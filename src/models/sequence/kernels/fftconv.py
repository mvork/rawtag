# Source: adapted from the s4-main repository (Gu, Goel, Ré, 2022); modified for this thesis.
"""Module for FFT convolution that accepts a flexible kernel parameterization."""

import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from src.models.sequence import SequenceModule
from src.models.sequence.kernels import registry as kernel_registry
from src.models.nn import Activation, DropoutNd

log = logging.getLogger(__name__)

contract = torch.einsum

try:
    from flashfftconv import FlashFFTConv
    has_flashfftconv = True
except ImportError:
    has_flashfftconv = False


def _next_power_of_2(n):
    return 1 << (int(math.ceil(math.log2(n))) if n > 0 else 0)

class FFTConv(SequenceModule):
    """Implements an FFT Convolution around a convolution kernel.

    d_model (H): Model dimension (in CNN terminology, this would be "channels").
    l_max (L): The maximum kernel length. Set l_max=None to always use a global kernel.
    channels: Can be interpreted as a number of "heads"; the SSM is a map from a 1-dim to C-dim sequence. It's not recommended to change this; instead, increase d_model for larger models.
    bidirectional: If True, convolution kernel will be two-sided.
    activation: Activation after the full convolution.
    transposed, dropout, tie_dropout: More general model options, see SequenceModule.
    mode: Which kernel algorithm to use. 'nplr' is the full S4 model; 'diag' is the simpler S4D. Other options can be found in the kernel registry.

    kernel_args: See the class .kernel.SSMKernel for the kernel constructor which accepts kernel_args. Relevant options that are worth considering and tuning include "mode", "init", "dt_min", "dt_max", "lr"
    """

    def __init__(
        self,
        d_model,
        l_max=None,
        channels=1,
        swap_channels=False,
        bidirectional=False,
        activation=None, # Activation after layer
        transposed=True,
        dropout=0.0,
        tie_dropout=False,
        drop_kernel=0.0,
        mode='dplr',
        kernel=None,
        fft_backend='auto', # 'auto', 'flash', or 'torch'
        **kernel_args,  # Arguments passed into inner convolution kernel
    ):
        super().__init__()
        self.d_model = d_model
        self.L = self.l_max = l_max
        self.bidirectional = bidirectional
        self.channels = channels
        self.transposed = transposed
        self.swap_channels = swap_channels


        if activation is not None and activation.startswith('glu'):
            channels *= 2
        self.activation = Activation(activation, dim=1 if self.transposed else -1)

        self.D = nn.Parameter(torch.randn(channels, self.d_model))

        if self.bidirectional:
            channels *= 2

        # Inner convolution kernel
        if mode is not None:
            assert kernel is None, "Pass either mode or kernel but not both"
            kernel, mode = mode, kernel
        kernel_cls = kernel_registry[kernel]
        self.kernel = kernel_cls(
            d_model=self.d_model,
            l_max=self.l_max,
            channels=channels,
            **kernel_args,
        )

        dropout_fn = DropoutNd if tie_dropout else nn.Dropout
        self.drop = dropout_fn(dropout) if dropout > 0.0 else nn.Identity()
        self.drop_kernel = nn.Dropout(drop_kernel) if drop_kernel > 0.0 else nn.Identity()

        # FlashFFTConv setup. FlashFFTConv only supports power-of-2 fft sizes
        # in [256, 4194304]; smaller sizes (deep U-Net levels with
        # l_max <= 127) must fall back to torch.fft.
        FLASH_FFT_MIN = 256
        FLASH_FFT_MAX = 4194304
        self._use_flash = False
        self._flash_fft = None
        if fft_backend == 'flash' and not has_flashfftconv:
            raise ImportError("fft_backend='flash' requires flashfftconv: pip install flashfftconv")
        if fft_backend in ('auto', 'flash') and has_flashfftconv and l_max is not None:
            fft_size = _next_power_of_2(2 * l_max)
            if FLASH_FFT_MIN <= fft_size <= FLASH_FFT_MAX:
                self._flash_fft = FlashFFTConv(fft_size, dtype=torch.bfloat16)
                self._flash_fft_size = fft_size
                self._use_flash = True
                log.info("FlashFFTConv initialized with fft_size=%d for l_max=%d", fft_size, l_max)
            elif fft_backend == 'flash':
                raise ValueError(
                    f"fft_backend='flash' requires fft_size in "
                    f"[{FLASH_FFT_MIN}, {FLASH_FFT_MAX}]; got fft_size={fft_size} "
                    f"(l_max={l_max}). Use fft_backend='auto' or increase l_max."
                )
            else:
                log.info(
                    "FlashFFTConv skipped: fft_size=%d for l_max=%d outside "
                    "[%d, %d]; falling back to torch.fft.",
                    fft_size, l_max, FLASH_FFT_MIN, FLASH_FFT_MAX,
                )

    def forward(self, x, state=None, rate=1.0, **kwargs): # absorbs return_output and transformer src mask
        """
        x: (B D L) if self.transposed else (B L D)
        """

        # Always work with (B D L) dimension in this module
        if not self.transposed: x = x.transpose(-1, -2)
        L = x.size(-1)

        # Cross-resolution rescaling. Folds the eval-time resolution rate (set
        # by src.utils.resolution.apply_resolution) into `rate`; defaults to 1.0
        # (no-op). The SSM kernel uses `rate` to scale dt and the kernel length.
        rate = rate * getattr(self, "_resolution_rate", 1.0)

        # Compute SS Kernel
        l_kernel = L if self.L is None else min(L, round(self.L / rate))
        k, k_state =  self.kernel(L=l_kernel, rate=rate, state=state) # (C H L) (B C H L)

        # Convolution
        if self.bidirectional:
            k0, k1 = rearrange(k, '(s c) h l -> s c h l', s=2)
            k = F.pad(k0, (0, L)) \
                    + F.pad(k1.flip(-1), (L, 0))
            # The above has an off-by-one in the reverse direction
            # This is a deliberate choice since the off-by-one should not affect any applications
            # This can be amended which may be very slightly slower
            # k = F.pad(k0, (0, L)) \
            #         + F.pad(k1[..., 1:].flip(-1), (L+1, 0)) \
            #         + F.pad(k1[..., :1], (0, l_kernel+L-1))

        # Kernel dropout
        k = self.drop_kernel(k)

        # FFT convolution: dispatch to FlashFFTConv or torch.fft
        if self._use_flash and self._flash_fft is not None and x.device.type == 'cuda':
            y = self._fftconv_flash(x, k, L, l_kernel)
        else:
            y = self._torch_fftconv(x, k, L, l_kernel)


        # Compute D term in state space equation - essentially a skip connection
        y = y + contract('bhl,ch->bchl', x, self.D)

        # Compute state update
        if state is not None:
            assert not self.bidirectional, "Bidirectional not supported with state forwarding"
            y = y + k_state #
            next_state = self.kernel.forward_state(x, state)
        else:
            next_state = None


        # Reshape to flatten channels
        if self.swap_channels:
            y = rearrange(y, 'b c h l -> b (h c) l')
        else:
            y = rearrange(y, 'b c h l -> b (c h) l')

        y = self.drop(y)  # DropoutNd better with transposed=True

        if not self.transposed: y = y.transpose(-1, -2)
        y = self.activation(y)

        return y, next_state

    def _torch_fftconv(self, x, k, L, l_kernel):
        """Standard FFT convolution using torch.fft.

        torch.fft does not support bf16/half on most builds, but the model runs
        under bf16-mixed autocast. Compute the transform in fp32 and restore the
        input dtype on the result. This fallback is reached whenever the conv
        length exceeds the preallocated FlashFFTConv buffer — e.g. the upsampling
        cross-resolution eval, where L exceeds the training l_max so the flash
        buffer (sized for l_max) is too small.
        """
        orig_dtype = x.dtype
        n = l_kernel + L
        k_f = torch.fft.rfft(k.float(), n=n)  # (C H L)
        x_f = torch.fft.rfft(x.float(), n=n)  # (B H L)
        y_f = contract('bhl,chl->bchl', x_f, k_f)
        y = torch.fft.irfft(y_f, n=n)[..., :L]  # (B C H L)
        return y.to(orig_dtype)

    def _fftconv_flash(self, x, k, L, l_kernel):
        """FFT convolution using FlashFFTConv (fused rfft->multiply->irfft kernel).

        FlashFFTConv expects:
          - u: (B, H, fft_size) in bfloat16
          - k: (H, fft_size) in float32 (per-channel call)
        Returns: (B, H, fft_size) in bfloat16
        """
        fft_n = l_kernel + L
        # If actual convolution length exceeds pre-allocated fft_size, fall back to torch
        if _next_power_of_2(fft_n) > self._flash_fft_size:
            return self._torch_fftconv(x, k, L, l_kernel)

        orig_dtype = x.dtype
        B, H, _ = x.shape
        C = k.shape[0]

        # Pad x to fft_size and cast to bfloat16
        x_pad = F.pad(x, (0, self._flash_fft_size - L)).to(torch.bfloat16)
        # Pad k to fft_size (keep float32 as required by FlashFFTConv)
        k_pad = F.pad(k, (0, self._flash_fft_size - k.shape[-1])).float()

        # FlashFFTConv operates on (B, H, fft_size) x (H, fft_size) -> (B, H, fft_size)
        # We need to compute the outer product over C channels
        parts = []
        for c in range(C):
            y_c = self._flash_fft(x_pad, k_pad[c])  # (B, H, fft_size)
            parts.append(y_c[..., :L].to(orig_dtype))
        return torch.stack(parts, dim=1)  # (B, C, H, L)

    def setup_step(self, **kwargs):
        self.kernel._setup_step(**kwargs)

    def step(self, x, state):
        """Step one time step as a recurrent model. Intended to be used during validation.

        x: (B H)
        state: (B H N)
        Returns: output (B H), state (B H N)
        """

        y, next_state = self.kernel.step(x, state) # (B C H)
        y = y + x.unsqueeze(-2) * self.D
        y = rearrange(y, 'b c h -> b (c h)')
        y = self.activation(y)
        return y, next_state

    def default_state(self, *batch_shape, device=None):
        # kernel is not a SequenceModule so it doesn't need to adhere to same interface
        # the kernel will know the device of its own parameters
        return self.kernel.default_state(*batch_shape)

    @property
    def d_state(self):
        return self.kernel.d_state

    @property
    def d_output(self):
        return self.d_model * self.channels

    @property
    def state_to_tensor(self):
        return self.kernel.state_to_tensor
