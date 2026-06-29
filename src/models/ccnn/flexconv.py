# Source: adapted from the ccnn-main repository (Knigge, Romero, et al., 2023); modified for this thesis.
import math
import logging

import torch
import torch.nn.functional as F
from .ckconv import CKConv
from .ckconv import CKConvBase
from . import functional as ckconv_F
from . import linear as _linear_mod
from .functional.causal_conv import causal_padding, padding

# typing
from omegaconf import OmegaConf

try:
    from flashfftconv import FlashFFTConv
    has_flashfftconv = True
except ImportError:
    has_flashfftconv = False

log = logging.getLogger(__name__)


def _next_power_of_2(n):
    return 1 << (int(math.ceil(math.log2(n))) if n > 0 else 0)

class FlexConvBase(CKConvBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        data_dim: int,
        kernel_cfg: OmegaConf,
        conv_cfg: OmegaConf,
        mask_cfg: OmegaConf,
        separable: bool,
        l_max: int = None,
        fft_backend: str = "auto",
        **kwargs,
    ):
        # Unpack mask_config values:
        mask_type = mask_cfg.type
        mask_init_value = mask_cfg.init_value
        mask_learn_mean = mask_cfg.learn_mean
        mask_dynamic_cropping = mask_cfg.dynamic_cropping
        mask_threshold = mask_cfg.threshold
        mask_temperature = mask_cfg.temperature
        # Optional dedicated learning rate for mask params (paper recipe:
        # mask_params_lr_factor=0.1). When None, mask params train at base LR.
        mask_lr = mask_cfg.get("lr", None) if hasattr(mask_cfg, "get") else None

        if mask_type == "gaussian":
            init_spatial_value = mask_init_value * 1.667
        elif mask_type == "sigmoid":
            init_spatial_value = 1.0 - mask_init_value
        elif mask_type == "hann":
            init_spatial_value = mask_init_value
        else:
            raise NotImplementedError(f"Mask of type '{mask_type}' not implemented.")

        # Overwrite init_spatial value
        kernel_cfg.init_spatial_value = init_spatial_value

        # call super class
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            data_dim=data_dim,
            kernel_cfg=kernel_cfg,
            conv_cfg=conv_cfg,
            separable=separable,
        )

        # define convolution types
        conv_types = {
            "spatial": f"conv{self.data_dim}d",
            "fft": f"fftconv{self.data_dim}d",
        }
        # Save convolution functions in self:
        for (key, value) in conv_types.items():
            conv_types[key] = getattr(ckconv_F, value)
        self.conv_types = conv_types

        # FlashFFTConv setup. FlashFFTConv only supports power-of-2 fft sizes
        # in [256, 4194304]; smaller sizes (deep U-Net levels with
        # l_max <= 127) must fall back to torch.fft.
        FLASH_FFT_MIN = 256
        FLASH_FFT_MAX = 4194304
        self._use_flash = False
        self._flash_fft = None
        if fft_backend == "flash" and not has_flashfftconv:
            raise ImportError(
                "fft_backend='flash' requires flashfftconv: pip install flashfftconv"
            )
        if fft_backend in ("auto", "flash") and has_flashfftconv and l_max is not None:
            fft_size = _next_power_of_2(2 * l_max)
            if FLASH_FFT_MIN <= fft_size <= FLASH_FFT_MAX:
                self._flash_fft = FlashFFTConv(fft_size, dtype=torch.bfloat16)
                self._flash_fft_size = fft_size
                self._use_flash = True
                log.info(
                    "FlashFFTConv initialized with fft_size=%d for l_max=%d", fft_size, l_max
                )
            elif fft_backend == "flash":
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

        # Define mask constructor
        self.mask_constructor = globals()[f"{mask_type}_mask"]
        # Define root finder & cropper functions
        if self.causal:
            root_function = f"{mask_type}_min_root"
            crop_function = self.crop_kernel_positions_causal
        else:
            root_function = f"{mask_type}_max_abs_root"
            crop_function = self.crop_kernel_positions_centered
        self.root_function = globals()[root_function]
        self.crop_function = crop_function

        # Define learnable parameters of the mask
        mask_width_param = {
            "gaussian": {
                1: torch.Tensor([mask_init_value]),
                2: torch.Tensor([mask_init_value, mask_init_value]),
            },
            "sigmoid": {  # Not used
                1: torch.Tensor([0.0]),
                2: torch.Tensor([0.0, 0.0]),
            },
            "hann": {  # Not used
                1: torch.Tensor([init_spatial_value]),
                2: torch.Tensor([init_spatial_value, init_spatial_value]),
            },
        }[mask_type][self.data_dim]
        self.mask_width_param = torch.nn.Parameter(mask_width_param)

        mask_mean_param = {
            "gaussian": {
                1: torch.Tensor([1.0 if self.causal else 0.0]),
                2: torch.Tensor([0.0, 0.0]),
            },
            "sigmoid": {  # Not used
                1: torch.Tensor([mask_init_value]),  # TODO: Non-causal
                2: torch.Tensor([mask_init_value, mask_init_value]),
            },
            # "hann": {  # Not used
            #     1: torch.Tensor([1.0 - 0.5 / init_spatial_value]),  # TODO: Non-causal
            #     2: torch.Tensor(
            #         [1.0 - 0.5 / init_spatial_value, 1.0 - 0.5 / init_spatial_value]
            #     ),
            # },
        }[mask_type][self.data_dim]
        if mask_learn_mean:
            self.mask_mean_param = torch.nn.Parameter(mask_mean_param)
        else:
            self.register_buffer("mask_mean_param", mask_mean_param)

        # Tag mask params with a dedicated LR (consumed by train.py's _optim
        # merge at configure_optimizers). Matches flexconv-master/optim.py:106
        # where mask_params get lr = mask_params_lr_factor * base_lr.
        if mask_lr is not None:
            mask_optim = {"lr": float(mask_lr)}
            self.mask_width_param._optim = mask_optim
            if mask_learn_mean:
                self.mask_mean_param._optim = mask_optim

        # Define threshold of mask for dynamic cropping
        mask_threshold = mask_threshold * torch.ones(1)
        self.register_buffer("mask_threshold", mask_threshold, persistent=True)

        self.mask_temperature = mask_temperature

        # Save values in self
        self.dynamic_cropping = mask_dynamic_cropping

    def crop_kernel_positions_causal(
        self,
        kernel_pos: torch.Tensor,
        root: float,
    ):
        # In 1D, only one part of the array must be cut.
        if abs(root) >= 1.0:
            return kernel_pos
        else:
            # We not find the index from which the positions must be cropped
            # index = value - initial_linspace_value / step_size
            index = (
                torch.floor((root + 1.0) / self.linspace_stepsize).int().item()
            )  # TODO: zero?
            return kernel_pos[..., index:]

    def crop_kernel_positions_centered(
        self,
        kernel_pos: torch.Tensor,
        root: float,
    ):
        crops_needed = torch.abs(root) < 1.0

        mid_point = (
            torch.tensor(kernel_pos.shape[-self.data_dim :], device=kernel_pos.device)
            // 2
        )
        index = torch.ceil((root - 0.0) / self.linspace_stepsize + 1e-8).int()
        index_1 = mid_point - (index - 1)
        index_2 = mid_point + index

        slices = [
            slice(None),
        ] * len(kernel_pos.shape)

        for i, crop_needed in enumerate(crops_needed):
            if not crop_needed:
                pass
            else:
                slices[i + 2] = slice(index_1[i], index_2[i])

        return kernel_pos[tuple(slices)]

    def construct_masked_kernel(self, x):
        # Construct kernel
        # 1. Get kernel positions
        kernel_pos = self.handle_kernel_positions(x)
        # 2. dynamic cropping
        if self.dynamic_cropping:
            # Based on the current mean and sigma values, compute the [min, max] values of the array.
            with torch.no_grad():
                roots = self.root_function(
                    thresh=self.mask_threshold,
                    mean=self.mask_mean_param,
                    sigma=self.mask_width_param,
                    temperature=self.mask_temperature,  # Only used for sigmoid
                )
                kernel_pos = self.crop_function(kernel_pos, roots)
        # 3. chang-initialize self.Kernel if not done yet.
        self.chang_initialization(kernel_pos)
        # 4. sample the kernel
        x_shape = x.shape
        conv_kernel = self.Kernel(kernel_pos).view(
            -1, x_shape[1], *kernel_pos.shape[2:]
        )
        # 5. construct mask and multiply with conv-kernel
        mask = self.mask_constructor(
            kernel_pos,
            self.mask_mean_param.view(1, -1, *(1,) * self.data_dim),
            self.mask_width_param.view(1, -1, *(1,) * self.data_dim),
            temperature=self.mask_temperature,
        )
        # Cross-resolution renormalization (FlexConv Eq. 9). Defaults to 1.0
        # (no-op) unless src.utils.resolution.apply_resolution has set it.
        self.conv_kernel = mask * conv_kernel * getattr(self, "_resolution_norm", 1.0)
        # Return the masked kernel
        return self.conv_kernel


class FlexConv(FlexConvBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        data_dim: int,
        kernel_cfg: OmegaConf,
        conv_cfg: OmegaConf,
        mask_cfg: OmegaConf,
    ):
        # call super class
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            data_dim=data_dim,
            kernel_cfg=kernel_cfg,
            conv_cfg=conv_cfg,
            mask_cfg=mask_cfg,
            separable=False,
        )

    def forward(self, x):
        # 1. Compute the masked kernel
        conv_kernel = self.construct_masked_kernel(x)
        # 2. Compute convolution & return result
        # if the kernel is larger than 50, use fftconv
        if self.conv_use_fft and all(s > 50 for s in conv_kernel.shape[2:]):
            conv_type = self.conv_types["fft"]
        else:
            conv_type = self.conv_types["spatial"]
        out = conv_type(x, conv_kernel, self.bias, separable=False, causal=self.causal)
        return out


class SeparableFlexConv(FlexConvBase):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        data_dim: int,
        kernel_cfg: OmegaConf,
        conv_cfg: OmegaConf,
        mask_cfg: OmegaConf,
        l_max: int = None,
        fft_backend: str = "auto",
    ):
        # call super class
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            data_dim=data_dim,
            kernel_cfg=kernel_cfg,
            conv_cfg=conv_cfg,
            mask_cfg=mask_cfg,
            separable=True,
            l_max=l_max,
            fft_backend=fft_backend,
        )
        # Create the point-wise convolution
        ChannelMixerClass = getattr(_linear_mod, f"Linear{data_dim}d")
        self.channel_mixer = ChannelMixerClass(
            in_channels=in_channels,
            out_channels=out_channels,
            bias=conv_cfg.bias,
        )
        # initialize
        torch.nn.init.kaiming_normal_(self.channel_mixer.weight)
        if self.channel_mixer.bias is not None:
            torch.nn.init._no_grad_fill_(self.channel_mixer.bias, 0.0)

    def forward(self, x):
        # 1. Compute the masked kernel
        conv_kernel = self.construct_masked_kernel(x)
        # 2. Select convolution type: FlashFFTConv > torch.fft > spatial
        use_fft = self.conv_use_fft and all(s > 50 for s in conv_kernel.shape[2:])
        if use_fft and self._use_flash and x.device.type == "cuda":
            depthwise_out = self._flash_fftconv(x, conv_kernel)
        elif use_fft:
            depthwise_out = self.conv_types["fft"](
                x, conv_kernel, self.bias, separable=True, causal=self.causal
            )
        else:
            depthwise_out = self.conv_types["spatial"](
                x, conv_kernel, self.bias, separable=True, causal=self.causal
            )
        # 3. Pointwise channel mixing
        out = self.channel_mixer(depthwise_out)
        return out

    def _flash_fftconv(self, x, conv_kernel):
        """Separable FFT convolution using FlashFFTConv.

        FlashFFTConv computes convolution:    iFFT(FFT(x) * FFT(k))
        The existing paths compute correlation: iFFT(FFT(x) * conj(FFT(k)))
        Since linear_corr(x, k) = linear_conv(x, flip(k)) with an offset of K-1,
        we flip the kernel after padding and extract at the corrected offset.

        Args:
            x:           (B, H, L) input signal
            conv_kernel: (1, H, K) depthwise kernel from construct_masked_kernel
        Returns:         (B, H, L) convolution output
        """
        orig_L = x.shape[-1]
        orig_dtype = x.dtype

        # 1. Apply the same padding as fftconv1d
        if self.causal:
            x_padded, k_padded = causal_padding(x, conv_kernel)
        else:
            x_padded, k_padded = padding(x, conv_kernel)

        K_eff = k_padded.shape[-1]  # kernel length after causal even-padding
        L_padded = x_padded.shape[-1]

        # 2. Fall back to torch.fft if padded length exceeds pre-allocated buffer
        if L_padded > self._flash_fft_size:
            return self.conv_types["fft"](
                x, conv_kernel, self.bias, separable=True, causal=self.causal
            )

        # 3. Flip kernel (correlation -> convolution equivalence)
        k_padded = k_padded.flip(-1)

        # 4. Pad kernel to match x_padded length (same as fftconv1d)
        k_padded = F.pad(k_padded, [0, L_padded - K_eff])

        # 5. Pad both to fft_size, cast to required dtypes
        x_flash = F.pad(x_padded, (0, self._flash_fft_size - L_padded)).to(torch.bfloat16)
        k_flash = k_padded.squeeze(0)  # (1, H, fft_size) -> (H, fft_size)
        k_flash = F.pad(k_flash, (0, self._flash_fft_size - k_flash.shape[-1])).float()

        # 6. Fused FFT convolution
        out = self._flash_fft(x_flash, k_flash)  # (B, H, fft_size)

        # 7. Extract at offset K_eff-1 to match cross-correlation convention
        out = out[..., K_eff - 1 : K_eff - 1 + orig_L].to(orig_dtype)

        # 8. Add bias
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)

        return out


###############################
# Gaussian Masks / Operations #
###############################
def gaussian_mask(
    kernel_pos: torch.Tensor,
    mask_mean_param: torch.Tensor,
    mask_width_param: torch.Tensor,
    **kwargs,
):
    # mask.shape = [1, 1, Y, X] in 2D or [1, 1, X] in 1D
    return torch.exp(
        -0.5
        * (1.0 / (mask_width_param ** 2 + 1e-8) * (kernel_pos - mask_mean_param) ** 2).sum(
            1, keepdim=True
        )
    )


def gaussian_inv_thresh(
    thresh: float,
    mean: float,
    sigma: float,
    **kwargs,
):
    # Based on the threshold value, compute the value of the roots
    aux = sigma * torch.sqrt(-2.0 * torch.log(thresh))
    return torch.stack([mean - aux, mean + aux], dim=1)


def gaussian_min_root(
    thresh: float,
    mean: float,
    sigma: float,
    **kwargs,
):
    return torch.min(gaussian_inv_thresh(thresh, mean, sigma))


def gaussian_max_abs_root(
    thresh: float,
    mean: float,
    sigma: float,
    **kwargs,
):
    return torch.max(torch.abs(gaussian_inv_thresh(thresh, mean, sigma)), dim=1).values


###############################
# Sigmoid Masks / Operations #
###############################
def sigmoid_mask_1d(
    rel_positions: torch.Tensor,
    mask_params: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    return torch.sigmoid(
        kwargs["temperature"] * (rel_positions[0, 0] - mask_params[0, 0])
    )


def sigmoid_inv_thresh(
    thresh: float,
    mean: float,
    **kwargs,
):
    # Based on the threshold value, compute the value of the root
    #  = - 1/temp * ln(1/thresh - 1) + offset
    return -1.0 / kwargs["temperature"] * torch.log(1.0 / thresh - 1.0) + mean


# Alias for the function
sigmoid_min_root = sigmoid_inv_thresh


###############################
# Sigmoid Masks / Operations #
###############################
def hann_mask_1d(
    rel_positions: torch.Tensor,
    mask_params: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    return hann_mask(rel_positions[0, 0], mask_params[0, 0], mask_params[0, 1])


def hann_mask(
    x: torch.Tensor,
    mean: float,
    scale: float,
) -> torch.Tensor:
    return torch.sin(torch.pi * scale * (x - mean)) ** 2


def hann_inv_thresh(
    thresh: float,
    mean: float,
    sigma: float,
    **kwargs,
):
    return mean


# Alias for the function
hann_min_root = hann_inv_thresh