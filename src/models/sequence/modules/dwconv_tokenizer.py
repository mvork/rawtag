"""Depthwise-separable convolutional tokenizer.

Designed for insertion at the encoder→bottleneck interface in `SequenceUNet`.
For pool-flexconv-mamba (d_model=32, expand=2, pool=[4,4,4]), this operates on
the bottleneck-shaped tensor (B, 256, 924).

Architecture (per the experiment spec):

    DepthwiseConv1d(d, kernel_size=k, groups=d, padding=k//2)
        ↓
    SiLU
        ↓
    PointwiseConv1d(d, kernel_size=1)
        ↓
    LayerNorm(d)

Param count: d*k + d*d + 2*d  (depthwise + pointwise + LayerNorm γ/β)
"""
import torch.nn as nn

from src.models.sequence.base import SequenceModule


class DWConvTokenizer(SequenceModule):
    def __init__(
        self,
        d_model: int,
        transposed: bool = True,
        kernel_size: int = 8,
        post_norm_activation: str = None,
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self.transposed = transposed
        self.kernel_size = kernel_size

        # padding = k//2 produces length L+1 for even k; we slice [:, :, :L] in
        # forward to keep length exactly preserved.
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size,
            groups=d_model, padding=kernel_size // 2,
        )
        self.act = nn.SiLU()
        self.pointwise = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

        # Intervention 4 (mamba-degeneracy-interventions.md): optional
        # asymmetric nonlinearity after the final LayerNorm to restore positive
        # kurtosis of the tokenizer output. None → identity (current default).
        if post_norm_activation is None:
            self.post_act = nn.Identity()
        else:
            act_cls = {
                "silu": nn.SiLU,
                "gelu": nn.GELU,
                "relu": nn.ReLU,
            }[post_norm_activation.lower()]
            self.post_act = act_cls()

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        # Bring x into (B, C, L) shape for Conv1d
        if not self.transposed:
            x = x.transpose(1, 2)

        L = x.shape[-1]
        y = self.depthwise(x)
        # length-preserving slice for even kernel size (padding=k//2 → length L+1)
        if y.shape[-1] != L:
            y = y[..., :L]
        y = self.act(y)
        y = self.pointwise(y)
        # LayerNorm normalizes the last dim → transpose channel to last
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = self.post_act(y)

        if not self.transposed:
            y = y.transpose(1, 2)
        return y, None

    def default_state(self, *args, **kwargs):
        return None


class DWConvTokenizerStack(SequenceModule):
    """N-layer depthwise-separable conv tokenizer with strided downsampling.

    Each block: DepthwiseConv1d(k, stride) → activation → PointwiseConv1d(1) → LayerNorm
    With n_blocks=3, stride=2: sequence length reduces by stride^n_blocks = 8×.
    For MTAT bottleneck input (B, 256, 924): output is (B, 256, ~116).

    The activation is applied INSIDE each block, so consecutive blocks always
    have a nonlinearity between them (i.e. block i ends with LayerNorm,
    block i+1 starts with DepthwiseConv1d → activation; the LN→DW transition
    is the "between layers" interface).

    Per-block param count: d*k + d + d^2 + d + 2d  (DW weights/bias + PW
    weights/bias + LayerNorm γ/β). For d=256, k=8 → 68,608 per block.
    """
    def __init__(
        self,
        d_model: int,
        transposed: bool = True,
        n_blocks: int = 3,
        kernel_size: int = 8,
        stride: int = 2,
        activation: str = "silu",
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self.transposed = transposed
        self.n_blocks = n_blocks
        self.kernel_size = kernel_size
        self.stride = stride

        act_cls = {
            "silu": nn.SiLU,
            "gelu": nn.GELU,
            "relu": nn.ReLU,
        }[activation.lower()]

        self.depthwise = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.pointwise = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_blocks):
            self.depthwise.append(nn.Conv1d(
                d_model, d_model, kernel_size,
                stride=stride, groups=d_model, padding=kernel_size // 2,
            ))
            self.acts.append(act_cls())
            self.pointwise.append(nn.Conv1d(d_model, d_model, kernel_size=1))
            self.norms.append(nn.LayerNorm(d_model))

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        if not self.transposed:
            x = x.transpose(1, 2)
        y = x
        for dw, act, pw, ln in zip(self.depthwise, self.acts, self.pointwise, self.norms):
            y = dw(y)
            y = act(y)
            y = pw(y)
            y = ln(y.transpose(1, 2)).transpose(1, 2)
        if not self.transposed:
            y = y.transpose(1, 2)
        return y, None

    def default_state(self, *args, **kwargs):
        return None
