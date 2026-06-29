# Source: adapted from the ccnn-main repository (Knigge, Romero, et al., 2023); modified for this thesis.
import torch
import torch.nn as nn
from src.models.sequence.base import SequenceModule
from src.models.ccnn.ckconv import CKConv
from src.models.ccnn.flexconv import SeparableFlexConv
from src.models.nn import DropoutNd
from omegaconf import OmegaConf

class CKConvLayer(SequenceModule):
    """Wraps CKConv (kernel dynamically instantiated) as a SequenceModule
    """

    def __init__(
        self,
        d_model: int,
        transposed: bool = True,
        kernel_type: str = "MAGNet",
        kernel_no_layers: int = 3,
        kernel_hidden_channels: int = 32,
        kernel_omega_0: float = 100.0,
        kernel_alpha: float = 6.0,
        kernel_beta: float = 1.0,
        kernel_init_spatial_value: float = 1.0,
        kernel_bias: bool = True,
        kernel_size: str = "same",
        conv_type: str = "fftconv1d",
        conv_bias: bool = True,
        conv_use_fft: bool = True,
        causal: bool = False,
        chang_initialize: bool = True,
        dropout: float = 0.0,
        initializer: str = None,
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self._transposed = transposed

        # Build OmegaConf objects that CKConv expects
        kernel_cfg = OmegaConf.create({
            "type": kernel_type,
            "no_hidden": kernel_hidden_channels,
            "no_layers": kernel_no_layers,
            "nonlinearity": "GELU",
            "norm": "Identity",
            "omega_0": kernel_omega_0,
            "alpha": kernel_alpha,
            "beta": kernel_beta,
            "init_spatial_value": kernel_init_spatial_value,
            "bias": kernel_bias,
            "size": kernel_size,
            "causal": causal,
            "chang_initialize": chang_initialize,
            "steerable": False,
        })
        conv_cfg = OmegaConf.create({
            "type": conv_type,
            "bias": conv_bias,
            "use_fft": conv_use_fft,
            "padding": "same",
            "stride": 1,
            "causal": causal,
        })

        self.ckconv = CKConv(
            in_channels=d_model,
            out_channels=d_model,
            data_dim=1,
            kernel_cfg=kernel_cfg,
            conv_cfg=conv_cfg,
        )

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        # x shape: (B, H, L) if transposed, (B, L, H) otherwise
        if not self._transposed:
            x = x.transpose(1, 2)

        y = self.ckconv(x)  # CKConv expects (B, C, L), returns (B, C, L)

        if not self._transposed:
            y = y.transpose(1,2)

        return y, None

    def default_state(self, *args, **kwargs):
        return None


class FlexConvLayer(SequenceModule):
    """Wraps SeparableFlexConv (depthwise-separable CKConv + Gaussian kernel
    masking with dynamic cropping) as a SequenceModule.

    Matches the CCNN paper's S4Block structure:
        SeparableFlexConv -> GELU -> Dropout2d -> Linear(d->d) -> GELU

    The outer SequenceResidualBlock provides: PreNorm -> [this layer] -> Residual
    So the full block becomes: Norm -> Conv -> GELU -> Dropout2d -> Linear -> GELU -> +Residual
    """

    def __init__(
        self,
        d_model: int,
        transposed: bool = True,
        # Kernel params
        kernel_type: str = "MAGNet",
        kernel_no_layers: int = 3,
        kernel_hidden_channels: int = 32,
        kernel_omega_0: float = 1295.61,
        kernel_alpha: float = 6.0,
        kernel_beta: float = 1.0,
        kernel_init_spatial_value: float = 1.0,
        kernel_bias: bool = True,
        kernel_size: str = "same",
        # Conv params
        conv_bias: bool = True,
        conv_use_fft: bool = True,
        causal: bool = True,
        chang_initialize: bool = True,
        # Mask params (Gaussian mask with dynamic cropping from CCNN paper)
        mask_type: str = "gaussian",
        mask_init_value: float = 0.075,
        mask_learn_mean: bool = False,
        mask_dynamic_cropping: bool = True,
        mask_threshold: float = 0.1,
        mask_temperature: float = 0.0,
        # Optional dedicated LR for mask params (paper recipe: 0.1 * base_lr).
        # When None, mask params train at base LR.
        mask_lr: float = None,
        # Dropout2d (DropoutNd) between Linear and final GELU, matching CCNN paper
        dropout: float = 0.0,
        initializer: str = None,
        # FlashFFTConv
        l_max: int = None,
        fft_backend: str = "auto",
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self._transposed = transposed

        kernel_cfg = OmegaConf.create({
            "type": kernel_type,
            "no_hidden": kernel_hidden_channels,
            "no_layers": kernel_no_layers,
            "nonlinearity": "GELU",
            "norm": "Identity",
            "omega_0": kernel_omega_0,
            "alpha": kernel_alpha,
            "beta": kernel_beta,
            "init_spatial_value": kernel_init_spatial_value,
            "bias": kernel_bias,
            "size": kernel_size,
            "causal": causal,
            "chang_initialize": chang_initialize,
            "steerable": False,
        })
        conv_cfg = OmegaConf.create({
            "bias": conv_bias,
            "use_fft": conv_use_fft,
            "padding": "same",
            "stride": 1,
            "causal": causal,
        })
        mask_cfg = OmegaConf.create({
            "type": mask_type,
            "init_value": mask_init_value,
            "learn_mean": mask_learn_mean,
            "dynamic_cropping": mask_dynamic_cropping,
            "threshold": mask_threshold,
            "temperature": mask_temperature,
            "lr": mask_lr,
        })

        self.conv = SeparableFlexConv(
            in_channels=d_model,
            out_channels=d_model,
            data_dim=1,
            kernel_cfg=kernel_cfg,
            conv_cfg=conv_cfg,
            mask_cfg=mask_cfg,
            l_max=l_max,
            fft_backend=fft_backend,
        )

        # CCNN paper S4Block: Conv -> GELU -> Dropout2d -> Linear(d->d) -> GELU
        self.act1 = nn.GELU()
        self.drop = DropoutNd(dropout, transposed=True) if dropout > 0.0 else nn.Identity()
        self.linear = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.act2 = nn.GELU()

        # Match CCNN paper initialization (kaiming_normal_ + zero bias)
        nn.init.kaiming_normal_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        # x shape: (B, H, L) if transposed, (B, L, H) otherwise
        if not self._transposed:
            x = x.transpose(1, 2)

        # SeparableFlexConv -> GELU -> Dropout2d -> Linear(d->d) -> GELU
        y = self.conv(x)
        y = self.act1(y)
        y = self.drop(y)
        y = self.linear(y)
        y = self.act2(y)

        if not self._transposed:
            y = y.transpose(1, 2)

        return y, None

    def default_state(self, *args, **kwargs):
        return None