# Source: adapted from the mamba repository (Dao & Gu, 2024); modified for this thesis.
import torch
import torch.nn as nn
from src.models.sequence.base import SequenceModule


class MambaCPUFallback(nn.Module):
    """Shape-compatible Mamba substitute for CPU testing.

    Mimics Mamba2Simple's I/O: (B, L, D) -> (B, L, D).
    Uses a gated MLP with similar parameter count so that the full
    pipeline (forward, backward, optimizer step) can be validated
    without GPU. NOT meant to produce meaningful results.
    """

    def __init__(self, d_model, expand=2, **kwargs):
        super().__init__()
        d_inner = expand * d_model
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.act = nn.SiLU()

    def forward(self, x, **kwargs):
        # x: (B, L, D)
        xz = self.in_proj(x)           # (B, L, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)     # each (B, L, d_inner)
        y = x * self.act(z)            # gated activation
        return self.out_proj(y)         # (B, L, D)


class MambaLayer(SequenceModule):
    """Wraps Mamba2Simple as a SequenceModule.

    Mamba expects (B, L, D) -- channel last.
    UNet operates in (B, H, L) -- channel first (transposed=True).
    This adapter handles the transpose.

    Extra init-control parameters (all have Mamba2Simple defaults if omitted):
        dt_min       : lower bound for initial Δ (default 0.001)
        dt_max       : upper bound for initial Δ (default 0.1); raise to 0.5 to
                       make the SSM update state more aggressively at init.
        A_init_range : (lo, hi) for A uniform init (default (1, 16)); narrow to
                       (1, 4) to slow eigenvalue decay → longer initial memory.
        bias         : enable bias in in_proj / out_proj (default False); must be
                       True for z_init_bias to take effect.
        z_init_bias  : positive constant added to the z-gate slice of in_proj.bias
                       after construction. silu(z_init_bias) > 0 at init keeps the
                       gate open, preventing gradient starvation of the SSM.
                       Only applied when bias=True. (default 0.0 → no change)
    """

    def __init__(
        self,
        d_model: int,
        transposed: bool = True,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 256,
        dropout: float = 0.0,
        initializer: str = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        A_init_range: tuple = (1, 16),
        bias: bool = False,
        z_init_bias: float = 0.0,
        zero_D: bool = False,
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self._transposed = transposed

        if not torch.cuda.is_available():
            self.mamba = MambaCPUFallback(d_model, expand=expand)
        else:
            from src.models.sequence.modules.mamba2_simple import Mamba2Simple, causal_conv1d_fn
            headdim_actual = headdim if d_model * expand >= headdim else d_model * expand
            self.mamba = Mamba2Simple(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=headdim_actual,
                ngroups=ngroups,
                chunk_size=chunk_size,
                use_mem_eff_path=causal_conv1d_fn is not None,
                dt_min=dt_min,
                dt_max=dt_max,
                A_init_range=tuple(A_init_range),
                bias=bias,
            )
            # Warm up the z gate: add a positive constant to the z-branch bias so
            # silu(z) > 0 at init, keeping gradient flowing into the SSM.
            if z_init_bias != 0.0 and bias and hasattr(self.mamba, "in_proj") \
                    and self.mamba.in_proj.bias is not None:
                d_inner = self.mamba.d_inner
                with torch.no_grad():
                    self.mamba.in_proj.bias[:d_inner] += z_init_bias

            # Remove the D skip path entirely: zero it and freeze so that
            # output = SSM_state(x) only, with no feedthrough bypass.
            if zero_D and hasattr(self.mamba, "D"):
                with torch.no_grad():
                    self.mamba.D.zero_()
                self.mamba.D.requires_grad_(False)

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        # x: (B, H, L) if transposed
        if self._transposed:
            x = x.transpose(1, 2)  # -> (B, L, H) for Mamba

        # Cross-resolution timestep scale (set by apply_resolution); 1.0 = no-op.
        rate = getattr(self, "_resolution_rate", 1.0)
        y = self.mamba(x, rate=rate)  # (B, L, D) -> (B, L, D)

        if self._transposed:
            y = y.transpose(1, 2)  # -> (B, H, L)

        return y, None

    def default_state(self, *args, **kwargs):
        return None