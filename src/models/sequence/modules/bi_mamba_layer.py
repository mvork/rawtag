"""Bidirectional Mamba layer.

Two independent causal Mamba2 scans — one forward, one backward (input flipped) —
whose outputs are summed. This matches the mechanism in Bi-Mamba4TS (Liu et al. 2024):
no special bidirectional kernel is needed; the flip gives the backward context.

Interface: same as MambaLayer (SequenceModule), drop-in replacement as center_layer.
"""

from src.models.sequence.base import SequenceModule
from src.models.sequence.modules.mamba_layer import MambaLayer


class BiMambaLayer(SequenceModule):
    """Bidirectional Mamba2 via two independent causal scans.

    forward pass:
        y_fwd = MambaLayer(x)                    # left-to-right
        y_bwd = MambaLayer(x.flip(L)).flip(L)    # right-to-left
        return y_fwd + y_bwd

    x shape: (B, H, L) when transposed=True (UNet default), else (B, L, H).
    The two branches share no weights, so the model can learn asymmetric
    forward/backward representations independently.
    """

    def __init__(self, d_model: int, transposed: bool = True, **mamba_kwargs):
        super().__init__()
        self._d_model = d_model
        self._transposed = transposed
        self.forward_mamba = MambaLayer(d_model, transposed=transposed, **mamba_kwargs)
        self.backward_mamba = MambaLayer(d_model, transposed=transposed, **mamba_kwargs)

    @property
    def d_output(self):
        return self._d_model

    def forward(self, x, state=None, **kwargs):
        """
        x: (B, H, L) if transposed=True, else (B, L, H)
        returns: (B, H, L) or (B, L, H), same as input shape
        """
        flip_dim = -1 if self._transposed else 1

        y_fwd, _ = self.forward_mamba(x, state=state, **kwargs)
        y_bwd, _ = self.backward_mamba(x.flip(flip_dim), state=state, **kwargs)
        y_bwd = y_bwd.flip(flip_dim)

        return y_fwd + y_bwd, None

    def default_state(self, *args, **kwargs):
        return None
