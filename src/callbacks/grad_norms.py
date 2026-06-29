"""Per-component gradient norm callback.
Logs the L2 gradient norm per parameter group at every epoch end to wandb.
Groups are: S4_SSM_kernel, S4_projection, Mamba, FlexConv_MAGNet,
FlexConv_other, FFN, Encoder_decoder, Norm_bias, Other.

Usage:
    callbacks:
      grad_norms:
        log_every_n_epochs: 1
"""

import collections
import math

import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only


def _component_of(name: str, param) -> str:
    # 1. S4 SSM kernel: the S4 layer marks these with a low learning rate via _optim.
    #    After _apply_component_hparams, these still carry lr~0.001 because existing
    #    _optim keys take precedence during the merge.
    if hasattr(param, "_optim") and param._optim.get("lr", 0.01) < 0.005:
        return "S4_SSM_kernel"

    # 2. Mamba
    if ".mamba." in name:
        return "Mamba"

    # 3. FlexConv MAGNet kernel generator + Gaussian mask
    if ".conv.kernel." in name or ".conv.mask." in name:
        return "FlexConv_MAGNet"

    # 4. Other FlexConv parameters (linear projections, point-wise ops)
    if ".conv." in name:
        return "FlexConv_other"

    # 5. S4 projection layers (input D, output D inside the S4 block)
    if ".layer." in name:
        return "S4_projection"

    # 6. Feed-forward / channel-mix blocks
    if ".ff." in name or ".ffn." in name or name.startswith("ff") or ".ff_" in name:
        return "FFN"

    # 7. Encoder / decoder / task head
    if any(kw in name for kw in ("encoder", "decoder", "output_transform")):
        return "Encoder_decoder"

    # 8. Normalisation and bias terms
    if any(kw in name for kw in (".norm", "_norm", ".bn", ".ln", ".bias")):
        return "Norm_bias"

    return "Other"


class GradNormCallback(pl.Callback):
    """Log per-component gradient norm at the end of every N training epochs."""

    def __init__(self, log_every_n_epochs: int = 1):
        super().__init__()
        self._log_every = log_every_n_epochs
        # Accumulated sum of squared gradient norms per component per step
        self._sum_sq: dict[str, float] = collections.defaultdict(float)
        self._n_steps: int = 0

    def on_after_backward(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Accumulate per-component squared gradient norm after every backward pass."""
        for name, param in pl_module.named_parameters():
            if param.grad is None:
                continue
            comp = _component_of(name, param)
            self._sum_sq[comp] += param.grad.detach().norm().item() ** 2
        self._n_steps += 1

    @rank_zero_only
    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Log epoch-average gradient norm per component to wandb."""
        epoch = trainer.current_epoch
        if (epoch + 1) % self._log_every != 0:
            return
        if self._n_steps == 0 or not self._sum_sq:
            return

        logs = {}
        for comp, sum_sq in self._sum_sq.items():
            # RMS norm: sqrt(total_sum_sq / n_steps)
            rms_norm = math.sqrt(sum_sq / self._n_steps)
            logs[f"grad_norm/{comp}"] = rms_norm

        pl_module.log_dict(
            logs,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
        )

        # Reset accumulators for next epoch
        self._sum_sq.clear()
        self._n_steps = 0
