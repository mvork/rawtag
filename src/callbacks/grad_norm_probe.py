"""Gradient-flow probe for diagnosing Mamba bottleneck training health.
Fires five times per epoch, at 0/25/50/75/100% of the epoch's steps, and
reports for every Mamba block in the model

Usage:
    callbacks:
      grad_norm_probe:
        _name_: grad_norm_probe
        log_every_n_steps: 500
"""

import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

from src.callbacks._probe_common import (
    quarter_marks,
    find_all_mamba2simple,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _named_params(m2s):
    """Return {display_name: parameter} for the key Mamba2Simple tensors.

    Display names are space-padded for stdout alignment; use _clean_key() for
    wandb keys.
    """
    named = {}
    for attr, label in [
        ("A_log",   "A_log  "),
        ("dt_bias", "dt_bias"),
        ("D",       "D      "),
    ]:
        if hasattr(m2s, attr):
            named[label] = getattr(m2s, attr)

    for submod, attr, label in [
        ("in_proj",  "weight", "in_proj "),
        ("out_proj", "weight", "out_proj"),
        ("conv1d",   "weight", "conv1d  "),
    ]:
        mod = getattr(m2s, submod, None)
        if mod is not None and hasattr(mod, attr):
            named[label] = getattr(mod, attr)

    return named


def _clean_key(label: str) -> str:
    """Strip alignment whitespace from _named_params labels for use in wandb keys."""
    return label.strip().replace(" ", "_")


# Per-block grad/rel groups, keyed by Mamba2Simple sub-tensor labels.
_SSM_LABELS  = ("A_log  ", "dt_bias", "D      ")
_PROJ_LABELS = ("in_proj ", "out_proj", "conv1d  ")

# Global (whole-network) reference groups: (log_key, include_substrings, exclude_substrings)
_GLOBAL_GROUPS = [
    ("channel_mixer", ["c_layers"],                  [".mamba."]),
    ("decoder",       ["decoder.0.output_transform"], []),
    ("encoder",       ["encoder.0.weight"],          []),
    ("flexconv",      [".conv."],                    []),
]


def _group_rel(named, labels):
    """|grad| / |param| over the listed Mamba sub-tensors. None if no grads."""
    sq_g = 0.0
    sq_p = 0.0
    for lab in labels:
        p = named.get(lab)
        if p is None or p.grad is None:
            continue
        sq_g += p.grad.float().pow(2).sum().item()
        sq_p += p.float().detach().pow(2).sum().item()
    if sq_p <= 1e-24:
        return None
    return (sq_g ** 0.5) / (sq_p ** 0.5)


def _adamw_effective_update(p, state, group):
    """Return lr · ||m̂ / (√v̂ + eps)|| / ||param||, the AdamW per-step
    relative parameter change. None if state isn't ready or param is ≈ 0.
    """
    if not state or "exp_avg" not in state or "exp_avg_sq" not in state:
        return None

    step = state.get("step", 0)
    if isinstance(step, torch.Tensor):
        step = step.item()
    if step == 0:
        return None

    b1, b2 = group.get("betas", (0.9, 0.999))
    eps    = float(group.get("eps", 1e-8))
    lr     = float(group.get("lr", 0.0))

    bc1 = 1.0 - b1 ** step
    bc2 = 1.0 - b2 ** step
    if bc1 <= 0 or bc2 <= 0:
        return None

    m_hat  = state["exp_avg"].float() / bc1
    v_hat  = state["exp_avg_sq"].float() / bc2
    update = m_hat / (v_hat.sqrt() + eps)

    upd_norm   = update.norm().item()
    param_norm = p.float().detach().norm().item()
    if param_norm < 1e-12:
        return None
    return lr * upd_norm / param_norm


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

class GradNormProbeCallback(pl.Callback):
    """Logs per-Mamba-block gradient norms, |grad|/|param| ratios, and AdamW
    state at 0/25/50/75/100 % of each training epoch.

    Args:
        log_every_n_steps: Accepted for config back-compat; ignored (firing is
            now quarter-epoch based).
    """

    def __init__(self, log_every_n_steps: int = 500):
        super().__init__()
        self._log_every     = log_every_n_steps   # retained for back-compat
        self._marks         = {0: 0.0}            # {batch_idx: fraction}
        self._this_frac     = None                # set per marked batch, else None
        self._nan_inf_count = 0                   # per-epoch NaN/Inf events

    # ------------------------------------------------------------------
    # Epoch boundaries: recompute quarter marks; reset/flush NaN counter
    # ------------------------------------------------------------------

    @rank_zero_only
    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        self._marks = quarter_marks(trainer.num_training_batches)
        self._nan_inf_count = 0

    @rank_zero_only
    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        if trainer.logger:
            trainer.logger.log_metrics(
                {"optim/nan_inf_count": float(self._nan_inf_count)},
                step=trainer.global_step,
            )

    @rank_zero_only
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._this_frac = self._marks.get(batch_idx, None)

    # ------------------------------------------------------------------
    # Gradient snapshot — after backward(), before optimizer.step()
    # ------------------------------------------------------------------

    @rank_zero_only
    def on_before_optimizer_step(self, trainer: pl.Trainer,
                                  pl_module: pl.LightningModule, optimizer):
        blocks = find_all_mamba2simple(pl_module)

        # Per-step NaN/Inf check on Mamba grads (cheap, runs every step)
        for _, _, m2s in blocks:
            grads = [p.grad for p in _named_params(m2s).values() if p.grad is not None]
            if any(not torch.isfinite(g).all() for g in grads):
                self._nan_inf_count += 1
                break

        if self._this_frac is None:
            return

        frac = self._this_frac
        step = trainer.global_step
        epoch = trainer.current_epoch
        logs = {}

        print(f"\n[GradProbe] epoch={epoch} frac={frac:.2f} step={step}")

        # --- Global reference groups (printed once per mark) ---
        all_params = list(pl_module.named_parameters())
        glob_line = []
        for key, includes, excludes in _GLOBAL_GROUPS:
            sq_g = sq_p = 0.0
            for name, p in all_params:
                if p.grad is None or not any(s in name for s in includes):
                    continue
                if any(s in name for s in excludes):
                    continue
                sq_g += p.grad.float().pow(2).sum().item()
                sq_p += p.float().detach().pow(2).sum().item()
            if sq_p > 1e-24:
                rel = (sq_g ** 0.5) / (sq_p ** 0.5)
                logs[f"grad/rel/{key}"] = rel
                glob_line.append(f"{key}={rel:.3e}")
        if glob_line:
            print("  global grad/rel: " + "  ".join(glob_line))

        if not blocks:
            print("[GradProbe] WARNING: no Mamba2Simple blocks found")
            if logs and trainer.logger:
                trainer.logger.log_metrics(logs, step=step)
            return

        # --- Per-block grad norms per group + parameter gradients ---
        for label, _name, m2s in blocks:
            named = _named_params(m2s)
            ssm_rel  = _group_rel(named, _SSM_LABELS)
            proj_rel = _group_rel(named, _PROJ_LABELS)
            if ssm_rel is not None:
                logs[f"grad/rel/mamba_ssm/{label}"]  = ssm_rel
            if proj_rel is not None:
                logs[f"grad/rel/mamba_proj/{label}"] = proj_rel

            print(f"  block {label} grad norms per group:")
            print(f"    mamba_ssm ={ssm_rel if ssm_rel is None else f'{ssm_rel:.3e}'}  "
                  f"mamba_proj={proj_rel if proj_rel is None else f'{proj_rel:.3e}'}")

            print(f"  block {label} Mamba parameter gradients:")
            for name, p in named.items():
                g = p.grad
                if g is None:
                    print(f"    {name}: GRAD IS NONE  requires_grad={p.requires_grad}")
                    continue
                gnorm  = g.float().norm().item()
                pnorm  = p.float().detach().norm().item()
                ratio  = gnorm / max(pnorm, 1e-12)
                finite = torch.isfinite(g).all().item()
                if pnorm > 1e-12:
                    logs[f"grad/rel/mamba_{_clean_key(name)}/{label}"] = ratio
                print(f"    {name}: |grad|={gnorm:.3e}  |param|={pnorm:.3e}  "
                      f"ratio={ratio:.3e}  finite={finite}")

        if logs and trainer.logger:
            trainer.logger.log_metrics(logs, step=step)

    # ------------------------------------------------------------------
    # AdamW state snapshot — after optimizer.step()
    # ------------------------------------------------------------------

    @rank_zero_only
    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                           outputs, batch, batch_idx):
        if self._this_frac is None:
            return
        self._this_frac = None   # consume the mark for this batch

        blocks = find_all_mamba2simple(pl_module)
        if not blocks:
            return

        optimizer = trainer.optimizers[0]
        step = trainer.global_step

        # Pre-build param → group map (lr, betas, eps differ per group)
        param_to_group = {}
        for g in optimizer.param_groups:
            for q in g["params"]:
                param_to_group[id(q)] = g

        logs = {}
        for label, _name, m2s in blocks:
            print(f"  block {label} AdamW state (after step):")
            for name, p in _named_params(m2s).items():
                state = optimizer.state.get(p, {})
                if not state:
                    print(f"    {name}: no optimizer state yet")
                    continue
                key = f"{_clean_key(name)}/{label}"
                if "exp_avg" in state:
                    logs[f"optim/exp_avg_norm/{key}"]    = state["exp_avg"].float().norm().item()
                if "exp_avg_sq" in state:
                    logs[f"optim/exp_avg_sq_norm/{key}"] = state["exp_avg_sq"].float().norm().item()
                group = param_to_group.get(id(p))
                if group is not None:
                    eff = _adamw_effective_update(p, state, group)
                    if eff is not None:
                        logs[f"optim/effective_update/{key}"] = eff

                ea_norm    = state["exp_avg"].float().norm().item()    if "exp_avg"    in state else float("nan")
                ea_sq_norm = state["exp_avg_sq"].float().norm().item() if "exp_avg_sq" in state else float("nan")
                opt_step   = state.get("step", "?")
                print(f"    {name}: exp_avg_norm={ea_norm:.3e}  "
                      f"exp_avg_sq_norm={ea_sq_norm:.3e}  step={opt_step}")

        if logs and trainer.logger:
            trainer.logger.log_metrics(logs, step=step)
