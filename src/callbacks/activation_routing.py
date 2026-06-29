"""Per-Mamba-scan routing probe.
Fires five times per epoch, at 0/25/50/75/100 % of the epoch's steps, and
reports for every Mamba SSM scan in the model

Usage:
    callbacks:
      activation_routing:
        _name_: activation_routing
        log_every_n_epochs: 1   # run on epochs where epoch % this == 0
        num_batches: 4          # val batches to average over per mark
"""

import math
import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only

from src.callbacks._probe_common import (
    quarter_marks,
    find_all_mamba_scans,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fnorm(t: torch.Tensor) -> float:
    """Mean per-sample L2 norm (averages over all non-batch dims)."""
    return t.float().detach().flatten(1).norm(dim=1).mean().item()


def _to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device)
    if isinstance(item, (list, tuple)):
        return type(item)(_to_device(t, device) for t in item)
    return item


# ---------------------------------------------------------------------------
# Callback
# ---------------------------------------------------------------------------

class ActivationRoutingCallback(pl.Callback):
    """Measures per-block routing metrics at 0/25/50/75/100 % of each epoch.

    Args:
        log_every_n_epochs: Run only on epochs where epoch % this == 0 (default 1).
        num_batches: Number of val batches to average over (default 4).
    """

    def __init__(self, log_every_n_epochs: int = 1, num_batches: int = 4):
        super().__init__()
        self._log_every   = log_every_n_epochs
        self._num_batches = num_batches
        self._marks       = {0: 0.0}

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def _measure_batch(self, pl_module, batch, scans):
        """One forward pass; return {scan_label: metrics} for all scans."""
        device = next(pl_module.parameters()).device
        batch_dev = tuple(_to_device(item, device) for item in batch)

        block_in = {}    # id(res_block) -> x_in
        scan_io  = {}     # label -> {"m_in", "m_out"}
        handles  = []
        hooked_blocks = set()

        def _mk_block_in(bid):
            def _h(mod, inp, out):
                block_in[bid] = inp[0].detach()
            return _h

        def _mk_scan(label):
            def _h(mod, inp, out):
                d = scan_io.setdefault(label, {})
                d["m_in"]  = inp[0].detach()
                d["m_out"] = out[0].detach()   # out = (y, state)
            return _h

        for label, res_block, scan_module, _m2s in scans:
            bid = id(res_block)
            if bid not in hooked_blocks:
                hooked_blocks.add(bid)
                handles.append(res_block.register_forward_hook(_mk_block_in(bid)))
            handles.append(scan_module.register_forward_hook(_mk_scan(label)))

        with torch.no_grad():
            pl_module(batch_dev)
        for h in handles:
            h.remove()

        results = {}
        for label, res_block, scan_module, m2s in scans:
            x_in_t = block_in.get(id(res_block))
            cap    = scan_io.get(label, {})
            if x_in_t is None or "m_out" not in cap:
                continue
            x_in  = x_in_t.float()         # (B, H, L)  block input
            m_out = cap["m_out"].float()   # (B, H, L)  this scan's output
            metrics = {}

            metrics["bn_x_norm"]         = _fnorm(x_in)
            metrics["block_mamba_ratio"] = _fnorm(m_out) / (_fnorm(x_in) + 1e-8)

            # ssm_share via D-zero re-run of just this scan
            if hasattr(m2s, "D") and "m_in" in cap:
                m_in_dev = cap["m_in"].to(device)
                D_backup = m2s.D.data.clone()
                m2s.D.data.zero_()
                with torch.no_grad():
                    ssm_out, _ = scan_module(m_in_dev)
                m2s.D.data.copy_(D_backup)
                ssm_out   = ssm_out.float().detach()
                D_contrib = m_out.to(ssm_out.device) - ssm_out
                full_norm = _fnorm(m_out)
                metrics["ssm_frac"]    = _fnorm(ssm_out)   / (full_norm + 1e-8)
                metrics["D_frac"]      = _fnorm(D_contrib) / (full_norm + 1e-8)
                metrics["D_absmax"]    = m2s.D.float().detach().abs().max().item()
                metrics["D_trainable"] = float(m2s.D.requires_grad)

            # dt_A_retained — parameter-only
            A_mean = dt_mean = None
            if hasattr(m2s, "A_log"):
                A = -torch.exp(m2s.A_log.float().detach())
                A_mean = A.mean().item()
            if hasattr(m2s, "dt_bias"):
                dt = torch.nn.functional.softplus(m2s.dt_bias.float().detach())
                dt_mean = dt.mean().item()
            if A_mean is not None and dt_mean is not None:
                metrics["dt_A_retained"] = math.exp(dt_mean * A_mean)

            results[label] = metrics
        return results

    def _run_measurement(self, pl_module, scans):
        """Average per-scan metrics over self._num_batches val batches."""
        try:
            val_dl = pl_module.dataset.val_dataloader()
            if isinstance(val_dl, (list, tuple)):
                val_dl = val_dl[0]
        except Exception:
            return {}

        pl_module.eval()
        accum = {}   # label -> {metric: sum}
        n_ok  = {}   # label -> count
        for i, batch in enumerate(val_dl):
            if i >= self._num_batches:
                break
            try:
                per_scan = self._measure_batch(pl_module, batch, scans)
                for label, m in per_scan.items():
                    a = accum.setdefault(label, {})
                    for k, v in m.items():
                        a[k] = a.get(k, 0.0) + v
                    n_ok[label] = n_ok.get(label, 0) + 1
            except Exception as e:
                print(f"[ActivationRouting] batch {i} error: {e}")
        pl_module.train()

        return {
            label: {k: v / n_ok[label] for k, v in a.items()}
            for label, a in accum.items() if n_ok.get(label, 0) > 0
        }

    # ------------------------------------------------------------------
    # Logging / printing
    # ------------------------------------------------------------------

    @staticmethod
    def _ssm_share(metrics):
        """ssm_share, or None when D is frozen at 0 / numerically zero."""
        D_absmax = metrics.get("D_absmax", 0.0)
        D_train  = metrics.get("D_trainable", 1.0)
        total    = metrics.get("D_frac", 0.0) + metrics.get("ssm_frac", 0.0)
        if (D_absmax > 1e-8 or D_train > 0.5) and total > 1e-8:
            return metrics["ssm_frac"] / total
        return None

    def _log_and_print(self, pl_module, per_scan, epoch, frac):
        print(f"\n[ActivationRouting] epoch={epoch} frac={frac:.2f}")
        log_dict = {}
        for label, m in per_scan.items():
            ssm_share = self._ssm_share(m)
            bmr = m.get("block_mamba_ratio", float("nan"))
            dar = m.get("dt_A_retained", float("nan"))
            xn  = m.get("bn_x_norm", float("nan"))

            log_dict[f"routing/signal/block_mamba_ratio/{label}"] = bmr
            log_dict[f"routing/params/dt_A_retained/{label}"]     = dar
            log_dict[f"bottleneck_input/x_norm/{label}"]          = xn
            if ssm_share is not None:
                log_dict[f"routing/share/ssm_share/{label}"] = ssm_share

            share_str = f"{ssm_share:.4f}" if ssm_share is not None else "[D frozen]"
            print(f"  scan {label}: block_mamba_ratio={bmr:.4f}  "
                  f"dt_A_retained={dar:.4f}  ssm_share={share_str}  "
                  f"bottleneck_input/x_norm={xn:.3f}")

        if log_dict and pl_module.logger:
            pl_module.logger.log_metrics(log_dict, step=pl_module.global_step)

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    @rank_zero_only
    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        self._marks = quarter_marks(trainer.num_training_batches)

    @rank_zero_only
    def on_train_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule,
                           outputs, batch, batch_idx):
        frac = self._marks.get(batch_idx, None)
        if frac is None:
            return
        epoch = trainer.current_epoch
        if self._log_every > 0 and epoch % self._log_every != 0:
            return

        unet = getattr(pl_module, "model", None)
        if unet is None or type(unet).__name__ != "SequenceUNet":
            return
        scans = find_all_mamba_scans(unet)
        if not scans:
            return

        per_scan = self._run_measurement(pl_module, scans)
        if per_scan:
            self._log_and_print(pl_module, per_scan, epoch, frac)
