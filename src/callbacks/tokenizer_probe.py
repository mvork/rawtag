"""Per-epoch probe for the DWConv tokenizer at the encoder→bottleneck interface.

Usage:
    callbacks:
      tokenizer_probe:
        _name_: tokenizer_probe
        log_every_n_epochs: 1
        num_batches: 1
        dump_every_n_epochs: 5
"""
import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only


def _per_sample_l2(x: torch.Tensor) -> float:
    """Mean per-sample L2 norm (averages over all non-batch dims)."""
    return x.float().detach().flatten(1).norm(dim=1).mean().item()


def _channel_kurtosis_mean(x: torch.Tensor) -> float:
    """Mean over channels of per-channel kurtosis.

    x is (B, C, L). For each (b, c), compute kurtosis = E[(x-μ)^4]/σ^4 - 3
    over the time axis, then mean over (b, c).
    """
    x = x.float().detach()
    if x.dim() != 3:
        return float("nan")
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-8)
    m4 = ((x - mu) ** 4).mean(dim=-1)
    kurt = m4 / (var.squeeze(-1) ** 2) - 3.0     # (B, C)
    return kurt.mean().item()


def _to_device(item, device):
    if isinstance(item, torch.Tensor):
        return item.to(device)
    if isinstance(item, (list, tuple)):
        return type(item)(_to_device(t, device) for t in item)
    return item


class TokenizerProbeCallback(pl.Callback):
    """Per-epoch [Tokenizer] probe + linear-probe activation dump.

    Args:
        log_every_n_epochs: How often to compute & log the scalar metrics.
        num_batches: How many val batches to average the metrics over.
        dump_every_n_epochs: How often (in epochs) to save a .pt activation dump.
            Set to 0 to disable dumping entirely.
    """

    def __init__(
        self,
        log_every_n_epochs: int = 1,
        num_batches: int = 1,
        dump_every_n_epochs: int = 5,
    ):
        super().__init__()
        self._log_every = log_every_n_epochs
        self._num_batches = num_batches
        self._dump_every = dump_every_n_epochs
        self._dump_dir = None
        self._fixed_val_batch = None   # cached on first use

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_tokenizer(self, pl_module):
        """Return the tokenizer module on the UNet, or None."""
        unet = getattr(pl_module, "model", None)
        if unet is None:
            return None
        tok = getattr(unet, "tokenizer", None)
        return tok

    def _capture(self, tokenizer):
        """Register hooks to capture tokenizer input + LayerNorm output.

        Supports both:
          - DWConvTokenizer (single-block): `.depthwise` and `.norm` are Modules.
          - DWConvTokenizerStack (N-block): `.depthwise` and `.norms` are
            ModuleLists; we hook the FIRST depthwise input and the LAST norm
            output so the metric covers the full tokenizer's I/O.
        """
        captured = {}
        handles = []

        # Resolve which submodule to hook for input/output. The stack variant
        # has ModuleList .depthwise; the single variant has a Module .depthwise.
        dw = tokenizer.depthwise
        if isinstance(dw, nn.ModuleList):
            in_mod = dw[0]
        else:
            in_mod = dw

        out_mod = getattr(tokenizer, "norms", None)
        if isinstance(out_mod, nn.ModuleList):
            out_mod = out_mod[-1]
        else:
            out_mod = tokenizer.norm

        def _h_in(mod, inp, out):
            captured["x_in"] = inp[0].detach()
        handles.append(in_mod.register_forward_hook(_h_in))

        def _h_out(mod, inp, out):
            # LayerNorm sees the transposed tensor (B, L, C); we want (B, C, L)
            captured["x_out"] = out.detach().transpose(1, 2).contiguous()
        handles.append(out_mod.register_forward_hook(_h_out))

        def _remove():
            for h in handles:
                h.remove()
        return captured, _remove

    def _measure_batch(self, pl_module, batch, tokenizer):
        device = next(pl_module.parameters()).device
        batch_dev = tuple(_to_device(item, device) for item in batch)
        captured, remove = self._capture(tokenizer)
        try:
            with torch.no_grad():
                pl_module(batch_dev)
        finally:
            remove()
        if "x_in" not in captured or "x_out" not in captured:
            return {}
        return {
            "tokenizer/in_norm":        _per_sample_l2(captured["x_in"]),
            "tokenizer/out_norm":       _per_sample_l2(captured["x_out"]),
            "tokenizer/kurtosis_mean":  _channel_kurtosis_mean(captured["x_out"]),
        }

    def _run_measurement(self, pl_module, tokenizer):
        try:
            val_dl = pl_module.dataset.val_dataloader()
            if isinstance(val_dl, (list, tuple)):
                val_dl = val_dl[0]
        except Exception:
            return {}

        pl_module.eval()
        sums = {}
        n_ok = 0
        for i, batch in enumerate(val_dl):
            if i >= self._num_batches:
                break
            try:
                m = self._measure_batch(pl_module, batch, tokenizer)
                for k, v in m.items():
                    sums[k] = sums.get(k, 0.0) + v
                n_ok += 1
            except Exception as e:
                print(f"[TokenizerProbe] batch {i} error: {e}")
        pl_module.train()
        if n_ok == 0:
            return {}
        return {k: v / n_ok for k, v in sums.items()}

    def _resolve_dump_dir(self, trainer):
        """Pick the dump dir once: W&B run dir if active, else trainer.log_dir."""
        if self._dump_dir is not None:
            return self._dump_dir
        base = None
        logger = getattr(trainer, "logger", None)
        if logger is not None:
            exp = getattr(logger, "experiment", None)
            if exp is not None and hasattr(exp, "dir"):
                base = exp.dir
        if base is None:
            base = getattr(trainer, "log_dir", None) or os.getcwd()
        self._dump_dir = os.path.join(base, "probe_activations")
        os.makedirs(self._dump_dir, exist_ok=True)
        return self._dump_dir

    def _cache_fixed_val_batch(self, pl_module):
        if self._fixed_val_batch is not None:
            return self._fixed_val_batch
        try:
            val_dl = pl_module.dataset.val_dataloader()
            if isinstance(val_dl, (list, tuple)):
                val_dl = val_dl[0]
            for batch in val_dl:
                self._fixed_val_batch = batch
                break
        except Exception as e:
            print(f"[TokenizerProbe] could not cache fixed val batch: {e}")
        return self._fixed_val_batch

    def _dump_activations(self, trainer, pl_module, tokenizer, epoch):
        batch = self._cache_fixed_val_batch(pl_module)
        if batch is None:
            return
        device = next(pl_module.parameters()).device
        batch_dev = tuple(_to_device(item, device) for item in batch)
        captured, remove = self._capture(tokenizer)
        pl_module.eval()
        try:
            with torch.no_grad():
                pl_module(batch_dev)
        finally:
            remove()
            pl_module.train()
        if "x_out" not in captured:
            return

        labels = batch_dev[1] if len(batch_dev) >= 2 else None
        path = os.path.join(
            self._resolve_dump_dir(trainer),
            f"tokenizer_out_epoch_{epoch:03d}.pt",
        )
        payload = {
            "epoch": int(epoch),
            "batch_idx": 0,
            "x_input": captured.get("x_in", None).cpu() if "x_in" in captured else None,
            "tokenizer_out": captured["x_out"].cpu(),
            "labels": labels.detach().cpu() if isinstance(labels, torch.Tensor) else labels,
        }
        torch.save(payload, path)
        print(f"[TokenizerProbe] dumped activations → {path}")

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    @rank_zero_only
    def on_train_start(self, trainer, pl_module):
        tokenizer = self._find_tokenizer(pl_module)
        if tokenizer is None:
            print("[TokenizerProbe] no tokenizer found on pl_module.model — disabling")
            return
        # epoch-0 snapshot
        metrics = self._run_measurement(pl_module, tokenizer)
        if metrics and trainer.logger:
            trainer.logger.log_metrics(metrics, step=0)
        if metrics:
            print(
                f"[Tokenizer] init  "
                f"||in||={metrics.get('tokenizer/in_norm', float('nan')):.3f}  "
                f"||out||={metrics.get('tokenizer/out_norm', float('nan')):.3f}  "
                f"kurt={metrics.get('tokenizer/kurtosis_mean', float('nan')):.3f}"
            )

    @rank_zero_only
    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        if (epoch + 1) % self._log_every != 0:
            return
        tokenizer = self._find_tokenizer(pl_module)
        if tokenizer is None:
            return
        metrics = self._run_measurement(pl_module, tokenizer)
        if not metrics:
            return
        pl_module.log_dict(
            metrics,
            on_step=False, on_epoch=True, prog_bar=False,
            add_dataloader_idx=False, sync_dist=True,
        )
        print(
            f"[Tokenizer] epoch {epoch+1:02d}  "
            f"||in||={metrics['tokenizer/in_norm']:.3f}  "
            f"||out||={metrics['tokenizer/out_norm']:.3f}  "
            f"kurt={metrics['tokenizer/kurtosis_mean']:.3f}"
        )

    @rank_zero_only
    def on_validation_epoch_end(self, trainer, pl_module):
        if self._dump_every <= 0:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self._dump_every != 0:
            return
        tokenizer = self._find_tokenizer(pl_module)
        if tokenizer is None:
            return
        self._dump_activations(trainer, pl_module, tokenizer, epoch)
