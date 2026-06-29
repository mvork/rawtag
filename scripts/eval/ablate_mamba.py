#!/usr/bin/env python
"""
Inference-time ablation of Mamba blocks. Forces a chosen subset of Mamba blocks
to identity (residual pass-through) and re-runs validation, isolating the effect
of removing Mamba while leaving the surrounding scaffold intact.

Usage:
  python scripts/eval/ablate_mamba.py experiment=mtat/pool-flexconv-mamba \\
      +checkpoint=/path/to/epoch-019.ckpt +target=center +csv_out=results/ablation.csv
"""
import sys
import os
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import hydra
import torch
_orig_load = torch.load
def _load_unrestricted(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)
torch.load = _load_unrestricted
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf


# Match by class NAME (not isinstance) — Hydra changes cwd and can load the
# same module twice under different sys.path roots, defeating isinstance().
_MAMBA_LAYER_NAMES = {"MambaLayer", "BiMambaLayer"}


def find_mamba_layers(unet, target):
    """Yield (label, residual_block) for every SequenceResidualBlock whose
    inner `.layer` is a Mamba variant. We hook the block rather than the inner
    layer so the forward-hook return value is applied reliably.

    target ∈ {'center', 'outer', 'all'}.
    """
    if target in ("center", "all"):
        for i, blk in enumerate(getattr(unet, "c_layers", [])):
            inner = getattr(blk, "layer", None)
            if inner is not None and type(inner).__name__ in _MAMBA_LAYER_NAMES:
                yield f"c_layers[{i}]", blk

    if target in ("outer", "all"):
        for i, blk in enumerate(getattr(unet, "d_layers", [])):
            inner = getattr(blk, "layer", None)
            if inner is not None and type(inner).__name__ in _MAMBA_LAYER_NAMES:
                yield f"d_layers[{i}]", blk


def block_passthrough(module, inputs, output):
    """Make a SequenceResidualBlock behave as identity by returning its input.

    SequenceResidualBlock.forward(self, x, state=None, **kwargs) returns
    (y, state) where y = x + layer(prenorm(x)).  Returning (x, state)
    drops the layer contribution entirely — equivalent to "block removed,
    residual path passes x straight through".
    """
    x = inputs[0]
    if isinstance(output, tuple):
        return (x,) + tuple(output[1:])
    return x


@hydra.main(config_path="../../configs", config_name="config.yaml")
def main(cfg: DictConfig):
    ckpt_path = cfg.get("checkpoint", None)
    target    = cfg.get("target", "baseline")
    csv_out   = cfg.get("csv_out", None)

    if target not in {"baseline", "center", "outer", "all"}:
        raise ValueError(
            f"target must be one of baseline/center/outer/all, got '{target}'"
        )
    if ckpt_path is None:
        raise ValueError("+checkpoint=/path/to/file.ckpt is required")

    OmegaConf.set_struct(cfg, False)

    from train import SequenceLightningModule
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n=== Loading checkpoint ===\n  {ckpt_path}")
    pl_model = SequenceLightningModule.load_from_checkpoint(
        ckpt_path, cfg=cfg, map_location=device
    )
    pl_model = pl_model.to(device).eval()

    # Build self.dataset before trainer.validate(); setup() is idempotent here.
    pl_model.setup()

    print("\n=== Sanity prints ===")
    print(f"  pl_model.training:       {pl_model.training}  (must be False)")
    try:
        bn = next(m for m in pl_model.modules()
                  if isinstance(m, torch.nn.BatchNorm1d))
        print(f"  BN.running_mean[:4]:     {bn.running_mean[:4].tolist()}")
        print(f"  BN.running_var[:4]:      {bn.running_var[:4].tolist()}")
        print(f"  BN.num_batches_tracked:  {int(bn.num_batches_tracked.item())}")
    except StopIteration:
        print("  (no BatchNorm1d found — model uses LayerNorm only)")
    try:
        print(f"  dataset.sample_len:      {cfg.dataset.get('sample_len')}")
    except Exception:
        pass
    val_dls = pl_model.val_dataloader()
    val_dl  = val_dls[0] if isinstance(val_dls, (list, tuple)) else val_dls
    print(f"  len(val_dl):             {len(val_dl)}")
    print(f"  val_dl.batch_size:       {val_dl.batch_size}")

    # Register hooks for the chosen condition
    handles = []
    ablated_labels = []
    if target != "baseline":
        targets = list(find_mamba_layers(pl_model.model, target))
        if not targets:
            print(f"  WARNING: no Mamba layers found for target={target} "
                  f"(is this a Mamba-containing config?)")
        for label, blk in targets:
            inner_name = type(getattr(blk, "layer", blk)).__name__
            print(f"  ablating {label} ({inner_name}) — block→identity")
            handles.append(blk.register_forward_hook(block_passthrough))
            ablated_labels.append(label)

    # Default precision matches the training-time forward path; override with
    # +precision=... on the CLI.
    precision = cfg.get("precision", "16-mixed")
    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=True,
        precision=precision,
    )
    print(f"  trainer.precision:       {trainer.precision}")

    print(f"\n=== Running validation (target={target}) ===")
    results = trainer.validate(pl_model)

    # Aggregate metrics across val dataloaders (MTAT has just one)
    flat = {}
    for r in results:
        flat.update(r)

    print("\n=== Validation results ===")
    print(f"  ckpt:    {ckpt_path}")
    print(f"  target:  {target}")
    print(f"  ablated: {ablated_labels if ablated_labels else '(none)'}")
    for k in sorted(flat.keys()):
        v = flat[k]
        try:
            print(f"    {k}: {float(v):.6f}")
        except (TypeError, ValueError):
            print(f"    {k}: {v}")

    # Optional CSV append for easy aggregation across runs
    if csv_out:
        csv_path = Path(csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        # Pull experiment name from Hydra config (e.g. mtat/pool-mamba-mamba)
        exp_name = cfg.get("experiment", "unknown")
        row = {
            "experiment":          str(exp_name),
            "checkpoint":          os.path.basename(ckpt_path),
            "target":              target,
            "n_ablated":           len(ablated_labels),
            "ablated_labels":      "|".join(ablated_labels),
        }
        # Headline metric for MTAT
        for k in ("val/clip_roc_auc", "val/clip_pr_auc",
                  "val/roc_auc",      "val/pr_auc",
                  "val/loss",         "val/accuracy"):
            if k in flat:
                row[k] = float(flat[k])

        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)
        print(f"\n  → appended row to {csv_path}")

    # Clean up
    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()
