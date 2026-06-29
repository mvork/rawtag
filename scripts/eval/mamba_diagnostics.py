#!/usr/bin/env python
"""
Two diagnostic checks for the Mamba bottleneck in a UNet model.

Check 1 — Init values: A and Δ ranges 
Check 2 — Bypass ratio: ||Mamba(x)|| / ||x|| at the bottleneck on a real batch

Usage (with or without a checkpoint):
    python scripts/eval/mamba_diagnostics.py experiment=mtat/pool-s4-mamba
    python scripts/eval/mamba_diagnostics.py experiment=mtat/pool-s4-mamba \\
        +checkpoint=/path/to/epoch-019.ckpt
"""

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import hydra 
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf


# ---------------------------------------------------------------------------
# Helpers to find Mamba2Simple blocks inside the model
# ---------------------------------------------------------------------------

def _find_mamba_blocks(module, prefix=""):
    """Walk the module tree, yielding (name, inner_mamba) pairs.

    Matches Mamba2Simple (GPU) and MambaCPUFallback by class name to stay robust
    against Hydra's cwd change loading the same module twice.
    """
    _MAMBA_LEAF_NAMES = {"Mamba2Simple", "MambaCPUFallback"}
    for name, child in module.named_modules():
        if type(child).__name__ in _MAMBA_LEAF_NAMES:
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, child


def _find_mamba_layers(unet):
    """Return (res_name, res_block, inner_layer, mamba_blocks) tuples for every
    SequenceResidualBlock in c_layers that wraps a Mamba / BiMamba layer.

    Class-name matching (not isinstance) for the same Hydra double-import reason
    as _find_mamba_blocks.
    """
    _MAMBA_LAYER_NAMES = {"MambaLayer", "BiMambaLayer"}

    results = []
    for i, block in enumerate(unet.c_layers):
        inner = getattr(block, "layer", None)
        if inner is None:
            continue
        if type(inner).__name__ in _MAMBA_LAYER_NAMES:
            mamba_blocks = list(_find_mamba_blocks(inner))
            if mamba_blocks:
                results.append((f"c_layers[{i}]", block, inner, mamba_blocks))
    return results


# ---------------------------------------------------------------------------
# Check 1 — Initialization values
# ---------------------------------------------------------------------------

def check_init_values(model):
    """
    Print A and Δ statistics for every Mamba2Simple block in the bottleneck.

    A_log is stored as log(A) where A > 0, so the actual eigenvalue fed to the
    SSM is  A_ssm = -exp(A_log)  (negative real part → stable decay).

    dt_bias is stored as  inv_softplus(Δ)  so the actual Δ is
    softplus(dt_bias).  The standard Mamba2 init draws Δ ~ Uniform(dt_min,
    dt_max) with dt_min=0.001, dt_max=0.1.
    """
    print("\n" + "=" * 60)
    print("CHECK 1 — Mamba init values")
    print("=" * 60)

    unet = model.model  # SequenceLightningModule → model attribute
    bottleneck_blocks = _find_mamba_layers(unet)

    if not bottleneck_blocks:
        print("  No Mamba blocks found in c_layers — is this the right model?")
        return

    for res_name, res_block, inner_layer, mamba_blocks in bottleneck_blocks:
        print(f"\n  Residual block: {res_name}")
        print(f"  Inner layer type: {type(inner_layer).__name__}")

        for mamba_path, mamba in mamba_blocks:
            mamba_cls = type(mamba).__name__
            print(f"\n    {mamba_cls} at '{mamba_path}':")

            if mamba_cls == "MambaCPUFallback":
                print("      Running on CPU — MambaCPUFallback has no SSM "
                      "parameters (A_log / dt_bias / D).")
                print("      Re-run on a GPU node to inspect real Mamba2Simple "
                      "init values.")
                continue

            # A: stored as log(A) with A > 0; SSM eigenvalue = -exp(A_log)
            A_ssm = -torch.exp(mamba.A_log.float().detach())
            print(f"      A_log range:  [{mamba.A_log.min().item():.4f}, "
                  f"{mamba.A_log.max().item():.4f}]")
            print(f"      A (SSM eig):  range [{A_ssm.min().item():.4f}, "
                  f"{A_ssm.max().item():.4f}]   "
                  f"mean {A_ssm.mean().item():.4f}")
            if A_ssm.max().item() >= 0:
                print("      WARNING: some A eigenvalues are non-negative "
                      "(unstable SSM)!")
            else:
                print("      A check PASSED (all negative)")

            # Δ: stored as inv_softplus(Δ); actual Δ = softplus(dt_bias)
            dt_actual = F.softplus(mamba.dt_bias.float().detach())
            print(f"      Δ (dt) range: [{dt_actual.min().item():.6f}, "
                  f"{dt_actual.max().item():.6f}]   "
                  f"mean {dt_actual.mean().item():.6f}")
            expected_range = (0.001, 0.1)
            if (dt_actual.min().item() < expected_range[0] * 0.01 or
                    dt_actual.max().item() > expected_range[1] * 100):
                print(f"      WARNING: Δ outside expected init range "
                      f"{expected_range} (possible drift or bad init)")
            else:
                print(f"      Δ check PASSED (within expected init range "
                      f"{expected_range})")

            # D: skip/feedthrough parameter
            D = mamba.D.float().detach()
            print(f"      D (skip):     range [{D.min().item():.4f}, "
                  f"{D.max().item():.4f}]   "
                  f"mean {D.mean().item():.4f}  "
                  f"(init=1 expected)")


# ---------------------------------------------------------------------------
# Check 2 — Bypass ratio (Mamba contribution magnitude)
# ---------------------------------------------------------------------------

def check_bypass_ratio(model, batch, device):
    """
    Measure ||Mamba(x)|| / ||x|| at every bottleneck Mamba block.

    Hooks the inner layer's input (post pre-norm) and output (pre outer skip):
        ratio_mamba = ||Mamba(x)|| / ||x||      output magnitude (≈0 suppressed,
                                                 ≈1 D-skip carries it)
        ratio_block = ||Mamba(x) - x|| / ||x||   how much Mamba changes its input
                                                 (≈0 near-identity)
    """
    print("\n" + "=" * 60)
    print("CHECK 2 — Mamba bypass ratio  ||Mamba(x)|| / ||x||")
    print("=" * 60)

    unet = model.model
    bottleneck_blocks = _find_mamba_layers(unet)

    if not bottleneck_blocks:
        print("  No Mamba blocks found in c_layers.")
        return

    model.eval()

    for res_name, res_block, inner_layer, _ in bottleneck_blocks:
        captured = {}

        def _hook_in(mod, inp, out):
            # inp[0] is (B, H, L) or (B, L, H) depending on transposed
            captured["layer_input"] = inp[0].detach().cpu()
            captured["layer_output"] = out[0].detach().cpu()  # out is (y, state)

        handle = inner_layer.register_forward_hook(_hook_in)

        # Pull one batch through the full model.
        # SequenceLightningModule.forward() expects the full batch tuple
        # (x, y, *z), not a raw tensor — move the audio tensor to device.
        batch_dev = []
        for item in batch:
            if isinstance(item, torch.Tensor):
                batch_dev.append(item.to(device))
            elif isinstance(item, (list, tuple)):
                batch_dev.append(
                    type(item)(
                        t.to(device) if isinstance(t, torch.Tensor) else t
                        for t in item
                    )
                )
            else:
                batch_dev.append(item)
        batch_dev = tuple(batch_dev)

        with torch.no_grad():
            _ = model(batch_dev)

        handle.remove()

        if not captured:
            print(f"  {res_name}: hook did not fire (block may not be reached)")
            continue

        inp_t = captured["layer_input"].float()   # prenormed x fed into MambaLayer
        out_t = captured["layer_output"].float()  # MambaLayer(prenormed x)

        # Mean per-position L2 over the feature axis (dim=1 in (B, H, L)).
        norm_dim = 1
        inp_norm   = inp_t.norm(dim=norm_dim).mean()
        out_norm   = out_t.norm(dim=norm_dim).mean()
        delta_norm = (out_t - inp_t).norm(dim=norm_dim).mean()

        ratio_mamba = out_norm / (inp_norm + 1e-8)
        ratio_block = delta_norm / (inp_norm + 1e-8)

        print(f"\n  Residual block: {res_name}  ({type(inner_layer).__name__})")
        print(f"    tensor shape (B, H, L): {tuple(inp_t.shape)}")
        print(f"    ||x||:                  {inp_norm.item():.6f}")
        print(f"    ||Mamba(x)||:           {out_norm.item():.6f}")
        print(f"    ||Mamba(x) - x||:       {delta_norm.item():.6f}")
        print(f"    ratio_mamba = ||Mamba(x)|| / ||x||:         {ratio_mamba.item():.6f}")
        print(f"    ratio_block = ||Mamba(x) - x|| / ||x||:     {ratio_block.item():.6f}")

        # Interpretation
        if ratio_mamba < 0.01:
            print("    ALERT: ratio_mamba < 0.01 — Mamba output is near-zero "
                  "(collapsed weights or broken init)")
        elif abs(ratio_mamba.item() - 1.0) < 0.05 and ratio_block < 0.05:
            print("    ALERT: ratio_mamba ≈ 1, ratio_block ≈ 0 — "
                  "D=1 skip is carrying the entire output; "
                  "selective SSM state is contributing nothing")
        elif ratio_block < 0.05:
            print("    WARNING: ratio_block < 0.05 — block is near-identity; "
                  "Mamba barely modifies its input")
        elif ratio_block < 0.1:
            print("    WARNING: ratio_block < 0.1 — Mamba contributes weakly")
        else:
            print("    OK: both ratios are in a healthy range")


# ---------------------------------------------------------------------------
# Entry point — Hydra config
# ---------------------------------------------------------------------------

@hydra.main(config_path="../../configs", config_name="config.yaml")
def main(cfg: DictConfig):
    import pytorch_lightning as pl

    # Allow passing a checkpoint via +checkpoint=... on the CLI
    ckpt_path = cfg.get("checkpoint", None)

    OmegaConf.set_struct(cfg, False)

    # Build the Lightning module (same path as train.py)
    from train import SequenceLightningModule

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ckpt_path:
        print(f"Loading checkpoint: {ckpt_path}")
        pl_model = SequenceLightningModule.load_from_checkpoint(
            ckpt_path, cfg=cfg, map_location=device
        )
    else:
        print("No checkpoint provided — using freshly initialised model.")
        pl_model = SequenceLightningModule(cfg)

    pl_model = pl_model.to(device)

    # ---- Check 1: init values (doesn't need data) ----
    check_init_values(pl_model)

    # ---- Check 2: bypass ratio (needs one real batch) ----
    # Build the dataloader the same way the trainer would
    from src.dataloaders import SequenceDataset

    pl_model.setup()  # sets up self.dataset
    dataset = pl_model.dataset

    # Grab the first split that has data
    for split in ("train", "val", "test"):
        try:
            dl = dataset.train_dataloader() if split == "train" else (
                dataset.val_dataloader()  if split == "val"   else
                dataset.test_dataloader()
            )
            # dl may be a list if there are multiple val/test loaders
            if isinstance(dl, (list, tuple)):
                dl = dl[0]
            batch = next(iter(dl))
            print(f"\nUsing one batch from '{split}' split for bypass ratio check.")
            break
        except Exception as e:
            print(f"Could not get batch from '{split}': {e}")
            batch = None

    if batch is not None:
        check_bypass_ratio(pl_model, batch, device)
    else:
        print("\nSkipping bypass ratio check (no data available).")


if __name__ == "__main__":
    main()
