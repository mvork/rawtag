#!/usr/bin/env python
"""
Linear / MLP probing of pretrained MTAT models. Freezes the backbone and trains a
shallow probe (linear or one-hidden MLP) on its features, either to test transfer
to other datasets or to localise where in the UNet musical information is
decodable. The two modes:
  --mode transfer  Train the probe on GTZAN / EmoMusic features.
  --mode depth     Train a probe at each intermediate UNet level using MTAT itself
                   (train→probe, val→early-stop, test→eval).

Probe training follows the MERT / MARBLE protocol (Li et al., ICLR 2024;
Yuan et al., NeurIPS 2023): Adam, ReduceLROnPlateau on the task validation
metric, early stopping, and best-checkpoint restore before the test evaluation.
Per-task defaults (epochs, patience, lr) come from the MARBLE MERT-v1-95M configs
and can be overridden on the CLI.

Usage:

  # GTZAN genre — linear AND MLP probes, MERT/MARBLE early stopping, test split:
  python scripts/eval/linear_probe.py \\
      --checkpoint checkpoints/epoch-015.ckpt \\
      --mode transfer --dataset gtzan --data-dir data/gtzan \\
      --probe both --split test

  # EmoMusic valence/arousal regression, bottleneck:
  python scripts/eval/linear_probe.py \\
      --checkpoint checkpoints/epoch-015.ckpt \\
      --mode transfer --dataset emomusic --data-dir data/emo \\
      --probe both --split test

  # Depth probe — MTAT multilabel tagging at all UNet levels:
  python scripts/eval/linear_probe.py \\
      --checkpoint checkpoints/epoch-015.ckpt \\
      --mode depth --probe both --split test
"""

import sys
import csv
import copy
import argparse
import functools
import collections
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ALL_LEVELS = ["level_0", "level_1", "level_2", "bottleneck"]

# Per-task probe-training defaults, taken verbatim from the MARBLE MERT-v1-95M
# probe configs (configs/probe.MERT-v1-95M.{GTZANGenre,EMO,MTT}.yaml).
# MERT (ICLR 2024 §B.2) specifies the *mechanism* (Adam, ReduceLROnPlateau,
# task-specific early-stopping patience, keep-best-val→test) and defers the
# numeric values to MARBLE. `monitor` names the higher-is-better val metric.
MARBLE_DEFAULTS = {
    "gtzan":    dict(max_epochs=100, early_stop_patience=20, plateau_patience=6, lr=5e-3, mlp_hidden=128, monitor="acc"),
    "emomusic": dict(max_epochs=100, early_stop_patience=20, plateau_patience=5, lr=1e-3, mlp_hidden=128, monitor="r2"),
    "deam":     dict(max_epochs=100, early_stop_patience=20, plateau_patience=5, lr=1e-3, mlp_hidden=128, monitor="r2"),
    "mtat":     dict(max_epochs=50,  early_stop_patience=10, plateau_patience=3, lr=1e-3, mlp_hidden=512, monitor="auroc"),
}
# mlp_hidden is smaller (128) for GTZAN/EMO than MARBLE's 512: those splits have
# only a few hundred *independent* songs, so a 512-unit head (~130K params) badly
# over-parameterises them. MTAT keeps 512 (tens of thousands of clips).

# MERT/MARBLE learning-rate grid, swept on the val metric when --lr-sweep is set.
LR_SWEEP_GRID = (1e-4, 5e-4, 1e-3, 5e-3, 1e-2)

# Dataset name → candidate directory names under data/, in priority order.
# EmoMusic is 'emomusic' on Snellius but 'emo' on some local setups, so we try
# both and use whichever exists. Used to resolve --data-dir when not given.
DATASET_DIRS = {
    "gtzan":    ["gtzan"],
    "deam":     ["deam"],
    "emomusic": ["emomusic", "emo"],
}


def resolve_data_dir(dataset):
    """First candidate dir under data/ that exists, else the first candidate."""
    candidates = DATASET_DIRS.get(dataset, [dataset])
    for cand in candidates:
        p = ROOT / "data" / cand
        if p.exists():
            return str(p)
    return str(ROOT / "data" / candidates[0])

# Standard pons2017 top-50 tag order
MTAT_TOP50_TAGS = [
    "guitar", "classical", "slow", "techno", "strings",
    "drums", "electronic", "rock", "fast", "piano",
    "ambient", "beat", "violin", "vocal", "synth",
    "female", "indian", "opera", "male", "singing",
    "vocals", "no vocals", "harpsichord", "loud", "quiet",
    "flute", "woman", "male vocal", "no vocal", "pop",
    "soft", "sitar", "solo", "man", "classic",
    "choir", "voice", "new age", "dance", "male voice",
    "female vocal", "beats", "harp", "cello", "no voice",
    "weird", "country", "metal", "female voice", "choral",
]

# Tag indices grouped by semantic category
TAG_CATEGORIES = {
    "instruments": [0, 4, 5, 9, 12, 14, 22, 25, 31, 42, 43],
    # guitar, strings, drums, piano, violin, synth, harpsichord, flute, sitar, harp, cello
    "genres":      [1, 3, 6, 7, 10, 16, 17, 29, 34, 37, 38, 46, 47],
    # classical, techno, electronic, rock, ambient, indian, opera, pop, classic, new age, dance, country, metal
    "vocal":       [13, 15, 18, 19, 20, 21, 26, 27, 28, 33, 35, 36, 39, 40, 44, 48, 49],
    # vocal, female, male, singing, vocals, no vocals, woman, male vocal, no vocal, man, choir, voice, male voice, female vocal, no voice, female voice, choral
    "tempo/mood":  [2, 8, 11, 23, 24, 30, 32, 41, 45],
    # slow, fast, beat, loud, quiet, soft, solo, beats, weird
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(ckpt_path, device="cuda"):
    """Load SequenceLightningModule from checkpoint and freeze all parameters."""
    from train import SequenceLightningModule
    from omegaconf import OmegaConf

    # Peek at stored hparams to inject disable_dataset before model construction
    # (prevents the dataset from being downloaded/set up during loading).
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt["hyper_parameters"]
    if isinstance(hparams, dict):
        hparams = OmegaConf.create(hparams)
    OmegaConf.set_struct(hparams, False)
    hparams.train.disable_dataset = True

    # PyTorch 2.6 changed the torch.load default to weights_only=True, which
    # blocks OmegaConf types stored inside Lightning checkpoints. PL's internal
    # load call doesn't pass weights_only, so we override temporarily.
    _orig_load = torch.load
    torch.load = functools.partial(_orig_load, weights_only=False)
    try:
        module = SequenceLightningModule.load_from_checkpoint(
            ckpt_path,
            cfg=hparams,
            map_location=device,
            strict=False,
        )
    finally:
        torch.load = _orig_load

    module.to(device).eval()

    for p in module.parameters():
        p.requires_grad_(False)

    return module


# ---------------------------------------------------------------------------
# Hook registration
# ---------------------------------------------------------------------------

def _pool_features(x, dim, pool):
    """Pool along `dim`. pool='mean' → (..., H); pool='mean_max' → (..., 2H)."""
    if pool == "mean":
        return x.mean(dim=dim)
    if pool == "mean_max":
        return torch.cat([x.mean(dim=dim), x.amax(dim=dim)], dim=-1)
    raise ValueError(f"Unknown pool: {pool!r} (expected 'mean' or 'mean_max')")


def register_hooks(module, pool="mean"):
    """Register forward hooks on the backbone to capture intermediate features.

    Dispatches on the backbone type:
      * UNet (SequenceUNet, has `d_layers`): a pre-hook on each DownPool layer
        captures the (B, H, L) input just before downsampling, plus the final
        LayerNorm for the bottleneck. Width grows with depth (32→…→256).
      * Isotropic (SequenceModel, has `layers`, no DownPool): see
        register_hooks_isotropic — a flat constant-width stack, so we hook
        evenly spaced layer OUTPUTS instead.

    Both produce the same level names (level_0/1/2 + bottleneck) so the rest of
    the depth-probe pipeline is identical.

    Returns:
        captured:     dict that will be populated during forward passes
        hooks:        list of hook handles (call h.remove() to clean up)
        feature_dims: dict mapping level name → feature dimension
    """
    from src.models.sequence.backbones.block import SequenceResidualBlock

    captured = {}
    hooks = []
    feature_dims = {}

    backbone = module.model

    # Isotropic backbones (SequenceModel) have no DownPool hierarchy.
    if not hasattr(backbone, "d_layers"):
        register_hooks_isotropic(backbone, pool, captured, hooks, feature_dims)
        return captured, hooks, feature_dims

    # --- UNet (pooling) backbone ---
    unet = backbone

    # Identify DownPool layers (non-residual layers in d_layers)
    pool_layers = [l for l in unet.d_layers if not isinstance(l, SequenceResidualBlock)]

    for i, pool_layer in enumerate(pool_layers):
        level_name = f"level_{i}"

        def make_pre_hook(name):
            def hook(mod, inp):
                # inp[0]: (B, H, L) in transposed mode → pool over L
                captured[name] = _pool_features(inp[0].detach(), dim=-1, pool=pool)
            return hook

        hooks.append(pool_layer.register_forward_pre_hook(make_pre_hook(level_name)))
        feature_dims[level_name] = None  # filled on first forward via infer_feature_dims

    # Bottleneck: hook the final LayerNorm
    # It receives (B, L_center, H_center) after the transpose-back (unet.py:178)
    def norm_hook(mod, inp, out):
        # out: (B, L_center, H_center) → pool over time
        captured["bottleneck"] = _pool_features(out.detach(), dim=1, pool=pool)

    hooks.append(unet.norm.register_forward_hook(norm_hook))
    feature_dims["bottleneck"] = unet.d_output * (2 if pool == "mean_max" else 1)

    return captured, hooks, feature_dims


def register_hooks_isotropic(backbone, pool, captured, hooks, feature_dims, n_levels=4):
    """Register hooks on an isotropic SequenceModel (flat, constant-width stack).

    An isotropic backbone has no DownPool layers — just `backbone.layers`, a stack
    of SequenceResidualBlocks at constant width `d_model`, followed by `backbone.norm`.
    We therefore capture `n_levels` representations at evenly spaced DEPTHS: the raw
    outputs of `n_levels - 1` intermediate layers (level_0 .. level_{n_levels-2}) plus
    the final normalised representation (bottleneck). This mirrors the 4-stage UNet
    probe (3 intermediate levels + bottleneck) so results drop into the same pipeline.

    Note: width is constant (= d_model) at every iso level, unlike the UNet whose
    feature_dim grows 32→64→128→256 with depth.

    A SequenceResidualBlock returns (y, state), so forward-hook `out` is a tuple → out[0].
    Captures are taken in the model's internal layout (transposed: (B, d, L) → pool
    over the last dim; else (B, L, d) → pool over dim 1).
    """
    layers = backbone.layers
    n = len(layers)
    pool_dim = -1 if getattr(backbone, "transposed", False) else 1

    # n_levels indices spread across the stack; idxs[-1] is the final layer.
    idxs = [round(k * (n - 1) / (n_levels - 1)) for k in range(n_levels)]

    def make_out_hook(name):
        def hook(mod, inp, out):
            feat = out[0] if isinstance(out, tuple) else out
            captured[name] = _pool_features(feat.detach(), dim=pool_dim, pool=pool)
        return hook

    # level_0 .. level_{n_levels-2}: raw outputs of the chosen intermediate layers.
    for level_i, layer_idx in enumerate(idxs[:-1]):
        name = f"level_{level_i}"
        hooks.append(layers[layer_idx].register_forward_hook(make_out_hook(name)))
        feature_dims[name] = None  # filled on first forward via infer_feature_dims

    # Bottleneck: final normalised representation (fall back to last layer if no norm).
    norm = getattr(backbone, "norm", None)
    if norm is not None and not isinstance(norm, nn.Identity):
        hooks.append(norm.register_forward_hook(make_out_hook("bottleneck")))
    else:
        hooks.append(layers[idxs[-1]].register_forward_hook(make_out_hook("bottleneck")))
    feature_dims["bottleneck"] = backbone.d_output * (2 if pool == "mean_max" else 1)


def infer_feature_dims(captured, feature_dims):
    """Fill in any None feature_dims from a captured batch (called after first forward)."""
    for level, feat in captured.items():
        if feature_dims.get(level) is None:
            feature_dims[level] = feat.shape[-1]
    return feature_dims


def standardize_features(train_feats, *other_feats):
    """Standardize tensors using train mean/std. Train stats only — no leakage.

    Returns a list of standardized tensors in input order: train first, then others.
    """
    mu  = train_feats.mean(dim=0, keepdim=True)
    std = train_feats.std(dim=0, keepdim=True).clamp_min(1e-6)
    return [(t - mu) / std for t in (train_feats, *other_feats)]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(module, dataloader, probe_levels, device, captured):
    """Run the frozen backbone on a dataloader and collect pooled features.

    Returns:
        feats:    Dict[level → torch.Tensor (N, H)]
        labels:   torch.Tensor (N, ...)
        clip_ids: torch.Tensor (N,)
    """
    feats = {l: [] for l in probe_levels}
    all_labels = []
    all_clip_ids = []
    total = len(dataloader)

    with torch.no_grad():
        for batch_idx, (x, labels, clip_ids) in enumerate(dataloader):
            x = x.to(device)
            # Encoder (linear projection (B,L,1)→(B,L,d_model)) then backbone;
            # hooks populate `captured`.
            x_enc, _ = module.encoder(x)
            module.model(x_enc)

            for level in probe_levels:
                feats[level].append(captured[level].cpu())
            all_labels.append(labels.cpu())
            all_clip_ids.append(clip_ids.cpu())

            if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == total:
                print(f"  Extracting features: {batch_idx + 1}/{total}")

    return (
        {l: torch.cat(v, dim=0) for l, v in feats.items()},
        torch.cat(all_labels, dim=0),
        torch.cat(all_clip_ids, dim=0),
    )


# ---------------------------------------------------------------------------
# Probe head, per-task validation metrics, and MERT/MARBLE-style training
# ---------------------------------------------------------------------------

def build_head(feature_dim, n_outputs, probe, mlp_hidden=512, dropout=0.2):
    """Build the probe head.

    probe='linear' → a single nn.Linear.
    probe='mlp'    → one hidden layer (MERT/MARBLE: 512 units, ReLU, dropout 0.2).
    """
    if probe == "linear":
        return nn.Linear(feature_dim, n_outputs)
    if probe == "mlp":
        return nn.Sequential(
            nn.Linear(feature_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, n_outputs),
        )
    raise ValueError(f"Unknown probe: {probe!r} (expected 'linear' or 'mlp')")


def resolve_probe_types(probe):
    """'both' → ['linear', 'mlp']; otherwise a single-element list."""
    return ["linear", "mlp"] if probe == "both" else [probe]


# --- Validation metrics (all higher-is-better; operate on raw head outputs) ---

def accuracy_metric(logits, labels):
    """Multiclass accuracy (GTZAN: MARBLE monitor 'val/acc')."""
    return (logits.argmax(dim=-1) == labels).float().mean().item()


def r2_uniform_metric(preds, labels):
    """Uniform-average R² over output dims (EMO: MARBLE monitor 'val/r2').

    Matches torchmetrics.R2Score(multioutput='uniform_average').
    """
    labels = labels.float()
    ss_res = ((labels - preds) ** 2).sum(dim=0)
    ss_tot = ((labels - labels.mean(dim=0, keepdim=True)) ** 2).sum(dim=0).clamp_min(1e-8)
    return (1.0 - ss_res / ss_tot).mean().item()


def macro_auroc_metric(logits, labels):
    """Macro ROC-AUC over multilabel tags with both classes present.

    MTT/MTAT: MARBLE monitor 'val/auroc'.
    """
    probs = torch.sigmoid(logits).numpy()
    y = labels.numpy()
    valid = [i for i in range(y.shape[1]) if 0 < y[:, i].sum() < len(y)]
    if not valid:
        return 0.0
    return float(roc_auc_score(y[:, valid], probs[:, valid], average="macro"))


def train_probe(feats, labels, feature_dim, n_outputs, loss_fn, device,
                val_feats, val_labels, val_metric_fn,
                probe="linear", mlp_hidden=512, dropout=0.2,
                lr=1e-3, batch_size=64, weight_decay=0.0,
                max_epochs=100, early_stop_patience=20,
                plateau_patience=5, plateau_factor=0.5, verbose=True):
    """Train a shallow probe with the MERT/MARBLE early-stopping protocol.

    Adam optimiser; ReduceLROnPlateau on the validation metric (mode='max');
    early stopping when the validation metric has not improved for
    `early_stop_patience` epochs; best-validation state restored before return.

    `val_metric_fn(logits, labels) -> float` must be higher-is-better and apply
    any softmax/sigmoid itself (it receives the raw head outputs).

    Returns:
        (head, best_val_metric)
    """
    head = build_head(feature_dim, n_outputs, probe, mlp_hidden, dropout).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=plateau_factor, patience=plateau_patience
    )

    loader = DataLoader(TensorDataset(feats, labels), batch_size=batch_size,
                        shuffle=True, drop_last=False)
    val_feats_d = val_feats.to(device)
    n = len(feats)

    best_metric = float("-inf")
    best_state = None
    epochs_no_improve = 0
    stop_epoch = max_epochs

    for epoch in range(1, max_epochs + 1):
        head.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = head(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)

        head.eval()
        with torch.no_grad():
            val_logits = head(val_feats_d).cpu()
        val_metric = val_metric_fn(val_logits, val_labels)
        sched.step(val_metric)

        improved = val_metric > best_metric + 1e-6
        if improved:
            best_metric = val_metric
            best_state = copy.deepcopy(head.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose:
            print(f"    Epoch {epoch}/{max_epochs}  loss={total_loss / n:.4f}"
                  f"  val_metric={val_metric:.4f}  best={best_metric:.4f}"
                  f"  lr={optimizer.param_groups[0]['lr']:.2e}"
                  f"{'  *' if improved else ''}")

        if epochs_no_improve >= early_stop_patience:
            stop_epoch = epoch
            if verbose:
                print(f"    Early stopping at epoch {epoch} "
                      f"(no val improvement for {early_stop_patience} epochs)")
            break

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    print(f"    Selected best-val checkpoint: val_metric={best_metric:.4f} "
          f"(trained {stop_epoch}/{max_epochs} epochs)")
    return head, best_metric


def train_probe_lr_sweep(lr_grid, **kwargs):
    """Train one probe per lr (on the already-extracted features) and keep the best.

    Features are extracted once upstream, so this only pays head-training cost.
    Returns (best_head, best_lr, best_val_metric).
    """
    best = {"metric": float("-inf"), "head": None, "lr": None}
    print(f"    LR sweep over {list(lr_grid)} (best-on-val)")
    for lr in lr_grid:
        head, metric = train_probe(lr=lr, verbose=False, **kwargs)
        marker = "  *" if metric > best["metric"] else ""
        print(f"      lr={lr:.0e}  val_metric={metric:.4f}{marker}")
        if metric > best["metric"]:
            best.update(metric=metric, head=head, lr=lr)
    print(f"    Best lr={best['lr']:.0e}  (val_metric={best['metric']:.4f})")
    return best["head"], best["lr"], best["metric"]


def fit_probe(args, **kwargs):
    """Fit a probe: a single fixed-lr run, or an lr sweep if --lr-sweep is set.

    `kwargs` are the train_probe arguments *except* lr (which fit_probe supplies).
    """
    if args.lr_sweep:
        head, _, _ = train_probe_lr_sweep(LR_SWEEP_GRID, **kwargs)
        return head
    head, _ = train_probe(lr=args.lr, **kwargs)
    return head


# ---------------------------------------------------------------------------
# Mode A — Transfer probe (external dataset)
# ---------------------------------------------------------------------------

def run_transfer_probe(module, args, captured, feature_dims, device):
    """Train and evaluate shallow probes on an external dataset (Mode A)."""
    levels = list(args.levels)
    probe_types = resolve_probe_types(args.probe)
    print(f"\n=== Transfer probe — dataset={args.dataset}, levels={levels}, "
          f"probes={probe_types}, pool={args.pool}, standardize={args.standardize} ===")
    print(f"    MERT/MARBLE: max_epochs={args.max_epochs}, "
          f"early_stop_patience={args.early_stop_patience}, "
          f"plateau_patience={args.plateau_patience}, mlp_hidden={args.mlp_hidden}, "
          f"lr={'SWEEP' + str(list(LR_SWEEP_GRID)) if args.lr_sweep else args.lr}")

    train_dl, eval_dl, n_classes, class_names, task, val_dl = \
        build_downstream_dataloaders(args, want_val=True)

    if task == "regression":
        return run_transfer_probe_regression(
            module, args, captured, feature_dims, device,
            train_dl, eval_dl, val_dl, n_classes, class_names, probe_types,
        )

    # --- Classification path (GTZAN) ---
    if val_dl is None:
        print("  [warn] no separate val split available; using the eval split for "
              "early stopping (LEAKAGE). Pass --split test to avoid this.")
        val_dl = eval_dl

    print("\nExtracting train features...")
    train_feats, train_labels, _ = extract_features(module, train_dl, levels, device, captured)
    feature_dims = infer_feature_dims(captured, feature_dims)

    print("Extracting val features...")
    val_feats_all, val_labels, _ = extract_features(module, val_dl, levels, device, captured)

    print(f"Extracting eval features ({args.split} split)...")
    eval_feats, eval_labels, eval_clip_ids = extract_features(module, eval_dl, levels, device, captured)

    results = []
    predictions = {}

    for probe in probe_types:
        for level in levels:
            fdim = feature_dims[level]
            print(f"\n--- Probe: {probe} | Level: {level} | feature_dim={fdim} ---")

            tr = train_feats[level]
            ev = eval_feats[level]
            va = val_feats_all[level]
            if args.standardize:
                tr, ev, va = standardize_features(tr, ev, va)

            head = fit_probe(
                args,
                feats=tr, labels=train_labels, feature_dim=fdim, n_outputs=n_classes,
                loss_fn=nn.CrossEntropyLoss(), device=device,
                val_feats=va, val_labels=val_labels, val_metric_fn=accuracy_metric,
                probe=probe, mlp_hidden=args.mlp_hidden, dropout=args.dropout,
                batch_size=args.batch_size, weight_decay=args.weight_decay,
                max_epochs=args.max_epochs, early_stop_patience=args.early_stop_patience,
                plateau_patience=args.plateau_patience, plateau_factor=args.plateau_factor,
            )

            # Eval — clip-level aggregation (avg softmax per clip)
            with torch.no_grad():
                all_probs = torch.softmax(head(ev.to(device)), dim=-1).cpu()

            clip_to_probs = collections.defaultdict(list)
            clip_to_label = {}
            for prob, label, cid in zip(all_probs, eval_labels, eval_clip_ids):
                cid = cid.item()
                clip_to_probs[cid].append(prob)
                clip_to_label[cid] = label.item()

            clip_avg_probs = {cid: torch.stack(v).mean(0) for cid, v in clip_to_probs.items()}
            clip_ids_sorted = sorted(clip_avg_probs)
            prob_matrix = torch.stack([clip_avg_probs[c] for c in clip_ids_sorted]).numpy()
            true_labels = np.array([clip_to_label[c] for c in clip_ids_sorted])
            pred_labels = prob_matrix.argmax(axis=1)

            n_clips = len(clip_ids_sorted)
            accuracy = (pred_labels == true_labels).mean()

            class_correct = collections.defaultdict(int)
            class_total = collections.defaultdict(int)
            for pred, true in zip(pred_labels, true_labels):
                class_total[true] += 1
                if pred == true:
                    class_correct[true] += 1

            print(f"  Clips evaluated : {n_clips}")
            print(f"  Accuracy        : {accuracy * 100:.1f}%")
            if class_names:
                print("  Per-class accuracy:")
                for i, name in enumerate(class_names):
                    if class_total[i] > 0:
                        acc_i = class_correct[i] / class_total[i]
                        print(f"    {name:<12}  {acc_i * 100:5.1f}%  "
                              f"({class_correct[i]}/{class_total[i]})")

            results.append({"probe": probe, "level": level, "feature_dim": fdim,
                            "metric": "accuracy", "value": float(accuracy),
                            "split": args.split, "dataset": args.dataset})
            predictions[f"{probe}:{level}"] = {
                "probe": probe, "level": level,
                "clip_ids": clip_ids_sorted, "true": true_labels,
                "pred": pred_labels, "probs": prob_matrix,
            }

    if args.save_predictions:
        save_predictions(args.save_predictions, predictions, class_names)

    return results


def run_transfer_probe_regression(module, args, captured, feature_dims, device,
                                   train_dl, eval_dl, val_dl, n_classes, class_names,
                                   probe_types):
    """Train and evaluate regression probes (valence + arousal).

    Early stopping on uniform-average R² (MARBLE EMO monitor 'val/r2'); reports
    R², Pearson r and RMSE per dimension on the test split (clip-level).
    """
    from scipy.stats import pearsonr

    if val_dl is None:
        print("  [warn] no separate val split available; using the eval split for "
              "early stopping (LEAKAGE). Pass --split test to avoid this.")
        val_dl = eval_dl

    print("\nExtracting train features...")
    train_feats, train_labels, _ = extract_features(module, train_dl, ["bottleneck"], device, captured)
    feature_dims = infer_feature_dims(captured, feature_dims)
    fdim = feature_dims["bottleneck"]
    print(f"  feature_dim={fdim}, n_train_segments={len(train_labels)}")

    print("Extracting val features...")
    val_feats, val_labels, _ = extract_features(module, val_dl, ["bottleneck"], device, captured)

    print(f"Extracting eval features ({args.split} split)...")
    eval_feats, eval_labels, eval_clip_ids = extract_features(module, eval_dl, ["bottleneck"], device, captured)

    dim_names = class_names if class_names else ["dim_0", "dim_1"]
    results = []

    for probe in probe_types:
        print(f"\n--- Probe: {probe} | Level: bottleneck | feature_dim={fdim} ---")

        tr = train_feats["bottleneck"]
        ev = eval_feats["bottleneck"]
        va = val_feats["bottleneck"]
        if args.standardize:
            tr, ev, va = standardize_features(tr, ev, va)

        head = fit_probe(
            args,
            feats=tr, labels=train_labels.float(), feature_dim=fdim, n_outputs=n_classes,
            loss_fn=nn.MSELoss(), device=device,
            val_feats=va, val_labels=val_labels.float(), val_metric_fn=r2_uniform_metric,
            probe=probe, mlp_hidden=args.mlp_hidden, dropout=args.dropout,
            batch_size=args.batch_size, weight_decay=args.weight_decay,
            max_epochs=args.max_epochs, early_stop_patience=args.early_stop_patience,
            plateau_patience=args.plateau_patience, plateau_factor=args.plateau_factor,
        )

        with torch.no_grad():
            all_preds = head(ev.to(device)).cpu()   # (N_segments, 2)

        # Aggregate segments → clip by averaging predictions
        clip_to_preds = collections.defaultdict(list)
        clip_to_labels = {}
        for pred, label, cid in zip(all_preds, eval_labels, eval_clip_ids):
            cid = cid.item()
            clip_to_preds[cid].append(pred)
            clip_to_labels[cid] = label
        clip_ids_sorted = sorted(clip_to_preds)
        pred_matrix = torch.stack([torch.stack(clip_to_preds[c]).mean(0)
                                   for c in clip_ids_sorted]).numpy()
        true_matrix = torch.stack([clip_to_labels[c]
                                   for c in clip_ids_sorted]).float().numpy()

        print(f"\nResults — probe={probe} | bottleneck | {args.split} set")
        print(f"  Clips evaluated : {len(clip_ids_sorted)}")
        print(f"  {'Dimension':<10}  {'R2':>8}  {'Pearson r':>10}  {'RMSE':>8}")
        print(f"  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*8}")
        for i, dim in enumerate(dim_names):
            pred_i = pred_matrix[:, i]
            true_i = true_matrix[:, i]
            ss_res = float(np.sum((true_i - pred_i) ** 2))
            ss_tot = float(np.sum((true_i - true_i.mean()) ** 2)) + 1e-8
            r2 = 1.0 - ss_res / ss_tot
            r, _ = pearsonr(true_i, pred_i)
            rmse = float(np.sqrt(np.mean((pred_i - true_i) ** 2)))
            print(f"  {dim:<10}  {r2:>8.4f}  {r:>10.4f}  {rmse:>8.4f}")
            for metric, value in (("r2", r2), ("r", float(r)), ("rmse", rmse)):
                results.append({"probe": probe, "level": "bottleneck", "feature_dim": fdim,
                                "metric": f"{dim}_{metric}", "value": float(value),
                                "split": args.split, "dataset": args.dataset})

    return results


def build_downstream_dataloaders(args, want_val=False):
    """Return (train_dl, eval_dl, n_classes, class_names, task, val_dl).

    val_dl is None unless want_val=True and a held-out validation split distinct
    from the eval split is available.
    """
    val_dl = None

    if args.dataset == "gtzan":
        from src.dataloaders.gtzan import GTZANDataset
        eval_split = "valid" if args.split == "validation" else args.split
        train_ds = GTZANDataset(root=args.data_dir, split="train",
                                sample_len=args.sample_len, target_sr=16000)
        eval_ds = GTZANDataset(root=args.data_dir, split=eval_split,
                               sample_len=args.sample_len, target_sr=16000)
        if want_val and eval_split != "valid":
            val_ds = GTZANDataset(root=args.data_dir, split="valid",
                                  sample_len=args.sample_len, target_sr=16000)
            val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=4, pin_memory=True)
        n_classes = 10
        class_names = GTZANDataset.GENRES
        task = "classification"

    elif args.dataset == "deam":
        from src.dataloaders.deam import DEAMDataset
        eval_split = "val" if args.split in ("validation", "valid") else args.split
        train_ds = DEAMDataset(root=args.data_dir, split="train",
                               sample_len=args.sample_len, target_sr=16000)
        eval_ds = DEAMDataset(root=args.data_dir, split=eval_split,
                              sample_len=args.sample_len, target_sr=16000)
        if want_val and eval_split != "val":
            val_ds = DEAMDataset(root=args.data_dir, split="val",
                                 sample_len=args.sample_len, target_sr=16000)
            val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=4, pin_memory=True)
        n_classes = 2
        class_names = DEAMDataset.DIMENSIONS
        task = "regression"

    elif args.dataset == "emomusic":
        from src.dataloaders.emo import EmoMusicDataset
        eval_split = "val" if args.split in ("validation", "valid") else args.split
        train_ds = EmoMusicDataset(root=args.data_dir, split="train",
                                   sample_len=args.sample_len, target_sr=16000)
        eval_ds = EmoMusicDataset(root=args.data_dir, split=eval_split,
                                  sample_len=args.sample_len, target_sr=16000)
        if want_val and eval_split != "val":
            val_ds = EmoMusicDataset(root=args.data_dir, split="val",
                                     sample_len=args.sample_len, target_sr=16000)
            val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=4, pin_memory=True)
        n_classes = 2
        class_names = EmoMusicDataset.DIMENSIONS
        task = "regression"

    else:
        raise NotImplementedError(
            f"Unknown dataset '{args.dataset}'. Supported: 'gtzan', 'deam', 'emomusic'."
        )

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)
    eval_dl = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)
    return train_dl, eval_dl, n_classes, class_names, task, val_dl


# ---------------------------------------------------------------------------
# Mode B — Depth probe (MTAT, intermediate levels)
# ---------------------------------------------------------------------------

def _print_per_class_mtat(all_probs, all_true, level):
    """Print per-class ROC-AUC / PR-AUC and category-group averages.

    Returns:
        {'category_means': dict[cat] → {'roc_auc','pr_auc'}, 'per_tag': [...]}
    """
    per_class = []
    for i, tag in enumerate(MTAT_TOP50_TAGS):
        support = int(all_true[:, i].sum())
        if support == 0 or support == len(all_true):
            per_class.append((tag, float("nan"), float("nan"), support))
            continue
        roc = roc_auc_score(all_true[:, i], all_probs[:, i])
        pr  = average_precision_score(all_true[:, i], all_probs[:, i])
        per_class.append((tag, roc, pr, support))

    col = 22
    hdr = f"  {'Tag':<{col}} {'ROC-AUC':>8}  {'PR-AUC':>8}  {'Support':>8}"
    sep = "  " + "─" * (len(hdr) - 2)
    print(f"\n  Per-class results — {level}")
    print(sep)
    print(hdr)
    print(sep)
    for tag, roc, pr, sup in per_class:
        roc_s = f"{roc:.4f}" if roc == roc else "     N/A"
        pr_s  = f"{pr:.4f}"  if pr  == pr  else "     N/A"
        print(f"  {tag:<{col}} {roc_s:>8}  {pr_s:>8}  {sup:>8}")
    print(sep)

    category_means = {}
    print(f"\n  Category averages — {level}")
    print(sep)
    print(hdr)
    print(sep)
    for cat_name, indices in TAG_CATEGORIES.items():
        rocs = [per_class[i][1] for i in indices if per_class[i][1] == per_class[i][1]]
        prs  = [per_class[i][2] for i in indices if per_class[i][2] == per_class[i][2]]
        mean_roc = float(np.mean(rocs)) if rocs else float("nan")
        mean_pr  = float(np.mean(prs))  if prs  else float("nan")
        category_means[cat_name] = {"roc_auc": mean_roc, "pr_auc": mean_pr}
        roc_s = f"{mean_roc:.4f}" if mean_roc == mean_roc else "     N/A"
        pr_s  = f"{mean_pr:.4f}"  if mean_pr  == mean_pr  else "     N/A"
        n_tags = len(indices)
        print(f"  {cat_name:<{col}} {roc_s:>8}  {pr_s:>8}  {n_tags:>8} tags")
    print(sep)

    return {"category_means": category_means, "per_tag": per_class}


def run_depth_probe(module, args, captured, feature_dims, device):
    """Train and evaluate probes at each UNet level using MTAT (Mode B)."""
    probe_types = resolve_probe_types(args.probe)
    print(f"\n=== Depth probe — MTAT, levels={args.levels}, probes={probe_types} ===")
    print(f"    MERT/MARBLE: max_epochs={args.max_epochs}, "
          f"early_stop_patience={args.early_stop_patience}, "
          f"plateau_patience={args.plateau_patience}, mlp_hidden={args.mlp_hidden}, "
          f"lr={'SWEEP' + str(list(LR_SWEEP_GRID)) if args.lr_sweep else args.lr}")

    train_dl, val_dl, eval_dl = build_mtat_dataloaders(args)

    results = []
    per_tag_by_level = {}   # key → list of (tag, roc, pr, support)

    for level in args.levels:
        print(f"\n--- Level: {level} ---")

        print("Extracting train features...")
        train_feats, train_labels, _ = extract_features(module, train_dl, [level], device, captured)
        feature_dims = infer_feature_dims(captured, feature_dims)
        fdim = feature_dims[level]
        print(f"  feature_dim={fdim}, n_train_segments={len(train_labels)}")

        print("Extracting val features...")
        val_feats, val_labels, _ = extract_features(module, val_dl, [level], device, captured)

        print(f"Evaluating on {args.split} split (clip-level)...")
        eval_feats, eval_labels, eval_clip_ids = extract_features(module, eval_dl, [level], device, captured)

        for probe in probe_types:
            key = f"{probe}/{level}" if len(probe_types) > 1 else level
            print(f"\n  >> Probe: {probe} | {key} | feature_dim={fdim}")

            tr = train_feats[level]
            ev = eval_feats[level]
            va = val_feats[level]
            if args.standardize:
                tr, ev, va = standardize_features(tr, ev, va)

            head = fit_probe(
                args,
                feats=tr, labels=train_labels.float(), feature_dim=fdim, n_outputs=50,
                loss_fn=nn.BCEWithLogitsLoss(), device=device,
                val_feats=va, val_labels=val_labels, val_metric_fn=macro_auroc_metric,
                probe=probe, mlp_hidden=args.mlp_hidden, dropout=args.dropout,
                batch_size=args.batch_size, weight_decay=args.weight_decay,
                max_epochs=args.max_epochs, early_stop_patience=args.early_stop_patience,
                plateau_patience=args.plateau_patience, plateau_factor=args.plateau_factor,
            )

            with torch.no_grad():
                all_logits = head(ev.to(device)).cpu()

            clip_to_logits = collections.defaultdict(list)
            clip_to_label = {}
            for logit, label, cid in zip(all_logits, eval_labels, eval_clip_ids):
                cid = cid.item()
                clip_to_logits[cid].append(logit)
                clip_to_label[cid] = label

            clip_to_avg_probs = {
                cid: torch.mean(torch.sigmoid(torch.stack(v, dim=0)), dim=0)
                for cid, v in clip_to_logits.items()
            }
            all_probs = torch.stack(list(clip_to_avg_probs.values()), dim=0).numpy()
            all_true = torch.stack(
                [clip_to_label[c] for c in clip_to_avg_probs], dim=0
            ).numpy()

            valid = [i for i in range(50) if all_true[:, i].sum() > 0]
            roc_auc = roc_auc_score(all_true[:, valid], all_probs[:, valid], average="macro")
            pr_auc = average_precision_score(all_true[:, valid], all_probs[:, valid], average="macro")

            print(f"\n  Results — {key} | feature_dim={fdim}")
            print(f"    Clips evaluated : {len(clip_to_avg_probs)}")
            print(f"    ROC-AUC (macro) : {roc_auc:.4f}")
            print(f"    PR-AUC  (macro) : {pr_auc:.4f}")

            detail = _print_per_class_mtat(all_probs, all_true, key)
            cat_means = detail["category_means"]
            per_tag_by_level[key] = detail["per_tag"]

            result = {"level": key, "feature_dim": fdim,
                      "roc_auc": roc_auc, "pr_auc": pr_auc, "split": args.split}
            for cat_name, m in cat_means.items():
                result[f"{cat_name}_roc_auc"] = m["roc_auc"]
                result[f"{cat_name}_pr_auc"]  = m["pr_auc"]
            results.append(result)

    # Summary tables — macro + per-category, side-by-side across levels
    cat_names = list(TAG_CATEGORIES.keys())
    col_w = max(10, max(len(c) for c in cat_names) + 1)
    total_w = 12 + 6 + 10 + col_w * len(cat_names) + 4

    def _fmt_row(level, dim, macro, by_cat):
        cells = "  ".join(f"{v:>{col_w}.4f}" if v == v else f"{'N/A':>{col_w}}"
                          for v in by_cat)
        return f"  {level:<12} {dim:>5}  {macro:>8.4f}  {cells}"

    for metric, label in (("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")):
        print("\n  Summary — " + label + " by category")
        print("  " + "─" * (total_w - 2))
        hdr_cells = "  ".join(f"{c:>{col_w}}" for c in cat_names)
        print(f"  {'Level':<12} {'Dim':>5}  {'macro':>8}  {hdr_cells}")
        print("  " + "─" * (total_w - 2))
        for r in results:
            by_cat = [r[f"{c}_{metric}"] for c in cat_names]
            print(_fmt_row(r["level"], r["feature_dim"], r[metric], by_cat))
        print("  " + "─" * (total_w - 2))

    # Per-tag summary tables — transposed (tags as rows, levels as columns)
    levels_seen = list(per_tag_by_level.keys())
    by_level_by_tag = {
        lvl: {t: (roc, pr, sup) for (t, roc, pr, sup) in per_tag_by_level[lvl]}
        for lvl in levels_seen
    }
    support_by_tag = {t: sup for (t, _, _, sup) in per_tag_by_level[levels_seen[0]]}

    lvl_w = max(8, max(len(l) for l in levels_seen) + 1)
    tag_w = max(len(t) for t in MTAT_TOP50_TAGS) + 1

    for metric_idx, metric_name in ((0, "ROC-AUC"), (1, "PR-AUC")):
        print(f"\n  Per-tag {metric_name} across levels")
        sep_w = tag_w + 8 + lvl_w * len(levels_seen) + 6
        print("  " + "─" * (sep_w - 2))
        hdr_lvls = "  ".join(f"{l:>{lvl_w}}" for l in levels_seen)
        print(f"  {'Tag':<{tag_w}} {'Support':>7}  {hdr_lvls}")
        print("  " + "─" * (sep_w - 2))
        for tag in MTAT_TOP50_TAGS:
            vals = []
            for lvl in levels_seen:
                v = by_level_by_tag[lvl][tag][metric_idx]
                vals.append(f"{v:>{lvl_w}.4f}" if v == v else f"{'N/A':>{lvl_w}}")
            sup = support_by_tag[tag]
            print(f"  {tag:<{tag_w}} {sup:>7}  " + "  ".join(vals))
        print("  " + "─" * (sep_w - 2))

    if args.output_csv:
        per_tag_path = Path(args.output_csv)
        per_tag_path = per_tag_path.with_name(per_tag_path.stem + "_per_tag.csv")
        per_tag_path.parent.mkdir(parents=True, exist_ok=True)
        with open(per_tag_path, "w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["level", "tag", "roc_auc", "pr_auc", "support", "split"]
            )
            w.writeheader()
            for lvl in levels_seen:
                for (tag, roc, pr, sup) in per_tag_by_level[lvl]:
                    w.writerow({
                        "level": lvl, "tag": tag,
                        "roc_auc": roc if roc == roc else "",
                        "pr_auc":  pr  if pr  == pr  else "",
                        "support": sup, "split": args.split,
                    })
        print(f"\nSaved per-tag results to {per_tag_path}")

    return results


def build_mtat_dataloaders(args):
    """Build MTAT train / val / eval DataLoaders for depth probing (random_crop=False).

    Validation (the 'validation' split) drives early stopping. If --split is
    'validation' the eval and val sets coincide → leakage; pass --split test.
    """
    from src.dataloaders.audio import MagnaTagATuneDataset
    data_dir = ROOT / "data" / "mtat"

    eval_split = "validation" if args.split == "valid" else args.split
    if eval_split == "validation":
        print("  [warn] eval split == 'validation', which is also the early-stopping "
              "val split (LEAKAGE). Pass --split test for a clean estimate.")

    train_ds = MagnaTagATuneDataset(path=data_dir, split="train",
                                    sample_len=args.sample_len, random_crop=False)
    val_ds = MagnaTagATuneDataset(path=data_dir, split="validation",
                                  sample_len=args.sample_len, random_crop=False)
    eval_ds = MagnaTagATuneDataset(path=data_dir, split=eval_split,
                                   sample_len=args.sample_len, random_crop=False)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    eval_dl = DataLoader(eval_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=4, pin_memory=True)
    return train_dl, val_dl, eval_dl


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def save_predictions(path, predictions, class_names):
    """Dump per-clip predictions as CSV for downstream McNemar tests.

    Columns: probe, level, clip_id, true, pred, prob_0..prob_{C-1}.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    first = next(iter(predictions.values()))
    n_classes = first["probs"].shape[1]
    prob_cols = [f"prob_{i}" for i in range(n_classes)]

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["probe", "level", "clip_id", "true", "pred"] + prob_cols)
        for p in predictions.values():
            for cid, true, pred, probs in zip(p["clip_ids"], p["true"],
                                              p["pred"], p["probs"]):
                writer.writerow([p["probe"], p["level"], int(cid), int(true), int(pred),
                                 *[f"{x:.6f}" for x in probs]])
    print(f"\nSaved predictions to {path}")


def save_csv(results, path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if mode == "transfer":
        fieldnames = ["probe", "level", "feature_dim", "metric", "value", "split", "dataset"]
    else:  # depth
        fieldnames = ["level", "feature_dim", "roc_auc", "pr_auc", "split"]
        for cat_name in TAG_CATEGORIES:
            fieldnames.append(f"{cat_name}_roc_auc")
            fieldnames.append(f"{cat_name}_pr_auc")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved results to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Linear / MLP probing of pretrained MTAT backbone models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to pretrained .ckpt file")
    parser.add_argument("--mode", type=str, required=True,
                        choices=["transfer", "depth"],
                        help="transfer: external dataset; depth: MTAT at all levels")

    # Mode A (transfer) args
    parser.add_argument("--dataset", type=str, default="gtzan",
                        help="Downstream dataset (transfer). Choices: gtzan, deam, emomusic.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Dataset root. Default: data/{dataset} under project root")

    parser.add_argument("--levels", type=str, nargs="+", default=None,
                        choices=ALL_LEVELS,
                        help="UNet levels to probe. Default: ['bottleneck'] in transfer, "
                             "all in depth. (Regression is bottleneck-only.)")

    # Probe head
    parser.add_argument("--probe", type=str, default="both",
                        choices=["linear", "mlp", "both"],
                        help="Probe head. 'both' trains a linear AND an MLP probe. Default: both")
    parser.add_argument("--mlp-hidden", type=int, default=None,
                        help="MLP hidden units. Default: per-task (128 for GTZAN/EMO, "
                             "512 for MTAT) to avoid over-parameterising small splits.")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="MLP dropout (MARBLE configs: 0.2). Default: 0.2")

    # Optimisation / MERT-MARBLE early stopping (None → per-task MARBLE default)
    parser.add_argument("--lr", type=float, default=None,
                        help="Adam learning rate. Default: per-task MARBLE value")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="Batch size for extraction and training. Default: 64")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="Adam L2 weight decay (MERT uses none). Default: 0.0")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Max training epochs. Default: per-task MARBLE value")
    parser.add_argument("--early-stop-patience", type=int, default=None,
                        help="Epochs without val improvement before stopping. "
                             "Default: per-task MARBLE value")
    parser.add_argument("--plateau-patience", type=int, default=None,
                        help="ReduceLROnPlateau patience. Default: per-task MARBLE value")
    parser.add_argument("--plateau-factor", type=float, default=0.5,
                        help="ReduceLROnPlateau decay factor. Default: 0.5")
    parser.add_argument("--lr-sweep", action="store_true",
                        help="Sweep lr ∈ {1e-4,5e-4,1e-3,5e-3,1e-2} (MERT/MARBLE) per "
                             "probe×level, keep best-on-val. Features extracted once; "
                             "overrides --lr.")

    # Features
    parser.add_argument("--pool", type=str, default="mean", choices=["mean", "mean_max"],
                        help="Temporal pooling at each hooked level. Default: mean")
    parser.add_argument("--standardize", action="store_true",
                        help="Standardize features per dim using train mean/std.")
    parser.add_argument("--sample-len", type=int, default=59136,
                        help="Audio window size in samples. Default: 59136")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "validation", "valid", "test"],
                        help="Final eval split. Default: test")
    parser.add_argument("--output-csv", type=str, default=None,
                        help="Optional path to save results as CSV")
    parser.add_argument("--save-predictions", type=str, default=None,
                        help="Optional path to dump per-clip predictions "
                             "(transfer/classification only) for McNemar.")
    args = parser.parse_args()

    # Resolve --levels default per mode
    if args.levels is None:
        args.levels = ["bottleneck"] if args.mode == "transfer" else ALL_LEVELS

    if args.data_dir is None:
        args.data_dir = resolve_data_dir(args.dataset)

    # Resolve per-task MERT/MARBLE defaults for anything left unset
    task_key = "mtat" if args.mode == "depth" else args.dataset
    d = MARBLE_DEFAULTS.get(task_key, MARBLE_DEFAULTS["mtat"])
    if args.max_epochs is None:
        args.max_epochs = d["max_epochs"]
    if args.early_stop_patience is None:
        args.early_stop_patience = d["early_stop_patience"]
    if args.plateau_patience is None:
        args.plateau_patience = d["plateau_patience"]
    if args.lr is None:
        args.lr = d["lr"]
    if args.mlp_hidden is None:
        args.mlp_hidden = d["mlp_hidden"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Mode: {args.mode}")

    print("\nLoading model...")
    module = load_model(args.checkpoint, device=device)

    captured, hooks, feature_dims = register_hooks(module, pool=args.pool)

    try:
        if args.mode == "transfer":
            results = run_transfer_probe(module, args, captured, feature_dims, device)
        else:
            results = run_depth_probe(module, args, captured, feature_dims, device)
    finally:
        for h in hooks:
            h.remove()

    if args.output_csv:
        save_csv(results, args.output_csv, args.mode)


if __name__ == "__main__":
    main()
