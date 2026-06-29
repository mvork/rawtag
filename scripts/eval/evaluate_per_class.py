#!/usr/bin/env python
"""
Evaluate a trained checkpoint on MTAT and print per-class ROC-AUC and PR-AUC for
each of the 50 tags individually, using clip-level aggregation: sigmoid per
segment, average probabilities per clip, then compute metrics on the clip-level
predictions.

Usage:
    python scripts/eval/evaluate_per_class.py \
        --checkpoint /path/to/last.ckpt \
        --split test \
        --batch-size 32 \
        --output-csv results/per_class_metrics.csv
"""

import sys
import csv
import argparse
import collections
import contextlib
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# Standard pons2017 top-50 tag order (from sota-music-tagging-models tags.npy)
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

# Category groupings for macro-averaged metrics by tag family.
# Covers all 50 tags exactly once.
TAG_CATEGORIES = {
    "genre": [
        "classical", "techno", "electronic", "rock", "ambient", "indian",
        "opera", "pop", "classic", "new age", "dance", "country", "metal",
        "choral",
    ],
    "instrument": [
        "guitar", "strings", "drums", "piano", "violin", "synth",
        "harpsichord", "flute", "sitar", "harp", "cello", "beat", "beats",
    ],
    "vocal": [
        "vocal", "female", "male", "singing", "vocals", "no vocals", "woman",
        "male vocal", "no vocal", "choir", "voice", "male voice",
        "female vocal", "no voice", "female voice", "man",
    ],
    "mood": [
        "slow", "fast", "loud", "quiet", "soft", "weird", "solo",
    ],
}


# Map Lightning `trainer.precision` strings to an autocast dtype (or None for
# full fp32). MUST match training: FlexConv/CKConv MAGNet kernels use a very
# high omega_0 (sin(omega_0 * x)), so a bf16-rounded kernel is ~75% different
# from the fp32 kernel. Models trained under bf16-mixed have weights calibrated
# to the bf16 kernel; evaluating them in fp32 silently wrecks the FlexConv path.
# (Smooth S4D/Mamba kernels are barely affected, which is why only FlexConv
# configs looked broken.)
_PRECISION_TO_DTYPE = {
    "bf16-mixed": torch.bfloat16, "bf16": torch.bfloat16, "bf16-true": torch.bfloat16,
    "16-mixed": torch.float16, "16": torch.float16, "16-true": torch.float16,
    "32": None, "32-true": None, "32-mixed": None, None: None,
}


def load_model(ckpt_path, device="cuda"):
    """Load SequenceLightningModule from checkpoint.

    Returns (module, train_sample_len, autocast_dtype):
      - train_sample_len: dataset.sample_len the checkpoint was trained with.
        FlexConv/CKConv layers bake a fixed-length kernel from the training
        sequence length (persistent `train_length` buffer), so evaluating at a
        different length silently corrupts their output. Length-agnostic layers
        (S4D, Mamba) are unaffected.
      - autocast_dtype: the dtype implied by the checkpoint's trainer.precision,
        so inference reproduces the training numerics (critical for FlexConv —
        see _PRECISION_TO_DTYPE above). None means full fp32.
    """
    from train import SequenceLightningModule

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt["hyper_parameters"]
    hparams["train"]["disable_dataset"] = True

    try:
        train_sample_len = int(hparams["dataset"]["sample_len"])
    except (KeyError, TypeError):
        train_sample_len = None

    precision = None
    try:
        precision = hparams["trainer"]["precision"]
    except (KeyError, TypeError):
        pass
    if precision not in _PRECISION_TO_DTYPE:
        print(f"WARNING: unknown trainer.precision={precision!r}; evaluating in fp32.")
    autocast_dtype = _PRECISION_TO_DTYPE.get(precision, None)

    module = SequenceLightningModule(hparams)
    module.load_state_dict(ckpt["state_dict"], strict=False)
    module.to(device).eval()
    return module, train_sample_len, autocast_dtype


def build_dataloader(split, sample_len=32000, batch_size=32):
    """Build a DataLoader for MTAT evaluation (no random crop)."""
    from src.dataloaders.audio import MagnaTagATuneDataset

    data_dir = ROOT / "data" / "mtat"
    ds = MagnaTagATuneDataset(
        path=data_dir,
        split=split,
        sample_len=sample_len,
        random_crop=False,
    )

    def collate_fn(batch):
        x, y, clip_ids = zip(*batch)
        lengths = torch.tensor([xi.shape[0] for xi in x])
        x = torch.nn.utils.rnn.pad_sequence(x, batch_first=True, padding_value=0.0)
        y = torch.stack(y)
        clip_ids = torch.stack(clip_ids)
        # Match the format expected by SequenceLightningModule.forward:
        # (x, y, z_dict) where z_dict contains extra args like lengths
        return x, (y, clip_ids), {"lengths": lengths}

    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=False,
    )
    return dl


def run_clip_evaluation(module, dl, device="cuda", autocast_dtype=None):
    """
    Run inference with clip-level aggregation.

    autocast_dtype: if set, run the forward under torch.autocast with this dtype
    to reproduce the training precision (essential for FlexConv — see load_model).

    Returns (all_probs, all_labels) tensors of shape (n_clips, 50).
    """
    clip_to_logits = collections.defaultdict(list)
    clip_to_labels = {}

    if autocast_dtype is not None:
        autocast_ctx = lambda: torch.autocast(device_type=device, dtype=autocast_dtype)
    else:
        autocast_ctx = contextlib.nullcontext

    total = len(dl)
    with torch.no_grad():
        for batch_idx, batch in enumerate(dl):
            # batch = (x, (labels, clip_ids), {"lengths": ...})
            x, (labels, clip_ids), z = batch
            # Move metadata tensors (e.g. lengths) to the device too, otherwise
            # the padding mask in s4block is built on CPU while x is on cuda
            # (only iso-s4d routes through that masking branch with a tensor).
            z = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in z.items()}
            batch = (x.to(device), (labels.to(device), clip_ids.to(device)), z)
            with autocast_ctx():
                logits, y, _ = module(batch)
            logits = logits.float()
            labels, clip_ids = y
            for logit, label, cid in zip(logits, labels, clip_ids):
                cid = cid.item()
                clip_to_logits[cid].append(logit.cpu())
                clip_to_labels[cid] = label.cpu()

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == total:
                print(f"  Batch {batch_idx + 1}/{total}")

    # Aggregate: sigmoid per segment, average probs per clip
    clip_to_avg_probs = {
        cid: torch.mean(torch.sigmoid(torch.stack(logits_list, dim=0)), dim=0)
        for cid, logits_list in clip_to_logits.items()
    }

    all_probs = torch.stack(list(clip_to_avg_probs.values()), dim=0)
    all_labels = torch.stack(
        [clip_to_labels[cid] for cid in clip_to_avg_probs.keys()], dim=0
    )
    return all_probs.numpy(), all_labels.numpy()


def compute_per_class_metrics(probs, labels, tag_names):
    """
    Compute per-class ROC-AUC, PR-AUC, and support.

    Returns list of dicts with keys: tag, roc_auc, pr_auc, support.
    """
    n_tags = probs.shape[1]
    results = []

    for i in range(n_tags):
        support = int(labels[:, i].sum())
        tag = tag_names[i] if i < len(tag_names) else f"tag_{i}"

        # Need both positive and negative examples for AUC
        if support == 0 or support == len(labels):
            roc_auc = float("nan")
            pr_auc = float("nan")
        else:
            roc_auc = roc_auc_score(labels[:, i], probs[:, i])
            pr_auc = average_precision_score(labels[:, i], probs[:, i])

        results.append({
            "tag": tag,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "support": support,
        })

    return results


def print_table(results):
    """Print a formatted table of per-class metrics."""
    header = f"{'Tag':<22} {'ROC-AUC':>8}  {'PR-AUC':>8}  {'Support':>8}"
    sep = "─" * len(header)
    print(sep)
    print(header)
    print(sep)

    valid_roc = []
    valid_pr = []
    for r in results:
        roc_str = f"{r['roc_auc']:.4f}" if not np.isnan(r["roc_auc"]) else "   N/A "
        pr_str = f"{r['pr_auc']:.4f}" if not np.isnan(r["pr_auc"]) else "   N/A "
        print(f"{r['tag']:<22} {roc_str:>8}  {pr_str:>8}  {r['support']:>8}")
        if not np.isnan(r["roc_auc"]):
            valid_roc.append(r["roc_auc"])
        if not np.isnan(r["pr_auc"]):
            valid_pr.append(r["pr_auc"])

    print(sep)
    macro_roc = np.mean(valid_roc) if valid_roc else float("nan")
    macro_pr = np.mean(valid_pr) if valid_pr else float("nan")
    print(f"{'MACRO AVERAGE':<22} {macro_roc:>8.4f}  {macro_pr:>8.4f}")
    print(sep)

    # Per-category macro means
    by_tag = {r["tag"]: r for r in results}
    print()
    cat_header = f"{'Category':<22} {'ROC-AUC':>8}  {'PR-AUC':>8}  {'#Tags':>8}"
    print(sep)
    print(cat_header)
    print(sep)
    for cat, tags in TAG_CATEGORIES.items():
        cat_roc = [by_tag[t]["roc_auc"] for t in tags
                   if t in by_tag and not np.isnan(by_tag[t]["roc_auc"])]
        cat_pr = [by_tag[t]["pr_auc"] for t in tags
                  if t in by_tag and not np.isnan(by_tag[t]["pr_auc"])]
        roc_mean = np.mean(cat_roc) if cat_roc else float("nan")
        pr_mean = np.mean(cat_pr) if cat_pr else float("nan")
        print(f"{cat:<22} {roc_mean:>8.4f}  {pr_mean:>8.4f}  {len(cat_roc):>8}")
    print(sep)


def save_csv(results, path):
    """Save per-class metrics to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "roc_auc", "pr_auc", "support"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved CSV: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Per-class ROC-AUC and PR-AUC on MTAT"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--sample-len",
        type=int,
        default=None,
        help="Audio segment length in samples. Default: read from the "
        "checkpoint's training config (dataset.sample_len). MUST match "
        "training for FlexConv/CKConv models, whose kernels are baked at a "
        "fixed length.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for inference"
    )
    parser.add_argument(
        "--output-csv", type=str, default=None, help="Optional path to save CSV"
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading model...")
    module, train_sample_len, autocast_dtype = load_model(args.checkpoint, device=device)
    print(
        f"Inference precision: "
        f"{'autocast ' + str(autocast_dtype) if autocast_dtype is not None else 'fp32'} "
        f"(matched to checkpoint's trainer.precision)"
    )

    sample_len = args.sample_len if args.sample_len is not None else train_sample_len
    if sample_len is None:
        parser.error(
            "Could not read dataset.sample_len from the checkpoint; "
            "pass --sample-len explicitly (must match the training length)."
        )
    if train_sample_len is not None and sample_len != train_sample_len:
        print(
            f"WARNING: --sample-len {sample_len} != training sample_len "
            f"{train_sample_len}. FlexConv/CKConv kernels are baked at the "
            f"training length; a mismatch will corrupt their output."
        )
    print(f"Using sample_len={sample_len} (training sample_len={train_sample_len})")

    print(f"Building dataloader (split={args.split})...")
    dl = build_dataloader(
        split=args.split, sample_len=sample_len, batch_size=args.batch_size
    )
    print(f"  {len(dl.dataset)} segments, {len(dl)} batches")

    print("Running clip-level evaluation...")
    probs, labels = run_clip_evaluation(
        module, dl, device=device, autocast_dtype=autocast_dtype
    )
    print(f"  {probs.shape[0]} clips evaluated")

    results = compute_per_class_metrics(probs, labels, MTAT_TOP50_TAGS)
    print()
    print_table(results)

    if args.output_csv:
        save_csv(results, args.output_csv)


if __name__ == "__main__":
    main()
