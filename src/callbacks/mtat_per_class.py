"""Per-tag and per-category ROC-AUC / PR-AUC breakdown for MTAT.

Usage:
    callbacks:
      mtat_per_class:
        _name_: mtat_per_class
"""

import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
from sklearn.metrics import roc_auc_score, average_precision_score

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

TAG_CATEGORIES = {
    "instruments": [0, 4, 5, 9, 12, 14, 22, 25, 31, 42, 43],
    "genres":      [1, 3, 6, 7, 10, 16, 17, 29, 34, 37, 38, 46, 47],
    "vocal":       [13, 15, 18, 19, 20, 21, 26, 27, 28, 33, 35, 36, 39, 40, 44, 48, 49],
    "tempo/mood":  [2, 8, 11, 23, 24, 30, 32, 41, 45],
}


def _compute_and_print(clip_to_logits, clip_to_labels, prefix):
    clip_to_avg_probs = {
        cid: torch.mean(torch.sigmoid(torch.stack(logits, dim=0)), dim=0)
        for cid, logits in clip_to_logits.items()
    }
    all_probs  = torch.stack(list(clip_to_avg_probs.values()), dim=0).numpy()
    all_labels = torch.stack(
        [clip_to_labels[cid] for cid in clip_to_avg_probs], dim=0
    ).numpy()

    n_clips = all_probs.shape[0]
    per_class = []
    for i, tag in enumerate(MTAT_TOP50_TAGS):
        support = int(all_labels[:, i].sum())
        if support == 0 or support == n_clips:
            per_class.append((tag, float("nan"), float("nan"), support))
        else:
            roc = roc_auc_score(all_labels[:, i], all_probs[:, i])
            pr  = average_precision_score(all_labels[:, i], all_probs[:, i])
            per_class.append((tag, roc, pr, support))

    col = 22
    hdr = f"  {'Tag':<{col}} {'ROC-AUC':>8}  {'PR-AUC':>8}  {'Support':>8}"
    sep = "  " + "─" * (len(hdr) - 2)

    print(f"\n[MTATPerClass] Per-tag results — {prefix} ({n_clips} clips)")
    print(sep)
    print(hdr)
    print(sep)
    for tag, roc, pr, sup in per_class:
        roc_s = f"{roc:.4f}" if roc == roc else "     N/A"
        pr_s  = f"{pr:.4f}"  if pr  == pr  else "     N/A"
        print(f"  {tag:<{col}} {roc_s:>8}  {pr_s:>8}  {sup:>8}")
    print(sep)

    print(f"\n[MTATPerClass] Category averages — {prefix}")
    print(sep)
    print(hdr)
    print(sep)
    for cat, indices in TAG_CATEGORIES.items():
        rocs = [per_class[i][1] for i in indices if per_class[i][1] == per_class[i][1]]
        prs  = [per_class[i][2] for i in indices if per_class[i][2] == per_class[i][2]]
        mean_roc = float(np.mean(rocs)) if rocs else float("nan")
        mean_pr  = float(np.mean(prs))  if prs  else float("nan")
        roc_s = f"{mean_roc:.4f}" if mean_roc == mean_roc else "     N/A"
        pr_s  = f"{mean_pr:.4f}"  if mean_pr  == mean_pr  else "     N/A"
        print(f"  {cat:<{col}} {roc_s:>8}  {pr_s:>8}  {len(indices):>5} tags")
    print(sep)


class MTATPerClassCallback(pl.Callback):
    """Prints per-tag and per-category ROC-AUC / PR-AUC at the end of the test epoch."""

    @rank_zero_only
    def on_test_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule):
        task = getattr(pl_module, "task", None)
        if task is None or not hasattr(task, "_clip_to_logits"):
            return

        for prefix, clip_to_logits in task._clip_to_logits.items():
            if not clip_to_logits:
                continue
            clip_to_labels = task._clip_to_labels.get(prefix, {})
            _compute_and_print(clip_to_logits, clip_to_labels, prefix)
