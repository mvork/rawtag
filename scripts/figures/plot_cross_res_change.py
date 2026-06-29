#!/usr/bin/env python
"""Cross-resolution score-change bar charts (MTAT), PR-AUC and ROC-AUC: per pool
model, paired bars (two-stage 8->16 kHz fine-tune vs from-scratch 16 kHz) showing
the percentage change against each model's baseline."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

POOL_MODELS = [
    "CCNN-CCNN",
    "CCNN-BiMamba",
    "S4D-S4D",
    "S4D-BiMamba",
    "BiMamba-BiMamba",
]

N_FT_STEPS = 5

BAR_LABELS = ["ep 1", "ep 2", "ep 3", "ep 4", "ep 5"]

SOURCE_RES_LABEL = r"source: $8\,\mathrm{kHz}$"
TARGET_RES_LABEL = r"target: $16\,\mathrm{kHz}$"

EPOCH_TICK_FONTSIZE = 11

COLOR_MIN = "#ffc287"
COLOR_MID = None
COLOR_MAX = "#ffc58c"

HIGHLIGHTS = [
    ("CCNN-CCNN", 1),
]
HIGHLIGHT_Y_SHIFT = -0.5
HIGHLIGHT_Y_PAD = 0.1


DATA_ROC = {
    "CCNN-CCNN":       {"source": 87.32, "zeroshot": 88.12,
                        "finetune": [86.7, 87.1, 87.3, 87.3, 87.7],
                        "scratch16": [72.25, 77.14, 80.92, 81.87, 83.00],
                        "scratch16_base": 87.32},
    "CCNN-BiMamba":    {"source": 86.07, "zeroshot": 85.57,
                        "finetune": [84.3, 84.5, 84.4, 85.2, 84.8],
                        "scratch16": [71.07, 74.20, 77.79, 80.13, 81.88],
                        "scratch16_base": 86.07},
    "S4D-S4D":         {"source": 89.53, "zeroshot": 85.00,
                        "finetune": [82.3, 80.7, 81.6, 81.1, 83.44],
                        "scratch16": [82.30, 86.72, 86.45, 87.34, 87.31],
                        "scratch16_base": 89.53},
    "S4D-BiMamba":     {"source": 89.53, "zeroshot": 86.08,
                        "finetune": [83.6, 85.6, 86.2, 86.9, 86.95],
                        "scratch16": [81.23, 85.94, 87.35, 87.08, 87.30],
                        "scratch16_base": 89.47},
    "BiMamba-BiMamba": {"source": 88.90, "zeroshot": 80.88,
                        "finetune": [87.8, 88.8, 88.5, 89.0, 88.55],
                        "scratch16": [81.31, 86.49, 86.96, 88.01, 88.69],
                        "scratch16_base": 89.62},
}

DATA_PR = {
    "CCNN-CCNN":       {"source": 31.21, "zeroshot": 33.10,
                        "finetune": [31.1, 31.7, 32.0, 32.0, 32.3],
                        "scratch16": [15.03, 17.84, 20.67, 22.56, 24.40],
                        "scratch16_base": 31.21},
    "CCNN-BiMamba":    {"source": 28.91, "zeroshot": 28.78,
                        "finetune": [26.7, 27.1, 27.2, 28.2, 28.1],
                        "scratch16": [13.77, 15.34, 18.44, 20.44, 22.20],
                        "scratch16_base": 28.91},
    "S4D-S4D":         {"source": 36.35, "zeroshot": 28.74,
                        "finetune": [24.7, 22.4, 24.6, 23.7, 25.82],
                        "scratch16": [24.20, 30.56, 31.21, 32.14, 31.34],
                        "scratch16_base": 36.35},
    "S4D-BiMamba":     {"source": 34.29, "zeroshot": 29.36,
                        "finetune": [26.6, 29.1, 30.8, 31.2, 30.96],
                        "scratch16": [23.65, 28.88, 31.56, 31.34, 31.92],
                        "scratch16_base": 34.29},
    "BiMamba-BiMamba": {"source": 36.74, "zeroshot": 22.84,
                        "finetune": [32.4, 34.3, 34.1, 34.7, 33.87],
                        "scratch16": [25.74, 30.91, 31.41, 33.33, 33.91],
                        "scratch16_base": 36.74},
}

METRICS = {
    "pr_auc":  ("PR-AUC", DATA_PR),
    "roc_auc": ("ROC-AUC", DATA_ROC),
}

OUT_DIR = Path(__file__).resolve().parent.parent.parent / "images" / "cross_res_score_change"


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 11,
            "ytick.labelsize": 13,
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def pct_change(source, target):
    """Percentage change of the target score relative to the source baseline."""
    if source is None or target is None:
        return np.nan
    return 100.0 * (target - source) / source


def model_bars(cell):
    """The N_FT_STEPS percentage-change bar heights for one model: one per
    fine-tuning epoch. Missing scores become NaN (blank bars)."""
    src = cell.get("source")
    targets = list(cell.get("finetune", []))
    return [pct_change(src, t) for t in targets]


def build_bar_matrix(data):
    """(n_models, N_FT_STEPS) matrix of percentage change (fine-tune epochs)."""
    mat = np.full((len(POOL_MODELS), N_FT_STEPS), np.nan)
    for i, model in enumerate(POOL_MODELS):
        bars = model_bars(data.get(model, {}))
        mat[i, : len(bars)] = bars[:N_FT_STEPS]
    return mat


def build_scratch_matrix(data):
    """(n_models, N_FT_STEPS) matrix for the FROM-SCRATCH 16 kHz bars.

    Each column holds the percentage change of that epoch's from-scratch 16 kHz
    score ("scratch16", a per-epoch list) relative to that run's OWN 16 kHz
    baseline base ("scratch16_base"):

        scratch_change[e] = 100 * (scratch16[e] - scratch16_base) / scratch16_base

    A scalar scratch16 is broadcast across epochs; a missing scratch16 entry or a
    missing base contributes NaN (that bar simply renders blank)."""
    mat = np.full((len(POOL_MODELS), N_FT_STEPS), np.nan)
    for i, model in enumerate(POOL_MODELS):
        cell = data.get(model, {})
        base = cell.get("scratch16_base")
        scratch = cell.get("scratch16")
        if not isinstance(scratch, (list, tuple)):
            scratch = [scratch] * N_FT_STEPS
        for j, s in enumerate(scratch[:N_FT_STEPS]):
            mat[i, j] = pct_change(base, s)
    return mat


def make_bar_figure(metric_key, label, data):
    ft_mat = build_bar_matrix(data)
    sc_mat = build_scratch_matrix(data)
    n_models = ft_mat.shape[0]
    n_pairs = N_FT_STEPS
    n_bars = 2 * n_pairs

    finite = ft_mat[np.isfinite(ft_mat)]
    if finite.size == 0:
        vmin, vmax = -10.0, 1.0
    else:
        span = max(abs(finite.min()), abs(finite.max()), 1e-6)
        vmin, vmax = -span, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    ramp = [COLOR_MIN, COLOR_MAX] if COLOR_MID is None else [COLOR_MIN, COLOR_MID, COLOR_MAX]
    cmap = LinearSegmentedColormap.from_list("ft_change", ramp)

    fig, ax = plt.subplots(figsize=(max(13, 2.8 * n_models), 4.8))

    group_w = 0.88
    x = np.arange(n_models)

    PAIR_GAP = 0.1
    duo_slot = group_w / n_pairs
    bar_w = (duo_slot * (1.0 - PAIR_GAP)) / 2.0

    tick_pos, tick_lab = [], []
    for e in range(n_pairs):
        duo_centre = x - group_w / 2 + (e + 0.5) * duo_slot
        for k, (mat, is_scratch) in enumerate(((ft_mat, False), (sc_mat, True))):
            offs = duo_centre + (k - 0.5) * bar_w
            heights = mat[:, e]
            if is_scratch:
                colours = ["0.6" if np.isfinite(h) else "0.9" for h in heights]
            else:
                colours = [cmap(norm(h)) if np.isfinite(h) else "0.9" for h in heights]
            ax.bar(offs, np.nan_to_num(heights, nan=0.0), width=bar_w * 0.92,
                   color=colours, edgecolor="0.2", linewidth=0.4,
                   hatch="////" if is_scratch else None, zorder=2)
            for xi, h in zip(offs, heights):
                if np.isfinite(h):
                    ax.text(xi, h, f"{h:+.1f}", ha="center",
                            va="bottom" if h >= 0 else "top",
                            fontsize=6.5, rotation=90, color="0.15")
        tick_pos.extend(duo_centre)
        tick_lab.extend([f"{e + 1}"] * n_models)

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lab, rotation=0, fontsize=EPOCH_TICK_FONTSIZE)
    ax.tick_params(axis="x", length=0)
    name_tf = blended_transform_factory(ax.transData, ax.transAxes)
    for xi, model in zip(x, POOL_MODELS):
        ax.text(xi, 1.02, model, transform=name_tf, ha="center",
                va="bottom", fontsize=11)

    ax.axhline(0.0, color="0.3", linewidth=0.9, zorder=1)
    ax.set_ylabel(f"{label} change (%)")
    ax.set_xlabel("Epochs")
    ax.margins(x=0.01)

    finite_h = np.concatenate([ft_mat[np.isfinite(ft_mat)], sc_mat[np.isfinite(sc_mat)]])
    if finite_h.size:
        lo, hi = min(finite_h.min(), 0.0), max(finite_h.max(), 0.0)
        span = (hi - lo) or 1.0
        ax.set_ylim(lo - 0.16 * span, hi + 0.10 * span)

    y0, y1 = ax.get_ylim()
    for hmodel, hep in HIGHLIGHTS:
        if hmodel not in POOL_MODELS:
            continue
        i = POOL_MODELS.index(hmodel)
        e = hep - 1
        if not (0 <= e < n_pairs):
            continue
        dc = i - group_w / 2 + (e + 0.5) * duo_slot
        half = bar_w
        xpad = 0.18 * bar_w
        vals = [v for v in (ft_mat[i, e], sc_mat[i, e]) if np.isfinite(v)] + [0.0]
        ypad = HIGHLIGHT_Y_PAD * (y1 - y0)
        ry = min(vals) - ypad + HIGHLIGHT_Y_SHIFT
        rh = (max(vals) - min(vals)) + 2 * ypad
        ax.add_patch(Rectangle((dc - half - xpad, ry), 2 * (half + xpad), rh,
                               fill=False, edgecolor="red", linewidth=1.6,
                               zorder=5))

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    if np.any(np.isfinite(sc_mat)):
        legend_handles = [
            Patch(facecolor=cmap(0.5), edgecolor="0.2", linewidth=0.4,
                  label=r"Finetuning"),
            Patch(facecolor="0.6", edgecolor="0.2", linewidth=0.4, hatch="////",
                  label=r"From scratch training"),
        ]
        ax.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(0.2, 1.3), fontsize=10,
                  framealpha=0.9, borderpad=0.6)

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = f"cross_res_{metric_key}_change"
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"Wrote:\n  {pdf_path}\n  {png_path}")


def main():
    configure_style()
    for metric_key, (label, data) in METRICS.items():
        make_bar_figure(metric_key, label, data)


if __name__ == "__main__":
    main()
