#!/usr/bin/env python
"""Cross-resolution zero-shot score grid (MTAT), PR-AUC and ROC-AUC: four stacked
1x5 rows of coloured boxes for the no-retraining transfer in both directions
(down 16->8 kHz, up 8->16 kHz), coloured by change vs the same-resolution baseline."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_cross_res_change as base

POOL_MODELS = base.POOL_MODELS
OUT_DIR = base.OUT_DIR
pct_change = base.pct_change

MARGIN = 2.0
MAX_GREEN = "#aec98b"

DOWNSAMPLE_ROC = {
    "CCNN-CCNN":       {"baseline": base.DATA_ROC["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 82.42},
    "CCNN-BiMamba":    {"baseline": base.DATA_ROC["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 80.48},
    "S4D-S4D":         {"baseline": base.DATA_ROC["S4D-S4D"]["scratch16_base"],         "zeroshot": 84.22},
    "S4D-BiMamba":     {"baseline": base.DATA_ROC["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 83.76},
    "BiMamba-BiMamba": {"baseline": base.DATA_ROC["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 81.27},
}

DOWNSAMPLE_PR = {
    "CCNN-CCNN":       {"baseline": base.DATA_PR["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 23.71},
    "CCNN-BiMamba":    {"baseline": base.DATA_PR["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 21.33},
    "S4D-S4D":         {"baseline": base.DATA_PR["S4D-S4D"]["scratch16_base"],         "zeroshot": 26.80},
    "S4D-BiMamba":     {"baseline": base.DATA_PR["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 24.99},
    "BiMamba-BiMamba": {"baseline": base.DATA_PR["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 22.71},
}

UPSAMPLE_ROC = {
    "CCNN-CCNN":       {"baseline": base.DATA_ROC["CCNN-CCNN"]["source"],       "zeroshot": base.DATA_ROC["CCNN-CCNN"]["zeroshot"]},
    "CCNN-BiMamba":    {"baseline": base.DATA_ROC["CCNN-BiMamba"]["source"],    "zeroshot": base.DATA_ROC["CCNN-BiMamba"]["zeroshot"]},
    "S4D-S4D":         {"baseline": base.DATA_ROC["S4D-S4D"]["source"],         "zeroshot": base.DATA_ROC["S4D-S4D"]["zeroshot"]},
    "S4D-BiMamba":     {"baseline": base.DATA_ROC["S4D-BiMamba"]["source"],     "zeroshot": base.DATA_ROC["S4D-BiMamba"]["zeroshot"]},
    "BiMamba-BiMamba": {"baseline": base.DATA_ROC["BiMamba-BiMamba"]["source"], "zeroshot": base.DATA_ROC["BiMamba-BiMamba"]["zeroshot"]},
}

UPSAMPLE_PR = {
    "CCNN-CCNN":       {"baseline": base.DATA_PR["CCNN-CCNN"]["source"],       "zeroshot": base.DATA_PR["CCNN-CCNN"]["zeroshot"]},
    "CCNN-BiMamba":    {"baseline": base.DATA_PR["CCNN-BiMamba"]["source"],    "zeroshot": base.DATA_PR["CCNN-BiMamba"]["zeroshot"]},
    "S4D-S4D":         {"baseline": base.DATA_PR["S4D-S4D"]["source"],         "zeroshot": base.DATA_PR["S4D-S4D"]["zeroshot"]},
    "S4D-BiMamba":     {"baseline": base.DATA_PR["S4D-BiMamba"]["source"],     "zeroshot": base.DATA_PR["S4D-BiMamba"]["zeroshot"]},
    "BiMamba-BiMamba": {"baseline": base.DATA_PR["BiMamba-BiMamba"]["source"], "zeroshot": base.DATA_PR["BiMamba-BiMamba"]["zeroshot"]},
}

FOURK_ROC = {
    "CCNN-CCNN":       {"baseline": base.DATA_ROC["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 85.80},
    "CCNN-BiMamba":    {"baseline": base.DATA_ROC["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 86.20},
    "S4D-S4D":         {"baseline": base.DATA_ROC["S4D-S4D"]["scratch16_base"],         "zeroshot": 80.02},
    "S4D-BiMamba":     {"baseline": base.DATA_ROC["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 82.57},
    "BiMamba-BiMamba": {"baseline": base.DATA_ROC["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 68.93},
}

FOURK_PR = {
    "CCNN-CCNN":       {"baseline": base.DATA_PR["CCNN-CCNN"]["scratch16_base"],       "zeroshot": 29.02},
    "CCNN-BiMamba":    {"baseline": base.DATA_PR["CCNN-BiMamba"]["scratch16_base"],    "zeroshot": 29.56},
    "S4D-S4D":         {"baseline": base.DATA_PR["S4D-S4D"]["scratch16_base"],         "zeroshot": 21.40},
    "S4D-BiMamba":     {"baseline": base.DATA_PR["S4D-BiMamba"]["scratch16_base"],     "zeroshot": 24.31},
    "BiMamba-BiMamba": {"baseline": base.DATA_PR["BiMamba-BiMamba"]["scratch16_base"], "zeroshot": 11.86},
}

DOWN_TITLE = r"Downsample  $f_{\mathrm{source}}=16000 \to f_{\mathrm{target}}=8000$"
UP_TITLE = r"Upsample  $f_{\mathrm{source}}=8000 \to f_{\mathrm{target}}=16000$"
FOURK_TITLE = r"Upsample $f_{\mathrm{source}}=4000 \to f_{\mathrm{target}}=16000$"


def _make_cmap():
    """Diverging red -> yellow -> soft green (top capped at MAX_GREEN)."""
    colors = ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b",
              "#ffffbf", "#aec98b", MAX_GREEN]
    cmap = LinearSegmentedColormap.from_list("RdYlGn_soft", colors)
    cmap.set_bad("0.9")
    return cmap


def _grid_values(data):
    """Return (pct, score) each shaped (1, n_models) for one direction/metric.

    pct   = percentage change of the zero-shot score vs the baseline (drives colour).
    score = the raw zero-shot test score (drives the cell annotation).
    """
    n = len(POOL_MODELS)
    pct = np.full((1, n), np.nan)
    score = np.full((1, n), np.nan)
    for j, m in enumerate(POOL_MODELS):
        c = data.get(m, {})
        pct[0, j] = pct_change(c.get("baseline"), c.get("zeroshot"))
        score[0, j] = c.get("zeroshot") if c.get("zeroshot") is not None else np.nan
    return pct, score


def _text_colour(rgba):
    """Black or white annotation text, whichever contrasts with the cell."""
    r, g, b = rgba[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "0.1" if luminance > 0.55 else "white"


def _metric_norm(*datas):
    """Shared diverging norm across several direction/metric dicts.

    Range hugs the pooled % changes (MARGIN below the smallest / above the
    largest). Passing both directions of a metric makes them share one colour
    scale so down vs up are directly comparable; the wider-ranging direction
    sets the range for both."""
    finite = []
    for d in datas:
        pct, _ = _grid_values(d)
        finite.append(pct[np.isfinite(pct)])
    finite = np.concatenate(finite) if finite else np.array([])
    if finite.size:
        return Normalize(vmin=finite.min() - MARGIN, vmax=finite.max() + MARGIN)
    return Normalize(vmin=-10.0, vmax=10.0)


def _draw_row(ax, label, data, norm, show_xticklabels, title=None):
    """Draw one direction/metric's 1 x n_models grid into `ax` with `norm`."""
    pct, score = _grid_values(data)
    n = len(POOL_MODELS)
    cmap = _make_cmap()

    ax.imshow(np.ma.masked_invalid(pct), cmap=cmap, norm=norm, aspect="auto")

    for j in range(n):
        if not np.isfinite(score[0, j]) and not np.isfinite(pct[0, j]):
            continue
        tc = _text_colour(cmap(norm(pct[0, j]))) if np.isfinite(pct[0, j]) else "0.1"
        if np.isfinite(score[0, j]):
            ax.text(j, -0.10, f"{score[0, j]:.2f}", ha="center", va="center",
                    fontsize=12, color=tc)
        if np.isfinite(pct[0, j]):
            ax.text(j, 0.22, f"{pct[0, j]:+.1f}%", ha="center", va="center",
                    fontsize=8.5, color=tc)

    ax.set_xticks(range(n))
    if show_xticklabels:
        ax.set_xticklabels(POOL_MODELS, rotation=0, ha="center", fontsize=9)
    else:
        ax.set_xticklabels([])
    ax.set_yticks([0])
    ax.set_yticklabels([label], fontsize=11)
    ax.tick_params(which="both", length=0)

    ax.set_xticks(np.arange(0.5, n - 0.5, 1), minor=True)
    ax.set_yticks([], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

    if title is not None:
        ax.set_title(title, loc="right", pad=8, fontsize=13)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.15, pad=0.02, shrink=0.8)
    cbar.set_label("% change", fontsize=10)


def make_zeroshot_grid():
    """One figure stacking the DOWN, UP and 4 kHz zero-shot (ROC, PR) groups."""
    n = len(POOL_MODELS)

    norm_roc = _metric_norm(DOWNSAMPLE_ROC, UPSAMPLE_ROC, FOURK_ROC)
    norm_pr = _metric_norm(DOWNSAMPLE_PR, UPSAMPLE_PR, FOURK_PR)

    groups = [
        (DOWN_TITLE,  DOWNSAMPLE_ROC, DOWNSAMPLE_PR),
        (UP_TITLE,    UPSAMPLE_ROC,   UPSAMPLE_PR),
        (FOURK_TITLE, FOURK_ROC,      FOURK_PR),
    ]

    SPACER = 0.55
    height_ratios, plot_rows = [], []
    r = 0
    for gi in range(len(groups)):
        if gi > 0:
            height_ratios.append(SPACER)
            r += 1
        plot_rows.append(r); height_ratios.append(1.0); r += 1
        plot_rows.append(r); height_ratios.append(1.0); r += 1

    fig_h = 1.15 * sum(height_ratios) + 0.4
    fig = plt.figure(figsize=(max(8.8, 1.87 * n), fig_h))
    gs = fig.add_gridspec(len(height_ratios), 1, height_ratios=height_ratios,
                          hspace=0.12, left=0.14, right=0.88, top=0.95, bottom=0.05)
    axes = [fig.add_subplot(gs[i]) for i in plot_rows]
    last_ax = axes[-1]

    ai = 0
    for title, roc_data, pr_data in groups:
        _draw_row(axes[ai], "ROC-AUC", roc_data, norm_roc,
                  show_xticklabels=(axes[ai] is last_ax), title=title)
        ai += 1
        _draw_row(axes[ai], "PR-AUC", pr_data, norm_pr,
                  show_xticklabels=(axes[ai] is last_ax), title=None)
        ai += 1

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "cross_res_zeroshot_grid_up_down"
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"Wrote:\n  {pdf_path}\n  {png_path}")


def main():
    base.configure_style()
    make_zeroshot_grid()


if __name__ == "__main__":
    main()
