#!/usr/bin/env python
"""Cross-resolution zero-shot score grid (MTAT), PR-AUC and ROC-AUC: a 1x5 row of
coloured boxes for the no-retraining up-sampling transfer (8 kHz -> 16 kHz),
coloured by the percentage change against each model's 8 kHz baseline."""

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


def _make_cmap():
    """Diverging red -> yellow -> soft green (top capped at MAX_GREEN)."""
    colors = ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b",
              "#ffffbf", "#aec98b", MAX_GREEN]
    cmap = LinearSegmentedColormap.from_list("RdYlGn_soft", colors)
    cmap.set_bad("0.9")
    return cmap

METRICS = {
    "roc_auc": ("ROC-AUC", base.DATA_ROC),
    "pr_auc":  ("PR-AUC", base.DATA_PR),
}

ROW_LABEL = r"up-sampling" + "\n" + r"$8 \to 16\,$kHz"


def _grid_values(up_data):
    """Return (pct, score) each shaped (1, n_models): single up-sampling row.

    pct   = percentage change vs the 8 kHz baseline (drives colour).
    score = the raw zero-shot test score (drives the cell annotation).
    """
    n = len(POOL_MODELS)
    pct = np.full((1, n), np.nan)
    score = np.full((1, n), np.nan)
    for j, m in enumerate(POOL_MODELS):
        up = up_data.get(m, {})
        pct[0, j] = pct_change(up.get("source"), up.get("zeroshot"))
        score[0, j] = up.get("zeroshot") if up.get("zeroshot") is not None else np.nan
    return pct, score


def _text_colour(rgba):
    """Black or white annotation text, whichever contrasts with the cell."""
    r, g, b = rgba[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "0.1" if luminance > 0.55 else "white"


def _draw_row(ax, label, up_data, show_xticklabels):
    """Draw one metric's 1 x n_models grid into `ax` (own per-metric colour range)."""
    pct, score = _grid_values(up_data)
    n = len(POOL_MODELS)
    cmap = _make_cmap()

    finite = pct[np.isfinite(pct)]
    if finite.size:
        vmin, vmax = finite.min() - MARGIN, finite.max() + MARGIN
    else:
        vmin, vmax = -10.0, 10.0
    norm = Normalize(vmin=vmin, vmax=vmax)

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

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, fraction=0.15, pad=0.02, shrink=0.8)
    cbar.set_label("% change", fontsize=11)


def make_zeroshot_grid():
    """One figure stacking the PR-AUC and ROC-AUC up-sampling rows."""
    n = len(POOL_MODELS)
    items = list(METRICS.items())
    fig, axes = plt.subplots(
        len(items), 1, figsize=(max(8.0, 1.7 * n), 1.05 * len(items) + 0.6)
    )
    axes = np.atleast_1d(axes)

    for ax, (_, (label, up_data)) in zip(axes, items):
        _draw_row(ax, label, up_data, show_xticklabels=(ax is axes[-1]))

    fig.tight_layout(h_pad=0.6)

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "cross_res_zeroshot_grid_upsample"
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
