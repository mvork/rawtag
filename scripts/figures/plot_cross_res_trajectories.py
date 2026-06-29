#!/usr/bin/env python
"""Cross-resolution fine-tuning trajectory line plots (MTAT), PR-AUC and ROC-AUC:
per-epoch scores on the 16 kHz target for the 4 kHz- and 8 kHz-pretrained
fine-tunes and a from-scratch run, against the native 16 kHz baseline."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_cross_res_change as base
import plot_cross_res_4khz_change as four

COLOR_FT_4KHZ  = "#4C72B0"
COLOR_FT_8KHZ  = "#DD8452"
COLOR_SCRATCH  = "#55A868"
COLOR_BASELINE = "#444444"

LEGEND_LOC = "upper center"
LEGEND_BBOX = (0.43, 0.99)
LEGEND_NCOL = 4
LEGEND_FONTSIZE = 12

XLABEL_TEXT = "Fine-tuning epoch"
XLABEL_X = 0.5
XLABEL_Y = 0.06
XLABEL_FONTSIZE = 13

TOP_RESERVE = 0.10
BOTTOM_RESERVE = 0.07

POOL_MODELS = base.POOL_MODELS
N_FT_STEPS = base.N_FT_STEPS
OUT_DIR = base.OUT_DIR

METRICS = [
    ("PR-AUC", base.DATA_PR, four.DATA_PR),
    ("ROC-AUC", base.DATA_ROC, four.DATA_ROC),
]


def _series(values):
    """Coerce a list possibly containing None / shorter-than-N into a length-N
    float array with NaN gaps (matplotlib draws NaN as a break in the line)."""
    arr = np.full(N_FT_STEPS, np.nan)
    if isinstance(values, (list, tuple)):
        for j, v in enumerate(values[:N_FT_STEPS]):
            arr[j] = np.nan if v is None else float(v)
    elif values is not None:
        arr[:] = float(values)
    return arr


def make_figure():
    n_models = len(POOL_MODELS)
    epochs = np.arange(1, N_FT_STEPS + 1)

    fig, axes = plt.subplots(
        len(METRICS), n_models,
        figsize=(max(13.0, 2.7 * n_models), 6.6),
        sharex=True, sharey="row", squeeze=False,
        gridspec_kw={"height_ratios": [1] * len(METRICS)},
    )

    for row, (label, data8, data4) in enumerate(METRICS):
        for col, model in enumerate(POOL_MODELS):
            ax = axes[row][col]
            cell8 = data8.get(model, {})
            cell4 = data4.get(model, {})

            ft4 = _series(cell4.get("finetune"))
            ft8 = _series(cell8.get("finetune"))
            scratch = _series(cell8.get("scratch16"))
            base_score = cell8.get("scratch16_base")

            ax.plot(epochs, ft4, color=COLOR_FT_4KHZ, lw=1.6, zorder=3)
            ax.plot(epochs, ft8, color=COLOR_FT_8KHZ, lw=1.6, zorder=3)
            ax.plot(epochs, scratch, color=COLOR_SCRATCH, lw=1.6, zorder=3)
            if base_score is not None:
                ax.axhline(float(base_score), color=COLOR_BASELINE, ls=":",
                           lw=1.3, zorder=2)

            ax.set_xticks(epochs)
            ax.grid(True, alpha=0.3)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)

            if row == 0:
                ax.set_title(model, fontsize=12)

        axes[row][0].set_ylabel(f"{label} (%)")

    fig.supxlabel(XLABEL_TEXT, x=XLABEL_X, y=XLABEL_Y, fontsize=XLABEL_FONTSIZE)

    handles = [
        Line2D([0], [0], color=COLOR_FT_4KHZ, lw=2.0,
               label=r"Fine-tuned from $4\,\mathrm{kHz}$"),
        Line2D([0], [0], color=COLOR_FT_8KHZ, lw=2.0,
               label=r"Fine-tuned from $8\,\mathrm{kHz}$"),
        Line2D([0], [0], color=COLOR_SCRATCH, lw=2.0,
               label=r"From scratch ($16\,\mathrm{kHz}$)"),
        Line2D([0], [0], color=COLOR_BASELINE, ls=":", lw=1.5,
               label=r"Native $16\,\mathrm{kHz}$ baseline"),
    ]
    fig.legend(handles=handles, loc=LEGEND_LOC, ncol=LEGEND_NCOL,
               bbox_to_anchor=LEGEND_BBOX, fontsize=LEGEND_FONTSIZE,
               frameon=True, framealpha=0.9, borderpad=0.6)

    fig.tight_layout(rect=[0, BOTTOM_RESERVE, 1, 1 - TOP_RESERVE])

    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "cross_res_finetune_trajectories"
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    print(f"Wrote:\n  {pdf_path}\n  {png_path}")


def main():
    base.configure_style()
    make_figure()


if __name__ == "__main__":
    main()
