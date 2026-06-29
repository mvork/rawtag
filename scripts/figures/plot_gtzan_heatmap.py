#!/usr/bin/env python
"""GTZAN per-class accuracy heatmap from linear probing: rows are models, columns
are genre classes, cells are accuracy (%) on a sequential blue scale."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT    = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "images" / "probe_heatmaps"


CLASSES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]

ISO_DATA_LINEAR = {
    "iso-flexconv": [ 3.2,  80.6, 63.3, 24.1, 40.7, 63.0, 33.3, 70.0, 34.6, 12.5],
    "iso-s4d":      [ 0.0, 100.0, 53.3, 75.9, 74.1, 74.1, 88.9, 70.0, 61.5, 28.1],
    "iso-bimamba":  [ 12.9, 100.0, 43.3, 65.5, 66.7, 66.7, 77.8, 63.3, 50.0, 34.4],
}

POOL_DATA_LINEAR = {
    "pool-flexconv-flexconv": [ 3.2,  87.1, 33.3,  3.4, 59.3, 37.0,  7.4, 16.7, 61.5,  3.1],
    "pool-s4d-s4d":           [ 0.0, 100.0, 40.0, 62.1, 77.8, 92.6, 81.5, 76.7, 53.8, 34.4],
    "pool-bimamba-bimamba":   [29.0, 100.0, 40.0, 44.8, 59.3, 74.1, 96.3, 73.3, 65.4, 18.8],
    "pool-flexconv-bimamba":  [12.9,  96.8, 66.7, 10.3,  7.4, 37.0, 18.5, 80.0, 34.6, 21.9],
    "pool-s4d-bimamba":       [ 3.2, 100.0, 36.7, 37.9, 81.5, 74.1, 88.9, 66.7, 57.7, 28.1],
}

ISO_DATA_MLP = {
    "iso-flexconv": [ 0.0,  87.1, 60.0, 37.9, 55.6, 59.3, 29.6, 33.3, 30.8, 12.5],
    "iso-s4d":      [ 0.0, 100.0, 46.7, 69.0, 74.1, 81.5, 96.3, 86.7, 50.0, 40.6],
    "iso-bimamba":  [ 9.7, 100.0, 63.3, 55.2, 66.7, 96.3, 85.2, 76.7, 57.7, 40.6],
}

POOL_DATA_MLP = {
    "pool-flexconv-flexconv": [ 3.2,  96.8, 33.3, 31.0, 70.4, 37.0,  0.0, 16.7, 46.2,  0.0],
    "pool-s4d-s4d":           [ 0.0,  96.8, 40.0, 58.6, 74.1, 85.2, 96.3, 76.7, 57.7, 34.4],
    "pool-bimamba-bimamba":   [25.8, 100.0, 46.7, 69.0, 63.0, 74.1, 88.9, 80.0, 73.1, 21.9],
    "pool-flexconv-bimamba":  [ 3.2,  96.8, 26.7, 44.8, 74.1, 33.3, 11.1,  6.7, 34.6, 34.4],
    "pool-s4d-bimamba":       [ 0.0, 100.0, 40.0, 51.7, 74.1, 63.0, 77.8, 73.3, 50.0, 34.4],
}

MODEL_NAMES = {
    "iso-flexconv":           "CCNN",
    "iso-s4d":                "S4D",
    "iso-bimamba":            "BiMamba",
    "pool-flexconv-flexconv": "CCNN-CCNN",
    "pool-s4d-s4d":           "S4D-S4D",
    "pool-bimamba-bimamba":   "BiMamba-BiMamba",
    "pool-flexconv-bimamba":  "CCNN-BiMamba",
    "pool-s4d-bimamba":       "S4D-BiMamba",
}


def row_label(model_key):
    """Exact y-axis label for a model key: MODEL_NAMES override, else the key
    with its 'iso-'/'pool-' prefix stripped."""
    if model_key in MODEL_NAMES:
        return MODEL_NAMES[model_key]
    return model_key.removeprefix("iso-").removeprefix("pool-")


def configure_style():
    plt.rcParams.update({
        "font.family":      "serif",
        "font.serif":       ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "cm",
        "axes.titlesize":   11,
        "axes.labelsize":   10,
        "axes.linewidth":   0.8,
        "xtick.labelsize":  9,
        "ytick.labelsize":  9,
        "figure.dpi":       130,
        "savefig.dpi":      300,
        "savefig.bbox":     "tight",
        "pdf.fonttype":     42,
        "ps.fonttype":      42,
    })


def draw_heatmap(fig, ax, iso_data, pool_data, title, order=None):
    """Draw one probe's heatmap into `ax`. Returns (im, order), where `order`
    is the (iso_names, pool_names, col_order) used. Pass a previously returned
    `order` to reuse another heatmap's row/column sorting instead of resorting."""
    if order is None:
        iso_names  = sorted(iso_data,  key=lambda n: np.mean(iso_data[n]))
        pool_names = sorted(pool_data, key=lambda n: np.mean(pool_data[n]))

        ordering_vals = np.array(
            [iso_data[n]  for n in iso_names] +
            [pool_data[n] for n in pool_names]
        )
        col_order = np.argsort(ordering_vals.mean(axis=0))
    else:
        iso_names, pool_names, col_order = order

    all_vals = np.array(
        [iso_data[n]  for n in iso_names] +
        [pool_data[n] for n in pool_names]
    )
    classes_sorted = [CLASSES[i] for i in col_order]

    data = all_vals[:, col_order]
    n_iso  = len(iso_names)
    n_pool = len(pool_names)

    row_avg = data.mean(axis=1, keepdims=True)
    data = np.hstack([data, row_avg])
    classes_sorted = classes_sorted + ["average"]

    n_rows, n_cols = data.shape

    row_labels = [row_label(n) for n in iso_names + pool_names]

    im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=100)

    for r in range(n_rows):
        for c in range(n_cols):
            val = data[r, c]
            text_color = "white" if val >= 62 else "black"
            ax.text(c, r, f"{val:.0f}", ha="center", va="center",
                    fontsize=7.5, color=text_color)

    ax.axhline(n_iso - 0.5, color="white", linewidth=3.0)

    ax.axvline(n_cols - 1.5, color="white", linewidth=3.0)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(classes_sorted, rotation=35, ha="right")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(row_labels)
    ax.tick_params(length=0)

    XTICK_SHIFT_PTS = 12.5
    if XTICK_SHIFT_PTS:
        from matplotlib.transforms import ScaledTranslation
        offset = ScaledTranslation(XTICK_SHIFT_PTS / 72.0, 0.0, fig.dpi_scale_trans)
        for lbl in ax.get_xticklabels():
            lbl.set_transform(lbl.get_transform() + offset)

    y_mid_iso  = 1.0 - (n_iso  / 2)           / n_rows
    y_mid_pool = 1.0 - (n_iso + n_pool / 2.0) / n_rows
    for y_frac, label in [(y_mid_iso, "isotropic"), (y_mid_pool, "pooling")]:
        ax.text(-0.27, y_frac, label,
                transform=ax.transAxes, va="center", ha="center",
                fontsize=9, rotation=90, color="0.25", style="italic")

    TITLE_LOC = "left"
    TITLE_PAD = 8
    ax.set_title(title, loc=TITLE_LOC, pad=TITLE_PAD, fontsize=12)

    for spine in ax.spines.values():
        spine.set_visible(False)

    return im, (iso_names, pool_names, col_order)


def make_heatmap():
    """Linear (top) and MLP (bottom) heatmaps stacked in one figure."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.6),
                             gridspec_kw={"hspace": 0.45})

    _, order = draw_heatmap(fig, axes[0], ISO_DATA_LINEAR, POOL_DATA_LINEAR, "Linear")
    im, _ = draw_heatmap(fig, axes[1], ISO_DATA_MLP, POOL_DATA_MLP, "MLP", order=order)

    cbar = fig.colorbar(im, ax=axes, fraction=0.030, pad=0.02)
    cbar.set_label("Accuracy (%)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.outline.set_linewidth(0.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        out = OUT_DIR / f"gtzan_perclass_heatmap.{suffix}"
        fig.savefig(out)
        print(f"Saved: {out}")
    plt.close(fig)


def main():
    configure_style()
    make_heatmap()


if __name__ == "__main__":
    main()
