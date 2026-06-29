#!/usr/bin/env python
"""Spider (radar) charts of MTAT tagging performance by tag category (Genre,
Instrument, Vocal, Mood): a 2x2 grid of ROC-AUC and PR-AUC for the isotropic and
pooling model groups, from the hardcoded thesis results table."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path as MplPath
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "images" / "tagging_spider"


CATEGORIES = ["Genre", "Instrument", "Vocal", "Mood"]

ISO_MODELS = {
    "Iso-CCNN":         {"Genre": (90.73, 39.47), "Instrument": (88.57, 32.80),
                     "Vocal": (79.92, 18.41), "Mood": (83.98, 25.41)},
    "Iso-BiMamba":      {"Genre": (92.18, 42.17), "Instrument": (91.52, 44.50),
                     "Vocal": (84.84, 23.52), "Mood": (85.72, 27.84)},
    "Iso-S4D":          {"Genre": (92.95, 44.02), "Instrument": (92.07, 45.79),
                     "Vocal": (85.87, 24.82), "Mood": (86.94, 28.61)},
}

POOL_MODELS = {
    "SampleCNN": {"Genre": (93.59, 46.24), "Instrument": (92.45, 46.32),
                    "Vocal": (86.39, 26.05), "Mood": (87.28, 29.50)},
    "Pool-CCNN-CCNN":     {"Genre": (91.66, 41.12), "Instrument": (89.62, 37.23),
                      "Vocal": (82.62, 19.61), "Mood": (85.09, 27.06)},
    "Pool-CCNN-BiMamba":  {"Genre": (90.60, 39.45), "Instrument": (88.12, 31.66),
                      "Vocal": (81.19, 18.86), "Mood": (84.31, 26.18)},
    "Pool-S4D-S4D":       {"Genre": (93.19, 44.83), "Instrument": (92.11, 46.32),
                      "Vocal": (85.54, 24.44), "Mood": (86.53, 28.41)},
    "Pool-S4D-BiMamba":   {"Genre": (92.53, 42.96), "Instrument": (91.58, 43.10),
                      "Vocal": (84.79, 23.11), "Mood": (86.02, 26.54)},
    "Pool-BiMamba-BiMamba": {"Genre": (93.17, 44.55), "Instrument": (92.15, 45.82),
                      "Vocal": (85.92, 26.31), "Mood": (86.63, 28.43)},
}

METRICS = {
    "roc_auc": ("ROC-AUC", 0, 10),
    "pr_auc":  ("PR-AUC", 1, 10),
}

LINESTYLE = {"iso": "-", "pool": "-"}

GROUPS = [
    ("iso", "Isotropic", ISO_MODELS, "iso"),
    ("pooling", "Pooling", POOL_MODELS, "pool"),
]


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "axes.titlesize": 15,
            "axes.labelsize": 15,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 18,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "0.4",
            "axes.grid": True,
            "grid.color": "0.6",
            "grid.alpha": 0.5,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


PROBE_MODELS = [
    "iso-bimamba", "iso-flexconv", "iso-s4d",
    "pool-bimamba-bimamba", "pool-flexconv-bimamba", "pool-flexconv-flexconv",
    "pool-s4d-bimamba", "pool-s4d-s4d", "samplelevelcnnse"
]

MODEL_COLORS = {
    "Iso-CCNN":          "#6FA8DC",
    "Iso-BiMamba":       "#7DBF5A",
    "SampleCNN":  "#CE2D4B",
    "Iso-S4D":           "#F4A340",
    "Pool-CCNN-CCNN":     "#1C5A9E",
    "Pool-CCNN-BiMamba":  "#A77BC9",
    "Pool-S4D-S4D":       "#BD5A0E",
    "Pool-S4D-BiMamba":   "#67308C",
    "Pool-BiMamba-BiMamba": "#2C7A2E",
}

SPIDER_TO_PROBE = {
    "Iso-CCNN": "iso-flexconv",
    "Iso-BiMamba": "iso-bimamba",
    "SampleCNN": "samplelevelcnnse",
    "Pool-CCNN-CCNN": "pool-flexconv-flexconv",
    "Pool-CCNN-BiMamba": "pool-flexconv-bimamba",
    "Pool-S4D-S4D": "pool-s4d-s4d",
    "Pool-S4D-BiMamba": "pool-s4d-bimamba",
    "Pool-BiMamba-BiMamba": "pool-bimamba-bimamba",
    "Iso-S4D": "iso-s4d",
}


def colour_map():
    """{display_name: rgba}, colours identical to plot_probe_trajectories.py."""
    names = sorted(PROBE_MODELS)
    cmap = plt.get_cmap("tab10" if len(names) <= 10 else "tab20")
    probe_colours = {n: cmap(i % cmap.N) for i, n in enumerate(names)}

    colours = {}
    n_used = len(names)
    for display, key in SPIDER_TO_PROBE.items():
        if key is not None:
            colours[display] = probe_colours[key]
        else:
            colours[display] = cmap(n_used % cmap.N)
            n_used += 1

    for display, colour in MODEL_COLORS.items():
        if display in colours:
            colours[display] = colour
    return colours


def shared_rlim(metric_key):
    _, idx, step = METRICS[metric_key]
    vals = [
        cats[c][idx]
        for models in (ISO_MODELS, POOL_MODELS)
        for cats in models.values()
        for c in CATEGORIES
    ]
    lo = math.floor(min(vals) / step) * step
    hi = math.ceil(max(vals) / step) * step
    return lo, hi, step


def radar_factory(num_vars, frame="polygon"):
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarTransform(PolarAxes.PolarTransform):
        def transform_path_non_affine(self, path):
            if frame == "polygon" and path._interpolation_steps > 1:
                path = path.interpolated(num_vars)
                return MplPath(self.transform(path.vertices), path.codes)
            return super().transform_path_non_affine(path)

    class RadarAxes(PolarAxes):
        name = "radar"
        PolarTransform = RadarTransform

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location("N")

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(*args, closed=closed, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        @staticmethod
        def _close_line(line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                line.set_data(np.append(x, x[0]), np.append(y, y[0]))

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            if frame == "circle":
                return Circle((0.5, 0.5), 0.5)
            return RegularPolygon((0.5, 0.5), num_vars, radius=0.5, edgecolor="k")

        def _gen_axes_spines(self):
            if frame == "circle":
                return super()._gen_axes_spines()
            spine = Spine(axes=self, spine_type="circle",
                          path=MplPath.unit_regular_polygon(num_vars))
            spine.set_transform(
                Affine2D().scale(0.5).translate(0.5, 0.5) + self.transAxes
            )
            return {"polar": spine}

    register_projection(RadarAxes)
    return theta


def place_varlabels_corners(ax, n):
    """Anchor each category label just outside the frame so it never overlaps the
    plot. With the 45° rotation the four anchors sit at the diagonal corners
    (NE/SE/SW/NW), keeping the top and bottom of each circle free so stacked
    panels' labels don't collide. Alignment makes each label grow into its corner.
    """
    corners = [("left", "bottom"), ("left", "top"),
               ("right", "top"), ("right", "bottom")]
    labels = ax.get_xticklabels()
    for i, lbl in enumerate(labels):
        ha, va = corners[i] if n == 4 and i < 4 else ("center", "center")
        lbl.set_horizontalalignment(ha)
        lbl.set_verticalalignment(va)


def draw_panel(ax, title_prefix, models, family, metric_key, colours):
    """Draw one radar (one model family) onto a polar axis.

    Returns the panel's (handles, labels) so the caller can build one merged
    legend for the whole figure instead of a legend per panel.
    """
    _, idx, _ = METRICS[metric_key]
    rlo, rhi, step = shared_rlim(metric_key)
    n = len(CATEGORIES)
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)

    ax.set_theta_offset(np.pi / 4)
    ax.set_theta_direction(-1)

    for name in sorted(models):
        vals = [models[name][c][idx] for c in CATEGORIES]
        ax.plot(
            theta, vals,
            color=colours[name],
            linestyle=LINESTYLE[family],
            linewidth=1.6,
            marker="o", markersize=3.5, markeredgewidth=0,
            label=name,
            alpha=0.95,
        )
        ax.fill(theta, vals, color=colours[name], alpha=0.08)

    ax.set_ylim(rlo, rhi)
    rticks = np.arange(rlo, rhi + step / 2, step)
    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{int(t)}" for t in rticks], fontsize=10)
    ax.set_rlabel_position(45)
    ax.tick_params(axis="y", colors="0.35")

    ax.set_varlabels(CATEGORIES)
    ax.tick_params(axis="x", pad=6)
    place_varlabels_corners(ax, n)

    return ax.get_legend_handles_labels()


METRIC_ORDER = ["roc_auc", "pr_auc"]


def make_combined(colours):
    """One figure, a 2x2 grid: ROC-AUC on the top row and PR-AUC on the bottom
    row, each row showing the isotropic radar (left) and the pooling radar
    (right). A single merged legend (all model names) runs along the top."""
    radar_factory(len(CATEGORIES), frame="circle")

    nrows, ncols = len(METRIC_ORDER), len(GROUPS)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(11.6, 10.6), subplot_kw=dict(projection="radar")
    )
    fig.subplots_adjust(wspace=0.45, hspace=0.14, top=0.82, bottom=0.04,
                        left=0.13, right=0.94)

    handles, labels = [], []
    row_labels = []
    for r, metric_key in enumerate(METRIC_ORDER):
        for c, (_, title_prefix, models, family) in enumerate(GROUPS):
            ax = axes[r][c]
            h, l = draw_panel(ax, title_prefix, models, family, metric_key, colours)
            if r == 0:
                handles.extend(h)
                labels.extend(l)
            if r == 0:
                ax.set_title(title_prefix, pad=24, fontsize=16)
        pos = axes[r][0].get_position()
        row_labels.append(fig.text(0.06, (pos.y0 + pos.y1) / 2,
                                   METRICS[metric_key][0], rotation=90,
                                   va="center", ha="center", fontsize=17))

    legend = fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=3, fontsize=15,
        framealpha=0.95, borderpad=0.6,
        handlelength=2.4, columnspacing=1.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "spider_roc_pr.pdf"
    png_path = OUT_DIR / "spider_roc_pr.png"
    for path in (pdf_path, png_path):
        fig.savefig(path, bbox_extra_artists=[legend, *row_labels],
                    bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return pdf_path


def main():
    configure_style()
    colours = colour_map()
    print(f"Writing combined spider chart to {OUT_DIR}\n")
    for metric_key in METRIC_ORDER:
        rlo, rhi, _ = shared_rlim(metric_key)
        print(f"{METRICS[metric_key][0]}: shared radial range [{rlo}, {rhi}] %")
    out = make_combined(colours)
    print(f"\n  wrote {out.stem}.{{pdf,png}}  (ROC over PR, iso + pooling)")


if __name__ == "__main__":
    main()
