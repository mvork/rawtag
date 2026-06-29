#!/usr/bin/env python
"""Depth-probe trajectory figures (MTAT): a metric (PR-AUC, ROC-AUC) vs UNet depth
for every probed model, read from the per-model CSVs in mtat-probe-results/."""

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR_CANDIDATES = [
    ROOT / "mtat-probe-results",
    ROOT / "mtat-probe",
]
OUT_DIR = ROOT / "images" / "probe_depth_trajectories"


METRICS = ["pr_auc", "roc_auc"]
METRIC_LABEL = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}

CATEGORIES = ["macro", "instruments", "genres", "vocal", "tempo/mood"]


def category_col(category, metric):
    """CSV column holding `metric` for `category` ("macro" -> the metric itself)."""
    return metric if category == "macro" else f"{category}_{metric}"

PROBES = ["linear", "mlp"]
PROBE_LABEL = {"linear": "Linear", "mlp": "MLP"}

MODEL_COLORS = {
    "iso-flexconv":             "#1C5A9E",
    "iso-s4d":                  "#BD5A0E",
    "iso-bimamba":              "#2C7A2E",
    "pool-flexconv-flexconv":   "#6FA8DC",
    "pool-flexconv-bimamba":    "#A77BC9",
    "pool-s4d-s4d":             "#F4A340",
    "pool-s4d-bimamba":         "#67308C",
    "pool-bimamba-bimamba":     "#7DBF5A",
}

MODEL_NAMES = {
    "iso-flexconv":             "Iso-CCNN",
    "iso-s4d":                  "Iso-S4D",
    "iso-bimamba":              "Iso-BiMamba",
    "pool-flexconv-flexconv":   "Pool-CCNN-CCNN",
    "pool-flexconv-bimamba":    "Pool-CCNN-BiMamba",
    "pool-s4d-s4d":             "Pool-S4D-S4D",
    "pool-s4d-bimamba":         "Pool-S4D-BiMamba",
    "pool-bimamba-bimamba":     "Pool-BiMamba-BiMamba",
}


def display_name(key):
    """Exact legend label for a model key (MODEL_NAMES override, else the key)."""
    return MODEL_NAMES.get(key, key)

PLOT_CATEGORIES = ["instruments", "genres", "vocal", "tempo/mood"]

LEVELS = ["level_0", "level_1", "level_2", "bottleneck"]
LEVEL_LABELS = [r"$h^{(1)}$", r"$h^{(2)}$", r"$h^{(3)}$", r"$h^{(\mathrm{bn})}$"]
LEVEL_X = {lvl: i for i, lvl in enumerate(LEVELS)}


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
            "grid.alpha": 0.35,
            "grid.linestyle": ":",
            "grid.linewidth": 0.6,
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def model_name_from_file(path):
    """'23398632-iso-flexconv-mtat.csv' -> 'iso-flexconv'."""
    stem = path.stem
    stem = re.sub(r"^\d+-", "", stem)
    stem = re.sub(r"-mtat$", "", stem)
    return stem


def load_csv(path):
    """Parse one depth-probe CSV -> dict[(probe, level)] -> {category: {metric: val}}."""
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            probe, _, level = row["level"].partition("/")
            if probe not in PROBES or level not in LEVELS:
                continue
            out[(probe, level)] = {
                cat: {m: float(row[category_col(cat, m)]) for m in METRICS}
                for cat in CATEGORIES
            }
    return out


def resolve_input_dir():
    """First candidate directory that contains at least one CSV."""
    for cand in INPUT_DIR_CANDIDATES:
        if cand.is_dir() and any(cand.glob("*.csv")):
            return cand
    raise SystemExit(
        "No probe-result CSVs found. Looked in:\n  "
        + "\n  ".join(str(c) for c in INPUT_DIR_CANDIDATES)
    )


def load_models():
    """Return {model_name: dict[(probe, level)] -> {cat: pr_auc}} for every CSV."""
    input_dir = resolve_input_dir()
    print(f"Reading probe CSVs from: {input_dir}")
    files = sorted(input_dir.glob("*.csv"))
    models = {}
    for path in files:
        models[model_name_from_file(path)] = load_csv(path)
    return models


def family_of(name):
    """'iso' (dashed) or 'pool' (solid), inferred from the name prefix."""
    return "iso" if name.lower().startswith("iso") else "pool"


LINESTYLE = {"iso": (0, (6, 3)), "pool": "-"}


def colour_map(model_names):
    """Stable colour per model (sorted name order) so colours match across figures.
    MODEL_COLORS overrides win for any model key it lists."""
    names = sorted(model_names)
    cmap = plt.get_cmap("tab10" if len(names) <= 10 else "tab20")
    return {name: MODEL_COLORS.get(name, cmap(i % cmap.N))
            for i, name in enumerate(names)}


def global_ylim(models, categories, metric, pad=0.02):
    """Shared y-range over the plotted categories (across all models/probes/levels).

    `pad` is an *absolute* margin in metric units (both AUCs live on 0–1, i.e.
    percentage points / 100), applied symmetrically: the top gridline sits ~`pad`
    above the highest score and the bottom ~`pad` below the lowest. With the
    default 0.02 a panel whose max is 0.061 gets an upper bound of ~0.081, and
    likewise the floor drops 2 points below the min. Clamped to [0, 1] so the
    margin never runs off the valid AUC interval."""
    vals = [
        cats[c][metric]
        for per_probe in models.values()
        for cats in per_probe.values()
        for c in categories
        if c in cats
    ]
    lo, hi = min(vals), max(vals)
    return max(0.0, lo - pad), min(1.0, hi + pad)


def trajectory(model_data, probe, category, metric):
    """(xs, ys) for one model/probe/category/metric, ordered by depth; skips gaps."""
    xs, ys = [], []
    for level in LEVELS:
        cats = model_data.get((probe, level))
        if cats is not None and category in cats:
            xs.append(LEVEL_X[level])
            ys.append(cats[category][metric])
    return xs, ys


def make_combined_figure(models, colours, ylim, metric):
    """One 4×2 grid for a metric: columns = probe type (linear, mlp),
    rows = tag categories. Column headers label the probe; the left column
    carries the per-row category labels and a single outer metric label; a
    shared model legend sits across the top.

    `nrows` = len(PLOT_CATEGORIES) (4), `ncols` = len(PROBES) (2)."""
    nrows, ncols = len(PLOT_CATEGORIES), len(PROBES)
    fig, axes = plt.subplots(
        nrows, ncols, sharex=True, sharey=True, figsize=(7.4, 9.0)
    )

    for r, category in enumerate(PLOT_CATEGORIES):
        for c, probe in enumerate(PROBES):
            ax = axes[r, c]
            for name in sorted(models):
                xs, ys = trajectory(models[name], probe, category, metric)
                if not xs:
                    continue
                ax.plot(
                    xs, ys,
                    label=display_name(name),
                    color=colours[name],
                    linestyle=LINESTYLE[family_of(name)],
                    linewidth=1.4,
                    alpha=0.95,
                )
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.margins(x=0.01)
            ax.set_xticks(range(len(LEVELS)))
            ax.set_xticklabels(LEVEL_LABELS)
            ax.set_xlim(-0.2, len(LEVELS) - 0.8)
            if r == 0:
                ax.set_title(PROBE_LABEL[probe], pad=8, fontsize=15)
            if c == 0:
                ax.set_ylabel(category, fontsize=12)
            if r == nrows - 1:
                ax.set_xlabel("Layer depth", fontsize=12)

    fig.tight_layout(rect=[0.03, 0.0, 1.0, 1.0])

    sup_y = fig.supylabel(METRIC_LABEL[metric], fontsize=13, x=0.005)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    leg = fig.legend(
        handles, labels,
        loc="lower center", bbox_to_anchor=(0.55, 1.0),
        ncol=3, fontsize=10,
        title="Model",
        title_fontsize=12, framealpha=0.95, borderpad=0.6,
        handlelength=2.4, columnspacing=1.5,
    )

    pdf_path = OUT_DIR / f"linear_mlp_{metric}_by_category.pdf"
    png_path = OUT_DIR / f"linear_mlp_{metric}_by_category.png"
    fig.savefig(pdf_path, bbox_extra_artists=[leg, sup_y], bbox_inches="tight", pad_inches=0.1)
    fig.savefig(png_path, bbox_extra_artists=[leg, sup_y], bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    return pdf_path


def main():
    configure_style()
    models = load_models()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colours = colour_map(models)

    print(f"\nModels plotted ({len(models)}): {', '.join(sorted(models))}")
    print(f"Categories (macro excluded): {', '.join(PLOT_CATEGORIES)}")
    print(f"Probes stacked per figure (top -> bottom): {', '.join(PROBES)}")
    print(f"Writing {len(METRICS)} combined figures (PDF + PNG) to {OUT_DIR}\n")

    for metric in METRICS:
        ylim = global_ylim(models, PLOT_CATEGORIES, metric)
        print(f"{METRIC_LABEL[metric]} shared y-range: [{ylim[0]:.3f}, {ylim[1]:.3f}]")
        out = make_combined_figure(models, colours, ylim, metric)
        print(f"  wrote {out.stem}.{{pdf,png}}")


if __name__ == "__main__":
    main()
