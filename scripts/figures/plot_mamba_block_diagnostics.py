#!/usr/bin/env python
"""Mamba-block training diagnostics (1x3) from wandb metrics CSVs: SSM path share,
residual-stream magnitude and A_log gradient vs optimisation step, runs overlaid."""

import csv
from pathlib import Path

import math

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "images" / "mamba_block_diagnostics"
RAW = ROOT / "raw_data" / "2x2_figure_data"


MODELS = [
    {
        "csv":   RAW / "mtat_exp_pool-flexconv-dwconv-id__kc7h8pq2__history.csv",
        "name":  "Pool-CCNN-DWConv-ID",
        "color": "#94132b",
    },
    {
        "csv":   RAW / "mtat_pool-flexconv-bimamba-noffn__5eeajm98__history.csv",
        "name":  "Pool-CCNN-BiMamba",
        "color": "#A77BC9",
    },
    {
        "csv":   RAW / "mtat_pool-bimamba-bimamba-noffn__jbf1hl58__history.csv",
        "name":  "Pool-BiMamba-BiMamba",
        "color": "#2C7A2E",
    },
    {
        "csv":   RAW / "mtat_exp_pool-flexconv-dwconv-bimamba__7nn85pya__history.csv",
        "name":  "Pool-CCNN-DWConv-BiMamba",
        "color": "#F4A340",
    },
    {
        "csv":   RAW / "mtat_exp_pool-bimamba-dwconv-bimamba__5k8t5ylp__history.csv",
        "name":  "Pool-BiMamba-DWConv-BiMamba",
        "color": "#ff002f",
    },
    {
        "csv":   RAW / "mtat_pool-s4d-bimamba__dq3e6f81__history.csv",
        "name":  "Pool-S4D-BiMamba",
        "color": "#67308C",
    },
]


DIR = "forward"
LAYER_CANDIDATES = ("c_layers.0", "layers.0")

STEP_COL = "_step"
SSM_SHARE_COL = f"routing/share/ssm_share/{{layer}}.{DIR}"
XNORM_COL = f"bottleneck_input/x_norm/{{layer}}.{DIR}"
ALOG_COL = f"grad/rel/mamba_A_log/{{layer}}.{DIR}"
PRAUC_COL = "val/clip_pr_auc"

PANELS = [
    (XNORM_COL, "Residual stream magnitude", r"$\|x_{\mathrm{in}}\|$",         True,  False),
    (ALOG_COL,  "Gradient A_log",            r"$\mathrm{grad}(A_{\log})$",     True,  False),
    (PRAUC_COL, "Validation PR-AUC",         "PR-AUC",                         False, False),
]


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "cm",
            "axes.titlesize": 15,
            "axes.labelsize": 16,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 17,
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


def _to_float(s):
    if s is None or s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_csv(path):
    """Return list of row dicts (raw strings) plus the header field list."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []
    return rows, fields


def resolve_col(template, fields):
    """Fill a "{layer}" column template against the layer names this run logged.

    Returns the first concrete column present in `fields`, or None if the run
    logs none of the candidates (e.g. the isotropic model has no bottleneck/
    routing columns at all). Templates without a "{layer}" placeholder (e.g.
    val/clip_pr_auc) are returned as-is when present.
    """
    if "{layer}" not in template:
        return template if template in fields else None
    for layer in LAYER_CANDIDATES:
        col = template.format(layer=layer)
        if col in fields:
            return col
    return None


def series(rows, col):
    """(steps, values) for one column, dropping rows where it is empty/NaN.

    Different metric families are logged on different steps, so each signal is
    extracted independently and sorted by step.
    """
    pairs = []
    for r in rows:
        x = _to_float(r.get(STEP_COL))
        y = _to_float(r.get(col))
        if x is not None and y is not None:
            pairs.append((x, y))
    pairs.sort()
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    return xs, ys


LINE_KW = dict(linewidth=1.4, alpha=0.95)


def _common_exponent(values, min_exp=3):
    """Shared power-of-ten for inline sci tick labels (0 = don't bother)."""
    m = max((abs(v) for v in values), default=0.0)
    if m <= 0:
        return 0
    exp = int(math.floor(math.log10(m)))
    return exp if abs(exp) >= min_exp else 0


def _sci_tick_formatter(exp):
    """Tick labels as mantissa x 10^exp, sharing one common exponent."""
    def fmt(v, _pos):
        if v == 0:
            return "0"
        return r"$%g{\times}10^{%d}$" % (v / 10.0 ** exp, exp)
    return FuncFormatter(fmt)


def _x_sci(v, _pos):
    """Format an x tick with a real power-of-ten exponent: 5000 -> 5x10^3,
    10000 -> 1x10^4, 15000 -> 1.5x10^4 (mathtext superscript)."""
    if v == 0:
        return "0"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / 10.0 ** exp
    return r"$%g{\times}10^{%d}$" % (mant, exp)


def make_figure(runs):
    """runs: list of (name, color, rows). Overlay every run on the 3 panels,
    laid out as two panels on the top row and one centered below them, with a
    single legend across the top. Panels share the x-axis (training step)."""
    fig = plt.figure(figsize=(10.0, 8.5))
    gs = fig.add_gridspec(2, 4)
    ax_tl = fig.add_subplot(gs[0, 0:2])
    ax_tr = fig.add_subplot(gs[0, 2:4], sharex=ax_tl)
    ax_b  = fig.add_subplot(gs[1, 1:3], sharex=ax_tl)
    flat = [ax_tl, ax_tr, ax_b]

    for ax, (template, title, ylabel, logy, sci) in zip(flat, PANELS):
        drawn = []
        for name, color, rows, fields in runs:
            col = resolve_col(template, fields)
            xs, ys = series(rows, col) if col else ([], [])
            drawn.append((name, color, xs, ys))
        drawn = [d for d in drawn if d[2]]

        for name, color, xs, ys in drawn:
            ax.plot(xs, ys, label=name, color=color, **LINE_KW)

        ax.set_title(title, loc="left", pad=4)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if sci:
                exp = _common_exponent([y for *_, ys in drawn for y in ys])
                if exp:
                    ax.yaxis.set_major_formatter(_sci_tick_formatter(exp))
        ax.xaxis.set_major_formatter(FuncFormatter(_x_sci))
        ax.margins(x=0.02)

    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.78])
    fig.supxlabel("training step", y=0.02)

    handles, labels, seen = [], [], set()
    for ax in flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                handles.append(h)
                labels.append(l)
    leg = fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        framealpha=0.95, borderpad=0.6,
        handlelength=2.4, columnspacing=1.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "mamba_block_diagnostics.pdf"
    png_path = OUT_DIR / "mamba_block_diagnostics.png"
    fig.savefig(pdf_path, bbox_extra_artists=[leg], bbox_inches="tight")
    fig.savefig(png_path, bbox_extra_artists=[leg], bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main():
    configure_style()

    runs = []
    for m in MODELS:
        path = Path(m["csv"])
        if not path.is_file():
            print(f"!! skipping (CSV not found): {path}")
            continue
        rows, fields = load_csv(path)
        runs.append((m["name"], m["color"], rows, fields))
        print(f"Loaded {len(rows):4d} rows  '{m['name']}'  <- {path.name}")

    if not runs:
        raise SystemExit(
            "No runs loaded. Edit the MODELS block at the top of this script "
            "and point each 'csv' entry at a real metrics CSV."
        )

    pdf, png = make_figure(runs)
    print(f"\nWrote:\n  {pdf}\n  {png}")


if __name__ == "__main__":
    main()
