#!/usr/bin/env python
"""Memory-horizon figure: how far back each Mamba head looks, per layer, from the
converged median state-decay (tau = -1/ln(a), in tokens or ms)."""

import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "raw_data" / "mamba_internals"
OUT_DIR = ROOT / "images" / "tokens_seen"

HOP_FULL_MS = 0.0625
CLIP_MS = 59136 * HOP_FULL_MS
SEL_LTI = 0.05
TAIL = 3

C_FWD, C_BWD = "#3575b5", "#d1495b"

LEGEND_X = 0.4
LEGEND_Y = 1.05

MODELS = {
    "Iso-BiMamba": {
        "csv": RAW / "mtat_iso-bimamba__u33ojle5__metrics.filtered.csv",
        "stages": [
            ("layers.0", r"$L_1$", 0.0625),
            ("layers.1", r"$L_2$", 0.0625),
            ("layers.2", r"$L_3$", 0.0625),
            ("layers.3", r"$L_4$", 0.0625),
        ],
    },
    "Pool-BiMamba-BiMamba": {
        "csv": RAW / "mtat_pool-bimamba-bimamba-noffn__jbf1hl58__metrics.filtered.csv",
        "stages": [
            ("d_layers.0", r"$L_1$",                0.0625),
            ("d_layers.2", r"$L_2$",                0.25),
            ("d_layers.4", r"$L_3$",                1.0),
            ("c_layers.0", r"$L_{\mathrm{bn}}$",    4.0),
        ],
    },
}

_HEAD = re.compile(r"^internal/(?P<metric>[^/]+)/(?P<branch>.+)/h(?P<head>\d+)$")


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "cm",
        "axes.titlesize": 15,
        "axes.labelsize": 16,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 13,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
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
    })


def _num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _converged(rows, col, tail=TAIL):
    vals = [v for v in (_num(r.get(col)) for r in rows) if v is not None]
    if not vals:
        return None
    seg = vals[-tail:]
    return sum(seg) / len(seg)


def _tau_tokens(a):
    a = min(max(a, 1e-9), 1.0 - 1e-9)
    return -1.0 / math.log(a)


def load_heads(path):
    """{branch: {head: {"ret":a, "sel":s}}} of converged per-head values."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for c in (rows[0].keys() if rows else []):
        m = _HEAD.match(c)
        if not m or m["metric"] not in ("retention_med", "selectivity"):
            continue
        d = data.setdefault(m["branch"], {}).setdefault(int(m["head"]), {})
        d["ret" if m["metric"] == "retention_med" else "sel"] = _converged(rows, c)
    return data


def stage_points(heads, branch, hop_ms):
    """Per-head tau_ms for one branch, capped at the clip ceiling."""
    taus = []
    for head in sorted(heads.get(branch, {})):
        a = heads[branch][head].get("ret")
        if a is None:
            continue
        taus.append(min(_tau_tokens(a) * hop_ms, CLIP_MS))
    return taus


def draw_direction(ax, heads, stages, direction, colour, jitter):
    """A per-stage geometric-mean line with a +/-1 sigma (across heads, in log
    space) spread band, for one scan direction."""
    xs, mid, lo, hi = [], [], [], []
    for i, (branch, _label, hop) in enumerate(stages):
        taus = stage_points(heads, f"{branch}.{direction}", hop)
        if not taus:
            continue
        x = i + jitter
        logs = [math.log10(t) for t in taus]
        lm = sum(logs) / len(logs)
        ls = (sum((v - lm) ** 2 for v in logs) / len(logs)) ** 0.5
        xs.append(x)
        mid.append(10 ** lm)
        lo.append(10 ** (lm - ls))
        hi.append(10 ** (lm + ls))
    if xs:
        ax.fill_between(xs, lo, hi, color=colour, alpha=0.15, linewidth=0,
                        zorder=1)
        ax.plot(xs, mid, color=colour, linewidth=1.8, alpha=0.95, zorder=2)


def make_figure():
    n = len(MODELS)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.6), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (name, cfg) in zip(axes, MODELS.items()):
        heads = load_heads(cfg["csv"])
        stages = cfg["stages"]
        draw_direction(ax, heads, stages, "forward",  C_FWD, jitter=0.0)
        draw_direction(ax, heads, stages, "backward", C_BWD, jitter=0.0)

        ax.axhline(CLIP_MS, color="0.35", linestyle="--", linewidth=1.2,
                   zorder=1)
        ax.text(len(stages) - 0.5, CLIP_MS * 1.18, "full clip (3.7 s)",
                ha="right", va="bottom", fontsize=12, color="0.3")

        ax.set_yscale("log")
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels([s[1] for s in stages])
        ax.set_xlim(-0.5, len(stages) - 0.5)
        ax.set_title(name, loc="left", pad=4)
        ax.set_xlabel("Layer depth")
        ax.yaxis.grid(True, which="major", color="0.7", linestyle="-",
                      linewidth=0.6, alpha=0.9)
        ax.xaxis.grid(True, which="major", color="0.7", linestyle="-",
                      linewidth=0.6, alpha=0.9)
        ax.set_axisbelow(True)
        ax.margins(x=0.04)

    axes[0].set_ylabel("memory horizon")
    axes[0].set_ylim(0.4, CLIP_MS * 3)

    handles = [
        Line2D([0], [0], color=C_FWD, lw=1.8, label="forward scan"),
        Line2D([0], [0], color=C_BWD, lw=1.8, label="backward scan"),
        Line2D([0], [0], color="0.35", lw=1.2, linestyle="--",
               label="full-clip ceiling"),
    ]
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    leg = fig.legend(handles=handles, loc="upper center",
                     bbox_to_anchor=(LEGEND_X, LEGEND_Y), ncol=3,
                     framealpha=0.95, borderpad=0.6, handlelength=2.2,
                     columnspacing=1.6)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf, png = OUT_DIR / "tokens_seen.pdf", OUT_DIR / "tokens_seen.png"
    for p in (pdf, png):
        fig.savefig(p, bbox_extra_artists=[leg], bbox_inches="tight")
    plt.close(fig)
    return pdf, png


def main():
    configure_style()
    for name, cfg in MODELS.items():
        if not Path(cfg["csv"]).is_file():
            raise SystemExit(f"missing CSV for {name}: {cfg['csv']}")
    pdf, png = make_figure()
    print(f"Wrote:\n  {pdf}\n  {png}")


if __name__ == "__main__":
    main()
