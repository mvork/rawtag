#!/usr/bin/env python
"""Per-instance Mamba internal-dynamics metrics laid out as a fixed N-section band,
from the per-layer / per-head internal/* diagnostics logged by
src/callbacks/mamba_internals.py (retention, selectivity, gating, derived tau)."""

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "images" / "mamba_internals"
RAW = ROOT / "raw_data" / "mamba_internals"


MODELS = {
    "Iso-BiMamba": RAW / "mtat_iso-bimamba__u33ojle5__metrics.csv",
    "Pool-BiMamba-BiMamba": RAW / "mtat_pool-bimamba-bimamba-noffn__jbf1hl58__metrics.csv",
}

MODEL_COLORS = {
    "Iso-BiMamba":          "#7DBF5A",
    "Pool-BiMamba-BiMamba": "#3575b5",
}

METRICS = [
    "retention_med",
    "selectivity",
    "d_share",
    "gate_open",
    "gate_passthrough",
]

_PERHEAD = {"d_share", "retention_q25", "retention_med", "retention_q75",
            "selectivity"}
_BRANCHLEVEL = {"gate_open", "gate_passthrough", "path_cosine",
                "dt_mean", "A_mean"}


def _tau_tokens(a):
    """tau = -1 / ln(a), the memory horizon in tokens."""
    a = min(max(a, 1e-9), 1.0 - 1e-9)
    return -1.0 / math.log(a)


DERIVED = {
    "retention_tau_tokens": ("retention_med", _tau_tokens),
}


def metric_spec(metric, hop_ms):
    """Resolve a (display) metric to (base_internal_metric, per_head, transform)."""
    if metric in DERIVED:
        base, tf = DERIVED[metric]
        return base, True, tf
    if metric == "retention_tau_ms":
        scale = hop_ms if hop_ms is not None else 1.0
        return "retention_med", True, (lambda a: _tau_tokens(a) * scale)
    return metric, (metric in _PERHEAD), None


LABEL_ALIASES = {
    "Iso-BiMamba": {
        "d_layers.0.forward":  "layers.0.forward",
        "d_layers.0.backward": "layers.0.backward",
        "d_layers.2.forward":  "layers.1.forward",
        "d_layers.2.backward": "layers.1.backward",
        "d_layers.4.forward":  "layers.2.forward",
        "d_layers.4.backward": "layers.2.backward",
        "c_layers.0.forward":  "layers.3.forward",
        "c_layers.0.backward": "layers.3.backward",
    },
}

SECTION_ORDER = [
    "d_layers.0.backward", "d_layers.0.forward",
    "d_layers.2.backward", "d_layers.2.forward",
    "d_layers.4.backward", "d_layers.4.forward",
    "c_layers.0.backward", "c_layers.0.forward",
]

X_KIND = "epoch"
NORMALIZE_X = True
EMA = 0.0

METRIC_LABEL = {
    "d_share": "D-path share",
    "selectivity": "selectivity",
    "retention_med": "retention",
    "retention_q25": r"retention $a_{25}$",
    "retention_q75": r"retention $a_{75}$",
    "retention_tau_tokens": r"$\tau$ (tokens)",
    "retention_tau_ms": r"$\tau$ (ms)",
    "gate_open": "gate open",
    "gate_passthrough": "passthrough",
    "path_cosine": "path cosine",
    "dt_mean": r"$\overline{\Delta t}$",
    "A_mean": r"$\overline{A}$",
}

DATASET = "MTAT"

X_KEYS = {"epoch": ["_epoch_frac", "epoch_bucket", "epoch", "trainer/epoch"],
          "step": ["_step", "trainer/global_step"]}
X_LABEL = {"epoch": "Epoch", "step": "Training step"}

_DATASET_PREFIX = re.compile(
    r"^(mtat|gtzan|sc35|scv2|sc|cifar10|cifar|smnist|listops|pathfinder|exp)[_/]"
)


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "cm",
        "axes.titlesize": 11,
        "axes.labelsize": 15,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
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


def clean_name(raw):
    prev = None
    while prev != raw:
        prev = raw
        raw = _DATASET_PREFIX.sub("", raw)
    return raw


def _num(v):
    """Coerce a history cell to float, or None for missing/NaN/non-numeric."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, float) and math.isnan(v)) else float(v)
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return None if math.isnan(f) else f


def _reconstruct_epoch_frac(rows, steps_per_epoch=None):
    """Add a fractional-epoch field '_epoch_frac' = _step / steps_per_epoch.

    The internal probe is logged at `_step` (global step). The `epoch` column is
    typically only populated on epoch-boundary rows that DON'T carry the probe
    metrics (so a raw `epoch` x-axis drops every metric row) — and in some W&B
    exports it is empty entirely. We recover a continuous epoch axis from `_step`
    using steps_per_epoch, taken from the explicit override when given, else
    derived as max(_step) / max(epoch). Without either, `_epoch_frac` is left
    unset and the caller falls back to a step axis."""
    spe = steps_per_epoch
    if spe is None:
        pairs = [(_num(r.get("_step")), _num(r.get("epoch"))) for r in rows]
        pairs = [(s, e) for s, e in pairs if s is not None and e is not None]
        if not pairs:
            return
        max_step = max(s for s, _ in pairs)
        max_epoch = max(e for _, e in pairs)
        if max_epoch <= 0 or max_step <= 0:
            return
        spe = max_step / max_epoch
    if spe <= 0:
        return
    for r in rows:
        s = _num(r.get("_step"))
        if s is not None:
            r["_epoch_frac"] = s / spe


def load_models(models, steps_per_epoch=None):
    """{display: {"rows", "cols", "populated"}} for each CSV. `populated` is the
    subset of columns with at least one numeric value — used for x-axis choice so
    we never pick a present-but-empty column (e.g. an all-NaN `epoch`)."""
    out = {}
    for name, path in models.items():
        p = Path(path)
        if not p.is_file():
            print(f"  [skip] {name}: no file at {p}")
            continue
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        _reconstruct_epoch_frac(rows, steps_per_epoch)
        cols = {k for r in rows for k in r}
        populated = {k for k in cols
                     if any(_num(r.get(k)) is not None for r in rows)}
        out[name] = {"rows": rows, "cols": cols, "populated": populated}
        print(f"  loaded {name}: {len(rows)} rows, {len(cols)} cols")
    return out


def labels_for_internal(cols, base_metric, per_head):
    """All <branch> such that the internal/ column(s) for (base_metric, branch)
    exist. For per-head metrics that means an internal/<m>/<branch>/h<k> column;
    for branch-level metrics, a bare internal/<m>/<branch> column."""
    pref = f"internal/{base_metric}/"
    labels = set()
    head_re = re.compile(r"^(?P<branch>.+)/h\d+$")
    for c in cols:
        if not c.startswith(pref):
            continue
        rest = c[len(pref):]
        if per_head:
            hm = head_re.match(rest)
            if hm:
                labels.add(hm.group("branch"))
        else:
            if "/" not in rest:
                labels.add(rest)
    return labels


def section_sort_key(label):
    """Canonical order: encoder(d_layers) before bottleneck(c_layers),
    by block index, backward before forward (requested layout)."""
    parts = label.split(".")
    tag = parts[0]
    tag_rank = {"d_layers": 0, "c_layers": 1}.get(tag, 2)
    idx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    direction = parts[2] if len(parts) > 2 else ""
    dir_rank = {"backward": 0, "forward": 1, "": 2}.get(direction, 3)
    return (tag_rank, idx, dir_rank)


def discover_sections(loaded, metrics, hop_ms):
    """Union of section branches across all models AND all metrics, so every
    stacked band shares the same column template."""
    union = set()
    for metric in metrics:
        base, per_head, _ = metric_spec(metric, hop_ms)
        for d in loaded.values():
            for lab in labels_for_internal(d["cols"], base, per_head):
                if lab.count(".") == 1:
                    union.add(lab + ".forward")
                else:
                    union.add(lab)
    return sorted(union, key=section_sort_key)


def _cols_for(cols, base_metric, per_head, label):
    """The actual CSV column(s) for one (base_metric, branch label)."""
    pref = f"internal/{base_metric}/{label}"
    if per_head:
        pat = re.compile(rf"^{re.escape(pref)}/h\d+$")
        return sorted(c for c in cols if pat.match(c))
    return [pref] if pref in cols else []


def resolve_columns(model_name, model, base_metric, per_head, section):
    """Column(s) in this model that feed `section`, applying aliases and the
    unidirectional bare-label -> .forward mapping. [] if the model lacks it."""
    cols = model["cols"]
    aliases = LABEL_ALIASES.get(model_name, {})

    candidates = [section, aliases.get(section, section)]
    if section.endswith(".forward"):
        base = section[: -len(".forward")]
        candidates += [base, aliases.get(base, base)]
    for cand in candidates:
        found = _cols_for(cols, base_metric, per_head, cand)
        if found:
            return found
    return []


def pretty_section(label, stage_ordinal):
    """'d_layers.2.forward' -> ('enc{k}', 'fwd'); 'c_layers.0.forward' -> ('bott','fwd')."""
    parts = label.split(".")
    tag = parts[0]
    base = f"enc{stage_ordinal}" if tag == "d_layers" else (
        "bott" if tag == "c_layers" else tag)
    direction = parts[2] if len(parts) > 2 else ""
    arrow = {"forward": "fwd", "backward": "bwd"}.get(direction, "")
    return base, arrow


def pick_x_key(populated, x_kind):
    """Return (column, kind_used). Try the requested kind's keys first, then the
    other kind, considering only POPULATED columns so an all-empty `epoch` is
    skipped. (None, None) if no usable axis exists."""
    for kind in [x_kind] + [k for k in X_KEYS if k != x_kind]:
        for key in X_KEYS[kind]:
            if key in populated:
                return key, kind
    return None, None


def ema(ys, alpha):
    """Causal exponential moving average (lags; kept as an opt-in --smooth mode)."""
    if not ys or alpha <= 0:
        return ys
    out = [ys[0]]
    for y in ys[1:]:
        out.append(alpha * out[-1] + (1 - alpha) * y)
    return out


def rolling_mean(ys, window):
    """Centered moving average over `window` points (no phase lag, keeps every
    x-point). window<=1 is a no-op; the window shrinks at the series ends."""
    n = len(ys)
    if window <= 1 or n <= 2:
        return ys
    half = window // 2
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = ys[lo:hi]
        out.append(sum(seg) / len(seg))
    return out


def bin_series(xs, series, nbins):
    """Bin points into `nbins` equal-width x-bins; return (bin-center xs, [binned
    series...]). Each y-series is averaged WITHIN the bin AFTER it was derived
    per-step, so a binned std stays a head-spread (not a time-spread)."""
    if not xs or nbins <= 1:
        return xs, series
    lo, hi = min(xs), max(xs)
    if hi <= lo:
        return xs, series
    width = (hi - lo) / nbins
    buckets = [[] for _ in range(nbins)]
    for i, x in enumerate(xs):
        b = min(int((x - lo) / width), nbins - 1)
        buckets[b].append(i)
    new_x, new_series = [], [[] for _ in series]
    for idxs in buckets:
        if not idxs:
            continue
        new_x.append(sum(xs[i] for i in idxs) / len(idxs))
        for k, s in enumerate(series):
            new_series[k].append(sum(s[i] for i in idxs) / len(idxs))
    return new_x, new_series


def apply_smoothing(xs, series, mode, window, nbins, ema_alpha):
    """Smooth a set of aligned y-series. Returns (xs2, [series2...]). For 'bin'
    the x grid changes (bin centers); 'rolling'/'ema'/'none' keep xs as-is."""
    if not xs or mode == "none":
        return xs, series
    if mode == "bin":
        return bin_series(xs, series, nbins)
    if mode == "ema":
        return xs, [ema(s, ema_alpha) for s in series]
    return xs, [rolling_mean(s, window) for s in series]


def section_trajectory(rows, x_key, columns, transform):
    """One trajectory for a section. Per row, reduce the resolved column(s) to a
    HEAD-MEAN and a HEAD-STD (population, ddof=0), applying `transform` to each
    head value first. Branch-level metrics resolve to a single column, so the
    mean is that value and the std is 0. Returns (xs, mean, std) sorted by x."""
    pts = []
    for r in rows:
        xv = _num(r.get(x_key))
        if xv is None:
            continue
        vals = []
        for c in columns:
            v = _num(r.get(c))
            if v is None:
                continue
            vals.append(transform(v) if transform is not None else v)
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        if len(vals) > 1:
            std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        else:
            std = 0.0
        pts.append((xv, mean, std))
    pts.sort(key=lambda p: p[0])
    return ([p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts])


_HEAD_IDX_RE = re.compile(r"/h(\d+)$")


def section_head_trajectories(rows, x_key, columns, transform):
    """Per-head (un-averaged) trajectories for a section. Returns a list of
    (head_index|None, xs, ys), one per resolved column, sorted by head index.
    A branch-level metric resolves to a single column -> head_index None."""
    out = []
    for c in sorted(columns,
                    key=lambda c: (int(_HEAD_IDX_RE.search(c).group(1))
                                   if _HEAD_IDX_RE.search(c) else -1)):
        hm = _HEAD_IDX_RE.search(c)
        head = int(hm.group(1)) if hm else None
        pts = []
        for r in rows:
            xv, yv = _num(r.get(x_key)), _num(r.get(c))
            if xv is None or yv is None:
                continue
            pts.append((xv, transform(yv) if transform is not None else yv))
        pts.sort(key=lambda p: p[0])
        out.append((head, [p[0] for p in pts], [p[1] for p in pts]))
    return out


def colour_map(names):
    """{model: colour}. Honours MODEL_COLORS overrides; the rest get tab10."""
    cmap = plt.get_cmap("tab10" if len(names) <= 10 else "tab20")
    return {name: MODEL_COLORS.get(name, cmap(i % cmap.N))
            for i, name in enumerate(names)}


FWD_BG = "#f6fafe"
TAG_LABEL = {"d_layers": "Encoder", "c_layers": "Bottleneck"}

ROW_H = 1.55
TOP_MARGIN = 1.50
BOT_MARGIN = 0.45


def head_colour(head):
    """Stable colour per head index, shared across all sections/bands."""
    return plt.get_cmap("tab10")(head % 10)


def _resolve_x(populated, x_kind):
    """(x_key, eff_kind) for one model, with epoch->step fallback + a warning."""
    key, kind = pick_x_key(populated, x_kind)
    eff = kind or x_kind
    if kind is not None and kind != x_kind:
        print(f"  [x-axis] '{x_kind}' unavailable (no populated column); "
              f"falling back to '{eff}'. Pass --steps-per-epoch for a true "
              f"epoch axis.")
    return key, eff


def render_band_figure(sections, metrics, eff_kind, cell_fn, legend_title,
                       out_stem, x_label=None, x_integer=None,
                       show_tag_brackets=False, bottleneck_h="combined"):
    """Build the fixed N-section band grid and let `cell_fn(ax, metric, sec)`
    draw the lines for one panel (returning True if it plotted anything). All
    layout — facecolors, f/b letters, ticks, aligned y-labels, the
    h(k)/h(bn) brackets, the shared legend — lives here, so the averaged and
    per-head figures stay pixel-identical in style.

    x_label / x_integer override the bottom axis label and integer-tick choice
    (used when the x-axis has been min-max normalised to a [0, 1] fraction).

    show_tag_brackets draws the top "Encoder"/"Bottleneck" row (pool per-head
    figure). bottleneck_h controls the h-bracket over the bottleneck stage:
      "combined" -> "h^(k) / h^(bn)"  (overlaid figure)
      "plain"    -> "h^(k)"            (iso per-head figure)
      "none"     -> no bracket         (pool per-head: it has the top brackets)."""
    if x_label is None:
        x_label = X_LABEL[eff_kind]
    if x_integer is None:
        x_integer = (eff_kind == "epoch")

    n, m = len(sections), len(metrics)
    fig_w = max(1.5 * n + 1.5, 6)
    fig_h = TOP_MARGIN + m * ROW_H + BOT_MARGIN
    fig, axes = plt.subplots(
        m, n, figsize=(fig_w, fig_h), squeeze=False,
        sharex=True, sharey="row",
        gridspec_kw={"wspace": 0.0, "hspace": 0.18},
    )

    plotted_any = False
    for r, metric in enumerate(metrics):
        for c, sec in enumerate(sections):
            ax = axes[r][c]
            parts = sec.split(".")
            direction = parts[2] if len(parts) > 2 else ""
            ax.set_facecolor(FWD_BG if direction == "forward" else "white")

            if cell_fn(ax, metric, sec):
                plotted_any = True

            if r == 0:
                letter = {"forward": r"$f$", "backward": r"$b$"}.get(direction, "")
                if letter:
                    ax.text(0.93, 0.95, letter, transform=ax.transAxes,
                            ha="right", va="top", fontsize=12, color="0.2",
                            bbox=dict(boxstyle="round,pad=0.1", fc="white",
                                      ec="none", alpha=0.6))
            ax.margins(x=0.04)
            ax.xaxis.set_major_locator(
                MaxNLocator(nbins=3, integer=x_integer, prune="both"))
            ax.xaxis.grid(False)
            ax.tick_params(bottom=False, labelbottom=False)
            ax.tick_params(left=(c == 0), labelleft=(c == 0))
            if c != 0:
                ax.spines["left"].set_visible(False)
            if c != n - 1:
                ax.spines["right"].set_visible(False)

        axes[r][0].set_ylabel(METRIC_LABEL.get(metric, metric), fontsize=13)

    if not plotted_any:
        plt.close(fig)
        return None

    fig.align_ylabels([axes[r][0] for r in range(m)])

    top_frac = 1.0 - TOP_MARGIN / fig_h
    bottom_frac = BOT_MARGIN / fig_h
    fig.subplots_adjust(left=0.095, right=0.995, top=top_frac,
                        bottom=bottom_frac, wspace=0.0, hspace=0.18)
    fig.text(0.5, bottom_frac * 0.35, x_label, ha="center", fontsize=14)

    from matplotlib.lines import Line2D
    top_axes = axes[0]
    panel_top_in = fig_h - TOP_MARGIN

    def yfrac(inches_above_panels):
        return (panel_top_in + inches_above_panels) / fig_h

    def bracket(i0, i1, y, label, cap_in=0.10, label_in=0.10, fs=15, lw=1.1):
        x0 = top_axes[i0].get_position().x0
        x1 = top_axes[i1].get_position().x1
        cap = cap_in / fig_h
        segs = [([x0, x1], [y, y]),
                ([x0, x0], [y, y - cap]),
                ([x1, x1], [y, y - cap])]
        for xs, ys in segs:
            fig.add_artist(Line2D(xs, ys, transform=fig.transFigure,
                                  color="0.25", lw=lw))
        fig.text((x0 + x1) / 2, y + label_in / fig_h, label,
                 ha="center", va="bottom", fontsize=fs)

    stage_groups = []
    for c, sec in enumerate(sections):
        tag = sec.split(".")[0]
        idx = sec.split(".")[1] if "." in sec else ""
        key = (tag, idx)
        if stage_groups and stage_groups[-1][0] == key:
            stage_groups[-1][1].append(c)
        else:
            stage_groups.append((key, [c]))
    for ordinal, ((tag, _idx), idxs) in enumerate(stage_groups, start=1):
        if tag == "c_layers":
            if bottleneck_h == "none":
                continue
            elif bottleneck_h == "plain":
                label = rf"$h^{{({ordinal})}}$"
            else:
                label = rf"$h^{{({ordinal})}}\,/\,h^{{(\mathrm{{bn}})}}$"
        else:
            label = rf"$h^{{({ordinal})}}$"
        bracket(min(idxs), max(idxs), yfrac(0.28), label)

    if show_tag_brackets:
        runs = []
        for c, sec in enumerate(sections):
            tag = sec.split(".")[0]
            if runs and runs[-1][0] == tag:
                runs[-1][2] = c
            else:
                runs.append([tag, c, c])
        for tag, i0, i1 in runs:
            bracket(i0, i1, yfrac(0.80), TAG_LABEL.get(tag, tag), cap_in=0.13)

    handles, labels, seen = [], [], set()
    for row in axes:
        for ax in row:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in seen:
                    seen.add(l)
                    handles.append(h)
                    labels.append(l)
    legend_in = 1.15 if show_tag_brackets else 0.62
    leg = fig.legend(
        handles, labels, loc="lower center",
        bbox_to_anchor=(0.5, yfrac(legend_in)),
        ncol=min(8, len(labels)), title=legend_title,
        title_fontsize=12, framealpha=0.95, borderpad=0.6, columnspacing=1.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OUT_DIR / f"{out_stem}.pdf", OUT_DIR / f"{out_stem}.png"]
    for p in paths:
        fig.savefig(p, bbox_extra_artists=[leg], bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return paths[0]


def _metrics_stem(metrics):
    if len(metrics) == 1:
        return metrics[0].replace("/", "_")
    return "stacked_" + "_".join(mt.split("/")[-1] for mt in metrics)


def _slug(name):
    return re.sub(r"[^0-9A-Za-z]+", "-", name).strip("-").lower()


def make_figure(loaded, sections, metrics, x_kind, hop_ms,
                smooth, window, nbins, ema_alpha):
    """Averaged figure: one line per model = head-MEAN, with a ±head-std band."""
    colours = colour_map(list(loaded))
    xinfo = {name: pick_x_key(loaded[name]["populated"], x_kind)
             for name in loaded}
    xbounds = {}
    for name in loaded:
        xk = xinfo[name][0]
        if xk is None:
            continue
        vals = [v for v in (_num(r.get(xk)) for r in loaded[name]["rows"])
                if v is not None]
        if vals:
            xbounds[name] = (min(vals), max(vals))
    used_kinds = {kind for _, kind in xinfo.values() if kind}
    eff_kind = x_kind if x_kind in used_kinds or not used_kinds else \
        next(iter(used_kinds))
    if eff_kind != x_kind:
        print(f"  [x-axis] '{x_kind}' unavailable (no populated column); "
              f"falling back to '{eff_kind}'. Pass --steps-per-epoch for a "
              f"true epoch axis.")

    def cell(ax, metric, sec):
        base_metric, per_head, transform = metric_spec(metric, hop_ms)
        plotted = False
        for name in loaded:
            cols = resolve_columns(name, loaded[name], base_metric, per_head, sec)
            x_key = xinfo[name][0]
            if not cols or x_key is None:
                continue
            xs, mean, std = section_trajectory(loaded[name]["rows"], x_key,
                                               cols, transform)
            if not xs:
                continue
            if NORMALIZE_X and name in xbounds:
                lo, hi = xbounds[name]
                span = (hi - lo) or 1.0
                xs = [(x - lo) / span for x in xs]
            xs, (mean, std) = apply_smoothing(
                xs, [mean, std], smooth, window, nbins, ema_alpha)
            colour = colours[name]
            if any(s > 0 for s in std):
                lo = [mu - s for mu, s in zip(mean, std)]
                hi = [mu + s for mu, s in zip(mean, std)]
                ax.fill_between(xs, lo, hi, color=colour, alpha=0.16,
                                linewidth=0, zorder=1)
            ax.plot(xs, mean, color=colour, linewidth=1.4, alpha=0.95,
                    label=name, zorder=2)
            plotted = True
        return plotted

    return render_band_figure(
        sections, metrics, eff_kind, cell, None,
        "internal_" + _metrics_stem(metrics),
        x_label=("Training progress" if NORMALIZE_X else None),
        x_integer=(False if NORMALIZE_X else None))


def make_per_head_figures(loaded, sections, metrics, x_kind, hop_ms,
                          smooth, window, nbins, ema_alpha):
    """One figure PER MODEL: every SSM head drawn as its own trajectory (no
    averaging, no band). Branch-level metrics stay a single line ('branch')."""
    written = []
    for name in loaded:
        model = loaded[name]
        x_key, eff_kind = _resolve_x(model["populated"], x_kind)

        def cell(ax, metric, sec, _model=model, _xkey=x_key):
            base_metric, per_head, transform = metric_spec(metric, hop_ms)
            cols = resolve_columns(name, _model, base_metric, per_head, sec)
            if not cols or _xkey is None:
                return False
            plotted = False
            for head, xs, ys in section_head_trajectories(
                    _model["rows"], _xkey, cols, transform):
                if not xs:
                    continue
                xs, (ys,) = apply_smoothing(xs, [ys], smooth, window, nbins,
                                            ema_alpha)
                if head is None:
                    colour, label = "0.25", "branch"
                else:
                    colour, label = head_colour(head), f"head {head}"
                ax.plot(xs, ys, color=colour, linewidth=1.2, alpha=0.9,
                        label=label, zorder=2)
                plotted = True
            return plotted

        has_bottleneck = any("/c_layers." in c for c in model["cols"])
        out = render_band_figure(
            sections, metrics, eff_kind, cell, name,
            f"internal_perhead_{_slug(name)}_{_metrics_stem(metrics)}",
            show_tag_brackets=has_bottleneck,
            bottleneck_h=("none" if has_bottleneck else "plain"))
        if out is not None:
            written.append(out)
    return written


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", action="append", default=[], metavar="name=path",
                   help="model CSV as name=path (repeatable); overrides MODELS")
    p.add_argument("--metrics", nargs="+", default=METRICS,
                   help="internal/* metric names (or retention_tau_tokens / "
                        "retention_tau_ms); one stacked band each")
    p.add_argument("--hop-ms", type=float, default=None,
                   help="ms per bottleneck token; needed for retention_tau_ms. "
                        "iso/16kHz=0.0625, pool[4,4,4]/16kHz=4.0")
    p.add_argument("--x", dest="x_kind", choices=["epoch", "step"], default=X_KIND)
    p.add_argument("--steps-per-epoch", type=float, default=None,
                   help="batches per training epoch; builds an _epoch_frac axis "
                        "from _step when the CSV's `epoch` column is empty")
    p.add_argument("--smooth", choices=["rolling", "bin", "ema", "none"],
                   default="rolling",
                   help="mean/std-band smoothing over time (default rolling). "
                        "rolling=centered moving avg (--window); bin=equal-width "
                        "x-bins (--bins); ema=causal EMA (--ema)")
    p.add_argument("--window", type=int, default=7,
                   help="centered window in points for --smooth rolling")
    p.add_argument("--bins", type=int, default=20,
                   help="number of x-bins for --smooth bin")
    p.add_argument("--ema", type=float, default=EMA,
                   help="EMA alpha in [0,1) for --smooth ema")
    p.add_argument("--dataset", default=DATASET, help="legend-title dataset label")
    p.add_argument("--per-head", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="also write a per-model figure with one line per SSM "
                        "head (no averaging). --no-per-head to skip")
    p.add_argument("--averaged", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="write the head-averaged figure. --no-averaged to skip")
    p.add_argument("--out-dir", default=None)
    return p.parse_args()


def main():
    global DATASET, OUT_DIR
    args = parse_args()
    DATASET = args.dataset
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)

    models = dict(MODELS)
    for spec in args.csv:
        if "=" not in spec:
            raise SystemExit(f"--csv expects name=path, got: {spec}")
        name, path = spec.split("=", 1)
        models[clean_name(name)] = path
    if not models:
        raise SystemExit("No models. Fill MODELS at the top or pass --csv name=path.")

    configure_style()
    loaded = load_models(models, args.steps_per_epoch)
    if not loaded:
        raise SystemExit("No CSVs loaded.")

    sections = (SECTION_ORDER if SECTION_ORDER is not None
                else discover_sections(loaded, args.metrics, args.hop_ms))
    if not sections:
        raise SystemExit(
            f"No internal/<metric>/<branch> columns found for {args.metrics} in "
            f"any CSV. Check --metrics and that the CSVs carry the internal/ keys.")

    print(f"\nMetrics ({len(args.metrics)}): {', '.join(args.metrics)}")
    print(f"Models : {', '.join(loaded)}")
    print(f"Sections ({len(sections)}): {', '.join(sections)}")

    wrote = []
    if args.averaged:
        out = make_figure(loaded, sections, args.metrics, args.x_kind,
                          args.hop_ms, args.smooth, args.window, args.bins,
                          args.ema)
        if out is not None:
            wrote.append(out)
    if args.per_head:
        wrote += make_per_head_figures(loaded, sections, args.metrics,
                                       args.x_kind, args.hop_ms, args.smooth,
                                       args.window, args.bins, args.ema)
    if not wrote:
        raise SystemExit("Nothing plotted — no model had data for these sections.")
    print("\nWrote:")
    for p in wrote:
        print(f"  {p.with_suffix('')}.{{pdf,png}}")


if __name__ == "__main__":
    main()
