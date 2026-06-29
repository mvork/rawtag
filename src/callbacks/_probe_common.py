"""Shared helpers for the per-Mamba-block diagnostic probes.

Both GradNormProbeCallback and ActivationRoutingCallback now:
  1. enumerate *every* Mamba block in the model (outer pool stages + center),
    not just the first one, and
  2. fire at five points within each training epoch — 0 %, 25 %, 50 %, 75 %
    and 100 % of the epoch's steps ("once per 1/4th within an epoch").
"""

# Fraction-of-epoch marks at which the probes fire.
EPOCH_FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.0)


def quarter_marks(n_batches):
    """Map {batch_idx: fraction_label} for the 0/25/50/75/100 % points."""
    try:
        n = int(n_batches)
    except (TypeError, ValueError, OverflowError):
        return {0: 0.0}
    if n <= 0:
        return {0: 0.0}

    marks = {}
    for f in EPOCH_FRACTIONS:
        idx = int(round(f * (n - 1)))
        idx = max(0, min(idx, n - 1))
        marks.setdefault(idx, f)   # keep the lowest fraction on collision
    return marks


def block_label(module_name: str) -> str:
    """Turn a Mamba2Simple module path into a compact block label.
    """
    parts = module_name.split(".")
    label_parts = []
    for tag in ("c_layers", "d_layers", "layers"):
        if tag in parts:
            i = parts.index(tag)
            label_parts.append(tag)
            if i + 1 < len(parts):
                label_parts.append(parts[i + 1])     # block index
            break
    if "forward_mamba" in parts:
        label_parts.append("forward")
    elif "backward_mamba" in parts:
        label_parts.append("backward")
    return ".".join(label_parts) if label_parts else module_name


def find_all_mamba2simple(pl_module):
    """Return [(block_label, module_name, Mamba2Simple), …] for every Mamba SSM."""
    out = []
    for name, mod in pl_module.named_modules():
        if type(mod).__name__ == "Mamba2Simple":
            out.append((block_label(name), name, mod))
    return out


def _first_mamba2simple(module):
    """First Mamba2Simple inside `module`, or None."""
    for _, child in module.named_modules():
        if type(child).__name__ == "Mamba2Simple":
            return child
    return None


def find_all_mamba_scans(unet):
    """Return [(label, res_block, scan_module, mamba2simple), …] per SSM *scan*."""
    scans = []
    for tag, layers in (("d_layers", getattr(unet, "d_layers", [])),
                        ("c_layers", getattr(unet, "c_layers", []))):
        for i, block in enumerate(layers):
            inner = getattr(block, "layer", None)
            tname = type(inner).__name__ if inner is not None else None
            if tname == "BiMambaLayer":
                for attr, suffix in (("forward_mamba", "forward"),
                                     ("backward_mamba", "backward")):
                    scan = getattr(inner, attr, None)
                    if scan is None:
                        continue
                    m2s = _first_mamba2simple(scan)
                    if m2s is not None:
                        scans.append((f"{tag}.{i}.{suffix}", block, scan, m2s))
            elif tname == "MambaLayer":
                m2s = _first_mamba2simple(inner)
                if m2s is not None:
                    scans.append((f"{tag}.{i}", block, inner, m2s))
    return scans
