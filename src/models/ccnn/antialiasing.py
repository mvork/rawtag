# Source: adapted from the flexconv-master repository (Romero et al., 2022); modified for this thesis.
"""Anti-aliasing regularizer for FlexConv blocks.

Ported from `flexconv-master/antialiasing.py` (Romero et al., 2022) with three
adaptations for rawtag:

1. Walks `FlexConvBase` so both `FlexConv` and `SeparableFlexConv` match.
2. Reads kernel grid size per-layer from `module.train_length[0]` (set lazily on
   first forward) instead of a single global horizon.
3. For `target='gabor+mask'`, reads `module.mask_width_param[d]` instead of the
   official `module.mask_params[d, 1]` (rawtag splits mean and sigma into two
   tensors).
"""
import math

import torch

from .flexconv import FlexConvBase

# One-shot guard so the debug prints below fire only on the first regularizer
# call that has live kernels (train_length set), not every training step.
_REG_DEBUG_PRINTED = False


def regularize_gabornet(
    model,
    factor: float,
    target: str = "gabor",
    fn: str = "l2_relu",
    method: str = "together",
    gauss_stddevs: float = 1.0,
):
    """Penalize FlexConv filter frequencies that exceed each layer's Nyquist.

    Returns a scalar tensor (the unscaled loss has been multiplied by `factor`).
    If no FlexConv modules have been forwarded yet (train_length still 0) this
    returns a zero tensor on the model's device.
    """
    modules = get_flexconv_modules(model)
    if len(modules) == 0:
        return torch.zeros((), device=_infer_device(model))

    per_layer_freqs = []   # list of (n_filters,) tensors, one per FlexConv layer
    per_layer_mask = []    # list of scalar mask freqs (if target needs it)
    per_layer_nyquist = [] # list of scalar Nyquist budgets per layer
    per_layer_ksize = []   # list of kernel sizes the Nyquist budget comes from

    has_masks = False
    for module in modules:
        kernel_size = int(module.train_length[0].item())
        if kernel_size == 0:
            # Forward hasn't run on this module yet — skip.
            continue
        magnet_freqs, mask_freq = gabor_layer_frequencies(
            module, target, method, gauss_stddevs=gauss_stddevs
        )
        per_layer_freqs.append(magnet_freqs)
        per_layer_nyquist.append(nyquist_frequency(kernel_size))
        per_layer_ksize.append(kernel_size)
        if mask_freq is not None:
            has_masks = True
            per_layer_mask.append(mask_freq)

    if len(per_layer_freqs) == 0:
        return torch.zeros((), device=_infer_device(model))

    # Compute the regularizer term per layer (layers may differ in n_filters),
    # then sum. This matches flexconv-master/antialiasing.py:32-65 but generalized
    # to per-layer kernel size, since rawtag layers can have different horizons.
    global _REG_DEBUG_PRINTED
    total = torch.zeros((), device=per_layer_freqs[0].device)
    for i, magnet_freqs in enumerate(per_layer_freqs):
        nyq_scalar = per_layer_nyquist[i]

        if method == "summed":
            layer_freqs = magnet_freqs.sum()
            if has_masks:
                layer_freqs = layer_freqs + per_layer_mask[i]
            nyq = torch.tensor(nyq_scalar, device=magnet_freqs.device)
        elif method == "together" and target == "gabor":
            layer_freqs = magnet_freqs
            # Official divides Nyquist budget evenly across filters in the layer.
            nyq = torch.full_like(
                layer_freqs, nyq_scalar / float(layer_freqs.shape[0])
            )
        elif method in ("together", "together+mask") and target == "gabor+mask":
            if not has_masks:
                raise NotImplementedError(
                    "target='gabor+mask' requires per-module mask frequencies."
                )
            n_filters = magnet_freqs.shape[0]
            distributed_mask = per_layer_mask[i] / float(n_filters)
            layer_freqs = magnet_freqs + distributed_mask
            nyq = torch.full_like(
                layer_freqs, nyq_scalar / float(layer_freqs.shape[0])
            )
        else:
            raise NotImplementedError(
                f"Unsupported (method={method}, target={target}) combination."
            )

        if not _REG_DEBUG_PRINTED:
            # 1) The Nyquist budget actually used in the comparison, and where it
            #    comes from: kernel_size -> nyquist_frequency() -> per-filter split.
            print(
                f"[reg-init] layer {i}: Nyquist used = {float(nyq.flatten()[0]):.6f} "
                f"(per-filter) | full-layer Nyquist = {nyq_scalar:.6f} "
                f"from kernel_size={per_layer_ksize[i]} "
                f"(method={method}, n_filters={layer_freqs.shape[0]})"
            )
            # 2) The max center frequency actually compared against that budget.
            print(
                f"[reg-init] layer {i}: max center freq compared = "
                f"{float(layer_freqs.max()):.6f} (target={target})"
            )

        if fn == "l2_relu":
            total = total + l2_relu(layer_freqs, nyq)
        elif fn == "offset_elu":
            total = total + offset_elu(layer_freqs, nyq, 4.0, 5.0)
        else:
            raise NotImplementedError(f"regularization function {fn}")

    _REG_DEBUG_PRINTED = True
    return factor * total


def nyquist_frequency(kernel_size: int) -> float:
    """Nyquist budget for a discrete kernel of length `kernel_size` (samples)."""
    return float((kernel_size - 1.0) / 2.0) * 0.5


def freq_effect(gamma: torch.Tensor, stddevs: float = 1.0) -> torch.Tensor:
    """Effective frequency contribution from a Gaussian-envelope gamma."""
    return gamma * stddevs / (2.0 * math.pi)


def gabor_layer_frequencies(module, target: str, method: str, gauss_stddevs: float = 1.0):
    """Return (per-filter freq tensor, optional outer-mask freq scalar) for a FlexConv."""
    n_filters = len(module.Kernel.filters)
    device = next(module.parameters()).device
    freqs = torch.zeros((n_filters,), dtype=torch.float32, device=device)

    for i, f in enumerate(module.Kernel.filters):
        if target == "sines":
            freqs[i] = torch.max(torch.absolute(f.linear.weight)) / (2.0 * math.pi)
        elif target == "gausses":
            gausses = freq_effect(f.gamma, stddevs=gauss_stddevs)
            freqs[i] = torch.max(torch.absolute(gausses))
        elif target in ("gabor", "gabor+mask"):
            sines = torch.absolute(f.linear.weight / (2.0 * math.pi))
            gausses = torch.absolute(freq_effect(f.gamma, stddevs=gauss_stddevs))
            if method in ("together", "summed", "together+mask"):
                combined = sines + gausses
                freqs[i] = torch.max(combined)
            else:
                raise NotImplementedError(f"method {method}")
        else:
            raise NotImplementedError(f"target {target}")

    mask_freq = None
    if target == "gabor+mask":
        # mask_width_param is shape (D,) in rawtag — sigma per spatial dim.
        # mask bandwidth ~ 1/sigma; take the worst (smallest) sigma across dims.
        widths = torch.absolute(module.mask_width_param).to(device)
        mask_gamma = 1.0 / widths
        mask_gamma = torch.max(mask_gamma)
        mask_freq = freq_effect(mask_gamma, stddevs=gauss_stddevs)

    return freqs, mask_freq


def l2_relu(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    over = torch.maximum(torch.tensor(0.0, device=x.device), x - target)
    return torch.sum(torch.square(over))


def offset_elu(x: torch.Tensor, target: torch.Tensor, offset: float, scale: float) -> torch.Tensor:
    over = x - target
    condition = over > offset
    elu = torch.where(condition, over - offset + 1.0, torch.exp(over - offset))
    return scale * torch.sum(elu)


def get_flexconv_modules(model):
    return [m for m in model.modules() if isinstance(m, FlexConvBase)]


def get_gabornet_summaries(model, target: str, method: str, gauss_stddevs: float = 1.0):
    """Per-layer / aggregate frequency summaries for logging.

    Returns a flat dict suitable for `self.log_dict(...)`. For target='gabor'
    summarises ['sines','gausses','gabor']; for 'gabor+mask' adds the mask term.
    """
    if target == "gabor":
        targets = ["sines", "gausses", "gabor"]
    elif target == "gabor+mask":
        targets = ["sines", "gausses", "gabor+mask"]
    else:
        targets = [target]

    stats = {}
    modules = get_flexconv_modules(model)
    if len(modules) == 0:
        return stats

    module_mask_freqs = torch.zeros((len(modules),), dtype=torch.float32)
    saw_mask = False

    for t in targets:
        per_layer_sums = torch.zeros((len(modules),), dtype=torch.float32)
        for i, module in enumerate(modules):
            if int(module.train_length[0].item()) == 0:
                continue
            magnet_freqs, mask_freq = gabor_layer_frequencies(
                module, t, method, gauss_stddevs=gauss_stddevs
            )
            per_layer_sums[i] = torch.sum(magnet_freqs).detach().cpu()
            stats[f"{t}_freq_{i}"] = per_layer_sums[i]
            if t == "gabor+mask" and mask_freq is not None:
                module_mask_freqs[i] = mask_freq.detach().cpu()
                stats[f"mask_freq_{i}"] = module_mask_freqs[i]
                saw_mask = True
        stats[f"{t}_freq_mean"] = torch.mean(per_layer_sums)
        stats[f"{t}_freq_std"] = torch.std(per_layer_sums)

    if saw_mask:
        stats["mask_freq_mean"] = torch.mean(module_mask_freqs)
        stats["mask_freq_std"] = torch.std(module_mask_freqs)

    return stats


def dump_flexconv_frequency_margins(
    model, target="gabor+mask", method="together", gauss_stddevs=1.0
):
    """One-shot init diagnostic: per-FlexConv-stage frequency margins.

    Prints, in stage order (model.modules() registration order == sashimi
    encoder stage order), each FlexConv's:
      - train_length : kernel grid size, set lazily on first forward. Shrinks by
                       the cumulative pool factor at deeper stages.
      - Nyquist      : (train_length-1)/2 * 0.5, the full-layer budget.
      - Nyq/n_filt   : the per-filter budget the regularizer actually compares
                       against (Nyquist/4 by default, since n_filters=no_layers+1).
      - max_center   : max center freq the regularizer compares (sines+gausses,
                       plus the distributed mask term for target='gabor+mask').
      - margin       : Nyq/n_filt - max_center. Negative => centers above budget
                       at init => the regularizer fights the kernel from step 0.

    Requires at least one forward pass to have populated train_length; modules
    not yet forwarded are reported as 'pending'.
    """
    modules = get_flexconv_modules(model)
    if len(modules) == 0:
        print("[reg-margins] no FlexConv modules found.")
        return

    print(
        f"[reg-margins] target={target} method={method} "
        f"gauss_stddevs={gauss_stddevs}"
    )
    print(
        f"[reg-margins] {'stage':>5} {'train_len':>10} {'n_filt':>6} "
        f"{'Nyquist':>10} {'Nyq/n_filt':>11} {'max_center':>11} {'margin':>9}"
    )
    for i, module in enumerate(modules):
        ks = int(module.train_length[0].item())
        if ks == 0:
            print(f"[reg-margins] {i:>5} {'pending':>10}  (not forwarded yet)")
            continue
        n_filters = len(module.Kernel.filters)
        magnet_freqs, mask_freq = gabor_layer_frequencies(
            module, target, method, gauss_stddevs=gauss_stddevs
        )
        # Mirror regularize_gabornet: distribute mask freq across filters, then max.
        if target == "gabor+mask" and mask_freq is not None:
            max_center = float((magnet_freqs + mask_freq / n_filters).max())
        else:
            max_center = float(magnet_freqs.max())
        nyq = nyquist_frequency(ks)
        budget = nyq / float(n_filters)
        margin = budget - max_center
        flag = "  <-- OVER BUDGET" if margin < 0 else ""
        print(
            f"[reg-margins] {i:>5} {ks:>10} {n_filters:>6} "
            f"{nyq:>10.3f} {budget:>11.3f} {max_center:>11.3f} {margin:>9.3f}{flag}"
        )


def _infer_device(model):
    for p in model.parameters():
        return p.device
    return torch.device("cpu")
