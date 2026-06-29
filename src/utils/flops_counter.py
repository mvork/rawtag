"""Theoretical FLOPs counter for the rawtag model family.

Why not `fvcore` / `ptflops`? Both hook standard PyTorch ops (Linear, Conv) and
silently skip custom CUDA kernels — exactly what Mamba2's `selective_scan_cuda`
and FlexConv/S4D's FFT path are. That undercounts the SSM stacks by orders of
magnitude and biases any efficiency comparison in their favour.

We use a hook-based walker with explicit formulas for the three custom block
types (Mamba2Simple, FlexConvBase/SeparableFlexConv, S4ND). When we hit one of
these, we count it as a single block and skip its descendants to avoid double-
counting. Everything else (Linear, Conv1d, LayerNorm, GroupNorm/RMSNormGated)
falls back to a standard formula.

Conventions
-----------
- All FLOPs are reported per sample (the harness divides by batch size).
- Forward FLOPs only. For training, multiply by ~3 (≈ 1× fwd + 2× bwd+opt).
- We count multiply-adds as 2 FLOPs (the GEMM convention).
- FFT cost: 5 N log2 N per complex FFT of size N; rfft is ~2.5 N log2 N. We
  use 5 N log2 N as a uniform proxy (within 2× — far less than the Mamba vs
  FFT-conv gap we're trying to measure).

Public API
----------
    compute_flops(pl_module, sample_batch) -> (per_sample_flops, breakdown)
        breakdown is {category: flops_per_sample} for ('mamba', 'flexconv',
        's4nd', 'linear', 'conv1d', 'norm', 'other').
"""

import math
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Per-module FLOPs formulas
# ---------------------------------------------------------------------------

def _flops_linear(mod: nn.Linear, in_shape, out_shape):
    """Per-sample: 2 · in · out · tokens, where tokens skips the batch dim."""
    tokens_per_sample = 1
    for s in out_shape[1:-1]:   # drop batch (first) and features (last)
        tokens_per_sample *= s
    return 2 * mod.in_features * mod.out_features * tokens_per_sample


def _flops_conv1d(mod: nn.Conv1d, in_shape, out_shape):
    """Per-sample: 2 · K · C_in/groups · C_out · L_out."""
    _, _, L_out = out_shape
    K = mod.kernel_size[0]
    cin_per_grp = mod.in_channels // mod.groups
    return 2 * K * cin_per_grp * mod.out_channels * L_out


def _flops_norm(mod, in_shape, out_shape):
    """Per-sample: ~4 ops per element (mean, var, scale, shift)."""
    n = 1
    for s in in_shape[1:]:      # skip batch
        n *= s
    return 4 * n


def _flops_mamba2simple(mod, in_shape, out_shape):
    """Mamba2Simple forward FLOPs per sample at sequence length L.

    Block layout (Dao & Gu 2024):
      in_proj   : Linear(d_model -> 2*d_inner + 2*ngroups*d_state + nheads)
      conv1d    : depthwise Conv1d over (d_inner + 2*ngroups*d_state), K=d_conv
      selective scan : ~9 · L · d_inner · d_state  (Mamba paper accounting)
      RMSNormGated : ~4 elementwise per token-channel + silu(z)*y gate
      out_proj  : Linear(d_inner -> d_model)
    """
    # in: (B, L, d_model)
    if len(in_shape) == 3:
        B, L, _ = in_shape
    else:
        # transposed = True (B, d_model, L)
        B, _, L = in_shape

    d_model  = mod.d_model
    d_inner  = mod.d_inner
    d_state  = mod.d_state
    d_conv   = mod.d_conv
    ngroups  = mod.ngroups
    d_in_proj = 2 * d_inner + 2 * ngroups * d_state + mod.nheads
    conv_dim  = d_inner + 2 * ngroups * d_state

    f  = 2 * d_model * d_in_proj * L                     # in_proj
    f += 2 * d_conv * conv_dim * L                        # depthwise conv1d
    f += 9 * L * d_inner * d_state                        # selective scan (per sample)
    f += 5 * d_inner * L                                  # gate (silu(z) * y) + RMSNorm scale
    f += 2 * d_inner * d_model * L                        # out_proj
    return f  # already per-sample


def _flops_flexconv(mod, in_shape, out_shape):
    """FlexConvBase / SeparableFlexConv per-sample forward FLOPs.

    Three components:
      1) MAGNet kernel generator runs each forward (~depth * 2 * H^2 * L_kernel).
      2) FFT depthwise conv over L (5 * N log2 N per channel for fwd FFT
         + complex multiply + inverse FFT; kernel FFT also each step since the
         kernel is regenerated).
      3) Channel mixer 1x1 conv (if SeparableFlexConv): 2 * C_in * C_out * L.

    Approximation: we use L itself as the kernel length and N = next_pow2(2L)
    as the FFT size, which matches the dynamic-cropping=off worst case.
    """
    # input shape: (B, C, L)
    B = in_shape[0]
    C_in = in_shape[1]
    L = in_shape[-1]
    C_out = out_shape[1]
    N = 1 << max(1, math.ceil(math.log2(max(2 * L, 2))))

    # --- 1) MAGNet kernel generator
    # The Kernel is a MAGNet with `no_layers` layers + final output_linear, all
    # operating on a coord grid of length L_kernel (≈ L). Each MAGNetLayer:
    # gaussian_window (~5 ops * H * L) + Linear1d(data_dim -> H) (2 * 1 * H * L)
    # + sin (~H * L). Combined with the inter-layer Linear1d(H -> H) and final
    # output_linear(H -> out_channels = C_in for depthwise).
    kernel_gen_flops = 0
    K_mod = getattr(mod, "Kernel", None)
    if K_mod is not None:
        H = getattr(K_mod, "hidden_channels", None) or 32
        no_layers = len(getattr(K_mod, "filters", [])) - 1 if hasattr(K_mod, "filters") else 3
        L_kernel = L
        # per MAGNet filter:  ~ 2*1*H*L (linear) + 6*H*L (gaussian+sin+mul)
        per_filter = (2 * H + 6 * H) * L_kernel
        # inter-layer linears (no_layers of them): 2 * H * H * L
        inter = no_layers * 2 * H * H * L_kernel
        # output linear: 2 * H * C_in * L
        out_lin = 2 * H * C_in * L_kernel
        kernel_gen_flops = (no_layers + 1) * per_filter + inter + out_lin

    # --- 2) FFT depthwise conv (per channel)
    # rfft input + rfft kernel + complex multiply + irfft output  ≈ 3 FFTs + mul
    # Use 5 N log2 N per FFT as a uniform proxy.
    n_groups = C_in  # depthwise
    fft_per_channel = 5 * N * max(1, math.log2(N))
    fft_flops = n_groups * (3 * fft_per_channel + 6 * N)

    # --- 3) Channel mixer (SeparableFlexConv only)
    mixer = getattr(mod, "channel_mixer", None)
    mixer_flops = 2 * C_in * C_out * L if mixer is not None else 0

    return int(kernel_gen_flops + fft_flops + mixer_flops)


def _flops_s4nd(mod, in_shape, out_shape):
    """S4ND per-sample forward FLOPs (1D audio: dim=1).

    Two components:
      1) SSKernel: produce kernel of length L. Per channel cost ~ 8 * d_state * L
         (matrix-vector products on a diagonal SSM, summed over n_ssm copies and
         bidirectional pairs).
      2) FFT conv (same accounting as FlexConv but kernel FFT is the conv kernel).

    Plus the post-conv Linear1x1 output mixer and final_act (glu doubles width).
    """
    B = in_shape[0]
    C = in_shape[1]
    L = in_shape[-1]
    N = 1 << max(1, math.ceil(math.log2(max(2 * L, 2))))

    d_state = getattr(mod, "d_state", 64) or 64
    n_ssm   = getattr(mod, "n_ssm", 1) or 1
    bidir   = bool(getattr(mod, "bidirectional", False))
    bidir_mul = 2 if bidir else 1

    # --- Kernel construction (diagonal SSM) ---
    # cumulative log-product over L steps for d_state * C / n_ssm × bidir_mul kernels
    # Loose estimate: 8 * d_state * L per output channel × bidir_mul
    kernel_flops = bidir_mul * 8 * d_state * C * L

    # --- FFT conv: depthwise on C channels ---
    fft_per_channel = 5 * N * max(1, math.log2(N))
    fft_flops = C * (3 * fft_per_channel + 6 * N)

    # --- Output linear (S4 always has one; final_act may add a glu = 2x width)
    # We assume a standard Linear(C->C) here; glu costs ~3*C*L extra.
    out_lin = 2 * C * C * L
    final_act = 3 * C * L

    return int(kernel_flops + fft_flops + out_lin + final_act)


# ---------------------------------------------------------------------------
# Module classification (string names so we don't have to import the symbols)
# ---------------------------------------------------------------------------

_BLOCK_HANDLERS = {
    "Mamba2Simple":     ("mamba",    _flops_mamba2simple),
    "FlexConv":         ("flexconv", _flops_flexconv),
    "SeparableFlexConv":("flexconv", _flops_flexconv),
    "S4ND":             ("s4nd",     _flops_s4nd),
}

_LEAF_HANDLERS = {
    "Linear":     ("linear", _flops_linear),
    "Conv1d":     ("conv1d", _flops_conv1d),
    "LayerNorm":  ("norm",   _flops_norm),
    "RMSNormGated":("norm",  _flops_norm),
    "GroupNorm":  ("norm",   _flops_norm),
    "BatchNorm1d":("norm",   _flops_norm),
}


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------

def compute_flops(pl_module, sample_batch):
    """Run one forward pass and return (per_sample_flops, breakdown_dict).

    Two-pass module walk to avoid double-counting:
      1. Identify every block module (Mamba2Simple, FlexConvBase, S4ND) and
         collect the ids of all *descendants* into `inside_block`.
      2. Register hooks on (a) block modules themselves, and (b) leaf modules
         NOT inside any block. Hooks inside a block never run, so their
         Linears/Conv1ds are not double-counted on top of the block formula.

    PyTorch fires forward hooks bottom-up (children before parents), so a
    skip-after-the-fact set wouldn't work — by the time the parent hook fires,
    the children have already been counted.
    """
    model = pl_module
    totals = {"mamba": 0, "flexconv": 0, "s4nd": 0,
              "linear": 0, "conv1d": 0, "norm": 0, "other": 0}

    # --- Pass 1: collect block roots + descendants
    inside_block = set()
    block_modules = []
    for _, mod in model.named_modules():
        if type(mod).__name__ in _BLOCK_HANDLERS:
            block_modules.append(mod)
            for child in mod.modules():
                if child is not mod:
                    inside_block.add(id(child))

    # --- Pass 2: register hooks selectively
    def _hook_for(mod, bucket, fn):
        def _h(_m, inputs, outputs):
            in0 = inputs[0] if inputs else None
            out0 = outputs[0] if isinstance(outputs, tuple) else outputs
            if in0 is None or not torch.is_tensor(in0):
                return
            in_shape = tuple(in0.shape)
            out_shape = tuple(out0.shape) if torch.is_tensor(out0) else in_shape
            try:
                totals[bucket] += int(fn(mod, in_shape, out_shape))
            except Exception:
                pass
        return _h

    handles = []
    for mod in block_modules:
        bucket, fn = _BLOCK_HANDLERS[type(mod).__name__]
        handles.append(mod.register_forward_hook(_hook_for(mod, bucket, fn)))
    for _, mod in model.named_modules():
        if id(mod) in inside_block or mod in block_modules:
            continue
        cls_name = type(mod).__name__
        if cls_name in _LEAF_HANDLERS:
            bucket, fn = _LEAF_HANDLERS[cls_name]
            handles.append(mod.register_forward_hook(_hook_for(mod, bucket, fn)))

    try:
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model(sample_batch)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    # All formulas above are per-sample, so no batch normalisation is needed.
    per_sample = dict(totals)
    total = sum(per_sample.values())
    return total, per_sample
