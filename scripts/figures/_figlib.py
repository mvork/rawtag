#!/usr/bin/env python
"""Shared helpers for the figure scripts: checkpoint loading, backbone
level-walking, audio loading and spectral utilities."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE_RATE = 16000        # MTAT raw audio
POOL_FACTORS = [4, 4, 4]   # UNet encoder pooling (per resolution level)
L_MAX = 32000              # 2 s @ 16 kHz (MTAT clip length / dataset l_max)


# Loading
def load_model(ckpt_path):
    """Load a trained SequenceLightningModule onto CPU. Returns (module, state_dict)."""
    from train import SequenceLightningModule

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hparams = ckpt["hyper_parameters"]
    hparams["train"]["disable_dataset"] = True

    module = SequenceLightningModule(hparams)

    # Drop keys whose shape disagrees with the instantiated model before loading.
    # The Mamba center layer's CPU fallback differs in shape (e.g. in_proj 1096 vs
    # 1024), which would make load_state_dict raise even with strict=False. We only
    # need the FlexConv / S4 weights, so skipping the mismatches is safe.
    sd = ckpt["state_dict"]
    own = module.state_dict()
    filtered = {k: v for k, v in sd.items()
                if k in own and own[k].shape == v.shape}
    dropped = [k for k in sd if k not in filtered]
    if dropped:
        print(f"  load_model: skipped {len(dropped)} shape-mismatched/unknown keys "
              f"(e.g. {dropped[0]})")
    module.load_state_dict(filtered, strict=False)
    module.eval()
    return module, ckpt["state_dict"]


# Layer identification
def _is_residual_block(layer):
    from src.models.sequence.backbones.block import SequenceResidualBlock
    return isinstance(layer, SequenceResidualBlock)


def _is_flexconv(layer):
    from src.models.sequence.modules.ckconv_layer import FlexConvLayer
    return _is_residual_block(layer) and isinstance(layer.layer, FlexConvLayer)


def _is_s4(layer):
    from src.models.sequence.modules.s4block import S4Block
    return _is_residual_block(layer) and isinstance(layer.layer, S4Block)


def iter_levels(module, kind):
    """Walk the backbone, yielding one record per FlexConv / S4 block.

    kind: "flexconv" | "s4".

    Handles both flat (backbone.layers) and UNet-encoder (backbone.d_layers)
    backbones, tracking the resolution level, effective sample rate, d_model and
    the per-level sequence length.

    Yields dicts with keys: level, sr, d_model, seq_len, inner (= block.layer).
    """
    backbone = module.model
    layers = getattr(backbone, "d_layers", None)
    if layers is None:
        layers = getattr(backbone, "layers", None)
    if layers is None:
        raise RuntimeError("Backbone exposes neither `d_layers` nor `layers`.")

    is_match = _is_flexconv if kind == "flexconv" else _is_s4

    d = backbone.d_model
    sr = SAMPLE_RATE
    level = 0
    pooled = 1
    for layer in layers:
        if not _is_residual_block(layer):  # a pooling / downsample layer
            p = POOL_FACTORS[min(level, len(POOL_FACTORS) - 1)]
            d *= 2                          # expand=2
            sr //= p
            pooled *= p
            level += 1
            continue
        if is_match(layer):
            yield dict(
                level=level,
                sr=sr,
                d_model=d,
                seq_len=max(1, L_MAX // pooled),
                inner=layer.layer,
            )


def select_level(module, kind, level=None, index=None):
    """Pick one block from iter_levels by resolution `level`, else by occurrence `index`."""
    recs = list(iter_levels(module, kind))
    if not recs:
        raise RuntimeError(f"No {kind} blocks found in the backbone.")
    if level is not None:
        matches = [r for r in recs if r["level"] == level]
        if not matches:
            present = sorted({r["level"] for r in recs})
            raise ValueError(f"No {kind} block at level {level}; levels present: {present}")
        return matches[0]
    return recs[index or 0]


# Audio
def load_audio(path, sample_len=L_MAX, offset=0):
    """Load any audio file as mono 16 kHz; return (waveform_np[L], x[1,L,1])."""
    import torchaudio

    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SAMPLE_RATE:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(wav)
    wav = wav.squeeze(0)
    if offset + sample_len > wav.shape[0]:
        wav = F.pad(wav, (0, offset + sample_len - wav.shape[0]))
    seg = wav[offset:offset + sample_len]
    return seg.numpy(), seg.view(1, -1, 1)


# Spectra
def mean_spectrum(arr, sr, n_fft=None, db=False):
    """One-sided magnitude spectrum of a (C, L) array, averaged over channels.

    Averaging is done in the magnitude domain (after |.|), so out-of-phase
    channels do not cancel. Returns (freqs_hz, mag[, dB]).
    """
    x = torch.as_tensor(arr).float()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    L = x.shape[-1]
    if n_fft is None:
        n_fft = max(4 * L, 2048)
    mag = torch.fft.rfft(x, n=n_fft, dim=-1).abs().mean(0)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / sr)
    if db:
        mag = 20 * torch.log10(mag + 1e-10)
    return freqs.numpy(), mag.numpy()
