"""Cross-resolution inference/fine-tuning utilities.

Configures an *already-trained* model so its continuous-time / continuous-kernel
layers behave correctly when evaluated (or fine-tuned) at a sampling rate that
differs from the one used during training. This implements the FlexConv §3.3
(Eq. 9) protocol for kernel-based layers and the S4 ``rate`` discretization
rescaling for state-space / Mamba layers.

Convention
----------
``rate = source_sr / target_sr``  (the relative sampling rate of the *training*
grid w.r.t. the *evaluation* grid).

  * Downsampling  16 kHz -> 8 kHz : rate = 2.0  (dt doubles, kernel grid halves)
  * Upsampling    16 kHz -> 32 kHz: rate = 0.5  (dt halves, kernel grid doubles)

Reproducibility contract
-------------------------
Every per-layer effect below is an *exact no-op* when ``rate == 1.0``:

  * S4D / S4ND : ``dt *= rate`` and ``l_kernel = round(L / rate)`` — rate=1 -> unchanged.
  * Mamba      : post-softplus ``dt *= rate`` — rate=1 -> unchanged.
  * FlexConv   : kernel grid is re-sampled at the new input length and the
                 sampled kernel is scaled by ``(source/target)^D = rate^D``
                 (Eq. 9). rate=1 -> grid identical, scale = 1.

The attributes read by the layer ``forward``s (``_resolution_rate``,
``_resolution_norm``) default to ``1.0`` via ``getattr`` fallbacks, so a model
that has never been touched by :func:`apply_resolution` trains and evaluates
byte-identically to before this module existed. No parameters are added and no
RNG is consumed.
"""

import logging

import torch

log = logging.getLogger(__name__)


def apply_resolution(model: torch.nn.Module, rate: float) -> dict:
    """Configure ``model`` (in place) for inference/fine-tuning at a new resolution.

    Args:
        model: the backbone (``SequenceLightningModule.model``) or any module
            tree containing the resolution-sensitive layers.
        rate: ``source_sr / target_sr``. ``1.0`` restores the training-time
            behavior exactly (use :func:`reset_resolution`).

    Returns:
        dict counting how many layers of each family were configured. Useful for
        a sanity assertion in the runner (e.g. an S4ND model should report
        ``s4 > 0`` and ``flexconv == mamba == 0``).
    """
    # Imported lazily to avoid any import-order coupling with the model package.
    from src.models.ccnn.ckconv import CKConvBase
    from src.models.sequence.kernels.fftconv import FFTConv
    from src.models.sequence.modules.s4nd import S4ND
    from src.models.sequence.modules.mamba_layer import MambaLayer

    counts = {"flexconv": 0, "s4": 0, "mamba": 0}

    for m in model.modules():
        if isinstance(m, CKConvBase):
            # FlexConv / CKConv: Eq. 9 magnitude renormalization (D = data_dim)
            # plus a reset of the cached kernel grid so the next forward
            # re-samples the MAGNet at the new input length. With kernel_size
            # "same"/"full" this makes the kernel size k track the new sequence
            # length automatically; the Chang-initialization flag is left set so
            # the trained generator is NOT re-initialized.
            m._resolution_norm = float(rate) ** m.data_dim
            _reset_ckconv_grid(m)
            counts["flexconv"] += 1
        elif isinstance(m, (FFTConv, S4ND)):
            # S4D / S4ND: the SSM kernel already rescales dt and the kernel
            # length by `rate`; we just make the layer pick it up at inference.
            m._resolution_rate = float(rate)
            counts["s4"] += 1
        elif isinstance(m, MambaLayer):
            # Mamba (and each direction of BiMamba, which is two MambaLayers):
            # post-softplus dt is scaled by `rate` inside Mamba2Simple.forward.
            m._resolution_rate = float(rate)
            counts["mamba"] += 1

    log.info(
        "apply_resolution(rate=%.4f): flexconv=%d s4=%d mamba=%d",
        rate, counts["flexconv"], counts["s4"], counts["mamba"],
    )
    return counts


def reset_resolution(model: torch.nn.Module) -> dict:
    """Restore training-time (rate = 1.0) behavior. Equivalent to apply_resolution(model, 1.0)."""
    return apply_resolution(model, 1.0)


def _reset_ckconv_grid(m) -> None:
    """Force a CKConv/FlexConv layer to recompute its kernel grid on next forward.

    ``handle_kernel_positions`` recomputes the grid only while
    ``kernel_positions.shape[-1] == 1`` and re-derives ``train_length`` from the
    input only while ``train_length[0] == 0``. Resetting both (and the derived
    step size) makes the next forward re-sample the kernel at the new input
    length. ``initialized`` is intentionally left untouched.
    """
    m.train_length.zero_()
    m.kernel_positions = torch.zeros(1, dtype=torch.float32, device=m.kernel_positions.device)
    m.linspace_stepsize = torch.zeros(1, dtype=torch.float32, device=m.linspace_stepsize.device)
