"""Training-time logging of the five Mamba-2 internal diagnostics.
The fused kernel consumes z and D internally, so the metrics cannot be hooked 
out of the training forward. So on logging steps only, a forward pre-hook 
captures each branch's input, and after the training step the input is 
replayed through a non-fused re-implementation under no_grad.
Training itself is untouched

Logged namespaces:

  internal/gate_open/{branch}              E[sigmoid(z)]        (summary stat, NOT the literal SiLU gate value)
  internal/gate_passthrough/{branch}       ||y*silu(z)|| / ||y||
  internal/d_share/{branch}/h{i}           per-head feedthrough energy share
  internal/d_share/{branch}/mean
  internal/path_cosine/{branch}            cross-term check for d_share
  internal/retention_{q25,med,q75}/{branch}/h{i}   quantiles of exp(dt*A)
  internal/selectivity/{branch}/h{i}       std_L(dt)/mean_L(dt)  (Delta channel
  internal/selectivity/{branch}/mean        of selectivity only)
  internal/dt_mean/{branch}, internal/A_mean/{branch}   attribution scalars
"""

from collections import OrderedDict

import torch
import torch.nn.functional as F
from einops import rearrange

# --- adapt to repo layout ---------------------------------------------------
from src.models.sequence.modules.mamba2_simple import (
    Mamba2Simple,
    causal_conv1d_fn,
)
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from src.callbacks._probe_common import block_label
# -----------------------------------------------------------------------------


# ===========================================================================
# Core: replay + reduction (identical math to the offline analysis script)
# ===========================================================================

@torch.no_grad()
def _capture_forward(m: Mamba2Simple, u: torch.Tensor, rate: float = 1.0):
    """Non-fused replay of Mamba2Simple.forward exposing internals.
    Scan is called with D=None/z=None so state and D paths are separable;
    D and gate are applied manually, matching the module's non-fused branch."""
    batch, seqlen, _ = u.shape

    zxbcdt = m.in_proj(u)
    A = -torch.exp(m.A_log.float())

    z, xBC, dt = torch.split(
        zxbcdt,
        [m.d_inner, m.d_inner + 2 * m.ngroups * m.d_state, m.nheads],
        dim=-1,
    )
    dt = F.softplus(dt + m.dt_bias)
    if rate != 1.0:
        dt = dt * rate

    if causal_conv1d_fn is None:
        xBC = m.act(m.conv1d(xBC.transpose(1, 2)).transpose(1, 2))[:, :seqlen, :]
    else:
        xBC = causal_conv1d_fn(
            x=xBC.transpose(1, 2),
            weight=rearrange(m.conv1d.weight, "d 1 w -> d w"),
            bias=m.conv1d.bias,
            activation=m.activation,
        ).transpose(1, 2)

    x, B, C = torch.split(
        xBC, [m.d_inner, m.ngroups * m.d_state, m.ngroups * m.d_state], dim=-1
    )
    x_h = rearrange(x, "b l (h p) -> b l h p", p=m.headdim)

    y_state = mamba_chunk_scan_combined(
        x_h, dt, A,
        rearrange(B, "b l (g n) -> b l g n", g=m.ngroups),
        rearrange(C, "b l (g n) -> b l g n", g=m.ngroups),
        chunk_size=m.chunk_size,
        D=None, z=None,
        **({} if m.dt_limit == (0.0, float("inf")) else dict(dt_limit=m.dt_limit)),
    )
    y_D = x_h * m.D.view(1, 1, -1, 1)
    y_flat = rearrange(y_state + y_D, "b l h p -> b l (h p)")

    return dict(z=z, dt=dt, A=A, y_state=y_state, y_D=y_D,
                y_flat=y_flat, y_gated=y_flat * F.silu(z))


@torch.no_grad()
def _reduce(t: dict, branch: str) -> "OrderedDict[str, float]":
    """Internals of one branch -> flat {metric_name: scalar} dict for W&B.
    Batch dim is averaged here (training-time logging wants scalars);
    per-clip spread is the offline script's job."""
    eps = 1e-12
    out = OrderedDict()
    z, dt, A = t["z"], t["dt"], t["A"]
    H = dt.shape[-1]

    a = torch.exp(dt * A.view(1, 1, -1))                              # (B,L,H)

    out[f"internal/gate_open/{branch}"] = torch.sigmoid(z).mean().item()
    out[f"internal/gate_passthrough/{branch}"] = (
        t["y_gated"].flatten(1).norm(dim=1)
        / (t["y_flat"].flatten(1).norm(dim=1) + eps)
    ).mean().item()

    e_state = t["y_state"].pow(2).sum(dim=(1, 3))                     # (B,H)
    e_D = t["y_D"].pow(2).sum(dim=(1, 3))
    d_share = (e_D / (e_state + e_D + eps)).mean(dim=0)               # (H,)
    out[f"internal/d_share/{branch}/mean"] = d_share.mean().item()
    out[f"internal/path_cosine/{branch}"] = F.cosine_similarity(
        t["y_state"].flatten(1), t["y_D"].flatten(1), dim=1).mean().item()

    q = torch.quantile(
        a.float().permute(0, 2, 1).contiguous(),                      # (B,H,L)
        torch.tensor([0.25, 0.50, 0.75], device=a.device), dim=-1
    ).mean(dim=1)                                                     # (3,H)

    sel = (dt.std(dim=1) / (dt.mean(dim=1) + eps)).mean(dim=0)        # (H,)
    out[f"internal/selectivity/{branch}/mean"] = sel.mean().item()

    for h in range(H):
        out[f"internal/d_share/{branch}/h{h}"] = d_share[h].item()
        out[f"internal/retention_q25/{branch}/h{h}"] = q[0, h].item()
        out[f"internal/retention_med/{branch}/h{h}"] = q[1, h].item()
        out[f"internal/retention_q75/{branch}/h{h}"] = q[2, h].item()
        out[f"internal/selectivity/{branch}/h{h}"] = sel[h].item()

    out[f"internal/dt_mean/{branch}"] = dt.mean().item()
    out[f"internal/A_mean/{branch}"] = A.mean().item()
    return out


# ===========================================================================
# Framework-free tracker
# ===========================================================================

class MambaInternalsTracker:
    """Attach to a model; call .step(global_step, log_fn) after each training
    step. log_fn receives a flat dict, e.g. wandb.log or pl_module.log_dict.

    max_clips bounds the replay batch (the captured input is sliced) so the
    extra forward stays cheap regardless of training batch size.
    """

    def __init__(self, model, log_every: int = 200, max_clips: int = 8):
        self.log_every = log_every
        self.max_clips = max_clips
        self._armed = False
        self._captured = {}
        # Compact labels (c_layers.0.forward, d_layers.2.backward) matching the
        # routing/ probes, so internal/* lines up with routing/* in plots.
        self.branches = OrderedDict(
            (block_label(n), m) for n, m in model.named_modules()
            if isinstance(m, Mamba2Simple))
        # CPU runs use MambaCPUFallback (not Mamba2Simple) -> no branches; the
        # tracker then no-ops instead of crashing.
        if not self.branches:
            self._handles = []
            print("[MambaInternals] no Mamba2Simple modules found "
                  "(CPU fallback?) — tracker disabled")
            return
        self._handles = [
            m.register_forward_pre_hook(self._make_hook(n), with_kwargs=True)
            for n, m in self.branches.items()]
        print(f"[MambaInternals] hooked {len(self.branches)} scan(s) "
              f"(log_every={self.log_every}, max_clips={self.max_clips}): "
              f"{list(self.branches)}")

    def _make_hook(self, name):
        def hook(module, args, kwargs):
            if self._armed:
                self._captured[name] = (
                    args[0][: self.max_clips].detach(),
                    kwargs.get("rate",
                               getattr(module, "_resolution_rate", 1.0)))
        return hook

    def arm_if_due(self, global_step: int):
        """Call BEFORE the forward of a step you may want to log."""
        self._armed = (global_step % self.log_every == 0)
        if self._armed:
            self._captured.clear()

    @torch.no_grad()
    def step(self, global_step: int, log_fn):
        """Call AFTER the training step. Replays captured inputs and logs."""
        if not self._armed or not self._captured:
            return
        metrics = {}
        for name, (u, rate) in self._captured.items():
            # Replay under the same autocast as training: the captured input is
            # bf16/fp16 but the params are fp32, so a bare matmul would
            # dtype-mismatch. _reduce stays OUTSIDE the autocast block (quantile
            # needs fp32; `a` is already fp32 via A.float()).
            if u.dtype in (torch.float16, torch.bfloat16):
                with torch.autocast(device_type=u.device.type, dtype=u.dtype):
                    internals = _capture_forward(self.branches[name], u, rate=rate)
            else:
                internals = _capture_forward(self.branches[name], u, rate=rate)
            metrics.update(_reduce(internals, branch=name))
        metrics["trainer/global_step"] = global_step
        log_fn(metrics)
        print(f"[MambaInternals] step={global_step}: logged "
              f"{len(metrics) - 1} metrics over {len(self._captured)} scan(s)")
        self._captured.clear()
        self._armed = False

    def detach(self):
        for h in self._handles:
            h.remove()


# ===========================================================================
# PyTorch Lightning callback
# ===========================================================================

try:
    import pytorch_lightning as pl

    class MambaInternalsCallback(pl.Callback):
        """trainer = Trainer(callbacks=[..., MambaInternalsCallback(200)])"""

        def __init__(self, log_every: int = 200, max_clips: int = 8):
            self.log_every = log_every
            self.max_clips = max_clips
            self.tracker = None

        def on_train_start(self, trainer, pl_module):
            self.tracker = MambaInternalsTracker(
                pl_module, log_every=self.log_every, max_clips=self.max_clips)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            self.tracker.arm_if_due(trainer.global_step)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch,
                               batch_idx):
            if trainer.logger is None:
                return
            self.tracker.step(
                trainer.global_step,
                lambda m: trainer.logger.log_metrics(
                    m, step=trainer.global_step))

        def on_train_end(self, trainer, pl_module):
            if self.tracker is not None:
                self.tracker.detach()

except ImportError:
    pass