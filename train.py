# Source: adapted from the s4-main repository (Gu, Goel, Ré, 2022); modified for this thesis.
import copy
import os
import random
import time
from functools import partial, wraps
from typing import Callable, List, Optional

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import functools as _functools

_orig_torch_load = torch.load
@_functools.wraps(_orig_torch_load)
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import torch.nn as nn
import torch.nn.functional as F
import wandb
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only, rank_zero_warn
from tqdm.auto import tqdm

import src.models.nn.utils as U
import src.utils as utils
import src.utils.train
from src.dataloaders import SequenceDataset  # TODO make registry
from src.tasks import decoders, encoders, tasks
from src.utils import registry
from src.utils.optim.ema import build_ema_optimizer
from src.utils.optim_groups import add_optimizer_hooks

log = src.utils.train.get_logger(__name__)

# Turn on TensorFloat32 (speeds up large model training substantially)
import torch.backends
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# Lots of annoying hacks to get WandbLogger to continuously retry on failure
class DummyExperiment:
    """Dummy experiment."""

    def nop(self, *args, **kw):
        pass

    def __getattr__(self, _):
        return self.nop

    def __getitem__(self, idx) -> "DummyExperiment":
        # enables self.logger.experiment[0].add_image(...)
        return self

    def __setitem__(self, *args, **kwargs) -> None:
        pass


def rank_zero_experiment(fn: Callable) -> Callable:
    """Returns the real experiment on rank 0 and otherwise the DummyExperiment."""

    @wraps(fn)
    def experiment(self):
        @rank_zero_only
        def get_experiment():
            return fn(self)

        return get_experiment() or DummyExperiment()

    return experiment


class CustomWandbLogger(WandbLogger):

    def __init__(self, *args, **kwargs):
        """Modified logger that insists on a wandb.init() call and catches wandb's error if thrown."""

        super().__init__(*args, **kwargs)

    @property
    @rank_zero_experiment
    def experiment(self):
        r"""
        Actual wandb object. To use wandb features in your
        :class:`~pytorch_lightning.core.lightning.LightningModule` do the following.
        Example::
        .. code-block:: python
            self.logger.experiment.some_wandb_function()
        """
        if self._experiment is None:
            if self._offline:
                os.environ["WANDB_MODE"] = "dryrun"

            attach_id = getattr(self, "_attach_id", None)
            if wandb.run is not None:
                # wandb process already created in this instance
                rank_zero_warn(
                    "There is a wandb run already in progress and newly created instances of `WandbLogger` will reuse"
                    " this run. If this is not desired, call `wandb.finish()` before instantiating `WandbLogger`."
                )
                self._experiment = wandb.run
            elif attach_id is not None and hasattr(wandb, "_attach"):
                # attach to wandb process referenced
                self._experiment = wandb._attach(attach_id)
            else:
                # create new wandb process
                print(f"[CustomWandbLogger] Calling wandb.init with: {self._wandb_init}")
                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        self._experiment = wandb.init(**self._wandb_init)
                        print(f"[CustomWandbLogger] wandb.init succeeded on attempt {attempt + 1}")
                        break
                    except Exception as e:
                        print(f"[CustomWandbLogger] wandb.init failed (attempt {attempt + 1}/{max_retries}): {e}")
                        if attempt == max_retries - 1:
                            raise RuntimeError(f"wandb.init failed after {max_retries} attempts: {e}") from e
                        t = random.randint(30, 60)
                        print(f"[CustomWandbLogger] Retrying in {t} seconds...")
                        time.sleep(t)

                # define default x-axis
                if getattr(self._experiment, "define_metric", None):
                    self._experiment.define_metric("trainer/global_step")
                    self._experiment.define_metric("*", step_metric="trainer/global_step", step_sync=True)

        return self._experiment


class SequenceLightningModule(pl.LightningModule):
    def __init__(self, config):
        # Disable profiling executor. This reduces memory and increases speed.
        try:
            torch._C._jit_set_profiling_executor(False)
            torch._C._jit_set_profiling_mode(False)
        except AttributeError:
            pass

        super().__init__()
        # Passing in config expands it one level, so can access by self.hparams.train instead of self.hparams.config.train
        self.save_hyperparameters(config, logger=False)

        # Dataset arguments
        self.dataset = SequenceDataset.registry[self.hparams.dataset._name_](
            **self.hparams.dataset
        )

        # Check hparams
        self._check_config()

        # PL has some bugs, so add hooks and make sure they're only called once
        self._has_setup = False

        self.setup()  ## Added by KS

    def setup(self, stage=None):
        if not self.hparams.train.disable_dataset:
            self.dataset.setup()

        # We need to set up the model in setup() because for some reason when training with DDP, one GPU uses much more memory than the others
        # In order to not overwrite the model multiple times during different stages, we need this hack
        # TODO PL 1.5 seems to have an option to skip hooks to avoid this
        # https://github.com/PyTorchLightning/pytorch-lightning/issues/5410#issuecomment-762257024
        if self._has_setup:
            return
        else:
            self._has_setup = True

        # Convenience feature: if model specifies encoder, combine it with main encoder
        encoder_cfg = utils.to_list(self.hparams.encoder) + utils.to_list(
            self.hparams.model.pop("encoder", None)
        )
        decoder_cfg = utils.to_list(
            self.hparams.model.pop("decoder", None)
        ) + utils.to_list(self.hparams.decoder)

        # FlexConv anti-aliasing regularizer config — pop before instantiation
        # since SequenceModel.__init__ doesn't accept this kwarg.
        self._regularize_cfg = self.hparams.model.pop("regularize", None)

        # Instantiate model
        self.model = utils.instantiate(registry.model, self.hparams.model)
        if (name := self.hparams.train.post_init_hook['_name_']) is not None:
            kwargs = self.hparams.train.post_init_hook.copy()
            del kwargs['_name_']
            for module in self.modules():
                if hasattr(module, name):
                    getattr(module, name)(**kwargs)

        # Instantiate the task
        self.task = utils.instantiate(
            tasks.registry, self.hparams.task, dataset=self.dataset, model=self.model
        )

        # Create encoders and decoders
        encoder = encoders.instantiate(
            encoder_cfg, dataset=self.dataset, model=self.model
        )
        decoder = decoders.instantiate(
            decoder_cfg, model=self.model, dataset=self.dataset
        )

        # Extract the modules so they show up in the top level parameter count
        self.encoder = U.PassthroughSequential(self.task.encoder, encoder)
        self.decoder = U.PassthroughSequential(decoder, self.task.decoder)
        self.loss = self.task.loss
        self.loss_val = self.task.loss
        if hasattr(self.task, 'loss_val'):
            self.loss_val = self.task.loss_val
        self.metrics = self.task.metrics

        print(
            "============================================================\n"
            "===================OBJECT-UNDERSTANDING=====================\n"
            "============================================================\n"
            f"ENCODER IS: {encoder}\n"
            f"DECODER IS: {decoder}\n"
            f"MODEL IS: {self.model}\n"
            f"TASK IS: {self.task}\n"
            f"DATASET IS: {self.dataset}\n"
        )

        # Handle state logic
        self._initialize_state()

        # Cache modules that expose a .metrics attribute (avoids iterating all modules every batch)
        self._metric_modules = [m for m in list(self.modules())[1:] if hasattr(m, "metrics")]

    def load_state_dict(self, state_dict, strict=True):
        if self.hparams.train.pretrained_model_state_hook['_name_'] is not None:
            model_state_hook = utils.instantiate(
                registry.model_state_hook,
                self.hparams.train.pretrained_model_state_hook.copy(),
                partial=True,
            )
            # Modify the checkpoint['state_dict'] inside model_state_hook e.g. to inflate 2D convs to 3D convs
            state_dict = model_state_hook(self.model, state_dict)

        print("Custom load_state_dict function is running.")

        # note, it needs to return something from the normal function we overrided
        return super().load_state_dict(state_dict, strict=strict)

    def _check_config(self):
        assert self.hparams.train.state.mode in [None, "none", "null", "reset", "bptt", "tbptt"]
        assert (
            (n := self.hparams.train.state.n_context) is None
            or isinstance(n, int)
            and n >= 0
        )
        assert (
            (n := self.hparams.train.state.n_context_eval) is None
            or isinstance(n, int)
            and n >= 0
        )

    def _initialize_state(self):
        # maybe add more?
        """Called at model setup and start of epoch to completely reset state"""
        self._state = None
        self._memory_chunks = []

    def _reset_state(self, batch, device=None):
        """Called to construct default_state when necessary, e.g. during BPTT"""
        device = device or batch[0].device
        self._state = self.model.default_state(*batch[0].shape[:1], device=device)

    def _detach_state(self, state):
        if isinstance(state, torch.Tensor):
            return state.detach()
        elif isinstance(state, tuple):
            return tuple(self._detach_state(s) for s in state)
        elif isinstance(state, list):
            return [self._detach_state(s) for s in state]
        elif isinstance(state, dict):
            return {k: self._detach_state(v) for k, v in state.items()}
        elif state is None:
            return None
        else:
            raise NotImplementedError

    def _process_state(self, batch, batch_idx, train=True):
        """Handle logic for state context."""
        # Number of context steps
        key = "n_context" if train else "n_context_eval"
        n_context = self.hparams.train.state.get(key)

        # Don't need to do anything if 0 context steps. Make sure there is no state
        if n_context == 0 and self.hparams.train.state.mode not in ['tbptt']:
            self._initialize_state()
            return

        # Reset state if needed
        if self.hparams.train.state.mode == "reset":
            if batch_idx % (n_context + 1) == 0:
                self._reset_state(batch)

        # Pass through memory chunks
        elif self.hparams.train.state.mode == "bptt":
            self._reset_state(batch)
            with torch.no_grad():  # should be unnecessary because individual modules should handle this
                for _batch in self._memory_chunks:
                    self.forward(_batch)
            # Prepare for next step
            self._memory_chunks.append(batch)
            self._memory_chunks = self._memory_chunks[-n_context:]

        elif self.hparams.train.state.mode == 'tbptt':
            _, _, z = batch
            reset = z["reset"]
            if reset:
                self._reset_state(batch)
            else:
                self._state = self._detach_state(self._state)

    def _on_epoch_start(self):
        self._initialize_state()

    def forward(self, batch):
        """Passes a batch through the encoder, backbone, and decoder"""
        # z holds arguments such as sequence length
        x, y, *z = batch # z holds extra dataloader info such as resolution
        if len(z) == 0:
            z = {}
        else:
            assert len(z) == 1 and isinstance(z[0], dict), "Dataloader must return dictionary of extra arguments"
            z = z[0]

        x, w = self.encoder(x, **z) # w can model-specific constructions such as key_padding_mask for transformers or state for RNNs
        x, state = self.model(x, **w, state=self._state)
        self._state = state
        x, w = self.decoder(x, state=state, **z)
        return x, y, w

    # for autoregressive modelling
    def step(self, x_t):
        x_t, *_ = self.encoder(x_t) # Potential edge case for encoders that expect (B, L, H)?
        x_t, state = self.model.step(x_t, state=self._state)
        self._state = state
        # x_t = x_t[:, None, ...] # Dummy length
        # x_t, *_ = self.decoder(x_t, state=state)
        # x_t = x_t[:, 0, ...]
        x_t, *_ = self.decoder.step(x_t, state=state)
        return x_t

    def _shared_step(self, batch, batch_idx, prefix="train"):

        self._process_state(batch, batch_idx, train=(prefix == "train"))

        x, y, w = self.forward(batch)

        # Loss
        if prefix == 'train':
            loss = self.loss(x, y, **w)
        else:
            loss = self.loss_val(x, y, **w)

        # Auxiliary bottleneck loss (UNet models with aux_loss_weight > 0 only)
        if (
            hasattr(self.model, "aux_head")
            and getattr(self.model, "_bottleneck_feat", None) is not None
            and self.model.aux_loss_weight > 0
        ):
            aux_labels = y[0].float() if isinstance(y, (list, tuple)) else y.float()
            aux_logits = self.model.aux_head(self.model._bottleneck_feat)  # (B, L_center, 50)
            aux_labels_exp = aux_labels.unsqueeze(1).expand_as(aux_logits)  # (B, L_center, 50)
            aux_loss = F.binary_cross_entropy_with_logits(aux_logits, aux_labels_exp)
            loss = loss + self.model.aux_loss_weight * aux_loss
        else:
            aux_loss = None

        # FlexConv anti-aliasing regularizer (Romero et al., 2022). Only applied
        # during training; controlled by model.regularize.enabled in the config.
        gabor_reg = None
        reg_cfg = self._regularize_cfg
        if (
            reg_cfg
            and reg_cfg.get("enabled", False)
            and prefix == "train"
        ):
            from src.models.ccnn.antialiasing import regularize_gabornet
            params = reg_cfg.params
            gabor_reg = regularize_gabornet(
                self.model,
                factor=params.factor,
                target=params.target,
                fn=params.fn,
                method=params.method,
                gauss_stddevs=params.gauss_stddevs,
            )
            loss = loss + gabor_reg

        # Metrics — only log loss (clip-level metrics are computed at epoch end via torchmetrics)
        metrics = {f"{prefix}/loss": loss}
        if aux_loss is not None:
            metrics[f"{prefix}/aux_loss"] = aux_loss.detach()
        if gabor_reg is not None:
            metrics[f"{prefix}/gabor_reg"] = gabor_reg.detach()

        # Calculate torchmetrics: these are accumulated and logged at the end of epochs
        self.task.torchmetrics(x, y, prefix)

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=False,
            sync_dist=True,
        )
        return loss

    def on_train_start(self):
        """Count per-sample forward FLOPs once, then stash for cumulative logging.

        Logs `compute/per_sample_fwd_flops` once (constant per run) and lets
        `training_step` emit `compute/cum_train_flops = step · batch · 3 · per_sample`
        each step. Failure here is non-fatal (Mamba selective_scan needs CUDA
        and may be unavailable in some environments).
        """
        self._per_sample_fwd_flops = 0
        try:
            from src.utils.flops_counter import compute_flops
            train_loader = self.train_dataloader()
            batch = next(iter(train_loader))
            device = next(self.parameters()).device
            if isinstance(batch, (list, tuple)):
                batch = tuple(b.to(device) if torch.is_tensor(b) else b for b in batch)
            total, breakdown = compute_flops(self, batch)
            self._per_sample_fwd_flops = float(total)
            print(f"[FLOPs] per-sample forward FLOPs = {total:.3e}  breakdown={breakdown}")
            if self.logger:
                logs = {"compute/per_sample_fwd_flops": float(total)}
                logs.update({f"compute/breakdown/{k}": float(v) for k, v in breakdown.items()})
                self.logger.log_metrics(logs, step=0)
        except Exception as e:
            print(f"[FLOPs] counter failed ({type(e).__name__}: {e}); cum_train_flops disabled.")

        # FlexConv init-frequency margins: per-stage train_length, Nyquist/4, and
        # max center at init. Diagnostic for the per-stage omega_0 mismatch —
        # deeper pool stages see 4x-smaller Nyquist but inherit one global omega_0,
        # so centers can sit above the per-filter budget from step 0.
        try:
            from src.models.ccnn.antialiasing import (
                dump_flexconv_frequency_margins,
                get_flexconv_modules,
            )
            flex_modules = get_flexconv_modules(self)
            if len(flex_modules) > 0:
                # Ensure train_length is populated (the FLOPs forward usually does
                # this; forward one batch ourselves if it was skipped/failed).
                if all(int(m.train_length[0].item()) == 0 for m in flex_modules):
                    device = next(self.parameters()).device
                    batch = next(iter(self.train_dataloader()))
                    if isinstance(batch, (list, tuple)):
                        batch = tuple(b.to(device) if torch.is_tensor(b) else b for b in batch)
                    self(batch)
                reg = self._regularize_cfg
                if reg is not None and reg.get("params", None) is not None:
                    p = reg.params
                    dump_flexconv_frequency_margins(
                        self, target=p.target, method=p.method, gauss_stddevs=p.gauss_stddevs
                    )
                else:
                    # No regularizer config — report margins with default settings.
                    dump_flexconv_frequency_margins(self)
        except Exception as e:
            print(f"[reg-margins] dump failed ({type(e).__name__}: {e})")

    def on_train_epoch_start(self):
        self._on_epoch_start()
        # Reset training torchmetrics
        self.task._reset_torchmetrics("train")

    def on_train_epoch_end(self):
        # Log training torchmetrics
        super().on_train_epoch_end()
        self.log_dict(
            {f"train/{k}": v for k, v in self.task.get_torchmetrics("train").items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            add_dataloader_idx=False,
            sync_dist=True,
        )

        # FlexConv anti-aliasing frequency summaries (per-layer + aggregate).
        reg_cfg = self._regularize_cfg
        if reg_cfg and reg_cfg.get("enabled", False) and reg_cfg.get("log_summaries", True):
            from src.models.ccnn.antialiasing import get_gabornet_summaries
            params = reg_cfg.params
            summaries = get_gabornet_summaries(
                self.model,
                target=params.target,
                method=params.method,
                gauss_stddevs=params.gauss_stddevs,
            )
            if summaries:
                self.log_dict(
                    {f"train/freq/{k}": v for k, v in summaries.items()},
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    add_dataloader_idx=False,
                    sync_dist=True,
                )

    def on_validation_epoch_start(self):
        self._on_epoch_start()
        # Reset all validation torchmetrics
        for name in self.val_loader_names:
            self.task._reset_torchmetrics(name)

    def on_validation_epoch_end(self):
        # Log all validation torchmetrics
        super().on_validation_epoch_end()
        for name in self.val_loader_names:
            self.log_dict(
                {f"{name}/{k}": v for k, v in self.task.get_torchmetrics(name).items()},
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                add_dataloader_idx=False,
                sync_dist=True,
            )

    def on_test_epoch_start(self):
        self._on_epoch_start()
        # Reset all test torchmetrics
        for name in self.test_loader_names:
            self.task._reset_torchmetrics(name)

    def on_test_epoch_end(self):
        # Log all test torchmetrics
        super().on_test_epoch_end()
        for name in self.test_loader_names:
            self.log_dict(
                {f"{name}/{k}": v for k, v in self.task.get_torchmetrics(name).items()},
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                add_dataloader_idx=False,
                sync_dist=True,
            )

    # custom hook connected with pl
    def training_step(self, batch, batch_idx):
        loss = self._shared_step(batch, batch_idx, prefix="train")

        # Log the loss explicitly so it shows up in WandB
        # Note that this currently runs into a bug in the progress bar with ddp (as of 1.4.6)
        # https://github.com/PyTorchLightning/pytorch-lightning/pull/9142
        # We additionally log the epochs under 'trainer' to get a consistent prefix with 'global_step'
        loss_epoch = {"trainer/loss": loss, "trainer/epoch": self.current_epoch}
        # Chinchilla-style "perf vs compute" axis: cumulative training FLOPs at
        # this step. Multiplier 3 = forward + backward + optimizer (rule of
        # thumb). Zero (skipped) when the FLOPs counter failed at startup.
        per_sample_fwd = getattr(self, "_per_sample_fwd_flops", 0.0)
        if per_sample_fwd > 0:
            batch_size = self.hparams.loader.batch_size
            loss_epoch["compute/cum_train_flops"] = (
                3.0 * per_sample_fwd * batch_size * (self.global_step + 1)
            )
        self.log_dict(
            loss_epoch,
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            add_dataloader_idx=False,
            sync_dist=True,
        )

        # Log any extra info that the models want to expose (e.g. output norms)
        if self._metric_modules:
            metrics = {}
            for module in self._metric_modules:
                metrics.update(module.metrics)
            self.log_dict(
                metrics,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
                add_dataloader_idx=False,
                sync_dist=True,
            )

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        ema = (
            self.val_loader_names[dataloader_idx].endswith("/ema")
            and self.optimizers().optimizer.stepped
        )  # There's a bit of an annoying edge case with the first (0-th) epoch; it has to be excluded due to the initial sanity check
        if ema:
            self.optimizers().swap_ema()
        loss = self._shared_step(
            batch, batch_idx, prefix=self.val_loader_names[dataloader_idx]
        )
        if ema:
            self.optimizers().swap_ema()

        return loss

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        return self._shared_step(
            batch, batch_idx, prefix=self.test_loader_names[dataloader_idx]
        )

    def _apply_component_hparams(self):
        """Set per-component lr/weight_decay on parameters via the _optim attribute.

        Reads `train.component_hparams` from config. Each key maps a component
        name to a dict of optimizer overrides (lr, weight_decay). Component
        detection uses parameter name patterns:
          - "mamba"    → param name contains ".mamba."
          - "flexconv" → param name contains ".conv." (FlexConv's SeparableFlexConv)
          - "s4"       → param name contains ".layer." (S4 blocks, fallback)
        Existing _optim attributes (e.g. S4 kernel SSM params) are preserved;
        component hparams only fill in keys that are not already set.
        """
        component_hparams = self.hparams.train.get('component_hparams', None)
        if component_hparams is None:
            return

        # Define detection patterns: checked in order, first match wins
        patterns = [
            ('mamba', '.mamba.'),
            ('flexconv', '.conv.'),
            ('s4', '.layer.'),
        ]

        for name, param in self.named_parameters():
            # Determine which component this param belongs to
            matched_component = None
            for comp_name, pattern in patterns:
                if comp_name in component_hparams and pattern in name:
                    matched_component = comp_name
                    break

            if matched_component is None:
                continue

            hp = dict(component_hparams[matched_component])

            if hasattr(param, '_optim'):
                # Merge: existing _optim keys take precedence
                existing = param._optim
                merged = {**hp, **existing}
                param._optim = merged
            else:
                param._optim = hp

    def configure_optimizers(self):

        # Intervention 7 (mamba-degeneracy-interventions.md): optionally allow
        # weight decay on Mamba's A_log and dt_bias. Mamba2Simple marks these
        # with `_no_weight_decay = True`, which add_optimizer_hooks below would
        # otherwise convert to _optim={"weight_decay": 0.0}, overwriting any
        # component-level WD. Clearing the flag and pre-setting _optim makes
        # the merge in _apply_component_hparams keep this WD value (existing
        # _optim keys win); add_optimizer_hooks then leaves these params alone.
        internal_wd = self.hparams.train.get("regularize_mamba_internal_wd", 0.0)
        if internal_wd and float(internal_wd) > 0.0:
            wd_val = float(internal_wd)
            for name, p in self.named_parameters():
                if name.endswith(".A_log") or name.endswith(".dt_bias"):
                    p._no_weight_decay = False
                    p._optim = {"weight_decay": wd_val}

        # Apply per-component hyperparameter overrides
        self._apply_component_hparams()

        # Set zero weight decay for some params
        if 'optimizer_param_grouping' in self.hparams.train:
            add_optimizer_hooks(self.model, **self.hparams.train.optimizer_param_grouping)

        # Normal parameters
        all_params = list(self.parameters())
        params = [p for p in all_params if not hasattr(p, "_optim")]


        # Construct optimizer, add EMA if necessary
        if self.hparams.train.ema > 0.0:
            optimizer = utils.instantiate(
                registry.optimizer,
                self.hparams.optimizer,
                params,
                wrap=build_ema_optimizer,
                polyak=self.hparams.train.ema,
            )
        else:
            # Create optimizer with global optimizer settings on normal parameters
            optimizer = utils.instantiate(registry.optimizer, self.hparams.optimizer, params)

        del self.hparams.optimizer._name_

        # Group special params by unique _optim dict and add each group to optimizer
        hps = [getattr(p, "_optim") for p in all_params if hasattr(p, "_optim")]
        hps = [
            # dict(s) for s in set(frozenset(hp.items()) for hp in hps)
            dict(s) for s in sorted(list(dict.fromkeys(frozenset(hp.items()) for hp in hps)))
            # dict(s) for s in dict.fromkeys(frozenset(hp.items()) for hp in hps)
        ]  # Unique dicts
        print("Hyperparameter groups", hps)
        for hp in hps:
            params = [p for p in all_params if getattr(p, "_optim", None) == hp]
            # **hp (_optim dict) overrides the global defaults 
            optimizer.add_param_group(
                {"params": params, **self.hparams.optimizer, **hp}
            )

        ### Layer Decay ###

        if self.hparams.train.layer_decay['_name_'] is not None:
            get_num_layer = utils.instantiate(
                registry.layer_decay,
                self.hparams.train.layer_decay['_name_'],
                partial=True,
            )

            # Go through all parameters and get num layer
            layer_wise_groups = {}
            num_max_layers = 0
            for name, p in self.named_parameters():
                # Get layer id for each parameter in the model
                layer_id = get_num_layer(name)

                # Add to layer wise group
                if layer_id not in layer_wise_groups:
                    layer_wise_groups[layer_id] = {
                        'params': [],
                        'lr': None,
                        'weight_decay': self.hparams.optimizer.weight_decay
                    }
                layer_wise_groups[layer_id]['params'].append(p)

                if layer_id > num_max_layers: num_max_layers = layer_id

            # Update lr for each layer
            for layer_id, group in layer_wise_groups.items():
                group['lr'] = self.hparams.optimizer.lr * (self.hparams.train.layer_decay.decay ** (num_max_layers - layer_id))

            # Reset the torch optimizer's param groups
            optimizer.param_groups = []
            for layer_id, group in layer_wise_groups.items():
                optimizer.add_param_group(group)

        # Print optimizer info for debugging
        keys = set([k for hp in hps for k in hp.keys()])  # Special hparams
        utils.train.log_optimizer(log, optimizer, keys)

        # Configure scheduler
        if "scheduler" not in self.hparams:
            return optimizer
        lr_scheduler = utils.instantiate(
            registry.scheduler, self.hparams.scheduler, optimizer
        )
        scheduler = {
            "scheduler": lr_scheduler,
            "interval": self.hparams.train.interval,  # 'epoch' or 'step'
            "monitor": self.hparams.train.monitor,
            "name": "trainer/lr",  # default is e.g. 'lr-AdamW'
        }
        # See documentation for how to configure the return
        # https://pytorch-lightning.readthedocs.io/en/latest/api/pytorch_lightning.core.lightning.html#pytorch_lightning.core.lightning.LightningModule.configure_optimizers
        return [optimizer], [scheduler]

    def train_dataloader(self):
        train_loader = self.dataset.train_dataloader(**self.hparams.loader)
        # Print stats in a try block since some dataloaders might not have a length?
        try:
            log.info(
                f"Loaded 'train' dataloader:".ljust(30) +
                f"{len(train_loader.dataset):7} examples | {len(train_loader):6} steps"
            )
        except:
            pass
        return train_loader

    def _eval_dataloaders_names(self, loaders, prefix):
        """Process loaders into a list of names and loaders"""
        if utils.is_dict(loaders):
            return [
                f"{prefix}/{k}" if k is not None else prefix for k in loaders.keys()
            ], list(loaders.values())
        elif utils.is_list(loaders):
            return [f"{prefix}/{i}" for i in range(len(loaders))], loaders
        else:
            return [prefix], [loaders]

    def _eval_dataloaders(self):
        # Return all val + test loaders
        val_loaders = self.dataset.val_dataloader(**self.hparams.loader)
        test_loaders = self.dataset.test_dataloader(**self.hparams.loader)
        val_loader_names, val_loaders = self._eval_dataloaders_names(val_loaders, "val")
        test_loader_names, test_loaders = self._eval_dataloaders_names(
            test_loaders, "test"
        )

        # Duplicate datasets for ema
        if self.hparams.train.ema > 0.0:
            val_loader_names += [name + "/ema" for name in val_loader_names]
            val_loaders = val_loaders + val_loaders
            test_loader_names += [name + "/ema" for name in test_loader_names]
            test_loaders = test_loaders + test_loaders

        # adding option to only have val loader at eval (eg if test is duplicate)
        if self.hparams.train.get("remove_test_loader_in_eval", None) is not None:
            eval_loader_names = val_loader_names
            eval_loaders = val_loaders
        # default behavior is to add test loaders in eval
        else:
            eval_loader_names = val_loader_names + test_loader_names
            eval_loaders = val_loaders + test_loaders

        return eval_loader_names, eval_loaders

    def val_dataloader(self):
        val_loader_names, val_loaders = self._eval_dataloaders()
        self.val_loader_names = val_loader_names
        try:
            for name, loader in zip(val_loader_names, val_loaders):
                log.info(
                    f"Loaded '{name}' dataloader:".ljust(30) +
                    f"{len(loader.dataset):7} examples | {len(loader):6} steps"
                )
        except:
            pass

        return val_loaders

    def test_dataloader(self):
        test_loader_names, test_loaders = self._eval_dataloaders()
        self.test_loader_names = ["final/" + name for name in test_loader_names]
        return test_loaders


### pytorch-lightning utils and entrypoint ###

def create_trainer(config):
    callbacks: List[pl.Callback] = []
    logger = None

    # WandB Logging
    if config.get("wandb") is not None:
        # Pass in wandb.init(config=) argument to get the nice 'x.y.0.z' hparams logged
        # Can pass in config_exclude_keys='wandb' to remove certain groups
        import wandb

        logger = WandbLogger(
            config=utils.to_dict(config, recursive=True),
            **config.wandb,
        )

    # Lightning callbacks
    if "callbacks" in config:
        for _name_, callback in config.callbacks.items():
            if callback is None: continue
            if config.get("wandb") is None and _name_ in ["learning_rate_monitor"]:
                continue
            log.info(f"Instantiating callback <{registry.callbacks[_name_]}>")
            callback._name_ = _name_
            callbacks.append(utils.instantiate(registry.callbacks, callback))

    # Profiler
    profiler = None
    if config.trainer.get("profiler", None) is not None:
        profiler = hydra.utils.instantiate(config.trainer.profiler)
        config.trainer.pop("profiler")


    # Configure ddp automatically
    if config.trainer.accelerator == 'gpu' and config.trainer.devices > 1:
        print("ddp automatically configured, more than 1 gpu used!")
        config.trainer.strategy = "ddp"

    # Add ProgressiveResizing callback
    if config.callbacks.get("progressive_resizing", None) is not None:
        num_stages = len(config.callbacks.progressive_resizing.stage_params)
        print(f"Progressive Resizing: {num_stages} stages")
        for i, e in enumerate(config.callbacks.progressive_resizing.stage_params):
            # Stage params are resolution and epochs, pretty print
            print(f"\tStage {i}: {e['resolution']} @ {e['epochs']} epochs")

    # Additional ModelCheckpoint callback for preemption
    if config.tolerance.id is not None:
        pass
        # if 'model_checkpoint' in config.callbacks.keys():
        #     callback_args = config.callbacks['model_checkpoint']
        #     callback_args._name_ = 'model_checkpoint'  # For the registry
        #     # Save last two checkpoints to be extra fault tolerant
        #     callback_args.save_top_k = 2
        #     callback_args.monitor = 'trainer/epoch'
        #     callback_args.mode = 'max'
        #     callback_args.save_last = False
        #     callback_args.filename = 'last'
        #     # callback_args.save_on_train_epoch_end = True # this is False for the other checkpoint callback
        #     ckpt_callback = utils.instantiate(registry.callbacks, callback_args)
        #     # ckpt_callback.CHECKPOINT_NAME_LAST = 'last_' # now we have two last checkpoints, last.ckpt and last_.ckpt
        #     callbacks.append(ckpt_callback)

    trainer = pl.Trainer(
        logger=logger,
        callbacks=callbacks,
        profiler=profiler,
        **config.trainer,
    )
    return trainer


def train(config):
    if config.train.seed is not None:
        pl.seed_everything(config.train.seed, workers=True)
    trainer = create_trainer(config)
    model = SequenceLightningModule(config)

    # Load pretrained_model if specified
    if config.train.get("pretrained_model_path", None) is not None:
        # PTL style.  Note, method returns a new model object, and need to pass config.
        model = SequenceLightningModule.load_from_checkpoint(
            config.train.pretrained_model_path,
            config=config,
            strict=config.train.pretrained_model_strict_load,
        )
        print("Loaded pretrained model from", config.train.pretrained_model_path)

        # Added by KS for pre-training
        # [22-07-21 AG] refactored, untested
        if config.train.get("ignore_pretrained_layers", False):
            pretrained_dict = pretrained_model.state_dict()
            model_dict = model.state_dict()
            for k, v in model_dict.items():
                for ignore_layer in config.train.ignore_pretrained_layers:
                    if ignore_layer in k:
                        pretrained_dict[k] = v
            model.load_state_dict(pretrained_dict)
        if config.train.get("pretrained_freeze_encoder", False):
            for name, param in model.named_parameters():
                if not("decoder" in name): param.requires_grad = False


    # Run initial validation epoch (useful for debugging, finetuning)
    if config.train.validate_at_start:
        print("Running validation before training")
        trainer.validate(model)

    if config.train.ckpt is not None:
        trainer.fit(model, ckpt_path=config.train.ckpt)
    else:
        trainer.fit(model)
    if config.train.test:
        trainer.test(model)



def _amp_dtype_from_precision(precision):
    """Map a Lightning ``trainer.precision`` to the ``torch.autocast`` dtype.

    Manual forwards in the cross-res helpers (BN recalibration, diagnostic) run
    OUTSIDE the trainer, so unless we autocast they default to fp32 — while the
    OOTB ``trainer.test`` runs under ``bf16-mixed``. FlexConv's MAGNet kernel
    (omega_0 ~ 1295) is ~75% different in fp32 vs bf16, so a fp32 forward would
    estimate BN stats / report diagnostics against the WRONG kernel. Match the
    test dtype here. fp32 (``32``/``32-true``) -> no-op autocast.
    """
    p = str(precision).lower()
    if "bf16" in p:
        return torch.bfloat16
    if "16" in p:
        return torch.float16
    return torch.float32


def _recalibrate_batchnorm(model, dataloader, num_batches, device, amp_dtype=torch.float32):
    """Refresh BatchNorm running statistics on a new-resolution data stream.

    The continuous FlexConv / SSM kernels are made resolution-invariant by
    ``apply_resolution``, but any ``nn.BatchNorm*`` layer carries
    ``running_mean``/``running_var`` calibrated to the *source*-resolution
    activation distribution. Under a resolution change those frozen statistics
    mis-normalize the (rescaled) activations, which collapses argmax accuracy
    while leaving ranking metrics (e.g. PR-AUC) comparatively intact.

    This resets each BN's running stats and re-estimates them with a cumulative
    moving average (``momentum=None``) over ``num_batches`` forward passes of the
    *target*-resolution training data. Model weights are NOT updated (no grads),
    so the OOTB test stays zero-shot w.r.t. the learned parameters; only the
    normalization statistics adapt to the new resolution. No-op if the model has
    no BatchNorm layers (e.g. norm=layer/instance).
    """
    bn_layers = [
        m for m in model.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if not bn_layers:
        log.info("[cross_res] recalibrate_bn: no BatchNorm layers found — skipping")
        return 0

    saved_momentum = [bn.momentum for bn in bn_layers]
    model.eval()                      # keep dropout etc. OFF
    for bn in bn_layers:
        bn.reset_running_stats()      # running_mean=0, running_var=1, num_batches_tracked=0
        bn.momentum = None            # cumulative moving average over the recalibration batches
        bn.train()                    # only BN updates its running stats on forward

    model._state = None               # non-recurrent forward (FlexConv/S4/Mamba blocks)
    seen = 0
    amp_enabled = amp_dtype != torch.float32
    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
    ):                                # match the bf16 test path (see _amp_dtype_from_precision)
        for batch in dataloader:
            batch = model.transfer_batch_to_device(batch, device, 0)
            model(batch)
            seen += 1
            if seen >= num_batches:
                break

    for bn, mom in zip(bn_layers, saved_momentum):
        bn.momentum = mom
        bn.eval()                     # freeze the freshly estimated stats for the test
    log.info(
        f"[cross_res] recalibrate_bn: refreshed {len(bn_layers)} BatchNorm layer(s) "
        f"over {seen} target-resolution batch(es)"
    )
    return len(bn_layers)


def _crossres_diagnostic(model, device, amp_dtype=torch.float32):
    """Log the target-resolution input, per-layer kernel length, and BN drift.

    Runs ONE forward on a real eval batch *under the test precision* (``amp_dtype``,
    matching the bf16 trainer) so the reported behavior matches the actual OOTB
    test rather than an fp32 kernel (omega_0~1295 -> ~75% off). Reports:

      * input shape/stats (confirm data arrived at target_sr, not NaN/constant);
      * per CKConv/FlexConv layer: re-derived ``train_length`` (must equal the new
        input length, not the source one), realized ``conv_kernel`` shape,
        ``_resolution_norm`` (Eq.9), and the layer in/out RMS (magnitude cascade);
      * per BatchNorm layer: the frozen running std vs the LIVE activation std at
        target_sr (``std_ratio``) and the mean shift in stored-sigma units
        (``mean_shift``). std_ratio far from 1 / large mean_shift is the direct
        signature of frozen-BN mis-normalization that ``recalibrate_bn`` repairs;
        if BN is ~ok the residual collapse is kernel aliasing instead.
    """
    from src.models.ccnn.ckconv import CKConvBase
    from torch.nn.modules.batchnorm import _BatchNorm
    try:
        loaders = model.test_dataloader()
        loader = loaders[0] if isinstance(loaders, (list, tuple)) else loaders
        batch = next(iter(loader))
        batch = model.transfer_batch_to_device(batch, device, 0)
        x0 = batch[0].float()
        log.info(
            f"[cross_res][diag] precision={amp_dtype} input: shape={tuple(batch[0].shape)} "
            f"mean={x0.mean():.4f} std={x0.std():.4f} min={x0.min():.4f} "
            f"max={x0.max():.4f} nan={bool(torch.isnan(x0).any())}"
        )

        # Capture each BN's live (target-res) input distribution and each CKConv's
        # in/out magnitude during the single forward via temporary hooks.
        bn_live, ck_io, handles = {}, {}, []

        def _bn_hook(mod, inp, out):
            x = inp[0]
            dims = [d for d in range(x.dim()) if d != 1]  # reduce all but channel dim
            bn_live[id(mod)] = (
                x.float().mean(dim=dims).detach(),
                x.float().var(dim=dims, unbiased=False).detach(),
            )

        def _ck_hook(mod, inp, out):
            xo = out[0] if isinstance(out, (tuple, list)) else out
            ck_io[id(mod)] = (
                float(inp[0].float().pow(2).mean().sqrt()),
                float(xo.float().pow(2).mean().sqrt()),
            )

        bns = [m for m in model.model.modules() if isinstance(m, _BatchNorm)]
        cks = [m for m in model.model.modules() if isinstance(m, CKConvBase)]
        for m in bns:
            handles.append(m.register_forward_hook(_bn_hook))
        for m in cks:
            handles.append(m.register_forward_hook(_ck_hook))

        model.eval()
        model._state = None
        amp_enabled = amp_dtype != torch.float32
        with torch.no_grad(), torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            model(batch)
        for h in handles:
            h.remove()

        for i, m in enumerate(cks):
            tl = int(m.train_length[0]) if m.train_length.numel() else -1
            ks = tuple(m.conv_kernel.shape) if torch.is_tensor(getattr(m, "conv_kernel", None)) else None
            rn = getattr(m, "_resolution_norm", 1.0)
            io = ck_io.get(id(m))
            io_s = f" in_rms={io[0]:.3f} out_rms={io[1]:.3f}" if io else ""
            log.info(
                f"[cross_res][diag] CKConv[{i}] train_length={tl} kernel_shape={ks} "
                f"resolution_norm={rn}{io_s}"
            )

        drift = []
        for i, m in enumerate(bns):
            run_std = (m.running_var.float() + m.eps).sqrt()
            run_std_rms = float(run_std.mean())
            live = bn_live.get(id(m))
            if live is None:
                log.info(f"[cross_res][diag] BN[{i}] run_std={run_std_rms:.3f} (no live capture)")
                continue
            live_mean, live_var = live
            live_std_rms = float((live_var + m.eps).sqrt().mean())
            std_ratio = live_std_rms / (run_std_rms + 1e-8)
            mean_shift = float(((live_mean - m.running_mean.float()).abs() / (run_std + 1e-8)).mean())
            drift.append((std_ratio, mean_shift))
            log.info(
                f"[cross_res][diag] BN[{i}] run_std={run_std_rms:.3f} live_std={live_std_rms:.3f} "
                f"std_ratio={std_ratio:.3f} mean_shift={mean_shift:.3f}(stored-sigma)"
            )
        if drift:
            max_sr = max(abs(sr - 1.0) for sr, _ in drift)
            max_ms = max(ms for _, ms in drift)
            bn_limited = max_sr > 0.3 or max_ms > 1.0
            verdict = (
                "BN drift significant -> recalibrate_bn expected to help"
                if bn_limited else
                "BN ~ok -> residual collapse is kernel aliasing, not BN"
            )
            log.info(
                f"[cross_res][diag] BN drift summary: max|std_ratio-1|={max_sr:.2f} "
                f"max mean_shift={max_ms:.2f} -> {verdict}"
            )
    except Exception as e:
        log.warning(f"[cross_res][diag] diagnostic forward failed: {e!r}")


def train_crossres(config):
    """Cross-resolution evaluation / fine-tuning (FlexConv Eq. 9 + S4/Mamba dt rescaling).

    Loads a model trained at ``cross_res.source_sr`` and evaluates it at
    ``cross_res.target_sr`` with a fixed clip *duration* (``clip_seconds``):
      1. (optional) zero-shot / out-of-the-box test at the target resolution;
      2. (optional) fine-tune at the target resolution, then test again.

    rate = source_sr / target_sr. Every layer effect is a no-op at rate=1.0, so
    this branch is fully isolated from the normal train() path (gated by
    cross_res.enabled).
    """
    from omegaconf import open_dict
    from src.utils.resolution import apply_resolution

    cr = config.cross_res
    if cr.ckpt is None:
        raise ValueError("cross_res.ckpt must point to the source-resolution checkpoint.")
    rate = float(cr.source_sr) / float(cr.target_sr)

    # The architecture MUST match the checkpoint exactly, regardless of which
    # `experiment=` was passed on the command line. Lightning's
    # load_from_checkpoint(config=config) rebuilds the model from the launch
    # config, so a mismatched experiment yields a state_dict load failure
    # (size mismatch / unexpected keys). Recover the architecture-defining
    # sections from the checkpoint's own saved hyper_parameters and overlay them,
    # keeping only the runtime bits (trainer/loader/wandb/cross_res) from launch.
    ckpt_data = torch.load(cr.ckpt, map_location="cpu", weights_only=False)
    ckpt_hp = ckpt_data.get("hyper_parameters", None)
    if ckpt_hp is None:
        raise ValueError(
            f"Checkpoint {cr.ckpt} has no saved hyper_parameters; cannot recover its "
            "architecture. Re-train with save_hyperparameters, or launch with an "
            "experiment= config that matches the checkpoint exactly."
        )
    with open_dict(config):
        for section in ("model", "encoder", "decoder", "task", "dataset"):
            if section not in ckpt_hp:
                continue
            val = ckpt_hp[section]
            # encoder/decoder may be plain scalars (e.g. encoder: "linear") — assign
            # those as-is. Only detach dict/list configs from the checkpoint's dead
            # hparam tree via a container round-trip (preserving interpolations).
            if OmegaConf.is_config(val):
                val = OmegaConf.create(OmegaConf.to_container(val, resolve=False))
            config[section] = val
    log.info("[cross_res] restored architecture (model/encoder/decoder/task/dataset) from checkpoint hparams")

    # Point the eval dataset at a DIFFERENT source of audio than the checkpoint
    # trained on. This is what makes the UPSAMPLING test work: a model trained on
    # the materialized 8 kHz set (cross_res.source_sr=8000) must be tested on the
    # *original* 16 kHz clips, not on the 8 kHz clips upsampled back to 16 kHz.
    #   MTAT:  cross_res.eval_dataset.data_dir=<original 16 kHz mtat dir>
    #   SC:    cross_res.eval_dataset.native_sr=16000  (read the 16 kHz cache)
    # Keys here are deep-merged into config.dataset BEFORE target_sr/sample_len are
    # derived (those come from the SR ratio below, not from the override). Null/None
    # leaves the checkpoint's own dataset in place (the downsampling test path).
    eval_ds = cr.get("eval_dataset", None)
    if eval_ds:
        with open_dict(config):
            for k, v in eval_ds.items():
                config.dataset[k] = v
        log.info(
            "[cross_res] eval_dataset overrides applied: %s",
            {k: v for k, v in eval_ds.items()},
        )

    # Keep the clip DURATION fixed (not the sample count): derive the target
    # sample_len from the source training sample_len scaled by the SR ratio, so
    # the eval clips span the same seconds the model trained on. e.g. MTAT
    # 59136 @ 16 kHz -> 29568 @ 8 kHz. An explicit cross_res.clip_seconds
    # overrides this if set.
    # Audio datasets (MTAT/GTZAN) use `sample_len`; SpeechCommands uses `length`.
    source_len = config.dataset.get("sample_len", None) or config.dataset.get("length", None)
    if source_len is None:
        raise ValueError(
            "cross_res: checkpoint dataset config defines neither `sample_len` nor "
            "`length`; cannot derive the source clip length."
        )
    source_len = int(source_len)
    if cr.get("clip_seconds", None):
        target_len = int(round(float(cr.clip_seconds) * float(cr.target_sr)))
    else:
        target_len = int(round(source_len * float(cr.target_sr) / float(cr.source_sr)))

    # Point the dataset at the target resolution with that fixed duration.
    # (sample_len is in samples; target_sr triggers on-the-fly resampling.)
    with open_dict(config):
        config.dataset.target_sr = int(cr.target_sr)
        config.dataset.sample_len = target_len
    log.info(
        f"[cross_res] source_sr={cr.source_sr} -> target_sr={cr.target_sr} Hz | rate={rate:.4f} | "
        f"sample_len {source_len} -> {target_len} (fixed {source_len/float(cr.source_sr):.3f}s duration)"
    )

    if config.train.seed is not None:
        pl.seed_everything(config.train.seed, workers=True)

    # Build the module at the TARGET dataset config and load source weights.
    # __init__ runs setup(), so model.model exists immediately after this call.
    model = SequenceLightningModule.load_from_checkpoint(
        cr.ckpt,
        config=config,
        strict=config.train.pretrained_model_strict_load,
    )
    log.info(f"[cross_res] loaded source-resolution model from {cr.ckpt}")

    # Configure every resolution-sensitive layer (no-op at rate=1.0).
    counts = apply_resolution(model.model, rate)
    log.info(f"[cross_res] configured layers: {counts}")

    do_finetune = bool(cr.get("finetune_epochs", 0)) and cr.finetune_epochs > 0
    if do_finetune:
        with open_dict(config):
            config.trainer.max_epochs = int(cr.finetune_epochs)

    # Single trainer (one W&B run) used for both the OOTB test and fine-tuning.
    trainer = create_trainer(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Manual (non-trainer) forwards below must use the SAME precision as the
    # OOTB test (bf16-mixed), or the FlexConv kernel differs ~75% (omega_0~1295).
    amp_dtype = _amp_dtype_from_precision(config.trainer.get("precision", "32"))

    # Optional: re-estimate BatchNorm running stats at the target resolution
    # before testing (weights stay frozen). BN running stats are not
    # resolution-invariant the way the continuous kernels are.
    if cr.get("recalibrate_bn", False):
        n_batches = int(cr.get("recalibrate_batches", 100))
        log.info(
            f"[cross_res] recalibrating BatchNorm on {n_batches} target-resolution "
            f"train batch(es) (precision={amp_dtype})"
        )
        _recalibrate_batchnorm(model, model.train_dataloader(), n_batches, device, amp_dtype)

    # Diagnostic: one forward pass on a real test batch to confirm (a) the data
    # arrives at target_sr and is sane, (b) each FlexConv/CKConv kernel re-derived
    # to the new length, and (c) how far the frozen BatchNorm stats drift at the
    # new resolution (the mechanism behind the argmax collapse).
    _crossres_diagnostic(model, device, amp_dtype)

    # 1. Zero-shot (out-of-the-box) test at the target resolution.
    if cr.get("ootb", True):
        log.info("[cross_res] OOTB (zero-shot) test at target resolution")
        ootb_metrics = trainer.test(model)
        try:
            wandb.run.summary["crossres/ootb"] = ootb_metrics[0] if ootb_metrics else {}
        except Exception:
            pass

    # 2. Optional fine-tuning at the target resolution, then test again. The
    #    FlexConv aliasing-reg Nyquist retargets automatically: it reads each
    #    layer's train_length, which was re-derived to the target length above.
    if do_finetune:
        log.info(f"[cross_res] fine-tuning {cr.finetune_epochs} epoch(s) at target resolution")
        trainer.fit(model)
        ft_metrics = trainer.test(model)
        try:
            wandb.run.summary["crossres/finetuned"] = ft_metrics[0] if ft_metrics else {}
        except Exception:
            pass


def preemption_setup(config):
    if config.tolerance.id is None:
        return config

    # Create path ./logdir/id/ to store information for resumption
    resume_dir = os.path.join(get_original_cwd(), config.tolerance.logdir, str(config.tolerance.id))

    if os.path.exists(resume_dir):
        print(f"Resuming from {resume_dir}")

        # Load path to the last checkpoint
        with open(os.path.join(resume_dir, "hydra.txt"), "r") as f:
            hydra_paths = list(f.readlines())

        # Look at the previous runs in reverse order
        checkpoint_path = None
        for hydra_path in reversed(hydra_paths):
            hydra_path = hydra_path.rstrip('\n')

            # Get the paths to the last.ckpt and last_.ckpt files
            last_path = os.path.join(hydra_path, "checkpoints", "last.ckpt")
            # last__path = os.path.join(hydra_path, "checkpoints", "last_.ckpt")
            # last_exists, last__exists = os.path.exists(last_path), os.path.exists(last__path)

            # if not last_exists or not last__exists:
            #     # This run doesn't have both checkpoints, so skip it
            #     print(f"\tSkipping {hydra_path}, not suitable for resuming (last_exists = {last_exists}, last__exists = {last__exists})")
            #     continue

            # # Read timestamp when checkpoints were modified
            # # We want to load the _earlier_ checkpoint, since that is guaranteed to be uncorrupted
            # last_timestamp = os.path.getmtime(last_path)
            # last__timestamp = os.path.getmtime(last__path)
            # print("\t\tlast_timestamp =", last_timestamp)
            # print("\t\tlast__timestamp =", last__timestamp)

            # if last_timestamp < last__timestamp:
            #     checkpoint_path = last_path
            # else:
            #     checkpoint_path = last__path
            # checkpoint_path = last_path
            # config.train.ckpt = checkpoint_path

            if os.path.exists(last_path):
                print("\tFound checkpoint at", last_path)
                config.train.ckpt = last_path
                # HACK TODO
                config.train.pretrained_model_path = None
                config.train.pretrained_model_state_hook._name_ = None
                # config.train.pretrained_model_reinit_hook._name_ = None
                break

        # If we didn't find a checkpoint
        if checkpoint_path is None:
            print("\tNo suitable checkpoint found, starting from scratch")

        # Set wandb run id to resume
        if os.path.exists(os.path.join(hydra_path, 'wandb')):
            run_info = [e for e in os.listdir(os.path.join(hydra_path, 'wandb')) if e.startswith('run-')][0]
            run_id = run_info.split('-')[-1]
            try:
                config.wandb.id = run_id
            except AttributeError:
                pass

    os.makedirs(resume_dir, exist_ok=True)

    # Store path to Hydra output folder
    with open(os.path.join(resume_dir, 'hydra.txt'), 'a') as f:
        f.write(os.getcwd() + '\n')

    return config


@hydra.main(config_path="configs", config_name="config.yaml")
def main(config: OmegaConf):

    # Process config:
    # - register evaluation resolver
    # - filter out keys used only for interpolation
    # - optional hooks, including disabling python warnings or debug friendly configuration
    config = utils.train.process_config(config)

    # Pretty print config using Rich library
    utils.train.print_config(config, resolve=True)

    config = preemption_setup(config)

    if config.get("cross_res", None) is not None and config.cross_res.enabled:
        train_crossres(config)
    else:
        train(config)


if __name__ == "__main__":
    main()
