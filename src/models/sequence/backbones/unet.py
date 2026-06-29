# Source: adapted from the s4-main repository (SaShiMi; Goel et al., 2022); modified for this thesis.
"""Different deep backbone that is essentially a 1-D UNet instead of ResNet/Transformer backbone.

Sequence length gets downsampled through the depth of the network while number of feature increases.
Then sequence length gets upsampled again (causally) and blocks are connected through skip connections.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig
from einops import rearrange, repeat, reduce

import src.utils as utils
import src.utils.registry as registry
from src.models.sequence.base import SequenceModule
from src.models.sequence.modules.pool import DownPool, UpPool, up_registry, registry as down_registry
from src.models.sequence.backbones.block import SequenceResidualBlock

contract = torch.einsum

class SequenceUNet(SequenceModule):
    """UNet backbone for 1-D sequence models.

    `layer` is a Namespace that specifies '_name_', referring to a constructor, and a list of arguments to that layer constructor.
    This layer must subscribe to the interface (i) takes a hidden dimension H and sequence length L (ii) forward pass transforms input sequence of shape (B, H, L) to output (B, H, L)
    """

    def __init__(
        self,
        d_model,
        n_layers,
        pool=[],
        pool_mode='linear',
        expand=1,
        ff=2,
        cff=0,
        prenorm=False,
        dropout=0.0,
        dropres=0.0,
        layer=None,
        center_layer=None,
        residual=None,
        norm=None,
        initializer=None,
        # l_max=-1,
        transposed=True,
        encoder_only=False,
        aux_loss_weight: float = 0.0,
        n_classes: int = 50,
        tokenizer=None,
        scale_omega_by_pool=False,
        # act_pool=None,
    ):
        super().__init__()
        self.d_model = d_model
        H = d_model
        self.transposed = transposed
        self.encoder_only = encoder_only

        # Layer arguments
        layer_cfg = layer.copy()
        if 'dropout' not in layer_cfg:
            layer_cfg['dropout'] = dropout
        layer_cfg['transposed'] = self.transposed
        layer_cfg['initializer'] = initializer

        center_layer_cfg = center_layer if center_layer is not None else layer_cfg.copy()
        if 'dropout' not in center_layer_cfg:
            center_layer_cfg['dropout'] = dropout
        center_layer_cfg['transposed'] = self.transposed

        ff_cfg = {
            '_name_': 'ffn',
            'expand': ff,
            'transposed': self.transposed,
            'activation': 'gelu',
            'initializer': initializer,
            'dropout': dropout,
        }

        def _residual(d, i, layer):
            return SequenceResidualBlock(
                d,
                i,
                prenorm=prenorm,
                dropout=dropres,
                transposed=self.transposed,
                layer=layer,
                residual=residual if residual is not None else 'R',
                norm=norm,
                pool=None,
            )

        def _level_cfg(base, l_max_val, factor):
            """Per-level layer cfg for a stage `factor`x downsampled by pooling.

            Sets this level's l_max (smaller FFT buffers at depth) and, when
            scale_omega_by_pool is on, scales kernel_omega_0 by 1/factor. A stage
            `factor`x deeper runs on a `factor`x shorter sequence, so its FlexConv
            kernel grid (train_length) and Nyquist budget are `factor`x smaller;
            omega_0/factor (== omega_0 * kernel_size_l/kernel_size_0) makes the
            Gabor centers track each stage's Nyquist, keeping a constant init
            margin so the anti-aliasing regularizer doesn't fight deep stages.
            No-op (returns base unchanged) when neither adjustment applies."""
            needs_omega = scale_omega_by_pool and factor != 1 and 'kernel_omega_0' in base
            needs_lmax = l_max_val is not None
            if not (needs_omega or needs_lmax):
                return base
            c = base.copy()
            if needs_lmax:
                c['l_max'] = l_max_val
            if needs_omega:
                c['kernel_omega_0'] = base['kernel_omega_0'] / float(factor)
            return c

        # Down blocks — track effective l_max per level so deeper layers use smaller FFT buffers
        d_layers = []
        current_l_max = layer_cfg.get('l_max', None)
        cum = 1  # cumulative pool (downsample) factor at the current level
        for p in pool:
            # Per-level config: correct l_max, plus per-stage omega_0 scaling.
            level_layer_cfg = _level_cfg(layer_cfg, current_l_max, cum)

            for i in range(n_layers):
                d_layers.append(_residual(H, i+1, level_layer_cfg))
                if ff > 0: d_layers.append(_residual(H, i+1, ff_cfg))

            # Add sequence downsampling and feature expanding
            d_pool = utils.instantiate(down_registry, pool_mode, H, stride=p, expand=expand, transposed=self.transposed)
            d_layers.append(d_pool)
            H *= expand
            if current_l_max is not None:
                current_l_max = current_l_max // p
            cum *= p
        self.d_layers = nn.ModuleList(d_layers)

        # Center block — deepest resolution (cum == prod(pool)); use l_max after
        # all pooling stages and scale omega_0 by the full cumulative factor.
        center_l_max = current_l_max if 'l_max' in center_layer_cfg else None
        center_layer_cfg = _level_cfg(center_layer_cfg, center_l_max, cum)
        c_layers = [ ]
        for i in range(n_layers):
            c_layers.append(_residual(H, i+1, center_layer_cfg))
            if cff > 0: c_layers.append(_residual(H, i+1, ff_cfg))
        self.c_layers = nn.ModuleList(c_layers)

        # Optional tokenizer at the encoder→bottleneck interface, operating on
        # the bottleneck-sized tensor at H = d_model * expand^len(pool).
        if tokenizer is not None:
            tok_cfg = tokenizer.copy() if hasattr(tokenizer, 'copy') else dict(tokenizer)
            tok_cfg['transposed'] = self.transposed
            self.tokenizer = utils.instantiate(registry.layer, tok_cfg, H)
        else:
            self.tokenizer = None

        # Up blocks
        if not self.encoder_only:
            u_layers = []
            for p in pool[::-1]:
                H //= expand
                u_pool = utils.instantiate(up_registry, pool_mode, H*expand, stride=p, expand=expand, causal=True, transposed=self.transposed)
                u_layers.append(u_pool)

                cum //= p  # resolution restored by this UpPool
                up_layer_cfg = _level_cfg(layer_cfg, None, cum)
                for i in range(n_layers):
                    u_layers.append(_residual(H, i+1, up_layer_cfg))
                    if ff > 0: u_layers.append(_residual(H, i+1, ff_cfg))
            self.u_layers = nn.ModuleList(u_layers)
            assert H == d_model
        else:
            self.u_layers = nn.ModuleList([])
            # H stays at d_model * expand^len(pool) (the bottleneck dimension)

        self._d_output = H
        self.norm = nn.LayerNorm(H)
        self.aux_loss_weight = aux_loss_weight
        if aux_loss_weight > 0:
            self.aux_head = nn.Linear(H, n_classes)
            self._bottleneck_feat = None

    @property
    def d_output(self):
        return self._d_output

    def forward(self, x, state=None, **kwargs):
        """
        input: (batch, length, d_input)
        output: (batch, length, d_output)
        """
        if self.transposed: x = x.transpose(1, 2)

        # Down blocks — only save skip connections at pool boundaries
        outputs = []
        for layer in self.d_layers:
            if not isinstance(layer, SequenceResidualBlock):
                # Pool layer: save x before downsampling for skip connection
                outputs.append(x)
            x, _ = layer(x)

        # Tokenizer at encoder→bottleneck interface (optional). When present,
        # the tokenized x becomes the new bottleneck input — used both for the
        # UNet center-block residual save and as input to c_layers.
        if self.tokenizer is not None:
            x, _ = self.tokenizer(x)

        # Center block
        outputs.append(x)
        for layer in self.c_layers:
            x, _ = layer(x)
        x = x + outputs.pop()

        if not self.encoder_only:
            # Up blocks — only add skip connections after pool (upsample) layers
            for layer in self.u_layers:
                x, _ = layer(x)
                if not isinstance(layer, SequenceResidualBlock):
                    # Pool layer: add skip connection from corresponding down-path level
                    x = x + outputs.pop()

        # feature projection
        if self.transposed: x = x.transpose(1, 2) # (batch, length, d_output)
        x = self.norm(x)

        if self.aux_loss_weight > 0:
            self._bottleneck_feat = x  # (B, L_center, H_bottleneck) — full sequence, no pooling

        return x, None # required to return a state

    def default_state(self, *args, **kwargs):
        """ x: (batch) """
        layers = list(self.d_layers) + list(self.c_layers) + list(self.u_layers)
        return [layer.default_state(*args, **kwargs) for layer in layers]

    def step(self, x, state, **kwargs):
        """
        input: (batch, d_input)
        output: (batch, d_output)
        """
        # States will be popped in reverse order for convenience
        state = state[::-1]

        # Down blocks
        outputs = [] # Store all layers for SequenceUNet structure
        next_state = []
        for layer in self.d_layers:
            outputs.append(x)
            x, _next_state = layer.step(x, state=state.pop(), **kwargs)
            next_state.append(_next_state)
            if x is None: break

        # Center block
        if x is None:
            # Skip computations since we've downsized
            skipped = len(self.d_layers) - len(outputs)
            for _ in range(skipped+len(self.c_layers)+skipped):
                next_state.append(state.pop())
            u_layers = list(self.u_layers)[skipped:]
        else:
            outputs.append(x)
            for layer in self.c_layers:
                x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                next_state.append(_next_state)
            x = x + outputs.pop()
            u_layers = self.u_layers

        if not self.encoder_only:
            for layer in u_layers:
                x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                next_state.append(_next_state)
                x = x + outputs.pop()

        # feature projection
        x = self.norm(x)
        return x, next_state
