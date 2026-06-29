# Source: adapted from the s4-main repository (SaShiMi; Goel et al., 2022); modified for this thesis.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.sequence.base import SequenceModule
from src.models.sequence.modules.pool import DownPool, UpPool
from src.models.sequence.backbones.block import SequenceResidualBlock


class Sashimi(SequenceModule):
    def __init__(
        self,
        d_model,
        n_layers,
        pool=[],
        expand=1,
        ff=2,
        prenorm=False,
        dropout=0.0,
        dropres=0.0,
        layer=None,
        center_layer=None,
        residual=None,
        norm=None,
        initializer=None,
        transposed=True,
        interp=0,
        act_pool=None,
        encoder_only=False,
    ):
        super().__init__()

        self.d_model = d_model
        H = d_model

        self.interp = interp
        self.transposed = transposed
        self.encoder_only = encoder_only

        # Layer arguments
        layer_cfg = layer.copy()
        layer_cfg['dropout'] = dropout
        layer_cfg['transposed'] = self.transposed
        layer_cfg['initializer'] = initializer

        center_layer_cfg = center_layer if center_layer is not None else layer_cfg.copy()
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

        if self.encoder_only:
            # Encoder-only: S4+FFN layers BEFORE each DownPool, no up-path
            d_layers = []
            for p in pool:
                for i in range(n_layers):
                    d_layers.append(_residual(H, i+1, layer_cfg))
                    if ff > 0: d_layers.append(_residual(H, i+1, ff_cfg))
                d_layers.append(DownPool(H, H*expand, stride=p, transposed=self.transposed, activation=act_pool))
                H *= expand
            self.d_layers = nn.ModuleList(d_layers)

            # Center block
            c_layers = []
            for i in range(n_layers):
                c_layers.append(_residual(H, i+1, center_layer_cfg))
                if ff > 0: c_layers.append(_residual(H, i+1, ff_cfg))
            self.c_layers = nn.ModuleList(c_layers)

            # No up-path
            self.u_layers = nn.ModuleList([])

            # H stays at bottleneck dimension: d_model * expand^len(pool)
            self._d_output = H
            self.norm = nn.LayerNorm(H)
        else:
            # Original SaShiMi: only DownPool in down-path, S4+FFN in up-path
            d_layers = []
            for p in pool:
                d_layers.append(DownPool(H, H*expand, stride=p, transposed=self.transposed, activation=act_pool))
                H *= expand
            self.d_layers = nn.ModuleList(d_layers)

            # Center block
            c_layers = []
            for i in range(n_layers):
                c_layers.append(_residual(H, i+1, center_layer_cfg))
                if ff > 0: c_layers.append(_residual(H, i+1, ff_cfg))
            self.c_layers = nn.ModuleList(c_layers)

            # Up blocks
            u_layers = []
            for p in pool[::-1]:
                block = []
                H //= expand
                block.append(UpPool(H*expand, H, stride=p, transposed=self.transposed, activation=act_pool))

                for i in range(n_layers):
                    block.append(_residual(H, i+1, layer_cfg))
                    if ff > 0: block.append(_residual(H, i+1, ff_cfg))

                u_layers.append(nn.ModuleList(block))

            self.u_layers = nn.ModuleList(u_layers)

            assert H == d_model
            self._d_output = H
            self.norm = nn.LayerNorm(H)

        if interp > 0:
            interp_layers = []
            assert interp % 2 == 0
            for i in range(int(math.log2(interp))):
                block = []
                for j in range(2):
                    block.append(_residual(H, i+1, layer_cfg))
                    if ff > 0: block.append(_residual(H, i+1, ff_cfg))

                interp_layers.append(nn.ModuleList(block))

            self.interp_layers = nn.ModuleList(interp_layers)

    @property
    def d_output(self):
        return self._d_output

    def forward(self, x, state=None, **kwargs):
        """
        input: (batch, length, d_input)
        output: (batch, length, d_output)
        """
        if self.interp > 0:
            # Interpolation will be used to reconstruct "missing" frames
            # Subsample the input sequence and run the SNet on that
            x_all = x
            x = x[:, ::self.interp, :]

            y = torch.zeros_like(x_all)
            # Run the interpolating layers
            interp_level = self.interp
            for block in self.interp_layers:
                # Pad to the right and discard the output of the first input
                # (creates dependence on the next time step for interpolation)
                z = x_all[:, ::interp_level, :]
                if self.transposed: z = z.transpose(1, 2)
                for layer in block:
                    z, _ = layer(z)

                z = F.pad(z[:, :, 1:], (0, 1), mode='replicate')
                if self.transposed: z = z.transpose(1, 2)
                y[:, interp_level//2 - 1::interp_level, :] += z
                interp_level = int(interp_level // 2)

        if self.transposed: x = x.transpose(1, 2)

        if self.encoder_only:
            # Down blocks with S4+FFN layers, skip connections at pool boundaries
            for layer in self.d_layers:
                x, _ = layer(x)

            # Center block with residual skip
            z = x
            for layer in self.c_layers:
                x, _ = layer(x)
            x = x + z
        else:
            # Original SaShiMi forward
            outputs = []
            outputs.append(x)
            for layer in self.d_layers:
                x, _ = layer(x)
                outputs.append(x)

            # Center block
            for layer in self.c_layers:
                x, _ = layer(x)
            x = x + outputs.pop() # add a skip connection to the last output of the down block

            for block in self.u_layers:
                for layer in block:
                    x, _ = layer(x)
                    if isinstance(layer, UpPool):
                        # Before modeling layer in the block
                        x = x + outputs.pop()
                        outputs.append(x)
                x = x + outputs.pop() # add a skip connection from the input of the modeling part of this up block

        # feature projection
        if self.transposed: x = x.transpose(1, 2) # (batch, length, d_output)
        x = self.norm(x)

        if self.interp > 0:
            y[:, self.interp - 1::self.interp, :] = x
            x = y

        return x, None # required to return a state

    def default_state(self, *args, **kwargs):
        """ x: (batch) """
        layers = list(self.d_layers) + list(self.c_layers) + [layer for block in self.u_layers for layer in block]
        return [layer.default_state(*args, **kwargs) for layer in layers]

    def step(self, x, state, **kwargs):
        """
        input: (batch, d_input)
        output: (batch, d_output)
        """
        # States will be popped in reverse order for convenience
        state = state[::-1]
        next_state = []

        if self.encoder_only:
            # Down blocks (S4+FFN + DownPool)
            for layer in self.d_layers:
                x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                next_state.append(_next_state)
                if x is None: break

            # Center block
            if x is not None:
                z = x
                for layer in self.c_layers:
                    x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                    next_state.append(_next_state)
                x = x + z
        else:
            # Original SaShiMi step
            outputs = []
            for layer in self.d_layers:
                outputs.append(x)
                x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                next_state.append(_next_state)
                if x is None: break

            # Center block
            if x is None:
                skipped = len(self.d_layers) - len(outputs)
                for _ in range(skipped + len(self.c_layers)):
                    next_state.append(state.pop())
                for i in range(skipped):
                    for _ in range(len(self.u_layers[i])):
                        next_state.append(state.pop())
                u_layers = list(self.u_layers)[skipped:]
            else:
                outputs.append(x)
                for layer in self.c_layers:
                    x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                    next_state.append(_next_state)
                x = x + outputs.pop()
                u_layers = self.u_layers

            for block in u_layers:
                for layer in block:
                    x, _next_state = layer.step(x, state=state.pop(), **kwargs)
                    next_state.append(_next_state)
                    if isinstance(layer, UpPool):
                        x = x + outputs.pop()
                        outputs.append(x)
                x = x + outputs.pop()

        # feature projection
        x = self.norm(x)
        return x, next_state
