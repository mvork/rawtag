# Source: adapted from the sota-music-tagging-models repository (Lee et al., 2018; Hu et al., 2018); modified for this thesis.
"""SampleCNN with Squeeze-and-Excitation + Residual (Kim et al. 2018).

Port of the SampleCNNSE model from sota-music-tagging-models, adapted to the
rawtag SequenceModule interface so that it can be used as a drop-in backbone
inside the standard train.py pipeline (encoder -> model -> decoder).

Original architecture: 11-layer stride-3 1D CNN operating on raw audio.
With the default `kernel_size=3, stride=3` first layer and eight `pool=3`
blocks, the effective receptive field consumes exactly 3**10 = 59049 samples,
so the input sequence length must be 59049 (e.g. 29.1 kHz -> ~2s, or 22.05 kHz
-> ~2.68s).  After all 11 layers the temporal dimension collapses to length 1,
which is then pooled/flattened by the decoder.

Expected input shape is (B, L, 1) — the rawtag standard "batch first, channel
last" layout — and output shape is (B, 1, c3) where c3 is the final channel
width.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.sequence.base import SequenceModule


class ResSE1d(nn.Module):
    """1D residual block with Squeeze-and-Excitation (Kim et al. 2018).

    Faithful port of sota-music-tagging-models / training / modules.py:ResSE_1d.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        pooling: int = 3,
    ):
        super().__init__()
        padding = kernel_size // 2

        # main path
        self.conv_1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding
        )
        self.bn_1 = nn.BatchNorm1d(out_channels)
        self.conv_2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding
        )
        self.bn_2 = nn.BatchNorm1d(out_channels)

        # squeeze & excitation
        self.dense1 = nn.Linear(out_channels, out_channels)
        self.dense2 = nn.Linear(out_channels, out_channels)

        # residual shortcut (only when shape changes)
        self.diff = (stride != 1) or (in_channels != out_channels)
        if self.diff:
            self.conv_3 = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
            )
            self.bn_3 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.mp = nn.MaxPool1d(pooling) if pooling > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # main path
        out = self.bn_2(self.conv_2(self.relu(self.bn_1(self.conv_1(x)))))

        # squeeze & excitation
        se_out = F.adaptive_avg_pool1d(out, 1).squeeze(-1)   # (B, C)
        se_out = self.relu(self.dense1(se_out))
        se_out = self.sigmoid(self.dense2(se_out))
        out = out * se_out.unsqueeze(-1)                     # (B, C, L)

        # residual
        if self.diff:
            x = self.bn_3(self.conv_3(x))
        out = x + out
        out = self.mp(self.relu(out))
        return out


class SampleCNNSE(SequenceModule):
    """11-layer SampleCNN+SE backbone wrapped as a SequenceModule.

    Input:  (B, L, d_model=1) with L = 59049
    Output: (B, 1, d_output=c3) — time dimension collapsed by the CNN stack

    Channel widths default to c1=42, c2=84, c3=168 which places the backbone
    (plus a matching Linear->BN->ReLU->Dropout->Linear head with 50 classes)
    at ~760K parameters, safely under the 800K budget used by the other
    flat/hierarchical MTAT baselines in this repository.  Use c1=128, c2=256,
    c3=512 to reproduce the original ~7M parameter model from Kim et al. 2018.
    """

    def __init__(
        self,
        d_model: int = 1,
        c1: int = 42,
        c2: int = 84,
        c3: int = 168,
        transposed: bool = False,
        **kwargs,
    ):
        super().__init__()
        self._d_model = d_model
        self._d_output = c3
        self.transposed = transposed
        # Accept and ignore any additional kwargs Hydra may leak in
        # (e.g. dropout defaults from shared block configs).

        # Exact layer schedule from SampleCNNSE(n_class=50) in
        # sota-music-tagging-models / training / model.py.
        self.layer1 = ResSE1d(d_model, c1, kernel_size=3, stride=3, pooling=1)
        self.layer2 = ResSE1d(c1, c1, kernel_size=3, stride=1, pooling=3)
        self.layer3 = ResSE1d(c1, c1, kernel_size=3, stride=1, pooling=3)
        self.layer4 = ResSE1d(c1, c2, kernel_size=3, stride=1, pooling=3)
        self.layer5 = ResSE1d(c2, c2, kernel_size=3, stride=1, pooling=3)
        self.layer6 = ResSE1d(c2, c2, kernel_size=3, stride=1, pooling=3)
        self.layer7 = ResSE1d(c2, c2, kernel_size=3, stride=1, pooling=3)
        self.layer8 = ResSE1d(c2, c2, kernel_size=3, stride=1, pooling=3)
        self.layer9 = ResSE1d(c2, c2, kernel_size=3, stride=1, pooling=3)
        self.layer10 = ResSE1d(c2, c3, kernel_size=3, stride=1, pooling=3)
        self.layer11 = ResSE1d(c3, c3, kernel_size=1, stride=1, pooling=1)

    @property
    def d_model(self):
        return self._d_model

    @property
    def d_output(self):
        return self._d_output

    def default_state(self, *batch_shape, device=None):
        return None

    def forward(self, x, state=None, **kwargs):
        # (B, L, d_model) -> (B, d_model, L)
        x = x.transpose(1, 2)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.layer8(x)
        x = self.layer9(x)
        x = self.layer10(x)
        x = self.layer11(x)

        # (B, c3, L_out) -> (B, L_out, c3)
        x = x.transpose(1, 2)
        return x, None

    def step(self, x, state=None, **kwargs):
        raise NotImplementedError(
            "SampleCNNSE is a fixed-length CNN backbone and does not support "
            "recurrent step() calls."
        )
