"""Wider LayerNorm-stabilized pose decoder for ST-HPE v7.

Replaces the 32-unit BatchNorm bottleneck only in improved variants while
leaving upstream model/utils/regression.py completely untouched for original.
"""
import math
from torch import nn

from .tcn_block import PoseEmbeddingRefiner


class WideStabilizedDecoder(nn.Module):
    """in_dim -> H (LN + LeakyReLU + Dropout) -> H (LN + LeakyReLU) -> [TemporalRefiner] -> out_dim.

    - Removes the 32-dim rank bottleneck (essential for 51-dim MM-Fi 3D poses).
    - Replaces BatchNorm1d with LayerNorm to eliminate train/eval statistics drift.
    - Removes Dropout immediately prior to the linear coordinate projection (fc3).
    - Initializes fc1/norm1/fc2/norm2/fc3 BEFORE optional temporal_refiner so
      non-temporal (v7_dsk_dec) and temporal (v7_tcn/v7_full) ablations share
      bit-identical backbone+decoder initialization under the same seed.
    - Exposes fc1, relu (FC1 activation only), and fc3 for DecoderHealthTracker.
    """
    def __init__(self, input_dim, output_dim, hidden_dim=128, negative_slope=0.1,
                 dropout=0.1, use_temporal_refiner=False):
        super().__init__()
        if input_dim < 1 or output_dim < 1 or hidden_dim < 1:
            raise ValueError("Decoder dimensions must be positive")
        if not math.isfinite(negative_slope) or not (0.0 < negative_slope < 1.0):
            raise ValueError("negative_slope must be finite and in (0, 1)")
        if not math.isfinite(dropout) or not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be finite and in [0, 1)")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        # Named `relu` strictly for FC1 activation so DecoderHealthTracker hooks FC1 only.
        self.relu = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.dropout = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.act2 = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.fc3 = nn.Linear(self.hidden_dim, self.output_dim)
        # Created last so non-temporal and temporal v7 variants keep identical fc1..fc3 init.
        self.temporal_refiner = (
            PoseEmbeddingRefiner(self.hidden_dim, mid_channels=max(16, self.hidden_dim // 2),
                                 dilations=(1, 2), zero_init_output=True)
            if use_temporal_refiner else None
        )

    def forward(self, x, sequence_shape=None):
        x = x.reshape(x.size(0), -1)
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.act2(x)
        if self.temporal_refiner is not None:
            if sequence_shape is None or sequence_shape[1] < 2:
                raise ValueError("WideStabilizedDecoder temporal_refiner requires ordered [B,W] windows with W>=2")
            batch, width = sequence_shape
            seq = x.reshape(batch, width, self.hidden_dim).transpose(1, 2)
            seq = self.temporal_refiner(seq)
            x = seq.transpose(1, 2).reshape(batch * width, self.hidden_dim)
        return self.fc3(x)
