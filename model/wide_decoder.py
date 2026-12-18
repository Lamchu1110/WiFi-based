"""Wider LayerNorm-stabilized pose decoder for ST-HPE v7/v8.

Replaces the 32-unit BatchNorm bottleneck only in improved variants while
leaving upstream model/utils/regression.py completely untouched for original.
"""
import math
import torch
from torch import nn

from .tcn_block import PoseEmbeddingRefiner, TemporalSelfAttentionBlock

_SKELETON_BONES = {
    'wipose': (
        18,
        [(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),(1,8),(8,9),
         (9,10),(1,11),(11,12),(12,13),(1,0),(0,14),(14,16),(0,15),(15,17)],
    ),
    'mmfi': (
        17,
        [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),
         (8,9),(9,10),(8,11),(11,12),(12,13),(8,14),(14,15),(15,16)],
    ),
}


class SkeletonCouplingHead(nn.Module):
    """Lightweight anatomical skeleton graph residual head predicting delta coordinates [N, J*D].

    Uses fixed normalized anatomical bone adjacency plus a zero-initialized symmetric
    learnable adjacency residual, and a zero-initialized coordinate projection so the
    decoder begins from its exact linear fc3 prediction.
    """
    def __init__(self, embed_dim, dataset, coords=2, joint_dim=24, negative_slope=0.1,
                 zero_init_output=True, num_layers=1):
        super().__init__()
        if dataset not in _SKELETON_BONES:
            raise ValueError(f"Unsupported skeleton dataset: {dataset}")
        if coords not in (2, 3) or joint_dim < 4 or int(num_layers) < 1:
            raise ValueError("coords must be 2 or 3, joint_dim >= 4, and num_layers >= 1")
        joints, bones = _SKELETON_BONES[dataset]
        self.joints = int(joints)
        self.coords = int(coords)
        self.joint_dim = int(joint_dim)
        self.num_layers = int(num_layers)
        adj = torch.eye(self.joints, dtype=torch.float32)
        for u, v in bones:
            adj[u, v] = 1.0
            adj[v, u] = 1.0
        deg_inv_sqrt = adj.sum(dim=1).pow(-0.5)
        norm_adj = deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :]
        self.register_buffer("base_adj", norm_adj)
        self.delta_adj = nn.Parameter(torch.zeros(self.joints, self.joints))
        self.joint_proj = nn.Linear(int(embed_dim), self.joints * self.joint_dim)
        self.norm1 = nn.LayerNorm(self.joint_dim)
        self.act1 = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.gcn_linear = nn.Linear(self.joint_dim, self.joint_dim)
        self.norm2 = nn.LayerNorm(self.joint_dim)
        self.act2 = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.extra_gcn = nn.ModuleList([
            nn.ModuleDict({
                "linear": nn.Linear(self.joint_dim, self.joint_dim),
                "norm": nn.LayerNorm(self.joint_dim),
                "act": nn.LeakyReLU(negative_slope=float(negative_slope)),
            })
            for _ in range(self.num_layers - 1)
        ])
        self.out_proj = nn.Linear(self.joint_dim, self.coords)
        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        batch = x.shape[0]
        h = self.joint_proj(x).reshape(batch, self.joints, self.joint_dim)
        h = self.act1(self.norm1(h))
        adj = self.base_adj + 0.5 * (self.delta_adj + self.delta_adj.transpose(0, 1))
        if self.num_layers == 1:
            # Preserve exact v8 WiPose single-hop behavior bit-for-bit.
            h = torch.einsum("ij,njc->nic", adj, h)
            h = self.act2(self.norm2(self.gcn_linear(h)))
        else:
            # Multi-hop residual anatomical message passing (prevents over-smoothing in 3D).
            h = h + self.act2(self.norm2(self.gcn_linear(torch.einsum("ij,njc->nic", adj, h))))
            for layer in self.extra_gcn:
                h = h + layer["act"](layer["norm"](layer["linear"](torch.einsum("ij,njc->nic", adj, h))))
        return self.out_proj(h).reshape(batch, self.joints * self.coords)


class WideStabilizedDecoder(nn.Module):
    """in_dim -> H (LN + LeakyReLU + Dropout) -> H (LN + LeakyReLU) -> [Temporal] -> out_dim (+ [SkeletonGCN]).

    - Removes the 32-dim rank bottleneck (essential for 51-dim MM-Fi 3D poses).
    - Replaces BatchNorm1d with LayerNorm to eliminate train/eval statistics drift.
    - Removes Dropout immediately prior to the linear coordinate projection (fc3).
    - Initializes fc1/norm1/fc2/norm2/fc3 BEFORE optional temporal/skeleton modules so
      non-temporal and temporal ablations share bit-identical backbone+decoder init.
    - Exposes fc1, relu (FC1 activation only), and fc3 for DecoderHealthTracker.
    """
    def __init__(self, input_dim, output_dim, hidden_dim=128, negative_slope=0.1,
                 dropout=0.1, use_temporal_refiner=False, temporal_padding_mode='zeros',
                 use_temporal_attention=False, attention_heads=4,
                 skeleton_dataset=None, skeleton_coords=2, skeleton_joint_dim=24,
                 temporal_dilations=(1, 2), attention_max_rel_pos=16, skeleton_num_layers=1):
        super().__init__()
        if input_dim < 1 or output_dim < 1 or hidden_dim < 1:
            raise ValueError("Decoder dimensions must be positive")
        if not math.isfinite(negative_slope) or not (0.0 < negative_slope < 1.0):
            raise ValueError("negative_slope must be finite and in (0, 1)")
        if not math.isfinite(dropout) or not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must be finite and in [0, 1)")
        if temporal_padding_mode not in ('zeros', 'replicate'):
            raise ValueError("temporal_padding_mode must be zeros or replicate")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.temporal_padding_mode = temporal_padding_mode
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.norm1 = nn.LayerNorm(self.hidden_dim)
        # Named `relu` strictly for FC1 activation so DecoderHealthTracker hooks FC1 only.
        self.relu = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.dropout = nn.Dropout(p=float(dropout))
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.norm2 = nn.LayerNorm(self.hidden_dim)
        self.act2 = nn.LeakyReLU(negative_slope=float(negative_slope))
        self.fc3 = nn.Linear(self.hidden_dim, self.output_dim)
        # Created after fc1..fc3 so non-temporal and temporal ablations share identical fc1..fc3 init.
        self.temporal_attn = (
            TemporalSelfAttentionBlock(self.hidden_dim, num_heads=int(attention_heads),
                                       max_rel_pos=int(attention_max_rel_pos),
                                       zero_init_output=True)
            if use_temporal_attention else None
        )
        self.temporal_refiner = (
            PoseEmbeddingRefiner(self.hidden_dim, mid_channels=max(16, self.hidden_dim // 2),
                                 dilations=tuple(int(d) for d in temporal_dilations),
                                 zero_init_output=True,
                                 padding_mode=temporal_padding_mode)
            if use_temporal_refiner else None
        )
        self.skeleton_head = (
            SkeletonCouplingHead(self.hidden_dim, skeleton_dataset, coords=int(skeleton_coords),
                                 joint_dim=int(skeleton_joint_dim), negative_slope=float(negative_slope),
                                 zero_init_output=True, num_layers=int(skeleton_num_layers))
            if skeleton_dataset is not None else None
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
        if self.temporal_attn is not None or self.temporal_refiner is not None:
            min_w = 1 if self.temporal_padding_mode == 'replicate' else 2
            if sequence_shape is None or sequence_shape[1] < min_w:
                raise ValueError(f"WideStabilizedDecoder temporal modules require ordered [B,W] windows with W>={min_w}")
            batch, width = sequence_shape
            seq = x.reshape(batch, width, self.hidden_dim).transpose(1, 2)
            if self.temporal_attn is not None:
                seq = self.temporal_attn(seq)
            if self.temporal_refiner is not None:
                seq = self.temporal_refiner(seq)
            x = seq.transpose(1, 2).reshape(batch * width, self.hidden_dim)
        out = self.fc3(x)
        if self.skeleton_head is not None:
            out = out + self.skeleton_head(x)
        return out
