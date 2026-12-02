"""Lightweight temporal convolutions preserving the input time axis."""
import torch
from torch import nn


def _group_norm_groups(channels, max_groups=8):
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class MultiScaleDilatedTCN(nn.Module):
    def __init__(self, channels, mid_channels=None, zero_init_output=False):
        super().__init__()
        # 320 channels for MM-Fi / 160 for WiPose: about 0.25M extra
        # parameters including the XYZ decoder, for either backbone.
        mid_channels = mid_channels if mid_channels is not None else max(1, 40960 // channels)
        if channels < 1 or mid_channels < 1:
            raise ValueError("Channel counts must be positive")
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=d, dilation=d,
                          groups=channels, bias=False),
                nn.Conv1d(channels, mid_channels, 1, bias=False),
            ) for d in (1, 2, 4)
        ])
        self.fusion = nn.Sequential(
            nn.BatchNorm1d(3 * mid_channels), nn.GELU(),
            nn.Conv1d(3 * mid_channels, channels, 1),
        )
        if zero_init_output:
            # Start from the same backbone. The projection learns first;
            # branch gradients follow once the projection is nonzero.
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        return x + self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))


class PoseMultiScaleTCNv7(nn.Module):
    """GroupNorm multi-scale pose-axis TCN matched to short ordered windows (W=8).

    Uses dilations (1, 2) (receptive fields 3 and 5) to avoid excessive zero-padding
    at d=4 on W=8, replaces BatchNorm1d with GroupNorm for small window batches, and
    zero-initializes the output projection for clean residual identity startup.
    """
    def __init__(self, channels, mid_channels=128, dilations=(1, 2), zero_init_output=True):
        super().__init__()
        if channels < 1 or mid_channels < 1 or not dilations:
            raise ValueError("Positive channels, mid_channels, and non-empty dilations required")
        self.dilations = tuple(int(d) for d in dilations)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=d, dilation=d,
                          groups=channels, bias=False),
                nn.Conv1d(channels, mid_channels, 1, bias=False),
            ) for d in self.dilations
        ])
        fused = len(self.dilations) * mid_channels
        self.fusion = nn.Sequential(
            nn.GroupNorm(_group_norm_groups(fused), fused),
            nn.GELU(),
            nn.Conv1d(fused, channels, 1),
        )
        if zero_init_output:
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        return x + self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))


class PoseEmbeddingRefiner(nn.Module):
    """Lightweight residual temporal refiner operating on decoder pose embeddings [B, H, W].

    Placed immediately before the final coordinate projection (fc3) so frame-to-frame
    pose dynamics are refined directly in the low-dimensional pose embedding space
    before predicting joint coordinates.
    """
    def __init__(self, embed_dim=128, mid_channels=None, dilations=(1, 2),
                 zero_init_output=True, padding_mode='zeros'):
        super().__init__()
        mid_channels = mid_channels if mid_channels is not None else max(16, embed_dim // 2)
        if embed_dim < 1 or mid_channels < 1 or not dilations:
            raise ValueError("Positive embed_dim, mid_channels, and non-empty dilations required")
        if padding_mode not in ('zeros', 'replicate'):
            raise ValueError("padding_mode must be zeros or replicate")
        self.dilations = tuple(int(d) for d in dilations)
        self.padding_mode = padding_mode
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(embed_dim, embed_dim, 3, padding=d, dilation=d,
                          groups=embed_dim, padding_mode=padding_mode, bias=False),
                nn.Conv1d(embed_dim, mid_channels, 1, bias=False),
            ) for d in self.dilations
        ])
        fused = len(self.dilations) * mid_channels
        self.fusion = nn.Sequential(
            nn.GroupNorm(_group_norm_groups(fused), fused),
            nn.GELU(),
            nn.Conv1d(fused, embed_dim, 1),
        )
        if zero_init_output:
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        return x + self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))


class PoseSubcarrierTCNv8(nn.Module):
    """Frequency-preserving multi-scale pose-axis TCN on [B, C, F, W].

    Unlike v7's global-averaged TCN, preserves every subcarrier position F while
    convolving along the ordered pose window W with replicate padding (supporting
    any length W>=1 without zero-padding distortion at window boundaries).
    """
    def __init__(self, channels, mid_channels=128, dilations=(1, 2),
                 zero_init_output=True, padding_mode='replicate'):
        super().__init__()
        if channels < 1 or mid_channels < 1 or not dilations:
            raise ValueError("Positive channels, mid_channels, and non-empty dilations required")
        if padding_mode not in ('zeros', 'replicate'):
            raise ValueError("padding_mode must be zeros or replicate")
        self.dilations = tuple(int(d) for d in dilations)
        self.padding_mode = padding_mode
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, (1, 3), padding=(0, d), dilation=(1, d),
                          groups=channels, padding_mode=padding_mode, bias=False),
                nn.Conv2d(channels, mid_channels, 1, bias=False),
            ) for d in self.dilations
        ])
        fused = len(self.dilations) * mid_channels
        self.fusion = nn.Sequential(
            nn.GroupNorm(_group_norm_groups(fused), fused),
            nn.GELU(),
            nn.Conv2d(fused, channels, 1),
        )
        if zero_init_output:
            nn.init.zeros_(self.fusion[-1].weight)
            nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[-1] < 1:
            raise ValueError("PoseSubcarrierTCNv8 requires [B, C, F, W] with W>=1")
        return x + self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))


class TemporalSelfAttentionBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention along ordered pose windows [B, H, W].

    Uses learned relative temporal position biases and a zero-initialized output
    projection so the block starts as an exact residual identity and works for
    any sequence length W>=1.
    """
    def __init__(self, embed_dim=160, num_heads=4, max_rel_pos=16,
                 attn_dropout=0.0, zero_init_output=True):
        super().__init__()
        if embed_dim < 1 or num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        if max_rel_pos < 1:
            raise ValueError("max_rel_pos must be positive")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.max_rel_pos = int(max_rel_pos)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.qkv = nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=True)
        self.rel_bias = nn.Parameter(torch.zeros(self.num_heads, 2 * self.max_rel_pos + 1))
        self.attn_drop = nn.Dropout(p=float(attn_dropout))
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        if zero_init_output:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        # x: [B, H, W]
        if x.ndim != 3 or x.shape[1] != self.embed_dim or x.shape[2] < 1:
            raise ValueError(f"Expected [B, {self.embed_dim}, W] with W>=1")
        batch, _, width = x.shape
        h = self.norm(x.transpose(1, 2))  # [B, W, H]
        qkv = self.qkv(h).reshape(batch, width, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, W, head_dim]
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, heads, W, W]
        pos = torch.arange(width, device=x.device)
        rel = (pos[:, None] - pos[None, :]).clamp(-self.max_rel_pos, self.max_rel_pos) + self.max_rel_pos
        scores = scores + self.rel_bias[:, rel].unsqueeze(0)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        context = torch.matmul(weights, v).transpose(1, 2).reshape(batch, width, self.embed_dim)
        delta = self.out_proj(context).transpose(1, 2)  # [B, H, W]
        return x + delta


class ShortGatedTCN(nn.Module):
    """CSI temporal adapter on [B,C,F,T], preserving frequency positions.

    Kernels span 3/5 time samples. A zero scalar gate starts at the backbone's
    exact identity; the nonzero random branch allows the gate to learn first.
    """
    def __init__(self, channels=64, mid_channels=32):
        super().__init__()
        if channels < 1 or mid_channels < 1:
            raise ValueError('Channel counts must be positive')
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, (1, 3), padding=(0, d),
                          dilation=(1, d), groups=channels, bias=False),
                nn.Conv2d(channels, mid_channels, 1, bias=False),
            ) for d in (1, 2)
        ])
        self.fusion = nn.Sequential(
            nn.GroupNorm(1, 2*mid_channels), nn.GELU(),
            nn.Conv2d(2*mid_channels, channels, 1),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        if x.ndim != 4 or x.shape[-1] < 2:
            raise ValueError('ShortGatedTCN requires [B,C,F,T] with T>=2')
        correction = self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))
        return x + self.alpha * correction


class ShortResidualTCN(nn.Module):
    """Identity-initialized early CSI adapter without a scalar gradient gate.

    The output projection starts at zero. It receives gradients immediately;
    temporal trunk gradients start after that projection becomes nonzero.
    This is an experimental alternative, not a claim of improved accuracy.
    """
    def __init__(self, channels=64, mid_channels=32):
        super().__init__()
        if channels < 1 or mid_channels < 1:
            raise ValueError('Channel counts must be positive')
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, (1, 3), padding=(0, d),
                          dilation=(1, d), groups=channels, bias=False),
                nn.Conv2d(channels, mid_channels, 1, bias=False),
            ) for d in (1, 2)
        ])
        self.fusion = nn.Sequential(
            nn.GroupNorm(1, 2*mid_channels), nn.GELU(),
            nn.Conv2d(2*mid_channels, channels, 1),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[-1] < 2:
            raise ValueError('ShortResidualTCN requires [B,C,F,T] with T>=2')
        return x + self.fusion(torch.cat([branch(x) for branch in self.branches], dim=1))
