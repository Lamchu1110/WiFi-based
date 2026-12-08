"""Contemporary SOTA WiFi-HPE baseline models for fair benchmarking against ST-DSKPose.

All 5 architectures are implemented in 100% pure PyTorch with zero extra external dependencies
(no torchvision, timm, einops, cv2, or torch_geometric) and zero edits to the 4 upstream
HPE-Li files (HPE_Wipose.py, HPE_no_denoiser.py, SKNet.py, regression.py).

Included SOTA baselines (supporting both WiPose [B, 9, 30, 5] -> [B, 18, 2] and
MM-Fi [B, 3, 114, 10] -> [B, 17, 3|2]):
  1. basic_cnn    — Basic CNN floor baseline (HPE-Li ECCV 2024, HPE_basic_cnn.py).
  2. metafi_pp    — MetaFi++ / WPFormer (Zhou et al., IEEE IoTJ 2023; ResNet-34 + ChannelTransformer).
  3. perunet      — PerUnet (Zhou et al., IEEE Sensors J. 2023; 4-stage deep U-Net + bottleneck attention).
  4. sknet_trans  — SKNet-Transformer (HPE-Li ECCV 2024, sknet_trans_wipose.py + ChanFreqTrans.py).
  5. dt_pose      — DT-Pose (2025; ViT MAE_Encoder + pose_prompt + 3-layer GraphConv + 3-layer Transformer).
"""
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .st_hpe import STHPE
from .utils.regression import regression

SOTA_ARCHS = ('basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose')


# ---------------------------------------------------------------------------
# Shared ChannelTransformer (adapted from HPE-Li ChanFreqTrans.py / MetaFi++)
# ---------------------------------------------------------------------------

class _ChannelEmbeddings(nn.Module):
    def __init__(self, img_size, in_channels, dropout_rate=0.1):
        super().__init__()
        n_patches = int(img_size[0]) * int(img_size[1])
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, in_channels))
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = x.flatten(2).transpose(-1, -2)  # [B, H*W, C]
        return self.dropout(x + self.position_embeddings)


class _Reconstruct2d(nn.Module):
    def __init__(self, in_channels, out_channels, img_size, kernel_size=1):
        super().__init__()
        padding = 1 if kernel_size == 3 else 0
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        b, _, hidden = x.size()
        h, w = self.img_size
        x = x.permute(0, 2, 1).contiguous().view(b, hidden, h, w)
        return self.activation(self.norm(self.conv(x)))


class _ChannelAttention(nn.Module):
    """Multi-head channel-wise self-attention matching MetaFi++ / HPE-Li ChannelTrans."""

    def __init__(self, channel_num, num_heads, dropout_rate=0.1):
        super().__init__()
        self.channel_num = int(channel_num)
        self.num_heads = int(num_heads)
        self.query_projs = nn.ModuleList([nn.Linear(channel_num, channel_num, bias=False) for _ in range(num_heads)])
        self.key_projs = nn.ModuleList([nn.Linear(channel_num, channel_num, bias=False) for _ in range(num_heads)])
        self.value_projs = nn.ModuleList([nn.Linear(channel_num, channel_num, bias=False) for _ in range(num_heads)])
        self.psi = nn.InstanceNorm2d(num_heads)
        self.softmax = nn.Softmax(dim=3)
        self.out_proj = nn.Linear(channel_num, channel_num, bias=False)
        self.attn_dropout = nn.Dropout(dropout_rate)
        self.proj_dropout = nn.Dropout(dropout_rate)

    def forward(self, emb):
        q = torch.stack([proj(emb) for proj in self.query_projs], dim=1)  # [B, H, N, C]
        k = torch.stack([proj(emb) for proj in self.key_projs], dim=1)
        v = torch.stack([proj(emb) for proj in self.value_projs], dim=1)

        scores = torch.matmul(q.transpose(-1, -2), k) / math.sqrt(self.channel_num)  # [B, H, C, C]
        probs = self.attn_dropout(self.softmax(self.psi(scores)))
        ctx = torch.matmul(probs, v.transpose(-1, -2))  # [B, H, C, N]
        ctx = ctx.permute(0, 3, 2, 1).contiguous().mean(dim=3)  # [B, N, C]
        return self.proj_dropout(self.out_proj(ctx))


class _ChannelMlp(nn.Module):
    def __init__(self, in_channel, mlp_channel, dropout_rate=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_channel, mlp_channel)
        self.fc2 = nn.Linear(mlp_channel, in_channel)
        self.act_fn = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.dropout(self.act_fn(self.fc1(x)))
        return self.dropout(self.fc2(x))


class _ChannelViTBlock(nn.Module):
    def __init__(self, channel_num, num_heads, expand_ratio=4):
        super().__init__()
        self.attn_norm = nn.LayerNorm(channel_num, eps=1e-6)
        self.channel_attn = _ChannelAttention(channel_num, num_heads)
        self.ffn_norm = nn.LayerNorm(channel_num, eps=1e-6)
        self.ffn = _ChannelMlp(channel_num, channel_num * expand_ratio)

    def forward(self, emb):
        emb = emb + self.channel_attn(self.attn_norm(emb))
        emb = emb + self.ffn(self.ffn_norm(emb))
        return emb


class ChannelTransformer(nn.Module):
    """Parameterized pure-PyTorch ChannelTransformer (MetaFi++ / SKNet-Transformer)."""

    def __init__(self, img_size, channel_num, num_layers=1, num_heads=3):
        super().__init__()
        self.embeddings = _ChannelEmbeddings(img_size=img_size, in_channels=channel_num)
        self.layers = nn.ModuleList([_ChannelViTBlock(channel_num, num_heads) for _ in range(num_layers)])
        self.encoder_norm = nn.LayerNorm(channel_num, eps=1e-6)
        self.reconstruct = _Reconstruct2d(channel_num, channel_num, img_size=img_size, kernel_size=1)

    def forward(self, en):
        emb = self.embeddings(en)
        for layer in self.layers:
            emb = layer(emb)
        emb = self.encoder_norm(emb)
        return self.reconstruct(emb) + en


# ---------------------------------------------------------------------------
# 1. Basic CNN Floor Baseline (HPE-Li ECCV 2024, model/HPE_basic_cnn.py)
# ---------------------------------------------------------------------------

class BasicCNNPose(nn.Module):
    """Basic single-stage 7x7 CNN + AvgPool + HPE-Li regression head (floor baseline)."""

    def __init__(self, dataset='wipose', direct_3d=False):
        super().__init__()
        self.dataset = dataset
        self.joints = 17 if dataset == 'mmfi' else 18
        self.coords = 3 if direct_3d else 2
        in_ch = 3 if dataset == 'mmfi' else 9
        # MM-Fi [3, 114, 10] matches HPE_basic_cnn.py verbatim (padding=0 -> 64*27*1=1728).
        # WiPose [9, 30, 5] has width 5 < 7, so padding=3 preserves spatial dims (-> 64*7*1=448).
        pad = 0 if dataset == 'mmfi' else 3
        flat_dim = 1728 if dataset == 'mmfi' else 448
        self.cnn1 = nn.Conv2d(in_channels=in_ch, out_channels=64, kernel_size=7, stride=1, padding=pad)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool2d((2, 2))
        self.regression = regression(input_dim=flat_dim, output_dim=self.joints * self.coords, hidden_dim=32)

    def forward(self, x):
        b = x.shape[0]
        x = self.pool(self.cnn1(x))
        x = self.pool(self.relu(self.bn(x)))
        x = self.regression(x)
        return x.reshape(b, self.joints, self.coords)


# ---------------------------------------------------------------------------
# 2. MetaFi++ / WPFormer (IEEE IoTJ 2023; ResNet-34 + ChannelTransformer)
# ---------------------------------------------------------------------------

class _ResNetBasicBlock(nn.Module):
    """Exact ResNet-34 BasicBlock in pure PyTorch (zero torchvision dependency)."""

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = None

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


def _make_resnet_layer(in_planes, planes, blocks, stride=1):
    layers = [_ResNetBasicBlock(in_planes, planes, stride=stride)]
    for _ in range(1, blocks):
        layers.append(_ResNetBasicBlock(planes, planes, stride=1))
    return nn.Sequential(*layers)


class MetaFiPlusPlus(nn.Module):
    """Faithful MetaFi++ (Zhou et al., IEEE IoTJ 2023; DT-Pose WiPose adaptation).

    Uses a shared from-scratch pure-PyTorch ResNet-34 backbone ([3, 4, 6, 3] BasicBlocks,
    zero torchvision/ImageNet dependency, zero unused layers) across the 3 TX antenna streams,
    concatenates stream embeddings along width into [B, 512, J, 12], refines via
    ChannelTransformer(512, layers=1, heads=3), and decodes to [B, J, D].
    """

    def __init__(self, dataset='wipose', direct_3d=False):
        super().__init__()
        self.dataset = dataset
        self.joints = 17 if dataset == 'mmfi' else 18
        self.coords = 3 if direct_3d else 2
        self.resize_hw = (8 * self.joints, 32)  # WiPose: (144, 32), MM-Fi: (136, 32)

        self.encoder_conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder_bn1 = nn.BatchNorm2d(64)
        self.encoder_relu = nn.ReLU(inplace=True)
        self.encoder_layer1 = _make_resnet_layer(64, 64, blocks=3, stride=1)
        self.encoder_layer2 = _make_resnet_layer(64, 128, blocks=4, stride=2)
        self.encoder_layer3 = _make_resnet_layer(128, 256, blocks=6, stride=2)
        self.encoder_layer4 = _make_resnet_layer(256, 512, blocks=3, stride=2)

        self.bn2 = nn.BatchNorm2d(512)
        self.tf = ChannelTransformer(
            img_size=(self.joints, 12),
            channel_num=512,
            num_layers=1,
            num_heads=3,
        )
        self.decode = nn.Sequential(
            nn.Conv2d(512, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, self.coords, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.coords),
            nn.ReLU(inplace=True),
        )
        self.avg_pool = nn.AvgPool2d((1, 12), stride=(1, 1))
        self.bn1 = nn.BatchNorm1d(self.coords)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _encode_stream(self, s):
        s = self.encoder_relu(self.encoder_bn1(self.encoder_conv1(s)))
        s = self.encoder_layer1(s)
        s = self.encoder_layer2(s)
        s = self.encoder_layer3(s)
        s = self.encoder_layer4(s)
        return s

    def forward(self, x):
        b = x.shape[0]
        if self.dataset == 'wipose':
            # [B, 9, 30, 5] -> 3 TX streams of [3 RX * 30 subcarriers, 5 packets]
            x = x.reshape(b, 3, 90, 5)
        streams = []
        for idx in range(3):
            s = F.interpolate(x[:, idx:idx + 1, :, :], size=self.resize_hw, mode='bilinear', align_corners=False)
            streams.append(self._encode_stream(s))
        feat = self.bn2(torch.cat(streams, dim=3))  # [B, 512, J, 12]
        feat = self.tf(feat)
        out = self.decode(feat)  # [B, D, J, 12]
        out = self.avg_pool(out).squeeze(dim=3)  # [B, D, J]
        out = self.bn1(out)
        return out.transpose(1, 2).contiguous()  # [B, J, D]


# ---------------------------------------------------------------------------
# 3. PerUnet (IEEE Sensors J. 2023; 4-Stage U-Net + Perceptual Bottleneck Attn)
# ---------------------------------------------------------------------------

class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _PerceptualBottleneckAttention(nn.Module):
    """Multi-head perceptual self-attention operating over U-Net bottleneck CSI tokens."""

    def __init__(self, channels=1024, inner_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(channels, inner_dim)
        self.norm1 = nn.LayerNorm(inner_dim)
        self.attn = nn.MultiheadAttention(inner_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(inner_dim)
        self.ffn = nn.Sequential(
            nn.Linear(inner_dim, inner_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim * 2, inner_dim),
            nn.Dropout(dropout),
        )
        self.out_proj = nn.Linear(inner_dim, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        z = self.in_proj(tokens)
        zn = self.norm1(z)
        attn_out, _ = self.attn(zn, zn, zn, need_weights=False)
        z = z + attn_out
        z = z + self.ffn(self.norm2(z))
        out = tokens + self.out_proj(z)
        return out.transpose(1, 2).contiguous().view(b, c, h, w)


class PerUnetPose(nn.Module):
    """PerUnet (Zhou et al., IEEE Sensors J. 2023; ~34M active params, matching HPE-Li Table 6).

    4-stage encoder-decoder U-Net (64->128->256->512->1024) with bottleneck perceptual
    multi-head attention and per-joint spatial regression head.
    """

    def __init__(self, dataset='wipose', direct_3d=False):
        super().__init__()
        self.dataset = dataset
        self.joints = 17 if dataset == 'mmfi' else 18
        self.coords = 3 if direct_3d else 2
        in_ch = 3 if dataset == 'mmfi' else 9
        self.grid_hw = (64, 32)  # Cleanly divisible by 2^4=16 -> bottleneck [4, 2] (8 tokens)

        self.enc1 = _DoubleConv(in_ch, 64)
        self.enc2 = _DoubleConv(64, 128)
        self.enc3 = _DoubleConv(128, 256)
        self.enc4 = _DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = _DoubleConv(512, 1024)
        self.bottleneck_attn = _PerceptualBottleneckAttention(1024, inner_dim=512, num_heads=8)

        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = _DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = _DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(128, 64)

        self.joint_maps = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, self.joints, kernel_size=1),
        )
        self.head_pool = nn.AvgPool2d(kernel_size=(4, 2))  # [B, J, 64, 32] -> [B, J, 16, 16]
        self.coord_head = nn.Linear(16 * 16, self.coords)

    def forward(self, x):
        x = F.interpolate(x, size=self.grid_hw, mode='bilinear', align_corners=False)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck_attn(self.bottleneck(self.pool(e4)))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        jmaps = self.head_pool(self.joint_maps(d1))  # [B, J, 16, 16]
        return self.coord_head(jmaps.flatten(2))  # [B, J, D]


# ---------------------------------------------------------------------------
# 4. SKNet-Transformer (HPE-Li ECCV 2024, model/sknet_trans_wipose.py)
# ---------------------------------------------------------------------------

class _SKTransConv(nn.Module):
    """Selective-kernel convolution with dual channel/frequency attention + ChannelTransformer."""

    def __init__(self, features, img_size, M=2, G=64, r=4, stride=1, L=32):
        super().__init__()
        d = max(int(features / r), L)
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    features, features, kernel_size=3, stride=stride,
                    padding=1 + i, dilation=1 + i, groups=G, bias=False,
                ),
                nn.BatchNorm2d(features),
                nn.ReLU(inplace=True),
            )
            for i in range(M)
        ])
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(features, d, kernel_size=1, bias=False),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),
        )
        self.fcs = nn.ModuleList([nn.Conv2d(d, features, kernel_size=1) for _ in range(M)])
        self.softmax = nn.Softmax(dim=1)
        self.norm = nn.BatchNorm2d(features)
        self.tf = ChannelTransformer(img_size=img_size, channel_num=features, num_layers=1, num_heads=3)

    def forward(self, x):
        feats = torch.stack([conv(x) for conv in self.convs], dim=1)  # [B, M, C, H, W]
        feats_u = feats.sum(dim=1)
        feats_z = self.fc(self.gap(feats_u))
        attn_c = self.softmax(torch.stack([fc(feats_z) for fc in self.fcs], dim=1))
        feats_channel = (feats * attn_c).sum(dim=1)

        feats_freq = feats.sum(dim=2)  # [B, M, H, W]
        feats_s_freq = F.adaptive_avg_pool2d(feats_freq, (feats_freq.size(2), 1))
        attn_f = self.softmax(feats_s_freq)
        feats_frequency = (feats * attn_f.unsqueeze(2)).sum(dim=1)

        feats_v = torch.cat([feats_channel, feats_frequency], dim=3)
        feats_v = self.norm(feats_v)
        feats_v = self.tf(feats_v)
        return F.avg_pool2d(feats_v, kernel_size=(1, 2))


class _SKTransUnit(nn.Module):
    def __init__(self, in_features, mid_features, out_features, img_size, M=2, G=64, r=4, stride=1, L=32):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, mid_features, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid_features),
            nn.ReLU(inplace=True),
        )
        self.conv2_sk = _SKTransConv(mid_features, img_size=img_size, M=M, G=G, r=r, stride=stride, L=L)
        self.norm = nn.BatchNorm2d(mid_features)
        self.conv3 = nn.Sequential(
            nn.Conv2d(mid_features, out_features, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_features),
        )

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2_sk(out)
        out = self.norm(out)
        return self.conv3(out)


class SKNetTransformerPose(nn.Module):
    """Official SKNet-Transformer (HPE-Li ECCV 2024, DSKNetTransWipose + MM-Fi support)."""

    def __init__(self, dataset='wipose', direct_3d=False):
        super().__init__()
        self.dataset = dataset
        self.joints = 17 if dataset == 'mmfi' else 18
        self.coords = 3 if direct_3d else 2
        in_ch = 3 if dataset == 'mmfi' else 9
        img1 = (114, 20) if dataset == 'mmfi' else (30, 10)
        img2 = (57, 10) if dataset == 'mmfi' else (15, 4)
        flat_dim = 7168 if dataset == 'mmfi' else 3840

        self.skunit1 = _SKTransUnit(in_ch, 64, 64, img_size=img1, M=2, G=64, r=4, stride=1, L=32)
        self.norm = nn.BatchNorm2d(64)
        self.pool = nn.AvgPool2d((2, 2))
        self.skunit2 = _SKTransUnit(64, 128, 128, img_size=img2, M=2, G=64, r=4, stride=1, L=32)
        self.regression = regression(input_dim=flat_dim, output_dim=self.joints * self.coords, hidden_dim=32)

    def forward(self, x):
        b = x.shape[0]
        out = self.pool(self.norm(self.skunit1(x)))
        out = self.skunit2(out)
        if self.dataset == 'mmfi':
            out = self.pool(out)
        out = self.regression(out)
        return out.reshape(b, self.joints, self.coords)


# ---------------------------------------------------------------------------
# 5. DT-Pose (2025; ViT MAE_Encoder + Pose Prompt + 3-Layer GCN + 3-Layer Trans)
# ---------------------------------------------------------------------------

class _PureViTBlock(nn.Module):
    """Pure-PyTorch equivalent of timm.models.vision_transformer.Block (no timm dependency)."""

    def __init__(self, dim=256, num_heads=4, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        xn = self.norm1(x)
        attn_out, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _DTGraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        return self.relu(self.fc(torch.matmul(adj, x)))


class _DTTransformerLayer(nn.Module):
    """Exact CustomTransformerEncoderLayer from cseeyangchen/DT-Pose/model/model.py."""

    def __init__(self, d_model=256, nhead=4, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src):
        src2, _ = self.self_attn(src, src, src, need_weights=False)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.linear2(F.relu(self.linear1(src)))
        return self.norm2(src + self.dropout2(src2))


def _normalized_skeleton_adj(dataset):
    """Symmetric degree-normalized adjacency D^{-1/2}(A + I)D^{-1/2} for WiPose 18 / MM-Fi 17."""
    if dataset == 'wipose':
        num_joints = 18
        edges = [
            (1, 2), (2, 3), (3, 4),
            (1, 5), (5, 6), (6, 7),
            (1, 8), (8, 9), (9, 10),
            (1, 11), (11, 12), (12, 13),
            (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
        ]
    elif dataset == 'mmfi':
        num_joints = 17
        edges = [
            (0, 1), (1, 2), (2, 3),
            (0, 4), (4, 5), (5, 6),
            (0, 7), (7, 8), (8, 9), (9, 10),
            (8, 11), (11, 12), (12, 13),
            (8, 14), (14, 15), (15, 16),
        ]
    else:
        raise ValueError(f'Unsupported dataset for DT-Pose adjacency: {dataset}')
    adj = torch.eye(num_joints, dtype=torch.float32)
    for i, j in edges:
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    deg_inv_sqrt = adj.sum(dim=1).pow(-0.5)
    return deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)


class DTPoseNet(nn.Module):
    """Faithful DT-Pose (2025; cseeyangchen/DT-Pose/model/model.py & train_pose.py).

    Pure-PyTorch implementation (zero timm/einops dependency):
      - WiPose: image_size=(90, 5), patch_size=(2, 1) -> 225 tokens, emb_dim=256, 4 ViT layers, 4 heads.
      - MM-Fi:  image_size=(114, 10), patch_size=(2, 2) -> 285 tokens, emb_dim=256, 4 ViT layers, 4 heads.
      - End-to-end supervised training (freeze_encoder=False) + learnable pose_prompt
        + 3-layer normalized GraphConv + 3-layer Transformer + MLP coordinate head.
    """

    def __init__(self, dataset='wipose', direct_3d=False, emb_dim=256, encoder_layers=4, encoder_heads=4):
        super().__init__()
        self.dataset = dataset
        self.joints = 17 if dataset == 'mmfi' else 18
        self.coords = 3 if direct_3d else 2
        self.emb_dim = int(emb_dim)

        if dataset == 'wipose':
            image_size, patch_size = (90, 5), (2, 1)
        elif dataset == 'mmfi':
            image_size, patch_size = (114, 10), (2, 2)
        else:
            raise ValueError(f'Unsupported dataset: {dataset}')

        num_patches = (image_size[0] // patch_size[0]) * (image_size[1] // patch_size[1])
        self.patchify = nn.Conv2d(3, emb_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, emb_dim))
        self.transformer = nn.Sequential(*[_PureViTBlock(emb_dim, encoder_heads) for _ in range(encoder_layers)])
        self.layer_norm = nn.LayerNorm(emb_dim)

        self.pose_prompt = nn.Parameter(torch.zeros(1, self.joints, emb_dim))
        self.gconv1 = _DTGraphConvLayer(emb_dim, emb_dim)
        self.gconv2 = _DTGraphConvLayer(emb_dim, emb_dim)
        self.gconv3 = _DTGraphConvLayer(emb_dim, emb_dim)
        self.register_buffer('adj_matrix', _normalized_skeleton_adj(dataset))

        self.transformer_encoder1 = _DTTransformerLayer(emb_dim, nhead=4)
        self.transformer_encoder2 = _DTTransformerLayer(emb_dim, nhead=4)
        self.transformer_encoder3 = _DTTransformerLayer(emb_dim, nhead=4)
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, emb_dim // 4),
            nn.ReLU(),
            nn.Linear(emb_dim // 4, self.coords),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.pose_prompt, std=0.02)

    def forward(self, x):
        b = x.shape[0]
        if self.dataset == 'wipose':
            x = x.reshape(b, 3, 90, 5)
        patches = self.patchify(x).flatten(2).transpose(1, 2)  # [B, N, D]
        patches = patches + self.pos_embedding
        tokens = torch.cat([self.cls_token.expand(b, -1, -1), patches], dim=1)
        features = self.layer_norm(self.transformer(tokens))[:, 1:, :].mean(dim=1)  # [B, D]

        joint_feats = features.unsqueeze(1).expand(b, self.joints, self.emb_dim) + self.pose_prompt
        adj = self.adj_matrix.to(dtype=joint_feats.dtype)
        joint_feats = self.gconv1(joint_feats, adj)
        joint_feats = self.gconv2(joint_feats, adj)
        joint_feats = self.gconv3(joint_feats, adj)

        joint_feats = self.transformer_encoder1(joint_feats)
        joint_feats = self.transformer_encoder2(joint_feats)
        joint_feats = self.transformer_encoder3(joint_feats)
        return self.fc(joint_feats)  # [B, J, coords]


# ---------------------------------------------------------------------------
# Unified Pipeline Wrapper & Factory
# ---------------------------------------------------------------------------

_SOTA_BUILDERS = {
    'basic_cnn': BasicCNNPose,
    'metafi_pp': MetaFiPlusPlus,
    'perunet': PerUnetPose,
    'sknet_trans': SKNetTransformerPose,
    'dt_pose': DTPoseNet,
}


class SOTAFrameWrapper(nn.Module):
    """Wraps any frame-level SOTA model to match STHPE's 4D/5D forward and metadata contract."""

    architecture_version = STHPE.architecture_version

    def __init__(self, dataset='wipose', model_arch='basic_cnn', direct_3d=False):
        super().__init__()
        if dataset not in ('mmfi', 'wipose'):
            raise ValueError('dataset must be mmfi or wipose')
        if model_arch not in _SOTA_BUILDERS:
            raise ValueError(f'Unsupported SOTA model_arch: {model_arch}')
        self.dataset = dataset
        self.model_arch = model_arch
        self.joints = 17 if dataset == 'mmfi' else 18
        self.direct_3d = bool(direct_3d)
        self.use_tcn = False
        self.temporal_axis = 'csi'
        self.temporal_block = 'none'
        self.tcn = nn.Identity()
        self.backbone = _SOTA_BUILDERS[model_arch](dataset=dataset, direct_3d=self.direct_3d)

    def forward(self, x):
        t0 = time.perf_counter()
        if x.ndim == 5:
            b, w, c, f, t = x.shape
            out = self.backbone(x.reshape(b * w, c, f, t)).reshape(b, w, self.joints, -1)
        elif x.ndim == 4:
            out = self.backbone(x)
        else:
            raise ValueError(f'Expected 4D [B,C,F,T] or 5D [B,W,C,F,T] input, got shape {tuple(x.shape)}')
        return out, time.perf_counter() - t0


def build_model(dataset='wipose', use_tcn=False, direct_3d=False, temporal_axis='csi',
                model_arch='sthpe', **model_options):
    """Unified factory: keeps STHPE 100% untouched for 'sthpe' and dispatches SOTA baselines."""
    if model_arch in (None, 'sthpe'):
        return STHPE(dataset, use_tcn=use_tcn, direct_3d=direct_3d,
                     temporal_axis=temporal_axis, **model_options)
    if use_tcn:
        raise ValueError(f'SOTA baseline {model_arch} is frame-level only (use_tcn must be False)')
    return SOTAFrameWrapper(dataset=dataset, model_arch=model_arch, direct_3d=direct_3d)
