"""ST-HPE using the original backbone and decoder, with versioned upgrades (v7/v8).

4D input produces a single pose. 5D [B,W,C,F,T] input produces W poses;
W denotes pose frames and T denotes CSI samples inside each frame.
Unchanged HPE-Li (`original`) keeps legacy DSK, standard pooling, legacy 32-dim ReLU
decoder, and no temporal blocks (zero numerical drift vs upstream HPE-Li).
"""
import math
import time
import torch
from torch import nn
from .HPE_no_denoiser import OriginalHPE
from .HPE_Wipose import HPEWiPoseModel
from .tcn_block import (
    MultiScaleDilatedTCN, PoseMultiScaleTCNv7, PoseSubcarrierTCNv8,
    ShortGatedTCN, ShortResidualTCN,
)
from .wide_decoder import WideStabilizedDecoder
from .utils.SKNet import SKConv


class STHPE(nn.Module):
    architecture_version = 8

    def __init__(self, dataset="mmfi", use_tcn=True, direct_3d=True, temporal_axis="csi",
                 dsk_layout='legacy', pooling_mode='auto', temporal_block='legacy',
                 decoder_activation='relu', decoder_negative_slope=0.1,
                 decoder_type='legacy', decoder_hidden_dim=128, decoder_dropout=0.1,
                 sk_residual=False):
        super().__init__()
        if dataset not in ("mmfi", "wipose"):
            raise ValueError("dataset must be mmfi or wipose")
        self.dataset = dataset
        self.joints = 17 if dataset == "mmfi" else 18
        self.direct_3d = direct_3d
        if temporal_axis not in ("csi", "pose"):
            raise ValueError("temporal_axis must be csi or pose")
        self.temporal_axis = temporal_axis
        self.use_tcn = use_tcn
        self.sk_residual = bool(sk_residual)
        if dsk_layout not in ('legacy', 'corrected') or pooling_mode not in ('auto', 'standard', 'preserve_csi'):
            raise ValueError('Invalid DSK layout or pooling mode')
        if temporal_block not in ('legacy', 'short_gated', 'short_residual',
                                  'pose_multiscale', 'pose_multiscale_v7', 'pose_subcarrier_v8'):
            raise ValueError('Invalid temporal block')
        if decoder_type not in ('legacy', 'wide_ln', 'wide_ln_v8'):
            raise ValueError('decoder_type must be legacy, wide_ln, or wide_ln_v8')
        if decoder_activation not in ('relu', 'leaky_relu', 'gelu'):
            raise ValueError('decoder_activation must be relu, leaky_relu, or gelu')
        if not math.isfinite(decoder_negative_slope) or not (0.0 < decoder_negative_slope < 1.0):
            raise ValueError('decoder_negative_slope must be finite and in (0, 1)')
        if temporal_block in ('pose_multiscale', 'pose_multiscale_v7', 'pose_subcarrier_v8') and temporal_axis != 'pose':
            raise ValueError(f'{temporal_block} requires actual ordered pose windows')
        if temporal_block in ('short_gated', 'short_residual') and (dataset != 'wipose' or temporal_axis != 'csi'):
            raise ValueError('Short TCN currently supports native WiPose CSI only')
        self.dsk_layout, self.temporal_block = dsk_layout, temporal_block
        self.decoder_type = decoder_type
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.decoder_dropout = float(decoder_dropout)
        self.decoder_activation = decoder_activation
        self.decoder_negative_slope = float(decoder_negative_slope)
        self.pooling_mode = pooling_mode
        if pooling_mode == 'auto':
            self.pooling_mode = ('preserve_csi' if dataset == 'wipose' and use_tcn
                                 and temporal_axis == 'csi' and temporal_block == 'legacy' else 'standard')
        if self.pooling_mode == 'preserve_csi' and (dataset != 'wipose' or temporal_axis != 'csi'):
            raise ValueError('preserve_csi pooling is defined for native WiPose only')
        if use_tcn and temporal_block == 'legacy' and dataset == 'wipose' and temporal_axis == 'csi' and self.pooling_mode != 'preserve_csi':
            raise ValueError('Late WiPose CSI TCN needs preserve_csi pooling; standard pooling leaves T=1')

        self.backbone = OriginalHPE() if dataset == "mmfi" else HPEWiPoseModel()
        for module in self.backbone.modules():
            if isinstance(module, SKConv):
                module.layout_mode = dsk_layout

        coords = 3 if direct_3d else 2
        output_dim = self.joints * coords
        if decoder_type in ('wide_ln', 'wide_ln_v8'):
            in_dim = self.backbone.regression.fc1.in_features
            is_v8_dec = (decoder_type == 'wide_ln_v8')
            use_refiner = bool(use_tcn and temporal_block in ('pose_multiscale_v7', 'pose_subcarrier_v8'))
            use_attn = bool(is_v8_dec and use_tcn and temporal_block == 'pose_subcarrier_v8')
            self.backbone.regression = WideStabilizedDecoder(
                input_dim=in_dim,
                output_dim=output_dim,
                hidden_dim=self.decoder_hidden_dim,
                negative_slope=self.decoder_negative_slope,
                dropout=self.decoder_dropout,
                use_temporal_refiner=use_refiner,
                temporal_padding_mode='replicate' if is_v8_dec else 'zeros',
                use_temporal_attention=use_attn,
                attention_heads=4,
                skeleton_dataset=dataset if is_v8_dec else None,
                skeleton_coords=coords,
                skeleton_joint_dim=24,
            )
        else:
            # Only alter decoder activation for improved variants; original keeps ReLU untouched.
            # Activation swap adds 0 parameters and consumes 0 RNG draws, preserving identical init.
            if decoder_activation == 'leaky_relu':
                self.backbone.regression.relu = nn.LeakyReLU(negative_slope=self.decoder_negative_slope)
            elif decoder_activation == 'gelu':
                self.backbone.regression.relu = nn.GELU()
            if direct_3d:
                old = self.backbone.regression.fc3
                self.backbone.regression.fc3 = nn.Linear(old.in_features, output_dim)

        channels = 128 if dataset == "mmfi" else 256
        # Keep backbone/decoder initialization identical across temporal ablations.
        if not use_tcn:
            self.tcn = nn.Identity()
        elif temporal_block == 'short_gated':
            self.tcn = ShortGatedTCN(64)
        elif temporal_block == 'short_residual':
            self.tcn = ShortResidualTCN(64)
        elif temporal_block == 'pose_subcarrier_v8':
            mid = 128 if dataset == "wipose" else 64
            self.tcn = PoseSubcarrierTCNv8(channels, mid_channels=mid, dilations=(1, 2),
                                           zero_init_output=True, padding_mode='replicate')
        elif temporal_block == 'pose_multiscale_v7':
            self.tcn = PoseMultiScaleTCNv7(channels, mid_channels=128, dilations=(1, 2), zero_init_output=True)
        elif temporal_block == 'pose_multiscale':
            self.tcn = MultiScaleDilatedTCN(channels, zero_init_output=True)
        else:
            self.tcn = MultiScaleDilatedTCN(channels)

    def _run_skunit(self, unit, x):
        out = unit(x)
        if self.sk_residual:
            # Reuses the existing SKUnit.shortcut registered in upstream SKNet.py without editing upstream files.
            out = unit.relu(out + unit.shortcut(x))
        return out

    def forward(self, x):
        start = time.perf_counter()
        if x.ndim not in (4, 5):
            raise ValueError("Expected [B,C,F,T] or [B,W,C,F,T]")
        sequence_shape = x.shape[:2] if x.ndim == 5 else None
        expected = (3, 114, 10) if self.dataset == "mmfi" else (9, 30, 5)
        if tuple(x.shape[-3:]) != expected:
            raise ValueError(f"Expected CSI shape {expected}, got {tuple(x.shape[-3:])}")
        min_w = 1 if self.temporal_block == 'pose_subcarrier_v8' else 2
        if self.use_tcn and self.temporal_axis == "pose" and (sequence_shape is None or sequence_shape[1] < min_w):
            raise ValueError(f"Pose TCN needs ordered [B,W,C,F,T] windows with W>={min_w}")
        if sequence_shape is not None:
            x = x.flatten(0, 1)
        pool = torch.nn.functional.avg_pool2d
        # In WiPose CSI mode keep all five measured time samples until the TCN.
        keep_csi = self.pooling_mode == 'preserve_csi'
        pool_size = (2, 1) if keep_csi else (2, 2)
        x = self._run_skunit(self.backbone.skunit1, x)
        if self.use_tcn and self.temporal_block in ('short_gated', 'short_residual'):
            x = self.tcn(x)
        x = pool(x, pool_size)
        x = self._run_skunit(self.backbone.skunit2, x)
        if self.dataset == "wipose":
            x = self._run_skunit(self.backbone.skunit3, pool(x, pool_size))
        # Convolve measured CSI time or ordered pose time explicitly, then
        # broadcast only the learned correction to preserve decoder geometry.
        if self.use_tcn and self.temporal_axis == "pose":
            batch, width = sequence_shape
            if self.temporal_block == 'pose_subcarrier_v8':
                # Preserve subcarrier axis F while convolving along ordered pose window W.
                temporal = x.mean(dim=3).reshape(batch, width, x.shape[1], x.shape[2]).permute(0, 2, 3, 1)
                correction = (self.tcn(temporal) - temporal).permute(0, 3, 1, 2).reshape(
                    batch * width, x.shape[1], x.shape[2], 1)
                x = x + correction
            else:
                temporal = x.mean(dim=(2, 3)).reshape(batch, width, x.shape[1]).transpose(1, 2)
                correction = (self.tcn(temporal) - temporal).transpose(1, 2).reshape(batch*width, x.shape[1], 1, 1)
                x = x + correction
        elif self.use_tcn and self.temporal_block == 'legacy':
            temporal = x.mean(dim=2)
            x = x + (self.tcn(temporal) - temporal).unsqueeze(2)
        if keep_csi:
            x = torch.nn.functional.adaptive_avg_pool2d(x, (7, 1))
        if self.dataset == "mmfi":
            x = pool(x, (2, 2))
        if isinstance(self.backbone.regression, WideStabilizedDecoder):
            decoded = self.backbone.regression(x, sequence_shape=sequence_shape)
        else:
            decoded = self.backbone.regression(x)
        pose = decoded.reshape(x.shape[0], self.joints, 3 if self.direct_3d else 2)
        if sequence_shape is not None:
            pose = pose.reshape(*sequence_shape, self.joints, pose.shape[-1])
        return pose, time.perf_counter() - start
