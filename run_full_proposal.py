"""Train ST-DSKPose Full v8 against unchanged HPE-Li on official home-turf and group splits.

v8 extends v7 with an airtight fair home-turf WiPose benchmark (--wipose-split official,
100.00% Test frame coverage, verbatim att_wipose.py + fixed-LR 64-frame HPE-Li controls)
and five focused, ablatable upgrades compatible with both WiPose 2D and MM-Fi 3D:
  1. Corrected Residual DSKNet (reusing upstream SKUnit.shortcut without editing SKNet.py).
  2. Frequency-Preserving PoseSubcarrierTCNv8 (Conv2d on [B, C, F, W], replicate padding).
  3. WideStabilizedDecoder v8 (H=160, LN + LeakyReLU) + Pre-LN TemporalSelfAttention +
     replicate PoseEmbeddingRefiner + anatomical SkeletonCouplingHead (zero-init residual GCN).
  4. Direct Euclidean Charbonnier-MPJPE Primary Loss (floor-clamped confidence 0.30 on WiPose,
     unweighted on MM-Fi 3D) + scale-invariant Charbonnier KinematicPoseLoss (0.04/0.08/0.015/0.12).
  5. Random-Offset per-epoch window sampling (<= att_wipose steps/epoch) + 100.00% full-coverage
     overlapping sliding-window evaluation strictly within contiguous recording segments.

Unchanged HPE-Li (`original`, `original_paper_exact`, `original_fair_64`) keeps legacy DSK,
standard pooling, legacy 32-dim ReLU decoder, and no temporal blocks (0.0 numerical parity).
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timedelta, timezone
import gc
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
from pathlib import Path
import platform
import sys
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from dataset_lib.proposal_data import proposal_bundle
from model import STHPE, SOTA_ARCHS, build_model
from training import fit, SCENARIOS, pose_objective, seed_all
from utils.experiment_archive import record_source
from utils.losses import KinematicPoseLoss
from utils.runtime import RunLock, Tee, atomic_json, replace_with_retry
from utils.trainability import DecoderHealthTracker, count_active_parameters, supports_decoder_health

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    'wipose': {
        'original':             'baseline',
        'original_paper_exact': 'baseline',
        'original_fair_64':     'baseline',
        'basic_cnn':            'baseline',
        'metafi_pp':            'baseline',
        'perunet':              'baseline',
        'sknet_trans':          'baseline',
        'dt_pose':              'baseline',
        'v8_dsk_dec':           'baseline',
        'v8_mse':               'tcn',
        'v8_kinematic':         'xy_kinematic',
        'v8_full':              'xy_full',
        'v7_dsk_dec':           'baseline',
        'v7_tcn':               'tcn',
        'v7_kinematic':         'xy_kinematic',
        'v7_full':              'xy_full',
        'full':                 'xy_full',
        'full_v6':              'xy_full',
        'full_v5':              'xy_full',
        'decoder_fix':          'xy_full',
        'loss_fix':             'xy_full',
        'loss_scaled10x':       'xy_full',
        'full_scaled10x':       'xy_full',
        'pose_tcn':             'tcn',
        'kinematic':            'xy_kinematic',
    },
    'mmfi': {
        'original':             'baseline',
        'original_paper_exact': 'baseline',
        'original_fair_64':     'baseline',
        'original_xyz_fair_64': 'xyz',
        'basic_cnn':            'xyz',
        'metafi_pp':            'xyz',
        'perunet':              'xyz',
        'sknet_trans':          'xyz',
        'dt_pose':              'xyz',
        'mmfi_dsk_dec':         'xyz',
        'mmfi_mse':             'xyz_tcn',
        'mmfi_kinematic':       'xyz_kinematic',
        'mmfi_full':            'full',
        'v8_dsk_dec':           'xyz',
        'v8_mse':               'xyz_tcn',
        'v8_kinematic':         'xyz_kinematic',
        'v8_full':              'full',
        'v7_dsk_dec':           'xyz',
        'v7_tcn':               'xyz_tcn',
        'v7_kinematic':         'xyz_kinematic',
        'v7_full':              'full',
        'full':                 'full',
        'xyz':                  'xyz',
        'full_v6':              'full',
        'full_v5':              'full',
        'decoder_fix':          'full',
        'loss_fix':             'full',
        'loss_scaled10x':       'full',
        'full_scaled10x':       'full',
        'pose_tcn':             'xyz_tcn',
        'kinematic':            'xyz_kinematic',
    },
}
VARIANT_PRESETS = {
    'wipose': {
        'official_v8': ['original_paper_exact', 'original_fair_64', 'v8_mse', 'v8_full'],
        'sota_wipose': ['basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose'],
        'sota_all':    ['original_paper_exact', 'original_fair_64', 'basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose', 'v8_mse', 'v8_full'],
        'compare_v8':  ['original_fair_64', 'v8_full'],
        'ablation_v8': ['original_fair_64', 'v8_dsk_dec', 'v8_mse', 'v8_kinematic', 'v8_full'],
        'compare_v7':  ['original', 'v7_full'],
        'ablation_v7': ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'ablation_v6': ['decoder_fix', 'loss_fix', 'full_v6'],
        'compare_v6':  ['original', 'decoder_fix', 'loss_fix', 'full_v6'],
        'all':         ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'all_full':    ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full_v6', 'full_v5'],
    },
    'mmfi': {
        'official_mmfi': ['original_paper_exact', 'original_xyz_fair_64', 'mmfi_mse', 'mmfi_full'],
        'compare_mmfi':  ['original_xyz_fair_64', 'mmfi_full'],
        'ablation_mmfi': ['original_xyz_fair_64', 'mmfi_dsk_dec', 'mmfi_mse', 'mmfi_kinematic', 'mmfi_full'],
        'sota_mmfi':     ['basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose'],
        'sota_all':      ['original_paper_exact', 'original_xyz_fair_64', 'basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose', 'mmfi_mse', 'mmfi_full'],
        'compare_v8':    ['original', 'v8_full'],
        'ablation_v8':   ['original', 'v8_dsk_dec', 'v8_mse', 'v8_kinematic', 'v8_full'],
        'compare_v7':    ['original', 'v7_full'],
        'ablation_v7':   ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'ablation_v6':   ['decoder_fix', 'loss_fix', 'full_v6'],
        'compare_v6':    ['original', 'xyz', 'decoder_fix', 'loss_fix', 'full_v6'],
        'all':           ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'all_full':      ['original', 'xyz', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full_v6', 'full_v5'],
    },
}
# MM-Fi tailored ST-DSKPose variants (3-stage Residual DSK + Intra-Frame CSI Agg + W=16 Subcarrier TCN d=(1,2,4) +
# Wide 256 Decoder + Pre-LN Attn + Refiner + 2-Layer Residual Skeleton GCN + 3D Directed Bone-Vector Loss).
MMFI_TAILORED_VARIANTS = {'mmfi_dsk_dec', 'mmfi_mse', 'mmfi_kinematic', 'mmfi_full'}
# v8 architectural variants (Corrected Residual DSK + WideStabilizedDecoder v8 + PoseSubcarrierTCNv8 + Attn + SkeletonGCN).
V8_VARIANTS = {'v8_dsk_dec', 'v8_mse', 'v8_kinematic', 'v8_full'}
# Frame-level home-turf baselines (independent shuffled frames matching upstream att_wipose.py / main.py).
FRAME_BASELINE_VARIANTS = {'original_paper_exact', 'original_fair_64', 'original_xyz_fair_64'}
# Contemporary SOTA WiFi-HPE frame-level baselines (same fair 64-frame recipe as original_fair_64 / original_xyz_fair_64).
SOTA_VARIANTS = set(SOTA_ARCHS)
# v7 architectural variants (corrected DSK + WideStabilizedDecoder + v7 temporal modules).
V7_VARIANTS = {'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full'}
# Legacy variants keeping exact original ReLU decoder.
RELU_DECODER_VARIANTS = {'original', 'original_paper_exact', 'original_fair_64', 'original_xyz_fair_64', 'xyz', 'full_v5', 'loss_fix', 'loss_scaled10x'}
# Legacy v5/v6 loss controls.
V5_LOSS_VARIANTS = {'full_v5', 'decoder_fix'}
SCALED10X_LOSS_VARIANTS = {'loss_scaled10x', 'full_scaled10x'}
V6_LOSS_VARIANTS = {'full_v6', 'loss_fix', 'kinematic'}
PATH_KEYS = ('dataset_root','dataset_zip','config','sequence_manifest','cache_dir','output','resume_suite')

RECIPES = {
    'mmfi': {
        'optimizer': 'adamw',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'schedule': 'warmup_cosine',
        'lr_warmup_epochs': 5,
        'epochs_train': 60,
        'window': 16,
        'batch_size': 4,
        'eval_batch_size': 4,
        'grad_clip': 1.0,
        'warmup_epochs': 5,
        'primary_loss': 'charbonnier_mpjpe',
        'primary_eps': 1e-3,
        'primary_conf_floor': 1.0,
        'aux_loss_type': 'charbonnier',
        'lambda_bone': 0.04,
        'lambda_bvec': 0.08,
        'lambda_smooth': 0.08,
        'lambda_sym': 0.015,
        'lambda_rel': 0.12,
        'decoder_hidden_dim': 256,
        'train_window_sampling': 'random_offset',
        'eval_coverage': 'full',
    },
    'v8': {
        'optimizer': 'adamw',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'schedule': 'warmup_cosine',
        'lr_warmup_epochs': 5,
        'epochs_train': 60,
        'window': 8,
        'batch_size': 8,
        'eval_batch_size': 8,
        'grad_clip': 1.0,
        'warmup_epochs': 5,
        'primary_loss': 'charbonnier_mpjpe',
        'primary_eps': 1e-3,
        'primary_conf_floor': 0.30,
        'aux_loss_type': 'charbonnier',
        'lambda_bone': 0.04,
        'lambda_bvec': 0.0,
        'lambda_smooth': 0.08,
        'lambda_sym': 0.015,
        'lambda_rel': 0.12,
        'decoder_hidden_dim': 160,
        'train_window_sampling': 'random_offset',
        'eval_coverage': 'full',
    },
    'v7': {
        'optimizer': 'adamw',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'schedule': 'warmup_cosine',
        'lr_warmup_epochs': 5,
        'epochs_train': 60,
        'window': 8,
        'batch_size': 8,
        'eval_batch_size': 8,
        'grad_clip': 1.0,
        'warmup_epochs': 5,
        'primary_loss': 'mse',
        'primary_eps': 1e-3,
        'primary_conf_floor': 1.0,
        'aux_loss_type': 'smooth_l1',
        'lambda_bone': 0.02,
        'lambda_bvec': 0.0,
        'lambda_smooth': 0.04,
        'lambda_sym': 0.005,
        'lambda_rel': 0.02,
        'decoder_hidden_dim': 128,
        'train_window_sampling': 'fixed',
        'eval_coverage': 'window',
    },
    'v6_sgd': {
        'optimizer': 'sgd',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 0.0,
        'schedule': 'constant',
        'lr_warmup_epochs': 0,
        'epochs_train': 50,
        'window': 8,
        'batch_size': 4,
        'eval_batch_size': 8,
        'grad_clip': 0.0,
        'warmup_epochs': 10,
        'primary_loss': 'mse',
        'primary_eps': 1e-3,
        'primary_conf_floor': 1.0,
        'aux_loss_type': 'smooth_l1',
        'lambda_bone': 0.02,
        'lambda_bvec': 0.0,
        'lambda_smooth': 0.02,
        'lambda_sym': 0.005,
        'lambda_rel': 0.0,
        'decoder_hidden_dim': 128,
        'train_window_sampling': 'fixed',
        'eval_coverage': 'window',
    },
}


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', choices=['mmfi', 'v8', 'v7', 'v6_sgd'], default='v7',
                   help='Unified training recipe (v8 for WiPose official; mmfi for MM-Fi 3D official; v7 default)')
    p.add_argument('--dataset', choices=['wipose', 'mmfi'], default='wipose')
    p.add_argument('--wipose-split', choices=['group_70_30', 'official'], default='group_70_30',
                   help='WiPose split: group_70_30 (v5-v7 70/30 groups) or official (exact Train/ 80% vs Test/ 20% folders)')
    p.add_argument('--eval-coverage', choices=['window', 'full'], default=None,
                   help='Evaluation coverage: window (v5-v7 non-overlapping W) or full (100.00% frame coverage via overlapping segments)')
    p.add_argument('--train-window-sampling', choices=['fixed', 'random_offset'], default=None,
                   help='Training window sampling: fixed (v5-v7) or random_offset (seeded per-epoch segment offsets)')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--dataset-root', type=Path)
    source.add_argument('--dataset-zip', type=Path)
    p.add_argument('--config', type=Path, default=ROOT/'dataset_lib/config.yaml')
    p.add_argument('--mmfi-label-unit', choices=['m', 'mm'])
    p.add_argument('--mmfi-split', choices=['random_split', 'cross_subject_split', 'cross_scene_split', 'manual_split'],
                   default=None, help='Optional CLI override for MM-Fi split_to_use in config.yaml')
    p.add_argument('--mmfi-protocol', choices=['protocol1', 'protocol2', 'protocol3'],
                   default=None, help='Optional CLI override for MM-Fi protocol in config.yaml')
    p.add_argument('--sequence-manifest', type=Path, help='Optional explicit WiPose frame/sequence mapping with source_description')
    p.add_argument('--joint-vector-layout', choices=['coordinate-major', 'joint-major'])
    p.add_argument('--mode', choices=['preflight', 'pilot', 'train'], default='preflight')
    p.add_argument('--stage', choices=['develop', 'final'], default='develop')
    p.add_argument('--variants', nargs='+', default=['original', 'v7_full'],
                   help='Presets: official_mmfi, official_v8, sota_wipose, sota_mmfi, sota_all, compare_mmfi, ablation_mmfi, compare_v8, ablation_v8, compare_v7, ablation_v7, compare_v6, ablation_v6, all')
    p.add_argument('--seeds', nargs='+', type=int, default=None, help='Default train: 0 1 2; pilot/preflight: 0')
    p.add_argument('--epochs', type=int, default=None, help='Default from recipe (mmfi/v8/v7: 60, v6_sgd: 50); pilot: 2')
    p.add_argument('--window', type=int, default=None, help='Ordered pose window length W (default from recipe: mmfi=16, v8/v7=8)')
    p.add_argument('--batch-size', type=int, default=None, help='WINDOWS per update (mmfi: 4x16=64f; v8/v7: 8x8=64f; v6_sgd: 4x8=32f)')
    p.add_argument('--eval-batch-size', type=int, default=None)
    p.add_argument('--split-seed', type=int, default=41)
    p.add_argument('--validation-seed', type=int, default=17)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--optimizer', choices=['sgd', 'adamw'], default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--momentum', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--schedule', choices=['constant', 'cosine', 'warmup_cosine', 'upstream_wipose', 'upstream_wipose_raw'], default=None)
    p.add_argument('--lr-warmup-epochs', type=int, default=None)
    p.add_argument('--csi-aug', choices=['off', 'mild'], default='off',
                   help='Optional mild CSI augmentation applied identically to all variants (default: off)')
    p.add_argument('--decoder-activation', choices=['relu', 'leaky_relu', 'gelu'], default='leaky_relu',
                   help='Decoder activation for legacy improved variants; original always keeps relu')
    p.add_argument('--decoder-negative-slope', type=float, default=.1, help='LeakyReLU negative slope for improved decoder')
    p.add_argument('--decoder-hidden-dim', type=int, default=None, help='Hidden width for WideStabilizedDecoder (v7: 128, v8: 160)')
    p.add_argument('--decoder-dropout', type=float, default=.1, help='FC1 dropout for WideStabilizedDecoder')
    p.add_argument('--primary-loss', choices=['mse', 'charbonnier_mpjpe'], default=None,
                   help='Primary coordinate objective for kinematic variants (v7: mse, v8: charbonnier_mpjpe)')
    p.add_argument('--primary-eps', type=float, default=None, help='Charbonnier smoothing epsilon (default 1e-3)')
    p.add_argument('--primary-conf-floor', type=float, default=None,
                   help='WiPose floor-clamped confidence weight in [0,1] for charbonnier_mpjpe (v8 default: 0.30; MM-Fi always 1.0)')
    p.add_argument('--aux-loss-type', choices=['l1_mse', 'smooth_l1', 'charbonnier'], default=None,
                   help='Auxiliary loss formula (v6/v7: smooth_l1, v8: charbonnier)')
    p.add_argument('--aux-beta', type=float, default=.05, help='SmoothL1 transition beta (0.05 = 50 px WiPose / 50 mm MM-Fi)')
    p.add_argument('--no-aux-confidence-weighting', action='store_true',
                   help='Disable clamped [0,1] confidence weighting on WiPose auxiliary terms')
    p.add_argument('--warmup-epochs', type=int, default=None)
    p.add_argument('--lambda-bone', type=float, default=None)
    p.add_argument('--lambda-bvec', type=float, default=None,
                   help='Weight for 3D/2D directed bone-vector loss L_bvec (mmfi recipe default: 0.08; others: 0.0)')
    p.add_argument('--lambda-smooth', type=float, default=None)
    p.add_argument('--lambda-sym', type=float, default=None)
    p.add_argument('--lambda-rel', type=float, default=None)
    p.add_argument('--grad-clip', type=float, default=None)
    p.add_argument('--select-metric', help='Default common XY MPJPE; XYZ metric allowed when original is excluded')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--cache', choices=['mmap', 'off'], default='mmap')
    p.add_argument('--cache-dir', type=Path, default=ROOT/'data/proposal_cache')
    p.add_argument('--pilot-train-windows', type=int, default=32)
    p.add_argument('--pilot-eval-windows', type=int, default=16)
    p.add_argument('--checkpoint-every', type=int, default=500)
    p.add_argument('--log-every', type=int, default=100)
    p.add_argument('--parameter-check-every', type=int, default=100)
    p.add_argument('--trainability-every', type=int, default=100)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--output', type=Path, default=ROOT/'runs_full_proposal_v8')
    p.add_argument('--resume-suite', type=Path)
    return p


def apply_recipe(args):
    """Fill unspecified hyperparameters from the selected recipe (explicit CLI flags always win)."""
    rec = RECIPES[args.recipe]
    for key in ('optimizer', 'lr', 'momentum', 'weight_decay', 'schedule', 'lr_warmup_epochs',
                'window', 'batch_size', 'eval_batch_size', 'grad_clip', 'warmup_epochs',
                'primary_loss', 'primary_eps', 'primary_conf_floor', 'aux_loss_type',
                'lambda_bone', 'lambda_bvec', 'lambda_smooth', 'lambda_sym', 'lambda_rel',
                'decoder_hidden_dim', 'train_window_sampling', 'eval_coverage'):
        if getattr(args, key, None) is None:
            setattr(args, key, rec[key])
    if getattr(args, 'wipose_split', 'group_70_30') == 'official' and args.eval_coverage == 'window':
        args.eval_coverage = 'full'
    if args.epochs is None:
        args.epochs = rec['epochs_train'] if args.mode == 'train' else 2
    if args.seeds is None:
        args.seeds = [0, 1, 2] if args.mode == 'train' else [0]
    return args


def settings(args, variant, seed, resume=None):
    apply_recipe(args)
    unit = 'px' if args.dataset == 'wipose' else 'mm'
    scenario = VARIANTS[args.dataset][variant]
    use_tcn, _, kinematic = SCENARIOS[scenario]
    is_mmfi_tailored = variant in MMFI_TAILORED_VARIANTS
    is_v8 = variant in V8_VARIANTS
    is_v7 = variant in V7_VARIANTS
    is_frame_baseline = variant in FRAME_BASELINE_VARIANTS
    is_sota = variant in SOTA_VARIANTS

    mmfi_stage3 = False
    temporal_dilations = None
    skeleton_joint_dim = 24
    skeleton_num_layers = 1

    if is_sota:
        model_arch = variant
        dsk_layout = 'none'
        sk_residual = False
        decoder_type = 'sota_native'
        decoder_activation = 'native'
        temporal_block = 'none'
    elif is_mmfi_tailored:
        model_arch = 'sthpe'
        dsk_layout = 'corrected'
        sk_residual = True
        mmfi_stage3 = True
        temporal_dilations = (1, 2, 4) if args.window >= 12 else (1, 2)
        skeleton_joint_dim = 32
        skeleton_num_layers = 2
        decoder_type = 'wide_ln_v8'
        decoder_activation = 'leaky_relu'
        temporal_block = 'pose_subcarrier_v8' if use_tcn else 'legacy'
    elif is_v8:
        model_arch = 'sthpe'
        dsk_layout = 'corrected'
        sk_residual = True
        decoder_type = 'wide_ln_v8'
        decoder_activation = 'leaky_relu'
        temporal_block = 'pose_subcarrier_v8' if use_tcn else 'legacy'
    elif is_v7:
        model_arch = 'sthpe'
        dsk_layout = 'corrected'
        sk_residual = False
        decoder_type = 'wide_ln'
        decoder_activation = 'leaky_relu'
        temporal_block = 'pose_multiscale_v7' if use_tcn else 'legacy'
    else:
        model_arch = 'sthpe'
        dsk_layout = 'legacy'
        sk_residual = False
        decoder_type = 'legacy'
        decoder_activation = 'relu' if variant in RELU_DECODER_VARIANTS else args.decoder_activation
        temporal_block = 'pose_multiscale' if use_tcn else 'legacy'

    primary_loss = 'mse'
    primary_eps = args.primary_eps
    primary_conf_floor = 1.0
    lbvec = 0.0
    if not kinematic:
        aux_loss_type = 'l1_mse'
        aux_beta = args.aux_beta
        aux_conf = False
        lb, ls, lsym, lrel = 0., 0., 0., 0.
    elif variant in V5_LOSS_VARIANTS:
        aux_loss_type = 'l1_mse'
        aux_beta = args.aux_beta
        aux_conf = False
        lb, ls, lsym, lrel = 0.1, 0.05, 0.02, 0.0
    elif variant in SCALED10X_LOSS_VARIANTS:
        aux_loss_type = 'l1_mse'
        aux_beta = args.aux_beta
        aux_conf = False
        lb, ls, lsym, lrel = 0.01, 0.005, 0.002, 0.0
    elif variant in V6_LOSS_VARIANTS:
        aux_loss_type = 'smooth_l1'
        aux_beta = args.aux_beta
        aux_conf = (not args.no_aux_confidence_weighting) and (args.dataset == 'wipose')
        lb, ls, lsym, lrel = 0.02, 0.02, 0.005, 0.0
    elif is_mmfi_tailored or is_v8:
        primary_loss = args.primary_loss
        primary_conf_floor = args.primary_conf_floor if args.dataset == 'wipose' else 1.0
        aux_loss_type = args.aux_loss_type
        aux_beta = args.aux_beta
        aux_conf = (not args.no_aux_confidence_weighting) and (args.dataset == 'wipose')
        lb, ls, lsym, lrel = args.lambda_bone, args.lambda_smooth, args.lambda_sym, args.lambda_rel
        lbvec = (getattr(args, 'lambda_bvec', 0.0) or 0.0) if is_mmfi_tailored else 0.0
    elif is_v7 and args.recipe in ('v8', 'mmfi'):
        aux_loss_type = 'smooth_l1'
        aux_beta = args.aux_beta
        aux_conf = (not args.no_aux_confidence_weighting) and (args.dataset == 'wipose')
        lb, ls, lsym, lrel = 0.02, 0.04, 0.005, 0.02
    else:
        aux_loss_type = args.aux_loss_type
        aux_beta = args.aux_beta
        aux_conf = (not args.no_aux_confidence_weighting) and (args.dataset == 'wipose')
        lb, ls, lsym, lrel = args.lambda_bone, args.lambda_smooth, args.lambda_sym, args.lambda_rel

    overrides = {}
    if variant == 'original_paper_exact':
        if args.dataset == 'mmfi':
            # Verbatim HPE-Li main.py training contract on MM-Fi:
            # OriginalHPE (2D XY), SGD(lr=0.001, momentum=0), bs=16, drop_last=True,
            # MSE(Z * predXY, Z * gtXY) / 32, upstream LambdaLR, val50 best PCK@20 selection.
            overrides = {
                'frame_level_train': True,
                'batch_size': 16,
                'keep_last_batch': False,
                'optimizer': 'sgd',
                'lr': 0.001,
                'momentum': 0.0,
                'weight_decay': 0.0,
                'schedule': 'upstream_wipose_raw',
                'lr_warmup_epochs': 0,
                'grad_clip': 0.0,
                'csi_aug': 'off',
                'legacy_objective': True,
                'objective_mode': None,
                'temporal_axis': 'csi',
                'select_metric': 'PCK20',
                'select_mode': 'max',
                'selection_policy': ('att_mmfi_val50' if args.stage == 'final' else 'validation'),
            }
        else:
            # Verbatim att_wipose.py training contract on WiPose Train/ -> Test/.
            frame_bs = args.batch_size * args.window
            overrides = {
                'frame_level_train': True,
                'batch_size': frame_bs,
                'optimizer': 'adamw',
                'lr': 0.001,
                'weight_decay': 0.01,
                'schedule': 'upstream_wipose_raw',
                'lr_warmup_epochs': 0,
                'grad_clip': 0.0,
                'csi_aug': 'off',
                'legacy_objective': True,
                'objective_mode': None,
                'temporal_axis': 'csi',
                'select_metric': 'PCK20',
                'select_mode': 'max',
                'selection_policy': ('att_wipose_val50'
                                     if (args.stage == 'final' and getattr(args, 'wipose_split', 'group_70_30') == 'official')
                                     else 'validation'),
            }
    elif variant in ('original_fair_64', 'original_xyz_fair_64') or is_sota:
        # Fair frame-level baseline contract: 64 independent shuffled frames + clean warmup_cosine recipe.
        frame_bs = args.batch_size * args.window
        overrides = {
            'frame_level_train': True,
            'batch_size': frame_bs,
            'temporal_axis': 'csi',
        }
        if args.dataset == 'mmfi':
            # Prevent rare size-1 trailing batch BatchNorm crash if zero-byte MM-Fi frames exist.
            overrides['keep_last_batch'] = False

    cfg = {
        **vars(args),
        'full_proposal_version': 8, 'model_arch': model_arch, 'seed': seed, 'resume': resume, 'legacy_objective': False,
        'objective_mode': 'paper_mse', 'metric_visibility': 'all', 'keep_last_batch': True,
        'frame_level_train': False,
        'temporal_axis': 'pose', 'dsk_layout': dsk_layout, 'sk_residual': sk_residual,
        'mmfi_stage3': mmfi_stage3, 'temporal_dilations': temporal_dilations,
        'skeleton_joint_dim': skeleton_joint_dim, 'skeleton_num_layers': skeleton_num_layers,
        'pooling_mode': 'standard', 'temporal_block': temporal_block,
        'decoder_type': decoder_type, 'decoder_hidden_dim': args.decoder_hidden_dim,
        'decoder_dropout': args.decoder_dropout,
        'decoder_activation': decoder_activation, 'decoder_negative_slope': args.decoder_negative_slope,
        'primary_loss': primary_loss, 'primary_eps': primary_eps, 'primary_conf_floor': primary_conf_floor,
        'aux_loss_type': aux_loss_type, 'aux_beta': aux_beta, 'aux_confidence_weighting': aux_conf,
        'track_decoder_health': True,
        'amp': args.precision == 'bf16', 'amp_dtype': 'bfloat16', 'symmetry_mode': 'target',
        'select_metric': args.select_metric or f'MPJPE_xy_{unit}', 'select_mode': 'min',
        'selection_policy': 'final' if args.stage == 'final' else 'validation',
        'evaluate_test': args.stage == 'final', 'save_predictions': True, 'preflight_only': False,
        # Explicitly inactive in non-kinematic variants: serialized configs reflect actual losses.
        'lambda_bone': lb, 'lambda_bvec': lbvec, 'lambda_smooth': ls, 'lambda_sym': lsym, 'lambda_rel': lrel,
    }
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


def preflight_model(args, variant, bundle):
    """Forward/backward on train frames, with all auxiliary terms active; no step."""
    cfg = settings(args, variant, args.seeds[0])
    use_tcn, xyz, kinematic = SCENARIOS[VARIANTS[args.dataset][variant]]
    seed_all(cfg.seed, cfg.deterministic)
    model = build_model(args.dataset, use_tcn=use_tcn, direct_3d=xyz, temporal_axis=cfg.temporal_axis,
                        model_arch=cfg.model_arch, dsk_layout=cfg.dsk_layout, pooling_mode=cfg.pooling_mode,
                        temporal_block=cfg.temporal_block,
                        decoder_activation=cfg.decoder_activation, decoder_negative_slope=cfg.decoder_negative_slope,
                        decoder_type=cfg.decoder_type, decoder_hidden_dim=cfg.decoder_hidden_dim,
                        decoder_dropout=cfg.decoder_dropout, sk_residual=cfg.sk_residual,
                        mmfi_stage3=cfg.mmfi_stage3, temporal_dilations=cfg.temporal_dilations,
                        skeleton_joint_dim=cfg.skeleton_joint_dim,
                        skeleton_num_layers=cfg.skeleton_num_layers).to(args.device)
    src = bundle.full_splits['train'] if (cfg.frame_level_train and getattr(bundle, 'full_splits', None)) else bundle.train
    samples = [src[i] for i in range(min(cfg.batch_size, 2))]
    x = torch.stack([s['input_wifi-csi'] for s in samples]).to(args.device)
    gt = torch.stack([s['output'] for s in samples]).to(args.device)
    param_counts = count_active_parameters(model, x)
    # Match training's independent dropout RNG across architectures.
    seed_all(cfg.seed + 1, cfg.deterministic)
    model.train()
    if supports_decoder_health(model):
        with DecoderHealthTracker(model.backbone.regression) as tracker:
            prediction = model(x)[0]
        decoder_health = tracker.summary()
    else:
        prediction = model(x)[0]
        decoder_health = None
    criterion = KinematicPoseLoss(args.dataset, cfg.lambda_bone, cfg.lambda_smooth, cfg.lambda_sym,
                                  cfg.warmup_epochs, aux_loss_type=cfg.aux_loss_type, aux_beta=cfg.aux_beta,
                                  aux_confidence_weighting=cfg.aux_confidence_weighting,
                                  lambda_rel=cfg.lambda_rel,
                                  primary_loss=cfg.primary_loss, primary_eps=cfg.primary_eps,
                                  primary_conf_floor=cfg.primary_conf_floor,
                                  lambda_bvec=cfg.lambda_bvec).to(args.device)
    grad_balance = None
    if kinematic:
        conf = gt[..., 2] if bundle.target_format == 'xy_conf' else None
        loss, parts = criterion(prediction, gt[..., :prediction.shape[-1]], epoch=cfg.warmup_epochs,
                                return_components=True, confidence=conf)
        pri_key = 'L_primary' if 'L_primary' in parts else 'L_mse'
        g_pri = torch.autograd.grad(parts[pri_key], prediction, retain_graph=True)[0].detach().reshape(-1)
        g_aux = torch.autograd.grad(loss - parts[pri_key], prediction, retain_graph=True)[0].detach().reshape(-1)
        pri_norm, aux_norm = float(g_pri.norm()), float(g_aux.norm())
        grad_balance = {
            'primary_key': pri_key,
            'aux_over_mse_pred_grad_ratio': aux_norm / pri_norm if pri_norm > 0 else None,
            'aux_mse_pred_grad_cosine': float(torch.nn.functional.cosine_similarity(g_aux.unsqueeze(0), g_pri.unsqueeze(0)).item()) if pri_norm > 0 and aux_norm > 0 else None,
            'total_mse_pred_grad_cosine': float(torch.nn.functional.cosine_similarity((g_pri + g_aux).unsqueeze(0), g_pri.unsqueeze(0)).item()) if pri_norm > 0 else None,
        }
    else:
        loss = pose_objective(prediction, gt, bundle.target_format, cfg.legacy_objective, cfg.objective_mode)
        parts = {'L_mse': loss}
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError('Nonfinite loss/gradient in preflight')
    result = {
        'variant': variant, 'model_arch': cfg.model_arch, 'input_shape': list(x.shape), 'output_shape': list(prediction.shape),
        'dsk_layout': cfg.dsk_layout, 'sk_residual': cfg.sk_residual,
        'decoder_type': cfg.decoder_type,
        'decoder_hidden_dim': cfg.decoder_hidden_dim if cfg.decoder_type in ('wide_ln', 'wide_ln_v8') else (None if cfg.decoder_type == 'sota_native' else 32),
        'decoder_activation': cfg.decoder_activation, 'decoder_negative_slope': cfg.decoder_negative_slope,
        'temporal_block': cfg.temporal_block, 'frame_level_train': cfg.frame_level_train,
        'primary_loss': cfg.primary_loss, 'primary_conf_floor': cfg.primary_conf_floor,
        'aux_loss_type': cfg.aux_loss_type, 'aux_beta': cfg.aux_beta, 'aux_confidence_weighting': cfg.aux_confidence_weighting,
        'lambdas': {'bone': cfg.lambda_bone, 'bvec': cfg.lambda_bvec, 'smooth': cfg.lambda_smooth, 'sym': cfg.lambda_sym, 'rel': cfg.lambda_rel},
        'mmfi_stage3': cfg.mmfi_stage3, 'temporal_dilations': list(cfg.temporal_dilations) if cfg.temporal_dilations else None,
        'skeleton_joint_dim': cfg.skeleton_joint_dim, 'skeleton_num_layers': cfg.skeleton_num_layers,
        'loss': float(loss.detach()), 'components': {k: float(v.detach()) for k, v in parts.items()},
        'grad_balance_at_pred': grad_balance, 'decoder_health': decoder_health,
        'params': param_counts['registered_params'], **param_counts,
        'backward': 'pass', 'optimizer_steps': 0,
        'aux_scale_checked': 1. if kinematic else 0., 'frame_source': 'train only',
    }
    del model, x, gt, prediction, loss, parts, gradients
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def compare(suite):
    config = json.loads((suite/'suite_config.json').read_text(encoding='utf-8'))
    split = 'test' if config['stage'] == 'final' else 'validation'
    rows = []
    for seed in config['seeds']:
        for variant in config['variants']:
            path = suite/f'seed_{seed}'/variant
            if not (path/'status.json').exists() or json.loads((path/'status.json').read_text())['status'] != 'complete':
                continue
            meta = json.loads((path/'config.json').read_text(encoding='utf-8'))
            metrics = json.loads((path/(split+'_metrics.json')).read_text(encoding='utf-8'))
            flat_metrics = {}
            for k, v in metrics.items():
                if k in ('best_epoch', 'best_score', 'evaluated_epoch', 'selection_policy', 'evaluation_split',
                         'model_arch', 'active_params', 'registered_params'):
                    continue
                if k in ('att_wipose_test_split50', 'att_mmfi_test_split50') and isinstance(v, dict):
                    for sk in ('MPJPE_xy_px', 'PA_MPJPE_xy_px', 'MPJPE_xy_mm', 'PA_MPJPE_xy_mm',
                               'MPJPE_xyz_mm', 'PA_MPJPE_xyz_mm',
                               'PCK5', 'PCK10', 'PCK20', 'PCK50',
                               'R.Wrist_PCK20', 'R.Wrist_PCK50', 'L.Wrist_PCK20', 'L.Wrist_PCK50',
                               'R.Hand_PCK20', 'R.Hand_PCK50', 'L.Hand_PCK20', 'L.Hand_PCK50',
                               'evaluated_frames'):
                        if sk in v:
                            flat_metrics['split50_' + sk] = v[sk]
                elif not isinstance(v, (dict, list)):
                    flat_metrics[k] = v
            rows.append({'variant': variant, 'model_arch': meta.get('model_arch', 'sthpe'), 'seed': seed, 'dataset': config['dataset'], 'evaluation_split': split,
                'wipose_split': config.get('wipose_split', 'group_70_30'),
                'mmfi_protocol': config.get('mmfi_protocol'),
                'mmfi_split': config.get('mmfi_split'),
                'active_params': metrics.get('active_params', meta.get('active_params')),
                'registered_params': metrics.get('registered_params', meta.get('registered_params')),
                'dsk_layout': meta.get('dsk_layout'), 'sk_residual': meta.get('sk_residual', False),
                'mmfi_stage3': meta.get('mmfi_stage3', False),
                'decoder_type': meta.get('decoder_type'),
                'decoder_activation': meta.get('decoder_activation'),
                'temporal_block': meta.get('temporal_block'),
                'frame_level_train': meta.get('frame_level_train', False),
                'primary_loss': meta.get('primary_loss', 'mse'),
                'aux_loss_type': meta.get('aux_loss_type'),
                'optimizer': meta.get('optimizer'), 'schedule': meta.get('schedule'),
                'selection_policy': metrics.get('selection_policy', meta.get('selection_policy')),
                'selected_epoch': metrics.get('best_epoch', metrics.get('evaluated_epoch')),
                'train_windows': meta['train_samples'], 'frames_per_update': meta['frames_per_batch'],
                **flat_metrics})
    metrics_keys = sorted({k for row in rows for k in row if any(k.startswith(s) for s in (
        'MPJPE', 'PA_MPJPE', 'PCK', 'R.', 'L.', 'velocity', 'acceleration', 'decoder_fc1', 'pred_pose_std', 'split50_', 'eval_fps'))})
    summaries = []
    for variant in config['variants']:
        selected = [r for r in rows if r['variant'] == variant]
        summary = {'variant': variant, 'completed_seeds': [r['seed'] for r in selected], 'planned_seeds': config['seeds']}
        for metric in metrics_keys:
            values = [r[metric] for r in selected if isinstance(r.get(metric), (int, float)) and r.get(metric) is not None]
            summary[metric+'_mean'] = float(np.mean(values)) if values else None
            summary[metric+'_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summaries.append(summary)
    result = {'status': 'complete' if len(rows) == len(config['seeds'])*len(config['variants']) else 'partial',
        'evaluation_split': split, 'rows': rows, 'mean_and_sample_std': summaries,
        'limits': 'Original predicts XY only; missing XYZ metrics are null, never substituted with confidence or fabricated Z.'}
    atomic_json(suite/'comparison.json', result)
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        tmp = suite/'comparison.csv.tmp'
        with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        replace_with_retry(tmp, suite/'comparison.csv')
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)
    return result


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = make_parser(); args = parser.parse_args(argv)
    resume = args.resume_suite is not None
    if resume:
        suite = args.resume_suite.resolve()
        saved = json.loads((suite/'suite_config.json').read_text(encoding='utf-8'))
        # Resume restores the exact recipe. max_steps is an interruption control.
        saved['max_steps'] = args.max_steps
        args = SimpleNamespace(**saved)
        for key in PATH_KEYS:
            if getattr(args, key, None) is not None:
                setattr(args, key, Path(getattr(args, key)))
        args.resume_suite = suite
    else:
        apply_recipe(args)
        if len(args.variants) == 1 and args.variants[0] in VARIANT_PRESETS[args.dataset]:
            args.variants = list(VARIANT_PRESETS[args.dataset][args.variants[0]])
        stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S_%f')
        split_tag = f'_{args.mmfi_split}' if (args.dataset == 'mmfi' and getattr(args, 'mmfi_split', None)) else ''
        suite = args.output/f'{args.mode}_{args.dataset}{split_tag}_{args.stage}_{stamp}'
    if any(v not in VARIANTS[args.dataset] for v in args.variants) or len(set(args.variants)) != len(args.variants):
        parser.error('Unknown or repeated variant; use --variants official_mmfi, official_v8, sota_wipose, sota_mmfi, sota_all, compare_mmfi, ablation_mmfi, compare_v8, ablation_v8, compare_v7, ablation_v7, or all')
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Distinct nonnegative seeds required')
    if args.mode == 'pilot' and args.stage == 'final':
        parser.error('Pilot uses development only; no test tuning')
    if not args.dataset_root and not args.dataset_zip:
        parser.error('Provide a dataset path')
    if args.dataset == 'wipose' and args.dataset_zip:
        parser.error('WiPose requires an extracted directory')
    if args.dataset_zip and args.workers and args.cache == 'off':
        parser.error('MM-Fi ZIP workers need mmap cache; otherwise use --workers 0')
    if min(args.window, args.batch_size, args.eval_batch_size, args.epochs, args.cpu_threads, args.checkpoint_every, args.log_every, args.parameter_check_every, args.decoder_hidden_dim) < 1 or args.window < 2:
        parser.error('Positive counts and window>=2 required')
    numeric = [args.lr, args.momentum, args.weight_decay, args.grad_clip, args.lambda_bone,
               getattr(args, 'lambda_bvec', 0.0) or 0.0,
               args.lambda_smooth, args.lambda_sym, args.lambda_rel, args.validation_fraction,
               args.decoder_negative_slope, args.decoder_dropout, args.aux_beta, args.primary_eps, args.primary_conf_floor]
    if (not all(math.isfinite(v) and v >= 0 for v in numeric) or args.lr <= 0 or not 0 < args.validation_fraction < 1
            or not 0 < args.decoder_negative_slope < 1 or not 0 <= args.decoder_dropout < 1 or args.aux_beta <= 0
            or args.primary_eps <= 0 or not 0.0 <= args.primary_conf_floor <= 1.0):
        parser.error('Invalid numeric hyperparameter')
    if min(args.workers, args.split_seed, args.validation_seed, args.warmup_epochs, args.lr_warmup_epochs, args.max_steps, args.trainability_every) < 0:
        parser.error('Negative count/seed/interval')
    if min(args.pilot_train_windows, args.pilot_eval_windows) < 1:
        parser.error('Pilot windows must be positive')
    if args.select_metric and 'xyz' in args.select_metric and (any(v in args.variants for v in ('original', 'original_paper_exact', 'original_fair_64')) or args.dataset == 'wipose'):
        parser.error('XYZ selection requires verified XYZ output in every selected variant')
    if args.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    suite.mkdir(parents=True, exist_ok=resume)
    with RunLock(suite), (suite/'suite.log').open('a', encoding='utf-8') as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                atomic_json(suite/'status.json', {'status': 'running', 'mode': args.mode})
                args.source_fingerprint = record_source(ROOT, suite, resume=resume)
                if not resume:
                    atomic_json(suite/'suite_config.json', vars(args))
                    atomic_json(suite/'command.json', {'argv': sys.argv if argv is None else argv, 'cwd': str(Path.cwd())})
                    packages = {}
                    for name in ('torch', 'torchvision', 'numpy', 'scipy', 'mat73', 'h5py', 'scikit-learn'):
                        try:
                            packages[name] = version(name)
                        except PackageNotFoundError:
                            packages[name] = None
                    atomic_json(suite/'environment.json', {'python': sys.version, 'platform': platform.platform(),
                        'packages': packages, 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None})
                    atomic_json(suite/'protocol.json', {'version': 9 if args.recipe == 'mmfi' else 8, 'recipe': args.recipe,
                        'wipose_split': getattr(args, 'wipose_split', 'group_70_30'),
                        'mmfi_protocol': getattr(args, 'mmfi_protocol', None),
                        'mmfi_split': getattr(args, 'mmfi_split', None),
                        'eval_coverage': args.eval_coverage,
                        'train_window_sampling': args.train_window_sampling,
                        'main_comparison': 'official_mmfi (original_paper_exact, original_xyz_fair_64, mmfi_mse, mmfi_full) or official_v8',
                        'fairness': 'original_paper_exact reproduces upstream main.py / att_wipose.py verbatim; original_xyz_fair_64 / original_fair_64 gives unchanged HPE-Li 64 independent shuffled frames + warmup_cosine; mmfi_mse / v8_mse isolates pure architecture under plain MSE; mmfi_full / v8_full adds Charbonnier-MPJPE + KinematicPoseLoss (with 3D directed bone-vector L_bvec on MM-Fi). All evaluated on 100.00% Test frames and paper test_split50.',
                        'training_recipe': f'{args.optimizer}(lr={args.lr}, wd={args.weight_decay}), schedule={args.schedule} (lr_warmup={args.lr_warmup_epochs}), epochs={args.epochs}, window={args.window}, batch_windows={args.batch_size} ({args.batch_size*args.window} frames/step), grad_clip={args.grad_clip}, csi_aug={args.csi_aug}',
                        'dsk': 'original controls keep legacy DSK; proposed uses Corrected Residual DSK (plus clean Stage-3 ResidualDSKStage + IntraFrameCSIAggregator on MM-Fi without editing upstream files)',
                        'decoder': f'original keeps unchanged 32-dim ReLU+BN regression; proposed uses WideStabilizedDecoder v8 (hidden={args.decoder_hidden_dim}, LN, LeakyReLU, Pre-LN TemporalSelfAttention, replicate PoseEmbeddingRefiner, anatomical SkeletonCouplingHead GCN)',
                        'temporal_block': 'proposed uses frequency-preserving PoseSubcarrierTCNv8 (Conv2d on [B,C,F,W], replicate padding) + TemporalSelfAttention + PoseEmbeddingRefiner',
                        'loss': f'full uses {args.primary_loss}(eps={args.primary_eps}, conf_floor={args.primary_conf_floor}) + {args.aux_loss_type} aux (bone={args.lambda_bone}, bvec={args.lambda_bvec}, smooth={args.lambda_smooth}, sym={args.lambda_sym}, rel={args.lambda_rel}, warmup={args.warmup_epochs})',
                        'selection': 'fixed final epoch (except original_paper_exact verbatim val50)' if args.stage == 'final' else 'common XY validation MPJPE by default; test untouched',
                        'units': 'WiPose scaled pixels, XY; MM-Fi labels explicitly converted to metres, XYZ',
                        'claims': 'No accuracy improvement claimed before controlled real-data experiments.'})
                bundle = proposal_bundle(args)
                if resume:
                    old = json.loads((suite/'split.json').read_text(encoding='utf-8'))
                    if old != bundle.split:
                        raise ValueError('Dataset split/order changed; refusing resume')
                else:
                    atomic_json(suite/'split.json', bundle.split)
                print(f'Suite: {suite}\nRecipe: {args.recipe} ({args.optimizer}, {args.schedule}, ep={args.epochs}, bs={args.batch_size})\nWindows train={len(bundle.train)} val={len(bundle.val) if bundle.val else 0} test={len(bundle.test)}; frames/update={args.batch_size*bundle.window}', flush=True)
                if args.mode == 'preflight':
                    results = [preflight_model(args, v, bundle) for v in args.variants]
                    atomic_json(suite/'preflight.json', {'status': 'pass', 'results': results, 'accuracy_evaluated': False})
                    for row in results:
                        print(json.dumps(row), flush=True)
                    atomic_json(suite/'status.json', {'status': 'preflight_pass'})
                    return 0
                for seed in args.seeds:
                    for variant in args.variants:
                        out = suite/f'seed_{seed}'/variant
                        status_path = out/'status.json'
                        if resume and status_path.exists() and json.loads(status_path.read_text())['status'] == 'complete':
                            continue
                        out.mkdir(parents=True, exist_ok=resume)
                        checkpoint = out/'last.pt' if resume and (out/'last.pt').exists() else None
                        with RunLock(out), (out/'train.log').open('a', encoding='utf-8') as train_log:
                            with redirect_stdout(Tee(sys.stdout, train_log)), redirect_stderr(Tee(sys.stderr, train_log)):
                                atomic_json(status_path, {'status': 'running', 'seed': seed, 'variant': variant})
                                try:
                                    result = fit(settings(args, variant, seed, checkpoint), args.dataset, VARIANTS[args.dataset][variant], bundle, out)
                                except BaseException:
                                    atomic_json(status_path, {'status': 'interrupted' if isinstance(sys.exc_info()[1], KeyboardInterrupt) else 'failed', 'error': traceback.format_exc()})
                                    raise
                                atomic_json(status_path, {'status': result, 'seed': seed, 'variant': variant})
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        compare(suite)
                        if result == 'interrupted':
                            atomic_json(suite/'status.json', {'status': 'interrupted'}); return 0
                atomic_json(suite/'status.json', {'status': 'complete', 'comparison': compare(suite)['status']})
                return 0
            except KeyboardInterrupt:
                atomic_json(suite/'status.json', {'status': 'interrupted'}); return 130
            except Exception:
                error = traceback.format_exc(); print(error, flush=True)
                atomic_json(suite/'status.json', {'status': 'failed', 'error': error}); return 1


if __name__ == '__main__':
    raise SystemExit(main())
