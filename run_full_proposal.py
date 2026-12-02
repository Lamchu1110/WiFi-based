"""Train ST-DSKPose Full v7 against unchanged HPE-Li under a unified fair recipe.

v7 builds directly on v6's verified findings with four focused, ablatable upgrades:
  1. Unified convergence recipe (applied identically to both original and v7):
     AdamW(lr=1e-3, wd=1e-4) + warmup_cosine schedule + 60 epochs + batch_size=8 (64 frames/update)
     + grad_clip=1.0 (while preserving --recipe v6_sgd for exact SGD reproduction).
  2. Corrected DSK frequency-channel layout (dsk_layout='corrected') on v7 variants only.
  3. WideStabilizedDecoder (in_dim -> 128 -> LN + LeakyReLU -> Dropout -> 128 -> LN + LeakyReLU -> J*D)
     removing the 32-dim rank bottleneck (critical for 51-dim MM-Fi 3D) and decoder BatchNorm drift.
  4. Upgraded Pose-Axis Temporal Modeling (GroupNorm PoseMultiScaleTCNv7 with dilations (1,2) +
     lightweight 128-dim PoseEmbeddingRefiner before fc3) and balanced KinematicPoseLoss v7
     (unweighted primary MSE + SmoothL1 + confidence weighting on WiPose aux terms + root-relative L_rel).

Unchanged HPE-Li (`original`) keeps legacy DSK, standard pooling, legacy 32-dim ReLU decoder,
no TCN, and plain MSE. Development never evaluates test; final uses a fixed epoch and all outer train.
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
from model import STHPE
from training import fit, SCENARIOS, pose_objective, seed_all
from utils.experiment_archive import record_source
from utils.losses import KinematicPoseLoss
from utils.runtime import RunLock, Tee, atomic_json, replace_with_retry
from utils.trainability import DecoderHealthTracker, count_active_parameters

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    'wipose': {
        'original':       'baseline',
        'v7_dsk_dec':     'baseline',
        'v7_tcn':         'tcn',
        'v7_kinematic':   'xy_kinematic',
        'v7_full':        'xy_full',
        'full':           'xy_full',
        'full_v6':        'xy_full',
        'full_v5':        'xy_full',
        'decoder_fix':    'xy_full',
        'loss_fix':       'xy_full',
        'loss_scaled10x': 'xy_full',
        'full_scaled10x': 'xy_full',
        'pose_tcn':       'tcn',
        'kinematic':      'xy_kinematic',
    },
    'mmfi': {
        'original':       'baseline',
        'v7_dsk_dec':     'xyz',
        'v7_tcn':         'xyz_tcn',
        'v7_kinematic':   'xyz_kinematic',
        'v7_full':        'full',
        'full':           'full',
        'xyz':            'xyz',
        'full_v6':        'full',
        'full_v5':        'full',
        'decoder_fix':    'full',
        'loss_fix':       'full',
        'loss_scaled10x': 'full',
        'full_scaled10x': 'full',
        'pose_tcn':       'xyz_tcn',
        'kinematic':      'xyz_kinematic',
    },
}
VARIANT_PRESETS = {
    'wipose': {
        'compare_v7':  ['original', 'v7_full'],
        'ablation_v7': ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'ablation_v6': ['decoder_fix', 'loss_fix', 'full_v6'],
        'compare_v6':  ['original', 'decoder_fix', 'loss_fix', 'full_v6'],
        'all':         ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'all_full':    ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full_v6', 'full_v5'],
    },
    'mmfi': {
        'compare_v7':  ['original', 'v7_full'],
        'ablation_v7': ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'ablation_v6': ['decoder_fix', 'loss_fix', 'full_v6'],
        'compare_v6':  ['original', 'xyz', 'decoder_fix', 'loss_fix', 'full_v6'],
        'all':         ['original', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full'],
        'all_full':    ['original', 'xyz', 'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full_v6', 'full_v5'],
    },
}
# v7 architectural variants (corrected DSK + WideStabilizedDecoder + v7 temporal modules).
V7_VARIANTS = {'v7_dsk_dec', 'v7_tcn', 'v7_kinematic', 'v7_full', 'full'}
# Legacy variants keeping exact original ReLU decoder.
RELU_DECODER_VARIANTS = {'original', 'xyz', 'full_v5', 'loss_fix', 'loss_scaled10x'}
# Legacy v5/v6 loss controls.
V5_LOSS_VARIANTS = {'full_v5', 'decoder_fix'}
SCALED10X_LOSS_VARIANTS = {'loss_scaled10x', 'full_scaled10x'}
V6_LOSS_VARIANTS = {'full_v6', 'loss_fix', 'kinematic'}
PATH_KEYS = ('dataset_root','dataset_zip','config','sequence_manifest','cache_dir','output','resume_suite')

RECIPES = {
    'v7': {
        'optimizer': 'adamw',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 1e-4,
        'schedule': 'warmup_cosine',
        'lr_warmup_epochs': 5,
        'epochs_train': 60,
        'batch_size': 8,
        'grad_clip': 1.0,
        'warmup_epochs': 5,
        'lambda_bone': 0.02,
        'lambda_smooth': 0.04,
        'lambda_sym': 0.005,
        'lambda_rel': 0.02,
    },
    'v6_sgd': {
        'optimizer': 'sgd',
        'lr': 0.001,
        'momentum': 0.9,
        'weight_decay': 0.0,
        'schedule': 'constant',
        'lr_warmup_epochs': 0,
        'epochs_train': 50,
        'batch_size': 4,
        'grad_clip': 0.0,
        'warmup_epochs': 10,
        'lambda_bone': 0.02,
        'lambda_smooth': 0.02,
        'lambda_sym': 0.005,
        'lambda_rel': 0.0,
    },
}


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', choices=['v7', 'v6_sgd'], default='v7',
                   help='Unified training recipe applied identically to original and proposed variants (default: v7)')
    p.add_argument('--dataset', choices=['wipose', 'mmfi'], default='wipose')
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
                   help='Main comparison by default; presets: compare_v7, ablation_v7, compare_v6, ablation_v6, all, all_full')
    p.add_argument('--seeds', nargs='+', type=int, default=None, help='Default train: 0 1 2; pilot/preflight: 0')
    p.add_argument('--epochs', type=int, default=None, help='Default from recipe (v7: 60, v6_sgd: 50); pilot: 2')
    p.add_argument('--window', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=None, help='WINDOWS per update (v7 default 8 -> 64 frames; v6_sgd default 4 -> 32 frames)')
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--split-seed', type=int, default=41)
    p.add_argument('--validation-seed', type=int, default=17)
    p.add_argument('--validation-fraction', type=float, default=.1)
    p.add_argument('--optimizer', choices=['sgd', 'adamw'], default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--momentum', type=float, default=None)
    p.add_argument('--weight-decay', type=float, default=None)
    p.add_argument('--schedule', choices=['constant', 'cosine', 'warmup_cosine'], default=None)
    p.add_argument('--lr-warmup-epochs', type=int, default=None)
    p.add_argument('--csi-aug', choices=['off', 'mild'], default='off',
                   help='Optional mild CSI augmentation applied identically to all variants (default: off)')
    p.add_argument('--decoder-activation', choices=['relu', 'leaky_relu', 'gelu'], default='leaky_relu',
                   help='Decoder activation for legacy improved variants; original always keeps relu')
    p.add_argument('--decoder-negative-slope', type=float, default=.1, help='LeakyReLU negative slope for improved decoder')
    p.add_argument('--decoder-hidden-dim', type=int, default=128, help='Hidden width for v7 WideStabilizedDecoder')
    p.add_argument('--decoder-dropout', type=float, default=.1, help='FC1 dropout for v7 WideStabilizedDecoder')
    p.add_argument('--aux-loss-type', choices=['l1_mse', 'smooth_l1'], default='smooth_l1',
                   help='Auxiliary loss formula for v6/v7 improved-loss variants')
    p.add_argument('--aux-beta', type=float, default=.05, help='SmoothL1 transition beta (0.05 = 50 px WiPose / 50 mm MM-Fi)')
    p.add_argument('--no-aux-confidence-weighting', action='store_true',
                   help='Disable clamped [0,1] confidence weighting on WiPose auxiliary terms')
    p.add_argument('--warmup-epochs', type=int, default=None)
    p.add_argument('--lambda-bone', type=float, default=None)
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
    p.add_argument('--output', type=Path, default=ROOT/'runs_full_proposal_v7')
    p.add_argument('--resume-suite', type=Path)
    return p


def apply_recipe(args):
    """Fill unspecified hyperparameters from the selected recipe (explicit CLI flags always win)."""
    rec = RECIPES[args.recipe]
    for key in ('optimizer', 'lr', 'momentum', 'weight_decay', 'schedule', 'lr_warmup_epochs',
                'batch_size', 'grad_clip', 'warmup_epochs',
                'lambda_bone', 'lambda_smooth', 'lambda_sym', 'lambda_rel'):
        if getattr(args, key, None) is None:
            setattr(args, key, rec[key])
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
    is_v7 = variant in V7_VARIANTS

    if is_v7:
        dsk_layout = 'corrected'
        decoder_type = 'wide_ln'
        decoder_activation = 'leaky_relu'
        temporal_block = 'pose_multiscale_v7' if use_tcn else 'legacy'
    else:
        dsk_layout = 'legacy'
        decoder_type = 'legacy'
        decoder_activation = 'relu' if variant in RELU_DECODER_VARIANTS else args.decoder_activation
        temporal_block = 'pose_multiscale' if use_tcn else 'legacy'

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
    else:
        aux_loss_type = args.aux_loss_type
        aux_beta = args.aux_beta
        aux_conf = (not args.no_aux_confidence_weighting) and (args.dataset == 'wipose')
        lb, ls, lsym, lrel = args.lambda_bone, args.lambda_smooth, args.lambda_sym, args.lambda_rel

    return SimpleNamespace(**{**vars(args),
        'full_proposal_version': 7, 'seed': seed, 'resume': resume, 'legacy_objective': False,
        'objective_mode': 'paper_mse', 'metric_visibility': 'all', 'keep_last_batch': True,
        'temporal_axis': 'pose', 'dsk_layout': dsk_layout, 'pooling_mode': 'standard',
        'temporal_block': temporal_block,
        'decoder_type': decoder_type, 'decoder_hidden_dim': args.decoder_hidden_dim,
        'decoder_dropout': args.decoder_dropout,
        'decoder_activation': decoder_activation, 'decoder_negative_slope': args.decoder_negative_slope,
        'aux_loss_type': aux_loss_type, 'aux_beta': aux_beta, 'aux_confidence_weighting': aux_conf,
        'track_decoder_health': True,
        'amp': args.precision == 'bf16', 'amp_dtype': 'bfloat16', 'symmetry_mode': 'target',
        'select_metric': args.select_metric or f'MPJPE_xy_{unit}', 'select_mode': 'min',
        'selection_policy': 'final' if args.stage == 'final' else 'validation',
        'evaluate_test': args.stage == 'final', 'save_predictions': True, 'preflight_only': False,
        # Explicitly inactive in non-kinematic variants: serialized configs reflect actual losses.
        'lambda_bone': lb, 'lambda_smooth': ls, 'lambda_sym': lsym, 'lambda_rel': lrel,
    })


def preflight_model(args, variant, bundle):
    """Forward/backward on train frames, with all auxiliary terms active; no step."""
    cfg = settings(args, variant, args.seeds[0])
    use_tcn, xyz, kinematic = SCENARIOS[VARIANTS[args.dataset][variant]]
    seed_all(cfg.seed, cfg.deterministic)
    model = STHPE(args.dataset, use_tcn, xyz, 'pose', cfg.dsk_layout, cfg.pooling_mode, cfg.temporal_block,
                  decoder_activation=cfg.decoder_activation, decoder_negative_slope=cfg.decoder_negative_slope,
                  decoder_type=cfg.decoder_type, decoder_hidden_dim=cfg.decoder_hidden_dim,
                  decoder_dropout=cfg.decoder_dropout).to(args.device)
    samples = [bundle.train[i] for i in range(min(cfg.batch_size, 2))]
    x = torch.stack([s['input_wifi-csi'] for s in samples]).to(args.device)
    gt = torch.stack([s['output'] for s in samples]).to(args.device)
    param_counts = count_active_parameters(model, x)
    # Match training's independent dropout RNG across architectures.
    seed_all(cfg.seed + 1, cfg.deterministic)
    model.train()
    with DecoderHealthTracker(model.backbone.regression) as tracker:
        prediction = model(x)[0]
    criterion = KinematicPoseLoss(args.dataset, cfg.lambda_bone, cfg.lambda_smooth, cfg.lambda_sym,
                                  cfg.warmup_epochs, aux_loss_type=cfg.aux_loss_type, aux_beta=cfg.aux_beta,
                                  aux_confidence_weighting=cfg.aux_confidence_weighting,
                                  lambda_rel=cfg.lambda_rel).to(args.device)
    grad_balance = None
    if kinematic:
        conf = gt[..., 2] if bundle.target_format == 'xy_conf' else None
        loss, parts = criterion(prediction, gt[..., :prediction.shape[-1]], epoch=cfg.warmup_epochs,
                                return_components=True, confidence=conf)
        g_mse = torch.autograd.grad(parts['L_mse'], prediction, retain_graph=True)[0].detach().reshape(-1)
        g_aux = torch.autograd.grad(loss - parts['L_mse'], prediction, retain_graph=True)[0].detach().reshape(-1)
        mse_norm, aux_norm = float(g_mse.norm()), float(g_aux.norm())
        grad_balance = {
            'aux_over_mse_pred_grad_ratio': aux_norm / mse_norm if mse_norm > 0 else None,
            'aux_mse_pred_grad_cosine': float(torch.nn.functional.cosine_similarity(g_aux.unsqueeze(0), g_mse.unsqueeze(0)).item()) if mse_norm > 0 and aux_norm > 0 else None,
            'total_mse_pred_grad_cosine': float(torch.nn.functional.cosine_similarity((g_mse + g_aux).unsqueeze(0), g_mse.unsqueeze(0)).item()) if mse_norm > 0 else None,
        }
    else:
        loss = pose_objective(prediction, gt, bundle.target_format, objective_mode='paper_mse')
        parts = {'L_mse': loss}
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError('Nonfinite loss/gradient in preflight')
    result = {
        'variant': variant, 'input_shape': list(x.shape), 'output_shape': list(prediction.shape),
        'dsk_layout': cfg.dsk_layout, 'decoder_type': cfg.decoder_type,
        'decoder_hidden_dim': cfg.decoder_hidden_dim if cfg.decoder_type == 'wide_ln' else 32,
        'decoder_activation': cfg.decoder_activation, 'decoder_negative_slope': cfg.decoder_negative_slope,
        'temporal_block': cfg.temporal_block,
        'aux_loss_type': cfg.aux_loss_type, 'aux_beta': cfg.aux_beta, 'aux_confidence_weighting': cfg.aux_confidence_weighting,
        'lambdas': {'bone': cfg.lambda_bone, 'smooth': cfg.lambda_smooth, 'sym': cfg.lambda_sym, 'rel': cfg.lambda_rel},
        'loss': float(loss.detach()), 'components': {k: float(v.detach()) for k, v in parts.items()},
        'grad_balance_at_pred': grad_balance, 'decoder_health': tracker.summary(),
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
            rows.append({'variant': variant, 'seed': seed, 'dataset': config['dataset'], 'evaluation_split': split,
                'dsk_layout': meta.get('dsk_layout'), 'decoder_type': meta.get('decoder_type'),
                'decoder_activation': meta.get('decoder_activation'),
                'temporal_block': meta.get('temporal_block'),
                'aux_loss_type': meta.get('aux_loss_type'),
                'optimizer': meta.get('optimizer'), 'schedule': meta.get('schedule'),
                'selected_epoch': metrics.get('best_epoch', metrics.get('evaluated_epoch')),
                'train_windows': meta['train_samples'], 'frames_per_update': meta['frames_per_batch'],
                **{k: v for k, v in metrics.items() if k not in ('best_epoch', 'best_score', 'evaluated_epoch', 'selection_policy', 'evaluation_split')}})
    metrics_keys = sorted({k for row in rows for k in row if any(k.startswith(s) for s in (
        'MPJPE', 'PA_MPJPE', 'PCK', 'R.', 'L.', 'velocity', 'acceleration', 'decoder_fc1', 'pred_pose_std'))})
    summaries = []
    for variant in config['variants']:
        selected = [r for r in rows if r['variant'] == variant]
        summary = {'variant': variant, 'completed_seeds': [r['seed'] for r in selected], 'planned_seeds': config['seeds']}
        for metric in metrics_keys:
            values = [r[metric] for r in selected if r.get(metric) is not None]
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
        suite = args.output/f'{args.mode}_{args.dataset}_{args.stage}_{stamp}'
    if any(v not in VARIANTS[args.dataset] for v in args.variants) or len(set(args.variants)) != len(args.variants):
        parser.error('Unknown or repeated variant; use --variants compare_v7, ablation_v7, original v7_full, compare_v6, ablation_v6, or all')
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
    numeric = [args.lr, args.momentum, args.weight_decay, args.grad_clip, args.lambda_bone, args.lambda_smooth,
               args.lambda_sym, args.lambda_rel, args.validation_fraction, args.decoder_negative_slope,
               args.decoder_dropout, args.aux_beta]
    if (not all(math.isfinite(v) and v >= 0 for v in numeric) or args.lr <= 0 or not 0 < args.validation_fraction < 1
            or not 0 < args.decoder_negative_slope < 1 or not 0 <= args.decoder_dropout < 1 or args.aux_beta <= 0):
        parser.error('Invalid numeric hyperparameter')
    if min(args.workers, args.split_seed, args.validation_seed, args.warmup_epochs, args.lr_warmup_epochs, args.max_steps, args.trainability_every) < 0:
        parser.error('Negative count/seed/interval')
    if min(args.pilot_train_windows, args.pilot_eval_windows) < 1:
        parser.error('Pilot windows must be positive')
    if args.select_metric and 'xyz' in args.select_metric and ('original' in args.variants or args.dataset == 'wipose'):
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
                    atomic_json(suite/'protocol.json', {'version': 7, 'recipe': args.recipe,
                        'main_comparison': 'original vs v7_full (and ablation_v7: original, v7_dsk_dec, v7_tcn, v7_kinematic, v7_full)',
                        'fairness': 'original (unchanged HPE-Li architecture) and all v7 variants share the exact same optimizer, LR schedule, epochs, batch size, grad clip, augmentation, split, seeds, and evaluation metrics',
                        'training_recipe': f'{args.optimizer}(lr={args.lr}, wd={args.weight_decay}), schedule={args.schedule} (lr_warmup={args.lr_warmup_epochs}), epochs={args.epochs}, batch_windows={args.batch_size} ({args.batch_size*args.window} frames/step), grad_clip={args.grad_clip}, csi_aug={args.csi_aug}',
                        'temporal_axis': 'ordered pose frames W; not within-frame CSI samples T',
                        'dsk': 'original/v5/v6 controls keep legacy DSK; v7 improved variants use corrected frequency-channel DSK layout',
                        'decoder': f'original keeps unchanged 32-dim ReLU+BN regression; v7 variants use WideStabilizedDecoder (hidden={args.decoder_hidden_dim}, LayerNorm, LeakyReLU({args.decoder_negative_slope}), no post-FC2 dropout)',
                        'temporal_block': 'v7 temporal variants use GroupNorm PoseMultiScaleTCNv7 (dilations 1,2) + zero-init PoseEmbeddingRefiner (128-dim) before fc3',
                        'loss': f'Primary MSE always unweighted over all joints; v7 aux uses SmoothL1(beta={args.aux_beta}) + WiPose clamped [0,1] confidence weighting (bone={args.lambda_bone}, smooth={args.lambda_smooth}, sym={args.lambda_sym}, root-relative={args.lambda_rel}, warmup={args.warmup_epochs})',
                        'selection': 'fixed final epoch' if args.stage == 'final' else 'common XY validation MPJPE by default; test untouched',
                        'units': 'WiPose scaled pixels, XY; MM-Fi labels explicitly converted to metres, XYZ',
                        'batch_unit': 'windows; effective frame batch = batch_size*window',
                        'split_compatibility': 'Identical WiPose recording-group split (seeds 41/17, W=8) to v5/v6; MM-Fi supports --mmfi-split (random_split / cross_subject_split / cross_scene_split)',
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
