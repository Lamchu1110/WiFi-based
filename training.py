"""Shared version-2 trainer: controlled windows, safe resume and streaming metrics."""
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from model import STHPE, build_model
from utils.losses import KinematicPoseLoss
from utils.metrics import PoseMetrics
from utils.runtime import atomic_json,atomic_save,rng_state,restore_rng,replace_with_retry
from utils.data_loading import OrderedSampler,make_loader
from utils.trainability import TemporalMonitor,DecoderHealthTracker,supports_decoder_health,count_active_parameters


SCENARIOS = {
    'baseline':(False,False,False), 'tcn':(True,False,False),
    'xyz':(False,True,False), 'xyz_tcn':(True,True,False),
    'xyz_kinematic':(False,True,True), 'full':(True,True,True),
    'xy_kinematic':(False,False,True), 'xy_full':(True,False,True),
}


def pose_objective(pred,gt,target_format,legacy=False,objective_mode=None):
    pred,gt = pred.float(),gt.float()
    target = gt[...,:pred.shape[-1]]
    if objective_mode == 'paper_mse':
        return torch.nn.functional.mse_loss(pred,target)
    if legacy:
        if pred.shape[-1] != 2:
            raise ValueError('Legacy objective only supports XY')
        return torch.nn.functional.mse_loss(pred*gt[...,2:3],target*gt[...,2:3])/32
    if target_format == 'xy_conf':
        confidence = gt[...,2:3]
        if (confidence < 0).any() or not torch.isfinite(confidence).all():
            raise ValueError('Confidence must be finite and nonnegative')
        denominator = confidence.sum()*pred.shape[-1]
        if denominator <= 0:
            raise ValueError('No visible joints in training batch')
        return ((pred-target).square()*confidence).sum()/denominator
    return torch.nn.functional.mse_loss(pred,target)


def evaluate(model,dataset,device,name,target_format,batch_size,coordinate_unit='m',workers=0,metric_visibility='visible',prediction_path=None,track_decoder_health=False):
    model.eval()
    metrics = PoseMetrics(name,model.direct_3d,coordinate_unit)
    generator = torch.Generator().manual_seed(123456)
    loader = make_loader(dataset,batch_size,device,workers,generator=generator)
    predictions, targets = [], []
    xy_count = 0
    xy_mean = np.zeros(model.joints * 2, dtype=np.float64)
    xy_m2 = np.zeros(model.joints * 2, dtype=np.float64)
    tracker = DecoderHealthTracker(model.backbone.regression) if (track_decoder_health and supports_decoder_health(model)) else None
    with torch.inference_mode():
        if tracker is not None:
            tracker.__enter__()
        try:
            for batch in loader:
                x = batch['input_wifi-csi'].float().to(device,non_blocking=True)
                gt = batch['output'].float()
                prediction = model(x)[0].float().cpu().numpy()
                metrics.update(prediction,gt.numpy(),gt[...,2].numpy() if target_format=='xy_conf' and metric_visibility=='visible' else None)
                if track_decoder_health:
                    xy = prediction[..., :2].astype(np.float64).reshape(-1, model.joints * 2)
                    n_b = int(xy.shape[0])
                    if n_b > 0:
                        b_mean = xy.mean(axis=0)
                        b_m2 = np.square(xy - b_mean).sum(axis=0)
                        delta = b_mean - xy_mean
                        new_count = xy_count + n_b
                        xy_mean = xy_mean + delta * (n_b / new_count)
                        xy_m2 = xy_m2 + b_m2 + np.square(delta) * (xy_count * n_b / new_count)
                        xy_count = new_count
                if prediction_path is not None:
                    predictions.append(prediction)
                    targets.append(gt.numpy())
        finally:
            if tracker is not None:
                tracker.__exit__(None, None, None)
    if prediction_path is not None:
        # Evaluation loader is ordered; split.json records the corresponding sample IDs.
        path = prediction_path.with_name(prediction_path.name+'.tmp')
        with path.open('wb') as stream:
            np.savez_compressed(stream,prediction=np.concatenate(predictions),target=np.concatenate(targets))
        replace_with_retry(path,prediction_path)
    result = metrics.result()
    if tracker is not None:
        result.update(tracker.summary())
    if track_decoder_health:
        unit_suffix = 'px' if coordinate_unit == 'scaled_pixel' else 'mm'
        if xy_count > 0:
            var = np.maximum(xy_m2 / xy_count, 0.0)
            result[f'pred_pose_std_{unit_suffix}'] = float(np.sqrt(var).mean() * 1000.0)
        else:
            result[f'pred_pose_std_{unit_suffix}'] = None
    return result


def _evaluate_frame_subset(model, full_split, indices, device, name, target_format, frame_batch_size,
                           coordinate_unit='m', metric_visibility='visible'):
    """Fast frame-level evaluation on an explicit subset of FullCoverageSplit (e.g. att_wipose val50)."""
    model.eval()
    metrics = PoseMetrics(name, model.direct_3d, coordinate_unit)
    with torch.inference_mode():
        for start in range(0, len(indices), frame_batch_size):
            batch_idx = indices[start:start + frame_batch_size]
            samples = [full_split[i] for i in batch_idx]
            x = torch.stack([s['input_wifi-csi'] for s in samples]).float().to(device, non_blocking=True)
            gt = torch.stack([s['output'] for s in samples]).float()
            pred = model(x)[0].float().cpu().numpy()
            metrics.update(pred, gt.numpy(),
                           gt[..., 2].numpy() if target_format == 'xy_conf' and metric_visibility == 'visible' else None)
    return metrics.result()


def evaluate_full_coverage(model, full_split, device, name, target_format, eval_batch_size, window,
                           coordinate_unit='m', workers=0, metric_visibility='visible',
                           prediction_path=None, track_decoder_health=False, split50_indices=None):
    """Evaluate any frame-level or pose-window model on 100.00% of frames in full_split.

    - Frame-level models run batched 4D inference on all frames in order.
    - Pose-window temporal models run overlapping sliding windows (stride=max(1, W//2)) strictly
      within each contiguous recording segment (never crossing boundaries), averaging overlaps,
      and evaluate short segments (1 <= L < W) directly so 0 frames are dropped.
    - Computes exact within-segment velocity/acceleration for every model.
    """
    model.eval()
    n_total = len(full_split)
    coords = 3 if model.direct_3d else 2
    pred_sum = np.zeros((n_total, model.joints, coords), dtype=np.float64)
    pred_cnt = np.zeros((n_total,), dtype=np.int64)
    first_gt = full_split[0]['output'].float().numpy()
    targets = np.zeros((n_total, *first_gt.shape), dtype=np.float32)
    tracker = DecoderHealthTracker(model.backbone.regression) if (track_decoder_health and supports_decoder_health(model)) else None

    use_windows = bool(model.use_tcn and model.temporal_axis == 'pose')
    frame_batch_size = max(1, int(eval_batch_size) * max(int(window), 1))

    with torch.inference_mode():
        if tracker is not None:
            tracker.__enter__()
        try:
            # Always populate targets in exact frame order.
            for i in range(n_total):
                targets[i] = full_split[i]['output'].float().numpy()

            if not use_windows:
                for start in range(0, n_total, frame_batch_size):
                    end = min(n_total, start + frame_batch_size)
                    x = torch.stack([full_split[i]['input_wifi-csi'] for i in range(start, end)]).float().to(
                        device, non_blocking=True)
                    pred = model(x)[0].float().cpu().numpy()
                    pred_sum[start:end] = pred
                    pred_cnt[start:end] = 1
            else:
                stride = max(1, int(window) // 2)
                full_jobs = []
                short_by_len = {}
                for seg_idx, (off, end) in enumerate(full_split.segment_slices):
                    seg_len = end - off
                    if seg_len >= window:
                        starts = list(range(0, seg_len - window + 1, stride))
                        if starts[-1] + window < seg_len:
                            starts.append(seg_len - window)
                        for s in starts:
                            full_jobs.append((off + s, window))
                    else:
                        short_by_len.setdefault(seg_len, []).append(off)

                for b_start in range(0, len(full_jobs), max(1, int(eval_batch_size))):
                    jobs = full_jobs[b_start:b_start + max(1, int(eval_batch_size))]
                    x = torch.stack([
                        torch.stack([full_split[off + t]['input_wifi-csi'] for t in range(w)])
                        for off, w in jobs
                    ]).float().to(device, non_blocking=True)
                    preds_b = model(x)[0].float().cpu().numpy()
                    for bi, (off, w) in enumerate(jobs):
                        pred_sum[off:off + w] += preds_b[bi]
                        pred_cnt[off:off + w] += 1

                allow_w1 = (getattr(model, 'temporal_block', 'legacy') == 'pose_subcarrier_v8')
                for seg_len, offsets in sorted(short_by_len.items()):
                    for b_start in range(0, len(offsets), max(1, int(eval_batch_size))):
                        offs = offsets[b_start:b_start + max(1, int(eval_batch_size))]
                        if seg_len == 1 and not allow_w1:
                            x = torch.stack([
                                torch.stack([full_split[off]['input_wifi-csi'], full_split[off]['input_wifi-csi']])
                                for off in offs
                            ]).float().to(device, non_blocking=True)
                            preds_b = model(x)[0][:, :1].float().cpu().numpy()
                        else:
                            x = torch.stack([
                                torch.stack([full_split[off + t]['input_wifi-csi'] for t in range(seg_len)])
                                for off in offs
                            ]).float().to(device, non_blocking=True)
                            preds_b = model(x)[0].float().cpu().numpy()
                        for bi, off in enumerate(offs):
                            pred_sum[off:off + seg_len] += preds_b[bi]
                            pred_cnt[off:off + seg_len] += 1
        finally:
            if tracker is not None:
                tracker.__exit__(None, None, None)

    if not (pred_cnt >= 1).all():
        raise RuntimeError('Full-coverage evaluator missed at least one frame')
    preds = (pred_sum / pred_cnt[:, None, None]).astype(np.float32)

    metrics = PoseMetrics(name, model.direct_3d, coordinate_unit)
    conf_arg = targets[..., 2] if (target_format == 'xy_conf' and metric_visibility == 'visible') else None
    metrics.update(preds, targets, conf_arg)

    # Exact within-segment velocity & acceleration across all contiguous recording segments.
    mask_all = np.ones(targets.shape[:-1], dtype=bool) if conf_arg is None else (conf_arg > 0)
    for dimensions, suffix in ((2, 'xy'), (3, 'xyz')):
        if dimensions > preds.shape[-1]:
            continue
        for off, end in full_split.segment_slices:
            seg_len = end - off
            if seg_len < 2:
                continue
            p_seg = preds[off:end, :, :dimensions].astype(np.float64)
            g_seg = targets[off:end, :, :dimensions].astype(np.float64)
            m_seg = mask_all[off:end]
            vmask = m_seg[1:] & m_seg[:-1]
            vel = np.diff(p_seg, axis=0) - np.diff(g_seg, axis=0)
            metrics.add(f'velocity_{suffix}_mm_per_frame', np.linalg.norm(vel, axis=-1)[vmask] * 1000.0)
            if seg_len >= 3:
                amask = m_seg[2:] & m_seg[1:-1] & m_seg[:-2]
                acc = np.diff(p_seg, n=2, axis=0) - np.diff(g_seg, n=2, axis=0)
                metrics.add(f'acceleration_{suffix}_mm_per_frame2', np.linalg.norm(acc, axis=-1)[amask] * 1000.0)

    if prediction_path is not None:
        path = prediction_path.with_name(prediction_path.name + '.tmp')
        seg_lens = np.array([end - off for off, end in full_split.segment_slices], dtype=np.int32)
        with path.open('wb') as stream:
            np.savez_compressed(stream, prediction=preds, target=targets, segment_lengths=seg_lens)
        replace_with_retry(path, prediction_path)

    result = metrics.result()
    result['evaluated_frames'] = int(n_total)
    if tracker is not None:
        result.update(tracker.summary())
    if track_decoder_health:
        unit_suffix = 'px' if coordinate_unit == 'scaled_pixel' else 'mm'
        xy = preds[..., :2].astype(np.float64).reshape(-1, model.joints * 2)
        result[f'pred_pose_std_{unit_suffix}'] = float(xy.std(axis=0).mean() * 1000.0) if len(xy) else None

    if split50_indices is not None and len(split50_indices) > 0:
        idx = np.asarray(split50_indices, dtype=np.int64)
        sub_metrics = PoseMetrics(name, model.direct_3d, coordinate_unit)
        sub_conf = targets[idx, ..., 2] if (target_format == 'xy_conf' and metric_visibility == 'visible') else None
        sub_metrics.update(preds[idx], targets[idx], sub_conf)
        sub_res = sub_metrics.result()
        sub_res['evaluated_frames'] = int(len(idx))
        split50_key = 'att_mmfi_test_split50' if name == 'mmfi' else 'att_wipose_test_split50'
        result[split50_key] = sub_res

    return result


def seed_all(seed,deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def apply_csi_augmentation(x, mode='off'):
    """Optional physically mild CSI augmentation applied identically across windows."""
    if mode == 'off':
        return x
    if mode != 'mild':
        raise ValueError(f'Unsupported csi_aug mode: {mode}')
    # Per-window amplitude gain jitter U(0.95, 1.05) + mild additive Gaussian noise (sigma=0.02).
    gain_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    gain = 0.95 + 0.10 * torch.rand(gain_shape, device=x.device, dtype=x.dtype)
    noise = 0.02 * torch.randn_like(x)
    return x * gain + noise


def fit(args,name,scenario,bundle,out):
    optimizer_name = getattr(args,'optimizer','sgd')
    schedule_name = getattr(args,'schedule','v2')
    lr_warmup_epochs = int(getattr(args,'lr_warmup_epochs',0))
    csi_aug = getattr(args,'csi_aug','off')
    keep_last = getattr(args,'keep_last_batch',False)
    selection_policy = getattr(args,'selection_policy','validation')
    objective_mode = getattr(args,'objective_mode',None)
    metric_visibility = getattr(args,'metric_visibility','visible')
    evaluate_test = getattr(args,'evaluate_test',True)
    parameter_check_every = getattr(args,'parameter_check_every',1)
    trainability_every = getattr(args,'trainability_every',0)
    if trainability_every < 0 or lr_warmup_epochs < 0:
        raise ValueError('trainability_every and lr_warmup_epochs must be nonnegative')
    if csi_aug not in ('off', 'mild'):
        raise ValueError(f'Unsupported csi_aug mode: {csi_aug}')
    model_arch = getattr(args,'model_arch',None) or 'sthpe'
    model_options = {key:getattr(args,key,default) for key,default in (
        ('dsk_layout','legacy'),('pooling_mode','auto'),('temporal_block','legacy'),
        ('decoder_activation','relu'),('decoder_negative_slope',0.1),
        ('decoder_type','legacy'),('decoder_hidden_dim',128),('decoder_dropout',0.1),
        ('sk_residual',False))}
    mmfi_ext_options = {}
    if getattr(args, 'mmfi_stage3', False):
        mmfi_ext_options['mmfi_stage3'] = True
    if getattr(args, 'temporal_dilations', None) is not None:
        td = tuple(int(d) for d in args.temporal_dilations)
        if td != (1, 2):
            mmfi_ext_options['temporal_dilations'] = td
    if int(getattr(args, 'skeleton_joint_dim', 24) or 24) != 24:
        mmfi_ext_options['skeleton_joint_dim'] = int(args.skeleton_joint_dim)
    if int(getattr(args, 'skeleton_num_layers', 1) or 1) != 1:
        mmfi_ext_options['skeleton_num_layers'] = int(args.skeleton_num_layers)
    primary_loss = getattr(args,'primary_loss',None) or 'mse'
    primary_eps = float(getattr(args,'primary_eps',None) or 1e-3)
    primary_conf_floor = float(1.0 if getattr(args,'primary_conf_floor',None) is None else args.primary_conf_floor)
    aux_loss_type = getattr(args,'aux_loss_type',None) or 'l1_mse'
    aux_beta = float(getattr(args,'aux_beta',None) or 0.05)
    aux_confidence_weighting = bool(getattr(args,'aux_confidence_weighting',False))
    lambda_rel = float(getattr(args,'lambda_rel',None) or 0.0)
    lambda_bvec = float(getattr(args,'lambda_bvec',None) or 0.0)
    track_decoder_health = bool(getattr(args,'track_decoder_health',False))
    frame_level_train = bool(getattr(args,'frame_level_train',False))
    eval_coverage = getattr(args,'eval_coverage',None) or 'window'
    train_window_sampling = getattr(args,'train_window_sampling',None) or 'fixed'
    if eval_coverage not in ('window', 'full'):
        raise ValueError(f'Unsupported eval_coverage: {eval_coverage}')
    if parameter_check_every < 1:
        raise ValueError('parameter_check_every must be positive')
    workers = getattr(args,'workers',0)
    if selection_policy not in ('validation','final','att_wipose_val50','att_mmfi_val50') or workers < 0:
        raise ValueError('Invalid checkpoint selection policy or workers')
    if selection_policy == 'validation' and bundle.val is None:
        raise ValueError('Validation checkpoint selection needs a validation set')
    if selection_policy in ('att_wipose_val50', 'att_mmfi_val50'):
        if getattr(bundle, 'att_wipose_split50', None) is None or getattr(bundle, 'full_splits', None) is None:
            raise ValueError(f'{selection_policy} selection requires split50 with full_splits')
    if getattr(args,'select_metric',None) is None:
        args.select_metric = 'MPJPE_xy_px' if bundle.coordinate_unit == 'scaled_pixel' else 'MPJPE_xy_mm'
    use_tcn,direct_3d,use_kinematic = SCENARIOS[scenario]
    if direct_3d and bundle.target_format != 'xyz':
        raise ValueError('Direct 3D needs verified XYZ labels; confidence is not Z')
    train_dataset = bundle.full_splits['train'] if (frame_level_train and getattr(bundle, 'full_splits', None)) else bundle.train
    effective_window = 1 if frame_level_train else bundle.window
    if use_kinematic and effective_window < 2:
        raise ValueError('Kinematic temporal training needs ordered W>=2 windows')
    temporal_axis = 'csi' if frame_level_train else args.temporal_axis
    if temporal_axis == 'auto':
        temporal_axis = 'pose' if effective_window > 1 else 'csi'
    if args.legacy_objective and (direct_3d or effective_window != 1):
        raise ValueError('Legacy XY reproduction requires window=1 and an XY scenario')
    if any(not len(s) for s in (train_dataset,bundle.val,bundle.test) if s is not None) or len(train_dataset) < args.batch_size:
        raise ValueError('Insufficient frames/windows; reduce batch/window or verify split')
    if use_tcn and temporal_axis=='pose' and effective_window < 2:
        raise ValueError('Pose TCN needs windows; native WiPose can use --temporal-axis csi')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable in this Python environment; install a CUDA PyTorch build or use --device cpu')
    if keep_last and effective_window == 1 and len(train_dataset) % args.batch_size == 1:
        raise ValueError('Last training batch would have one sample; change batch size or disable --keep-last-batch for BatchNorm')
    if args.amp and device.type != 'cuda':
        raise ValueError('--amp currently supports CUDA only')
    amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
    if args.amp and amp_dtype == torch.bfloat16:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('This GPU does not support BF16. Leave AMP off or explicitly pilot --amp-dtype float16.')
    contract = {
        'architecture_version':STHPE.architecture_version,'dataset':name,'scenario':scenario,'data_fingerprint':bundle.fingerprint,
        'target_format':bundle.target_format,'window':effective_window,'batch_size':args.batch_size,
        'eval_batch_size':args.eval_batch_size,
        'seed':args.seed,'epochs':args.epochs,'lr':args.lr,'momentum':args.momentum,
        'weight_decay':args.weight_decay,'temporal_axis':temporal_axis,'legacy_objective':args.legacy_objective,
        'warmup_epochs':args.warmup_epochs,'lambda_bone':args.lambda_bone,'lambda_smooth':args.lambda_smooth,
        'lambda_sym':args.lambda_sym,'lambda_rel':lambda_rel,'symmetry_mode':args.symmetry_mode,'grad_clip':args.grad_clip,
        'primary_loss':primary_loss,'primary_eps':primary_eps,'primary_conf_floor':primary_conf_floor,
        'aux_loss_type':aux_loss_type,'aux_beta':aux_beta,'aux_confidence_weighting':aux_confidence_weighting,
        'track_decoder_health':track_decoder_health,'csi_aug':csi_aug,
        'frame_level_train':frame_level_train,'eval_coverage':eval_coverage,'train_window_sampling':train_window_sampling,
        'amp':args.amp,'amp_dtype':args.amp_dtype,'deterministic':args.deterministic,'selection':args.select_metric,'selection_mode':args.select_mode,
        'optimizer':optimizer_name,'schedule':schedule_name,'lr_warmup_epochs':lr_warmup_epochs,'keep_last_batch':keep_last,
        'coordinate_unit':bundle.coordinate_unit,
        'selection_policy':selection_policy,'objective_mode':objective_mode,'metric_visibility':metric_visibility,
        **model_options,'evaluate_test':evaluate_test,'parameter_check_every':parameter_check_every,
        'source_fingerprint':getattr(args,'source_fingerprint',None),
        'trainability_every':trainability_every,
        'full_proposal_version':getattr(args,'full_proposal_version',None),
    }
    if model_arch != 'sthpe':
        contract['model_arch'] = model_arch
    if mmfi_ext_options:
        contract.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in mmfi_ext_options.items()})
    if lambda_bvec > 0.0:
        contract['lambda_bvec'] = lambda_bvec
    if args.resume:
        checkpoint = torch.load(args.resume,map_location='cpu',weights_only=True)
        if checkpoint.get('format_version') != 2 or checkpoint.get('contract') != contract:
            differences = [key for key in contract if checkpoint.get('contract',{}).get(key) != contract[key]]
            raise ValueError(f'Resume contract mismatch: {differences}. V1 checkpoints require a new experiment.')
    else:
        checkpoint = None
    metadata = {**vars(args),'contract':contract,'train_samples':len(train_dataset),
                'val_samples':len(bundle.val) if bundle.val is not None else 0,'test_samples':len(bundle.test),
                'frames_per_batch':args.batch_size*effective_window,
                'eval_window_counting':'full 100% frame coverage via overlapping sliding windows within segments' if eval_coverage=='full' else 'per window occurrence; default MM-Fi stride equals width, tails dropped',
                'metrics':'XY common; XYZ additionally; torso-normalized PCK5/10/20/50; velocity/acceleration within segments/windows',
                'causality':'frame-level model' if frame_level_train else 'noncausal window model; not an online/causal latency benchmark'}
    # Preflight and incompatible resume never overwrite a previous run's config/checkpoint.
    if args.preflight_only:
        for dataset in (train_dataset,bundle.val,bundle.test if evaluate_test else None):
            if dataset is None:
                continue
            for index in (0,len(dataset)-1):
                sample = dataset[index]
                if not all(torch.isfinite(v).all() for v in sample.values()):
                    raise ValueError('Nonfinite preflight sample')
        atomic_json(out/'preflight.json',metadata)
        print(f'Preflight PASS: train={len(train_dataset)} val={metadata["val_samples"]} test={len(bundle.test)} frames/batch={args.batch_size*effective_window}',flush=True)
        return 'preflight_pass'
    seed_all(args.seed,args.deterministic)
    model = build_model(name,use_tcn=use_tcn,direct_3d=direct_3d,temporal_axis=temporal_axis,
                        model_arch=model_arch,**model_options,**mmfi_ext_options).to(device)
    probe_x = torch.stack([train_dataset[0]['input_wifi-csi'], train_dataset[min(1, len(train_dataset)-1)]['input_wifi-csi']]).float().to(device)
    param_counts = count_active_parameters(model, probe_x)
    del probe_x
    metadata['model_arch'] = model_arch
    metadata.update(param_counts)
    extra_temporal = {}
    if getattr(model, 'mmfi_csi_agg', None) is not None:
        extra_temporal['csi_agg'] = model.mmfi_csi_agg
    reg_mod = getattr(model.backbone, 'regression', None)
    for ename, attr in (('attn', 'temporal_attn'), ('refiner', 'temporal_refiner'), ('skeleton_head', 'skeleton_head')):
        mod = getattr(reg_mod, attr, None)
        if mod is not None:
            extra_temporal[ename] = mod
    monitor = TemporalMonitor(model.tcn,out/'trainability.jsonl',trainability_every,
                              decoder=reg_mod if (track_decoder_health and supports_decoder_health(model)) else None,
                              extra_modules=extra_temporal or None)
    criterion = KinematicPoseLoss(name,args.lambda_bone,args.lambda_smooth,args.lambda_sym,
                                  args.warmup_epochs,args.symmetry_mode,
                                  aux_loss_type=aux_loss_type,aux_beta=aux_beta,
                                  aux_confidence_weighting=aux_confidence_weighting,
                                  lambda_rel=lambda_rel,
                                  primary_loss=primary_loss,primary_eps=primary_eps,
                                  primary_conf_floor=primary_conf_floor,
                                  lambda_bvec=lambda_bvec).to(device)
    if optimizer_name == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    elif optimizer_name == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(),lr=args.lr,momentum=args.momentum,weight_decay=args.weight_decay)
    else:
        raise ValueError(f'Unsupported optimizer: {optimizer_name}')
    # Versioned schedule: fixed 20-epoch plateau (or total epochs if shorter), then linear to 1%.
    plateau = min(20,args.epochs)
    if schedule_name == 'constant':
        lr_scale = lambda epoch: 1.0
    elif schedule_name == 'upstream_wipose':
        # att_wipose.py: fixed 20 epochs, decay over 31; clamp avoids negative LR beyond epoch 50.
        lr_scale = lambda epoch: max(0.0,1.0-max(0,epoch+1-20)/31.0)
    elif schedule_name == 'upstream_wipose_raw':
        # Literal att_wipose.py LambdaLR formula (reproduces upstream schedule verbatim).
        lr_scale = lambda epoch: 1.0-max(0,epoch+1-20)/31.0
    elif schedule_name == 'v2':
        lr_scale = lambda epoch: 1.0 if epoch < plateau else max(0.01,1-(epoch-plateau+1)*0.99/max(1,args.epochs-plateau))
    elif schedule_name == 'cosine':
        lr_scale = lambda epoch: 0.01 + 0.99 * (1+math.cos(math.pi*min(epoch,args.epochs)/args.epochs))/2
    elif schedule_name == 'warmup_cosine':
        eff_warmup = min(lr_warmup_epochs, args.epochs)
        decay_epochs = max(1, args.epochs - eff_warmup)
        def lr_scale(epoch, _w=eff_warmup, _d=decay_epochs):
            if _w > 0 and epoch < _w:
                return float(epoch + 1) / float(_w)
            progress = min(max(0, epoch - _w + 1), _d) / float(_d)
            return 0.01 + 0.99 * (1.0 + math.cos(math.pi * progress)) / 2.0
    else:
        raise ValueError(f'Unsupported schedule: {schedule_name}')
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    scaler = torch.amp.GradScaler('cuda',enabled=args.amp and amp_dtype == torch.float16)
    cursor = {'epoch':0,'next_batch':0,'global_step':0,'loss_sum':0.0,'samples':0,
              'components':{},'best_score':None,'best_epoch':None}
    best_model = None
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        cursor,best_model = checkpoint['cursor'],checkpoint['best_model']
        restore_rng(checkpoint['rng'])
    else:
        # Separate training randomness (e.g. dropout) from architecture initialization.
        seed_all(args.seed+1,args.deterministic)
    atomic_json(out/'config.json',metadata)
    atomic_json(out/'split.json',bundle.split)
    print(json.dumps({'scenario':scenario,'device':str(device),'window':effective_window,'temporal_axis':temporal_axis,
                      'train_samples':len(train_dataset),'frames_per_batch':args.batch_size*effective_window,
                      'resume_epoch':cursor['epoch'],'resume_batch':cursor['next_batch']}),flush=True)

    def finite_parameters():
        if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
            raise FloatingPointError('Optimizer produced nonfinite parameters; previous checkpoint preserved')

    def save():
        finite_parameters()
        atomic_save(out/'last.pt',{'format_version':2,'contract':contract,'model':model.state_dict(),
                    'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
                    'cursor':cursor,'best_model':best_model,'rng':rng_state()})

    # Roll CSV back to the checkpoint if a crash occurred after CSV append but before last.pt replace.
    csv_path = out/'metrics.csv'
    rows = []
    if csv_path.exists() and checkpoint:
        with csv_path.open(encoding='utf-8',newline='') as file:
            rows = [row for row in csv.DictReader(file) if int(row['epoch']) <= cursor['epoch']]
    elif csv_path.exists():
        raise FileExistsError('Refusing to overwrite existing metrics without --resume')
    if rows:
        with csv_path.open('w',encoding='utf-8',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    elif csv_path.exists():
        csv_path.write_text('',encoding='utf-8')
    save()  # Even interruption before the first optimizer update has a resumable checkpoint.
    in_step = False
    started = time.monotonic()
    sampler = OrderedSampler()
    generator = torch.Generator()
    loader = make_loader(train_dataset,args.batch_size,device,workers,sampler,
                         drop_last=not keep_last,generator=generator)
    split50 = getattr(bundle, 'att_wipose_split50', None)
    full_splits = getattr(bundle, 'full_splits', None)
    use_full_eval = (eval_coverage == 'full' and full_splits is not None)
    try:
        while cursor['epoch'] < args.epochs:
            epoch = cursor['epoch']
            if hasattr(train_dataset, 'set_epoch'):
                train_dataset.set_epoch(epoch, args.seed)
            model.train()
            permutation = torch.randperm(len(train_dataset),generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
            batch_count = math.ceil(len(permutation)/args.batch_size) if keep_last else len(permutation)//args.batch_size
            if cursor['next_batch'] > batch_count:
                raise ValueError('Invalid checkpoint cursor')
            sampler.indices = permutation[cursor['next_batch']*args.batch_size:batch_count*args.batch_size]
            generator.manual_seed(args.seed+epoch+100000)
            timing = {'epoch':epoch+1,'starting_batch':cursor['next_batch'],'data_seconds':0.0,
                      'train_seconds':0.0,'checkpoint_seconds':0.0,'samples':0}
            previous_end = time.perf_counter()
            for batch in loader:
                batch_start = time.perf_counter()
                timing['data_seconds'] += batch_start-previous_end
                in_step = True
                x,gt = batch['input_wifi-csi'].float().to(device,non_blocking=True),batch['output'].float().to(device,non_blocking=True)
                if not torch.isfinite(x).all() or not torch.isfinite(gt).all():
                    raise ValueError('Nonfinite training sample')
                if csi_aug != 'off':
                    x = apply_csi_augmentation(x, csi_aug)
                optimizer.zero_grad(set_to_none=True)
                monitor.begin(cursor['global_step']+1,epoch+1,cursor['next_batch']+1==batch_count)
                with torch.autocast(device_type=device.type,enabled=args.amp,dtype=amp_dtype):
                    prediction = model(x)[0]
                if use_kinematic:
                    conf = gt[..., 2] if bundle.target_format == 'xy_conf' else None
                    loss,parts = criterion(prediction,gt[...,:prediction.shape[-1]],epoch=epoch,
                                           return_components=True,confidence=conf)
                else:
                    loss = pose_objective(prediction,gt,bundle.target_format,args.legacy_objective,objective_mode)
                    zero = loss.detach()*0
                    parts = {'L_mse':loss,'L_bone':zero,'L_smooth':zero,'L_sym':zero}
                    if lambda_rel > 0.0:
                        parts['L_rel'] = zero
                    if lambda_bvec > 0.0:
                        parts['L_bvec'] = zero
                if getattr(args,'full_proposal_version',None):
                    scale = min(epoch/args.warmup_epochs,1.) if args.warmup_epochs else 1.
                    scale = scale if use_kinematic else 0.
                    parts['aux_scale'] = loss.detach().new_tensor(scale)
                    aux_pairs = [('L_bone',args.lambda_bone),('L_smooth',args.lambda_smooth),('L_sym',args.lambda_sym)]
                    if 'L_rel' in parts:
                        aux_pairs.append(('L_rel',lambda_rel))
                    if 'L_bvec' in parts:
                        aux_pairs.append(('L_bvec',lambda_bvec))
                    for key,weight in aux_pairs:
                        parts['weighted_'+key] = scale*weight*parts[key]
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip if args.grad_clip else math.inf,
                                                      error_if_nonfinite=True)
                monitor.gradients()
                scaler.step(optimizer)
                scaler.update()
                monitor.finish()
                if (cursor['global_step']+1) % parameter_check_every == 0:
                    finite_parameters()
                size = len(x)
                values = torch.stack([loss.detach(),*[v.detach() for v in parts.values()]]).cpu().tolist()
                cursor['loss_sum'] += values[0]*size
                cursor['samples'] += size
                for key,value in zip(parts,values[1:]):
                    cursor['components'][key] = cursor['components'].get(key,0.0)+value*size
                cursor['next_batch'] += 1
                cursor['global_step'] += 1
                in_step = False
                timing['samples'] += size
                timing['train_seconds'] += time.perf_counter()-batch_start
                if cursor['global_step'] % args.log_every == 0 or cursor['global_step']==1:
                    print(f"epoch={epoch+1}/{args.epochs} batch={cursor['next_batch']}/{batch_count} step={cursor['global_step']} loss={loss.item():.8f} grad_norm={float(norm):.5f} elapsed_s={time.monotonic()-started:.1f}",flush=True)
                if cursor['global_step'] % args.checkpoint_every == 0:
                    checkpoint_start = time.perf_counter()
                    save()
                    timing['checkpoint_seconds'] += time.perf_counter()-checkpoint_start
                if args.max_steps and cursor['global_step'] >= args.max_steps:
                    save()
                    print('Stopped at --max-steps; resume from last.pt with the same contract',flush=True)
                    return 'interrupted'
                previous_end = time.perf_counter()
            eval_start = time.perf_counter()
            if selection_policy == 'validation':
                if use_full_eval and full_splits.get('val') is not None:
                    metrics = evaluate_full_coverage(
                        model, full_splits['val'], device, name, bundle.target_format,
                        args.eval_batch_size, bundle.window, bundle.coordinate_unit, workers,
                        metric_visibility, track_decoder_health=track_decoder_health,
                    )
                else:
                    metrics = evaluate(model,bundle.val,device,name,bundle.target_format,args.eval_batch_size,bundle.coordinate_unit,workers,metric_visibility,track_decoder_health=track_decoder_health)
            elif selection_policy in ('att_wipose_val50', 'att_mmfi_val50'):
                metrics = _evaluate_frame_subset(
                    model, full_splits['test'], split50['val_indices'], device, name, bundle.target_format,
                    max(32, args.eval_batch_size * max(bundle.window, 1)),
                    bundle.coordinate_unit, metric_visibility,
                )
            else:
                metrics = {}
            timing['validation_seconds'] = time.perf_counter()-eval_start
            result = {'epoch':epoch+1,'global_step':cursor['global_step'],'lr':optimizer.param_groups[0]['lr'],
                      'train_loss':cursor['loss_sum']/cursor['samples'],
                      **{key:value/cursor['samples'] for key,value in cursor['components'].items()},**metrics}
            if hasattr(model.tcn,'alpha'):
                result['tcn_alpha'] = float(model.tcn.alpha.detach())
            if selection_policy in ('validation', 'att_wipose_val50', 'att_mmfi_val50'):
                score = result.get(args.select_metric)
                if score is None or not math.isfinite(score):
                    raise ValueError(f'Checkpoint selection metric unavailable: {args.select_metric}')
                improved = cursor['best_score'] is None or (score < cursor['best_score'] if args.select_mode=='min' else score >= cursor['best_score'])
                if improved:
                    cursor['best_score'],cursor['best_epoch'] = score,epoch+1
                    best_model = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            else:
                cursor['best_epoch'] = epoch+1
            exists = csv_path.exists() and csv_path.stat().st_size > 0
            with csv_path.open('a',encoding='utf-8',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=list(result))
                if not exists:
                    writer.writeheader()
                writer.writerow(result)
                file.flush()
                import os
                os.fsync(file.fileno())
            print(json.dumps(result,allow_nan=False),flush=True)
            scheduler.step()
            cursor.update(epoch=epoch+1,next_batch=0,loss_sum=0.0,samples=0,components={})
            checkpoint_start = time.perf_counter()
            save()
            if selection_policy in ('validation', 'att_wipose_val50', 'att_mmfi_val50'):
                atomic_save(out/'best.pt',{'format_version':2,'contract':contract,'model':best_model,
                                         'best_epoch':cursor['best_epoch'],'best_score':cursor['best_score']})
            timing['checkpoint_seconds'] += time.perf_counter()-checkpoint_start
            with (out/'performance.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(timing)+'\n')
            print('TIMING '+json.dumps(timing),flush=True)
    except KeyboardInterrupt:
        if not in_step:
            save()
        print('Interrupted. Last atomic checkpoint remains available; an in-flight optimizer step is never saved.',flush=True)
        return 'interrupted'
    finally:
        monitor.close()
    if selection_policy=='final':
        best_model = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
    if best_model is None:
        raise RuntimeError('No validated model available for test')
    # Restore best from last.pt as well: a crash between last.pt and best.pt cannot lose the best weights.
    model.load_state_dict(best_model)
    selected = {'evaluated_epoch':cursor['epoch'],'selection_policy':'final'} if selection_policy=='final' else {
        'best_epoch':cursor['best_epoch'],'best_score':cursor['best_score'],'selection_policy':selection_policy}
    atomic_save(out/('final.pt' if selection_policy=='final' else 'best.pt'),
                {'format_version':2,'contract':contract,'model':best_model,**selected})
    if not evaluate_test:
        if bundle.val is None:
            raise ValueError('Development evaluation requires a validation set')
        prediction_path = out/'validation_predictions.npz' if getattr(args,'save_predictions',False) else None
        if use_full_eval and full_splits.get('val') is not None:
            metrics = evaluate_full_coverage(
                model, full_splits['val'], device, name, bundle.target_format,
                args.eval_batch_size, bundle.window, bundle.coordinate_unit, workers,
                metric_visibility, prediction_path, track_decoder_health=track_decoder_health,
            )
        else:
            metrics = evaluate(model,bundle.val,device,name,bundle.target_format,args.eval_batch_size,
                               bundle.coordinate_unit,workers,metric_visibility,prediction_path,
                               track_decoder_health=track_decoder_health)
        atomic_json(out/'validation_metrics.json',{**selected,'evaluation_split':'validation','model_arch':model_arch,**param_counts,**metrics})
        print('VALIDATION '+json.dumps(metrics,allow_nan=False),flush=True)
        return 'complete'
    test_start = time.perf_counter()
    test_pred_path = out/'test_predictions.npz' if getattr(args,'save_predictions',False) else None
    if use_full_eval and full_splits.get('test') is not None:
        split50_test_idx = split50['test_indices'] if split50 is not None else None
        metrics = evaluate_full_coverage(
            model, full_splits['test'], device, name, bundle.target_format,
            args.eval_batch_size, bundle.window, bundle.coordinate_unit, workers,
            metric_visibility, test_pred_path, track_decoder_health=track_decoder_health,
            split50_indices=split50_test_idx,
        )
        test_count = len(full_splits['test'])
    else:
        metrics = evaluate(model,bundle.test,device,name,bundle.target_format,args.eval_batch_size,bundle.coordinate_unit,workers,metric_visibility,test_pred_path,track_decoder_health=track_decoder_health)
        test_count = len(bundle.test)
    test_elapsed = time.perf_counter() - test_start
    eval_fps = float(test_count / test_elapsed) if test_elapsed > 0 else None
    atomic_json(out/'test_timing.json',{'seconds':test_elapsed,'samples':test_count,'eval_fps':eval_fps})
    metric_metadata = selected if selection_policy=='final' else {'best_epoch':cursor['best_epoch'],'selection_policy':selection_policy}
    atomic_json(out/'test_metrics.json',{**metric_metadata,'model_arch':model_arch,**param_counts,'eval_fps':eval_fps,**metrics})
    print('TEST '+json.dumps(metrics,allow_nan=False),flush=True)
    return 'complete'
