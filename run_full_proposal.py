"""Train the complete pose-window proposal against unchanged HPE-Li.

Native WiPose: XY + pose-TCN + geometry/motion loss. MM-Fi: verified XYZ.
Development never evaluates test; final uses a fixed epoch and all outer train.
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

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    'wipose': {'original':'baseline','pose_tcn':'tcn','kinematic':'xy_kinematic','full':'xy_full'},
    'mmfi': {'original':'baseline','xyz':'xyz','pose_tcn':'xyz_tcn','kinematic':'xyz_kinematic','full':'full'},
}
PATH_KEYS = ('dataset_root','dataset_zip','config','sequence_manifest','cache_dir','output','resume_suite')


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['wipose','mmfi'],default='wipose')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--dataset-root',type=Path)
    source.add_argument('--dataset-zip',type=Path)
    p.add_argument('--config',type=Path,default=ROOT/'dataset_lib/config.yaml')
    p.add_argument('--mmfi-label-unit',choices=['m','mm'])
    p.add_argument('--sequence-manifest',type=Path,help='Optional explicit WiPose frame/sequence mapping with source_description')
    p.add_argument('--joint-vector-layout',choices=['coordinate-major','joint-major'])
    p.add_argument('--mode',choices=['preflight','pilot','train'],default='preflight')
    p.add_argument('--stage',choices=['develop','final'],default='develop')
    p.add_argument('--variants',nargs='+',default=['original','full'],help='Main comparison by default; all includes component ablations')
    p.add_argument('--seeds',nargs='+',type=int,default=None,help='Default train: 0 1 2; pilot/preflight: 0')
    p.add_argument('--epochs',type=int,default=None,help='Default train 50; pilot 2 (exercises loss warm-up)')
    p.add_argument('--window',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=4,help='WINDOWS per update: 4*8=32 frames for every variant')
    p.add_argument('--eval-batch-size',type=int,default=8)
    p.add_argument('--split-seed',type=int,default=41)
    p.add_argument('--validation-seed',type=int,default=17)
    p.add_argument('--validation-fraction',type=float,default=.1)
    p.add_argument('--optimizer',choices=['sgd','adamw'],default='sgd')
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--momentum',type=float,default=.9)
    p.add_argument('--weight-decay',type=float,default=0.)
    p.add_argument('--schedule',choices=['constant','cosine'],default='constant')
    p.add_argument('--warmup-epochs',type=int,default=10)
    p.add_argument('--lambda-bone',type=float,default=.1)
    p.add_argument('--lambda-smooth',type=float,default=.05)
    p.add_argument('--lambda-sym',type=float,default=.02)
    p.add_argument('--grad-clip',type=float,default=0.)
    p.add_argument('--select-metric',help='Default common XY MPJPE; XYZ metric allowed when original is excluded')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--precision',choices=['fp32','bf16'],default='fp32')
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--deterministic',action='store_true')
    p.add_argument('--cache',choices=['mmap','off'],default='mmap')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'data/proposal_cache')
    p.add_argument('--pilot-train-windows',type=int,default=32)
    p.add_argument('--pilot-eval-windows',type=int,default=16)
    p.add_argument('--checkpoint-every',type=int,default=500)
    p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--parameter-check-every',type=int,default=100)
    p.add_argument('--trainability-every',type=int,default=100)
    p.add_argument('--max-steps',type=int,default=0)
    p.add_argument('--output',type=Path,default=ROOT/'runs_full_proposal')
    p.add_argument('--resume-suite',type=Path)
    return p


def settings(args, variant, seed, resume=None):
    unit = 'px' if args.dataset=='wipose' else 'mm'
    scenario = VARIANTS[args.dataset][variant]
    use_tcn,_,kinematic = SCENARIOS[scenario]
    return SimpleNamespace(**{**vars(args),
        'full_proposal_version':5,'seed':seed,'resume':resume,'legacy_objective':False,
        'objective_mode':'paper_mse','metric_visibility':'all','keep_last_batch':True,
        'temporal_axis':'pose','dsk_layout':'legacy','pooling_mode':'standard',
        'temporal_block':'pose_multiscale' if use_tcn else 'legacy',
        'amp':args.precision=='bf16','amp_dtype':'bfloat16','symmetry_mode':'target',
        'select_metric':args.select_metric or f'MPJPE_xy_{unit}','select_mode':'min',
        'selection_policy':'final' if args.stage=='final' else 'validation',
        'evaluate_test':args.stage=='final','save_predictions':True,'preflight_only':False,
        # Explicitly inactive in baseline: serialized configs reflect actual losses.
        'lambda_bone':args.lambda_bone if kinematic else 0.,
        'lambda_smooth':args.lambda_smooth if kinematic else 0.,
        'lambda_sym':args.lambda_sym if kinematic else 0.,
    })


def preflight_model(args, variant, bundle):
    """Forward/backward on train frames, with all auxiliary terms active; no step."""
    cfg = settings(args,variant,args.seeds[0])
    use_tcn,xyz,kinematic = SCENARIOS[VARIANTS[args.dataset][variant]]
    seed_all(cfg.seed,cfg.deterministic)
    model = STHPE(args.dataset,use_tcn,xyz,'pose',cfg.dsk_layout,cfg.pooling_mode,cfg.temporal_block).to(args.device)
    samples = [bundle.train[i] for i in range(min(args.batch_size,2))]
    x = torch.stack([s['input_wifi-csi'] for s in samples]).to(args.device)
    gt = torch.stack([s['output'] for s in samples]).to(args.device)
    # Match training's independent dropout RNG across architectures.
    seed_all(cfg.seed+1,cfg.deterministic)
    model.train();prediction = model(x)[0]
    criterion = KinematicPoseLoss(args.dataset,cfg.lambda_bone,cfg.lambda_smooth,cfg.lambda_sym,cfg.warmup_epochs).to(args.device)
    if kinematic:
        loss,parts = criterion(prediction,gt[...,:prediction.shape[-1]],epoch=cfg.warmup_epochs,return_components=True)
    else:
        loss = pose_objective(prediction,gt,bundle.target_format,objective_mode='paper_mse')
        parts = {'L_mse':loss}
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not torch.isfinite(loss) or not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise ValueError('Nonfinite loss/gradient in preflight')
    result = {'variant':variant,'input_shape':list(x.shape),'output_shape':list(prediction.shape),
        'loss':float(loss.detach()),'components':{k:float(v.detach()) for k,v in parts.items()},
        'params':sum(p.numel() for p in model.parameters()),'backward':'pass','optimizer_steps':0,
        'aux_scale_checked':1. if kinematic else 0.,'frame_source':'train only'}
    del model,x,gt,prediction,loss,parts,gradients
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return result


def compare(suite):
    config = json.loads((suite/'suite_config.json').read_text(encoding='utf-8'))
    split = 'test' if config['stage']=='final' else 'validation'
    rows = []
    for seed in config['seeds']:
        for variant in config['variants']:
            path = suite/f'seed_{seed}'/variant
            if not (path/'status.json').exists() or json.loads((path/'status.json').read_text())['status'] != 'complete':
                continue
            meta = json.loads((path/'config.json').read_text(encoding='utf-8'))
            metrics = json.loads((path/(split+'_metrics.json')).read_text(encoding='utf-8'))
            rows.append({'variant':variant,'seed':seed,'dataset':config['dataset'],'evaluation_split':split,
                'selected_epoch':metrics.get('best_epoch',metrics.get('evaluated_epoch')),
                'train_windows':meta['train_samples'],'frames_per_update':meta['frames_per_batch'],
                **{k:v for k,v in metrics.items() if k not in ('best_epoch','best_score','evaluated_epoch','selection_policy','evaluation_split')}})
    metrics_keys = sorted({k for row in rows for k in row if any(k.startswith(s) for s in ('MPJPE','PA_MPJPE','PCK','R.','L.','velocity','acceleration'))})
    summaries = []
    for variant in config['variants']:
        selected = [r for r in rows if r['variant']==variant]
        summary = {'variant':variant,'completed_seeds':[r['seed'] for r in selected],'planned_seeds':config['seeds']}
        for metric in metrics_keys:
            values = [r[metric] for r in selected if r.get(metric) is not None]
            summary[metric+'_mean'] = float(np.mean(values)) if values else None
            summary[metric+'_std'] = float(np.std(values,ddof=1)) if len(values)>1 else None
        summaries.append(summary)
    result = {'status':'complete' if len(rows)==len(config['seeds'])*len(config['variants']) else 'partial',
        'evaluation_split':split,'rows':rows,'mean_and_sample_std':summaries,
        'limits':'Original predicts XY only; missing XYZ metrics are null, never substituted with confidence or fabricated Z.'}
    atomic_json(suite/'comparison.json',result)
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        tmp = suite/'comparison.csv.tmp'
        with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        replace_with_retry(tmp,suite/'comparison.csv')
        for row in rows:
            print(json.dumps(row,allow_nan=False),flush=True)
    return result


def main(argv=None):
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    parser = make_parser();args = parser.parse_args(argv)
    resume = args.resume_suite is not None
    if resume:
        suite = args.resume_suite.resolve()
        saved = json.loads((suite/'suite_config.json').read_text(encoding='utf-8'))
        # Resume restores the exact recipe. max_steps is an interruption control.
        saved['max_steps'] = args.max_steps
        args = SimpleNamespace(**saved)
        for key in PATH_KEYS:
            if getattr(args,key,None) is not None:setattr(args,key,Path(getattr(args,key)))
        args.resume_suite = suite
    else:
        args.epochs = args.epochs if args.epochs is not None else (50 if args.mode=='train' else 2)
        args.seeds = args.seeds if args.seeds is not None else ([0,1,2] if args.mode=='train' else [0])
        if args.variants == ['all']:args.variants = list(VARIANTS[args.dataset])
        stamp = datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S_%f')
        suite = args.output/f'{args.mode}_{args.dataset}_{args.stage}_{stamp}'
    if any(v not in VARIANTS[args.dataset] for v in args.variants) or len(set(args.variants))!=len(args.variants):
        parser.error('Unknown or repeated variant; use --variants original full or --variants all')
    if not args.seeds or len(set(args.seeds))!=len(args.seeds) or min(args.seeds)<0:
        parser.error('Distinct nonnegative seeds required')
    if args.mode=='pilot' and args.stage=='final':parser.error('Pilot uses development only; no test tuning')
    if not args.dataset_root and not args.dataset_zip:parser.error('Provide a dataset path')
    if args.dataset=='wipose' and args.dataset_zip:parser.error('WiPose requires an extracted directory')
    if args.dataset_zip and args.workers and args.cache=='off':
        parser.error('MM-Fi ZIP workers need mmap cache; otherwise use --workers 0')
    if min(args.window,args.batch_size,args.eval_batch_size,args.epochs,args.cpu_threads,args.checkpoint_every,args.log_every,args.parameter_check_every)<1 or args.window<2:
        parser.error('Positive counts and window>=2 required')
    numeric = [args.lr,args.momentum,args.weight_decay,args.grad_clip,args.lambda_bone,args.lambda_smooth,args.lambda_sym,args.validation_fraction]
    if not all(math.isfinite(v) and v>=0 for v in numeric) or args.lr<=0 or not 0<args.validation_fraction<1:
        parser.error('Invalid numeric hyperparameter')
    if min(args.workers,args.split_seed,args.validation_seed,args.warmup_epochs,args.max_steps,args.trainability_every)<0:
        parser.error('Negative count/seed/interval')
    if min(args.pilot_train_windows,args.pilot_eval_windows)<1:
        parser.error('Pilot windows must be positive')
    if args.select_metric and 'xyz' in args.select_metric and ('original' in args.variants or args.dataset=='wipose'):
        parser.error('XYZ selection requires verified XYZ output in every selected variant')
    if args.deterministic:os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    suite.mkdir(parents=True,exist_ok=resume)
    with RunLock(suite), (suite/'suite.log').open('a',encoding='utf-8') as log:
        with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)):
            try:
                atomic_json(suite/'status.json',{'status':'running','mode':args.mode})
                args.source_fingerprint = record_source(ROOT,suite,resume=resume)
                if not resume:
                    atomic_json(suite/'suite_config.json',vars(args))
                    atomic_json(suite/'command.json',{'argv':sys.argv if argv is None else argv,'cwd':str(Path.cwd())})
                    packages = {}
                    for name in ('torch','torchvision','numpy','scipy','mat73','h5py','scikit-learn'):
                        try:packages[name] = version(name)
                        except PackageNotFoundError:packages[name] = None
                    atomic_json(suite/'environment.json',{'python':sys.version,'platform':platform.platform(),
                        'packages':packages,'gpu':torch.cuda.get_device_name() if torch.cuda.is_available() else None})
                    atomic_json(suite/'protocol.json',{'version':5,'main_comparison':'original vs full',
                        'temporal_axis':'ordered pose frames W; not within-frame CSI samples T',
                        'dsk':'unchanged legacy in every variant; DSK correction excluded to isolate the proposal',
                        'loss':'MSE + ramp*(lambda_bone*bone_L1 + lambda_smooth*velocity_MSE + lambda_sym*target_asymmetry_L1)',
                        'warmup':'zero-based epoch 0 has no auxiliary contribution; epoch warmup_epochs reaches full strength',
                        'selection':'fixed final epoch' if args.stage=='final' else 'common XY validation MPJPE by default; test untouched',
                        'units':'WiPose scaled pixels, XY; MM-Fi labels explicitly converted to metres, XYZ',
                        'batch_unit':'windows; effective frame batch = batch_size*window',
                        'claims':'No accuracy improvement claimed before controlled real-data experiments.'})
                bundle = proposal_bundle(args)
                if resume:
                    old = json.loads((suite/'split.json').read_text(encoding='utf-8'))
                    if old != bundle.split:raise ValueError('Dataset split/order changed; refusing resume')
                else:atomic_json(suite/'split.json',bundle.split)
                print(f'Suite: {suite}\nWindows train={len(bundle.train)} val={len(bundle.val) if bundle.val else 0} test={len(bundle.test)}; frames/update={args.batch_size*bundle.window}',flush=True)
                if args.mode=='preflight':
                    results = [preflight_model(args,v,bundle) for v in args.variants]
                    atomic_json(suite/'preflight.json',{'status':'pass','results':results,'accuracy_evaluated':False})
                    for row in results:print(json.dumps(row),flush=True)
                    atomic_json(suite/'status.json',{'status':'preflight_pass'})
                    return 0
                for seed in args.seeds:
                    for variant in args.variants:
                        out = suite/f'seed_{seed}'/variant
                        status_path = out/'status.json'
                        if resume and status_path.exists() and json.loads(status_path.read_text())['status']=='complete':continue
                        out.mkdir(parents=True,exist_ok=resume)
                        checkpoint = out/'last.pt' if resume and (out/'last.pt').exists() else None
                        with RunLock(out), (out/'train.log').open('a',encoding='utf-8') as train_log:
                            with redirect_stdout(Tee(sys.stdout,train_log)),redirect_stderr(Tee(sys.stderr,train_log)):
                                atomic_json(status_path,{'status':'running','seed':seed,'variant':variant})
                                try:
                                    result = fit(settings(args,variant,seed,checkpoint),args.dataset,VARIANTS[args.dataset][variant],bundle,out)
                                except BaseException:
                                    atomic_json(status_path,{'status':'interrupted' if isinstance(sys.exc_info()[1],KeyboardInterrupt) else 'failed','error':traceback.format_exc()})
                                    raise
                                atomic_json(status_path,{'status':result,'seed':seed,'variant':variant})
                        gc.collect()
                        if torch.cuda.is_available():torch.cuda.empty_cache()
                        compare(suite)
                        if result=='interrupted':
                            atomic_json(suite/'status.json',{'status':'interrupted'});return 0
                atomic_json(suite/'status.json',{'status':'complete','comparison':compare(suite)['status']})
                return 0
            except KeyboardInterrupt:
                atomic_json(suite/'status.json',{'status':'interrupted'});return 130
            except Exception:
                error = traceback.format_exc();print(error,flush=True)
                atomic_json(suite/'status.json',{'status':'failed','error':error});return 1


if __name__=='__main__':
    raise SystemExit(main())
