"""Ordered pose windows, group splits and auditable preprocessing for proposal v5.

WiPose's release names encode action_recording-frameNNN. This is a disclosed
filename contract, not an assertion about subject identities or timestamps.
Never use sorted arbitrary filenames or shuffled frame batches as a sequence.
"""
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, Dataset, Subset

from .training_data import Bundle, MMFiFrames, MMFiStore, decode_mmfi_config, digest, file_digest
from utils.runtime import RunLock, atomic_json, replace_with_retry
from wipose.wipose_dataset import WiPoseDataset, MEAN, STD
from wipose.paper_data import CachedWiPose


class WiPoseSequenceFrames(Dataset):
    def __init__(self, root, vector_layout=None, manifest=None):
        parts = [WiPoseDataset(root, split, vector_layout) for split in ('Train','Test')]
        self.raw = ConcatDataset(parts)
        self.records, self.inventory = [], []
        supplied = None
        if manifest:
            supplied = json.loads(Path(manifest).read_text(encoding='utf-8-sig'))
            if not supplied.get('source_description'):
                raise ValueError('Sequence manifest needs source_description explaining ordering evidence')
            rows = supplied['frames']
            supplied = {row['path']:row for row in rows}
            if len(supplied) != len(rows):
                raise ValueError('Duplicate paths in sequence manifest')
        seen = set()
        for part in parts:
            for name in part.file_list:
                key = part.directory.name+'/'+name
                if supplied is not None:
                    if key not in supplied:
                        raise ValueError(f'Missing sequence metadata: {key}')
                    row = supplied[key]
                    group, frame = row['sequence_id'], row['frame_index']
                    if not isinstance(group,str) or not group or type(frame) is not int or frame < 0:
                        raise ValueError(f'Invalid sequence/frame: {key}')
                else:
                    # Strict, anchored schema of the inspected 166600-file release.
                    match = re.fullmatch(r'([A-Za-z]+_\d+)-frame(\d+)\.mat', name)
                    if not match:
                        raise ValueError(f'Unknown filename schema: {key}; supply --sequence-manifest, do not guess order')
                    group, frame = match[1], int(match[2])
                if (group,frame) in seen:
                    raise ValueError(f'Duplicate sequence/frame across the release: {group}/{frame}')
                seen.add((group,frame))
                self.records.append((group,frame,key))
                stat = (part.directory/name).stat()
                self.inventory.append((key,stat.st_size,stat.st_mtime_ns))
        if supplied is not None and set(supplied) != {r[2] for r in self.records}:
            raise ValueError('Sequence manifest contains missing/extra dataset files')
        self.order_source = ('explicit manifest SHA256 '+file_digest(manifest) if manifest else
                             'release filename action_recording-frameNNN; numeric adjacency; no timestamp/subject claim')
        self.signature = digest([self.inventory, self.records, vector_layout, MEAN, STD, self.order_source])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return self.raw[i]


class MMFiSequenceFrames(Dataset):
    def __init__(self, args):
        if not args.mmfi_label_unit:
            raise ValueError('MM-Fi requires explicit --mmfi-label-unit m or mm after inspecting annotation units')
        config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
        if getattr(args, 'mmfi_protocol', None):
            config['protocol'] = args.mmfi_protocol
        if getattr(args, 'mmfi_split', None):
            config['split_to_use'] = args.mmfi_split
        if config['modality'] != 'wifi-csi' or config['data_unit'] != 'frame':
            raise ValueError('Expected MM-Fi frame/wifi-csi configuration')
        self.mmfi_protocol = config['protocol']
        self.mmfi_split = config['split_to_use']
        forms = decode_mmfi_config(config)
        train_form = forms['train_dataset']['data_form']
        val_form = forms['val_dataset']['data_form']

        def _form_groups(form):
            groups = set()
            for subject, actions in form.items():
                num = int(subject[1:])
                scene = f'E{(num - 1) // 10 + 1:02d}'
                for action in actions:
                    groups.add(f'{scene}/{subject}/{action}')
            return groups

        train_groups = _form_groups(train_form)
        test_groups = _form_groups(val_form)
        if train_groups & test_groups:
            raise ValueError('MM-Fi config overlaps train and heldout sequences')

        # Build ONE canonical unified sequence table sorted by (subject, action, frame) so
        # random_split (P3-S1) and cross_subject_split (P3-S2) share the EXACT SAME 4.4 GB mmap cache!
        merged_form = defaultdict(set)
        for form in (train_form, val_form):
            for subject, actions in form.items():
                merged_form[subject].update(actions)
        merged_form = {subj: sorted(acts) for subj, acts in sorted(merged_form.items())}

        store = MMFiStore(args.dataset_root, args.dataset_zip)
        unified = MMFiFrames(store, merged_form)
        if args.mmfi_label_unit == 'mm':
            unified.labels = {k: v * .001 for k, v in unified.labels.items()}
        # Physical-unit sanity guard: catches accidental 1000x mm-vs-m unit mismatch before GPU training.
        if unified.labels:
            first_gt = next(iter(unified.labels.values()))
            med_height = float(torch.linalg.vector_norm(first_gt[:, 10] - first_gt[:, 0], dim=-1).median())
            if not (0.02 <= med_height <= 10.0):
                raise ValueError(
                    f'MM-Fi label unit mismatch? Median Pelvis(0)->Head(10) distance is {med_height:.4f} m '
                    f'under --mmfi-label-unit {args.mmfi_label_unit} (expected ~0.5-1.0 m).'
                )
        self.raw = unified
        self.records = [(g, f, f'{g}/frame{f+1:03d}') for g, f, _ in unified.records]
        self.outer_train = sorted(train_groups)
        self.test = sorted(test_groups)
        # Split-invariant cache signature enables zero-duplication mmap reuse across P3-S1 and P3-S2.
        self.cache_signature = digest(['mmfi_canonical_cache_v1', unified.signatures, args.mmfi_label_unit])
        self.signature = digest([unified.signatures, self.outer_train, self.test, config, args.mmfi_label_unit])
        self.order_source = 'MM-Fi scene/subject/action + frame index matched to ground_truth.npy'

    def __len__(self):
        return len(self.records)

    def __getitem__(self,i):
        return self.raw[i]


def build_segments(frames, groups):
    """Build sorted contiguous recording segments without bridging frame gaps."""
    buckets = defaultdict(list)
    wanted = set(groups)
    for i, (group, _, _) in enumerate(frames.records):
        if group in wanted:
            buckets[group].append(i)
    segments = []
    for _, ids in sorted(buckets.items()):
        ids.sort(key=lambda i: frames.records[i][1])
        cur = []
        for i in ids:
            if cur and frames.records[i][1] != frames.records[cur[-1]][1] + 1:
                segments.append(tuple(cur))
                cur = []
            cur.append(i)
        if cur:
            segments.append(tuple(cur))
    return segments


class SequenceWindows(Dataset):
    def __init__(self, frames, groups, width, sampling_mode='fixed'):
        if sampling_mode not in ('fixed', 'random_offset'):
            raise ValueError(f'Unsupported sampling_mode: {sampling_mode}')
        self.frames = frames
        self.width = int(width)
        self.sampling_mode = sampling_mode
        self.segments = build_segments(frames, groups)
        self.windows = []
        available = sum(len(seg) for seg in self.segments)
        for segment in self.segments:
            for start in range(0, len(segment) - self.width + 1, self.width):
                self.windows.append(tuple(segment[start:start + self.width]))
        self.fixed_windows = list(self.windows)
        self.pilot_limit = None
        self.dropped_frames = available - len(self.windows) * self.width

    def set_epoch(self, epoch, seed=0):
        """Deterministically resample per-segment window offsets for training epochs."""
        if self.sampling_mode != 'random_offset':
            return
        rng = np.random.default_rng([int(seed), int(epoch), 8081])
        width = self.width
        half = max(1, width // 2)
        windows = []
        for segment in self.segments:
            length = len(segment)
            if length < width:
                continue
            max_offset = min(width, length - width + 1)
            offset = int(rng.integers(0, max_offset))
            starts = list(range(offset, length - width + 1, width))
            if offset >= half:
                starts.insert(0, 0)
            if length - (starts[-1] + width) >= half:
                starts.append(length - width)
            for s in starts:
                windows.append(tuple(segment[s:s + width]))
        if self.pilot_limit is not None and len(windows) > self.pilot_limit:
            chosen = sorted(rng.choice(len(windows), self.pilot_limit, replace=False).tolist())
            windows = [windows[i] for i in chosen]
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        samples = [self.frames[j] for j in self.windows[i]]
        return {key: torch.stack([s[key] for s in samples]) for key in ('input_wifi-csi', 'output')}


class FullCoverageSplit(Dataset):
    """100% frame-coverage split preserving contiguous recording segments for frame & sliding-window eval."""
    def __init__(self, frames, segments, record_keys=None):
        self.frames = frames
        self.segments = [tuple(seg) for seg in segments]
        self.indices = [i for seg in self.segments for i in seg]
        self.keys = list(record_keys) if record_keys is not None else None
        self.segment_slices = []
        offset = 0
        for seg in self.segments:
            self.segment_slices.append((offset, offset + len(seg)))
            offset += len(seg)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.frames[self.indices[i]]


def cache_frames(raw, indices, cache_root, fingerprint):
    """Cache each selected frame once; windows never duplicate data on disk."""
    key = digest(['proposal_frame_cache_v1',fingerprint,indices])
    directory = Path(cache_root)/key
    directory.mkdir(parents=True,exist_ok=True)
    with RunLock(directory):
        complete = directory/'complete.json'
        if complete.exists():
            info = json.loads(complete.read_text())
            if info['fingerprint'] != key or info['count'] != len(indices):
                raise ValueError('Cache metadata mismatch')
            for file,sha in info['sha256'].items():
                if file_digest(directory/file) != sha:
                    raise ValueError('Corrupt cache; preserve it and use a new --cache-dir')
        else:
            first = raw[indices[0]]
            xshape, yshape = first['input_wifi-csi'].shape, first['output'].shape
            x = np.lib.format.open_memmap(directory/'csi.tmp.npy',mode='w+',dtype='float32',shape=(len(indices),*xshape))
            y = np.lib.format.open_memmap(directory/'pose.tmp.npy',mode='w+',dtype='float32',shape=(len(indices),*yshape))
            try:
                for i,index in enumerate(indices):
                    sample = raw[index]
                    a,b = sample['input_wifi-csi'],sample['output']
                    if a.shape != xshape or b.shape != yshape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
                        raise ValueError(f'Invalid frame during cache: {raw.records[index]}')
                    x[i],y[i] = a.numpy(),b.numpy()
                    if (i+1)%5000 == 0 or i+1 == len(indices):
                        print(f'Frame cache {i+1}/{len(indices)}',flush=True)
                x.flush();y.flush()
            finally:
                x._mmap.close();y._mmap.close()
            for kind in ('csi','pose'):
                replace_with_retry(directory/(kind+'.tmp.npy'),directory/(kind+'.npy'))
            atomic_json(complete,{'fingerprint':key,'count':len(indices),
                'sha256':{n:file_digest(directory/n) for n in ('csi.npy','pose.npy')}})
    return CachedWiPose(directory,len(indices)),{old:new for new,old in enumerate(indices)}


def proposal_bundle(args):
    if args.window < 2:
        raise ValueError('Full proposal requires W>=2 ordered pose frames')
    wipose_split = getattr(args, 'wipose_split', None) or 'group_70_30'
    eval_coverage = getattr(args, 'eval_coverage', None) or 'window'
    train_window_sampling = getattr(args, 'train_window_sampling', None) or 'fixed'
    variants = list(getattr(args, 'variants', []) or [])
    has_frame_variants = any(
        v in ('original_paper_exact', 'original_fair_64', 'original_xyz_fair_64',
              'basic_cnn', 'metafi_pp', 'perunet', 'sknet_trans', 'dt_pose')
        for v in variants
    )
    if args.dataset == 'wipose':
        if args.dataset_zip:
            raise ValueError('Extract WiPose into Train/ and Test/ first')
        if wipose_split not in ('group_70_30', 'official'):
            raise ValueError(f'Unsupported wipose_split: {wipose_split}')
        raw = WiPoseSequenceFrames(args.dataset_root,args.joint_vector_layout,args.sequence_manifest)
        if wipose_split == 'official':
            outer_train = sorted({r[0] for r in raw.records if r[2].startswith('Train/')})
            test = sorted({r[0] for r in raw.records if r[2].startswith('Test/')})
            if not outer_train or not test or (set(outer_train) & set(test)):
                raise ValueError('Official WiPose Train/ and Test/ recording groups must be nonempty and disjoint')
            origin = 'official WiPose Train/ and Test/ folders (recording-group disjoint; 80/20 on full release)'
        else:
            groups = sorted({r[0] for r in raw.records})
            outer_train,test = train_test_split(groups,test_size=.3,random_state=args.split_seed)
            origin = '70/30 recording groups; frame percentages may differ from 70/30'
        target_format,unit = 'xy_conf','scaled_pixel'
    else:
        raw = MMFiSequenceFrames(args)
        outer_train,test = raw.outer_train,raw.test
        target_format,unit = 'xyz','m'
        origin = f'outer train/test sequences from MM-Fi config ({raw.mmfi_protocol}/{raw.mmfi_split}); heldout is test'
    if args.stage == 'develop':
        strat = None
        if args.dataset == 'wipose' and wipose_split == 'official':
            actions = [g.split('_')[0] for g in sorted(outer_train)]
            counts = defaultdict(int)
            for a in actions:
                counts[a] += 1
            n_val = max(1, int(round(len(outer_train) * args.validation_fraction)))
            if len(counts) > 1 and min(counts.values()) >= 2 and n_val >= len(counts):
                strat = actions
        train,val = train_test_split(sorted(outer_train),test_size=args.validation_fraction,
                                     random_state=args.validation_seed,stratify=strat)
    else:
        train,val = outer_train,[]
    groups_by_split = {k:sorted(v) for k,v in [('train',train),('val',val),('test',test)]}
    if set(train)&set(val) or set(train)&set(test) or set(val)&set(test):
        raise ValueError('Sequence split overlap')
    sets = {
        name: SequenceWindows(raw, groups, args.window,
                              sampling_mode=train_window_sampling if name == 'train' else 'fixed')
        for name, groups in groups_by_split.items()
    }
    full_splits = {
        name: FullCoverageSplit(
            raw,
            sets[name].segments,
            [raw.records[i][2] for seg in sets[name].segments for i in seg],
        ) if groups_by_split[name] else None
        for name in ('train', 'val', 'test')
    }
    full_counts = {name:len(ds) for name,ds in sets.items()}
    if args.mode == 'pilot':
        for name,count in [('train',args.pilot_train_windows),('val',args.pilot_eval_windows)]:
            ds = sets[name]
            rng = np.random.default_rng(args.split_seed+(0 if name=='train' else 1))
            chosen = sorted(rng.choice(len(ds),min(count,len(ds)),replace=False).tolist())
            ds.windows = [ds.windows[i] for i in chosen]
            ds.fixed_windows = list(ds.windows)
            ds.pilot_limit = len(ds.windows)
            if full_splits[name] is not None and ds.windows:
                pilot_segs = [w for w in ds.windows]
                full_splits[name] = FullCoverageSplit(
                    raw, pilot_segs, [raw.records[i][2] for seg in pilot_segs for i in seg]
                )
    split = {'protocol':'full_proposal_sequence_v5','dataset':args.dataset,'stage':args.stage,'origin':origin,
        'order_source':raw.order_source,'split_seed':args.split_seed,'validation_seed':args.validation_seed,
        'validation_fraction':args.validation_fraction,'outer_train_groups':sorted(outer_train),
        'groups':groups_by_split,'window':args.window,'stride':args.window,'window_count_before_pilot':full_counts,
        'dropped_tail_or_short_segment_frames':{k:v.dropped_frames for k,v in sets.items()},
        'windows':{k:[[raw.records[i][2] for i in window] for window in v.windows] for k,v in sets.items()},
        'mode':args.mode,'coordinate_unit':unit,'target_format':target_format,
        'source_signature':raw.signature,'test_evaluated':args.stage=='final',
        'limits':['sequence-group protocol, not the historical random-frame 70/30 benchmark',
                  'noncausal ordered windows; velocity/acceleration per frame, not per second',
                  'all joints; XY confidence is neither Z nor a loss weight']}
    if wipose_split != 'group_70_30' or eval_coverage != 'window' or train_window_sampling != 'fixed':
        split['wipose_split'] = wipose_split
        split['eval_coverage'] = eval_coverage
        split['train_window_sampling'] = train_window_sampling
        split['full_frame_counts'] = {k: (len(v) if v is not None else 0) for k, v in full_splits.items()}
    signature = digest(split)
    active = ['train','val'] if args.stage=='develop' else ['train','test']
    if any(not len(sets[k]) for k in active) or len(sets['train']) < args.batch_size:
        raise ValueError('Insufficient complete sequence windows; inspect groups/gaps or reduce batch/window')
    cache_all_frames = (eval_coverage == 'full' or train_window_sampling == 'random_offset'
                        or has_frame_variants or (args.dataset == 'wipose' and wipose_split == 'official'))
    if args.cache == 'mmap' and args.mode != 'preflight':
        if cache_all_frames:
            indices = sorted({i for k in active if full_splits[k] is not None for i in full_splits[k].indices})
        else:
            indices = sorted({i for k in active for w in sets[k].windows for i in w})
        cache_sig = getattr(raw, 'cache_signature', raw.signature)
        cached,remap = cache_frames(raw,indices,args.cache_dir,cache_sig)
        for name in active:
            sets[name].windows = [tuple(remap[i] for i in w) for w in sets[name].windows]
            sets[name].fixed_windows = [tuple(remap[i] for i in w) for w in sets[name].fixed_windows]
            sets[name].segments = [tuple(remap[i] for i in seg) for seg in sets[name].segments if all(i in remap for i in seg)]
            sets[name].frames = cached
            if full_splits[name] is not None and cache_all_frames:
                remapped_segs = [tuple(remap[i] for i in seg) for seg in full_splits[name].segments]
                full_splits[name] = FullCoverageSplit(cached, remapped_segs, full_splits[name].keys)
    bundle = Bundle(sets['train'],sets['val'] if val else None,sets['test'],target_format,
                    signature,split,args.window,unit)
    bundle.full_splits = full_splits
    bundle.att_wipose_split50 = None
    want_split50 = (
        full_splits['test'] is not None and len(full_splits['test']) >= 2
        and ((args.dataset == 'wipose' and wipose_split == 'official') or args.dataset == 'mmfi')
    )
    if want_split50:
        # Exact 50/50 split of Test matching upstream att_wipose.py / main.py (random_state=41).
        val50, test50 = train_test_split(np.arange(len(full_splits['test'])), test_size=0.5, random_state=41)
        bundle.att_wipose_split50 = {'val_indices': sorted(int(i) for i in val50),
                                     'test_indices': sorted(int(i) for i in test50)}
    return bundle
