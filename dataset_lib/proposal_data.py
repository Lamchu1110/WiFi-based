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

from .training_data import Bundle, MMFiFrames, MMFiStore, digest, file_digest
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
        from .mmfi import decode_config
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
        forms = decode_config(config)
        store = MMFiStore(args.dataset_root,args.dataset_zip)
        parts = [MMFiFrames(store,forms[name]['data_form']) for name in ('train_dataset','val_dataset')]
        if set(parts[0].groups)&set(parts[1].groups):
            raise ValueError('MM-Fi config overlaps train and heldout sequences')
        if args.mmfi_label_unit == 'mm':
            for part in parts:
                part.labels = {k:v*.001 for k,v in part.labels.items()}
        self.raw = ConcatDataset(parts)
        self.records = [(g,f,f'{g}/frame{f+1:03d}') for p in parts for g,f,_ in p.records]
        self.outer_train, self.test = sorted(parts[0].groups),sorted(parts[1].groups)
        self.signature = digest([parts[0].signatures,parts[1].signatures,config,args.mmfi_label_unit])
        self.order_source = 'MM-Fi scene/subject/action + frame index matched to ground_truth.npy'

    def __len__(self):
        return len(self.records)

    def __getitem__(self,i):
        return self.raw[i]


class SequenceWindows(Dataset):
    def __init__(self, frames, groups, width):
        self.frames, self.width, self.windows = frames,width,[]
        buckets = defaultdict(list)
        wanted = set(groups)
        for i,(group,frame,_) in enumerate(frames.records):
            if group in wanted:
                buckets[group].append(i)
        available = sum(map(len,buckets.values()))
        for group,ids in sorted(buckets.items()):
            ids.sort(key=lambda i:frames.records[i][1])
            # Restart at a gap, instead of accidentally joining missing frames.
            segments = []
            for i in ids:
                if not segments or frames.records[i][1] != frames.records[segments[-1][-1]][1]+1:
                    segments.append([])
                segments[-1].append(i)
            for segment in segments:
                for start in range(0,len(segment)-width+1,width):
                    self.windows.append(tuple(segment[start:start+width]))
        self.dropped_frames = available-len(self.windows)*width

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,i):
        samples = [self.frames[j] for j in self.windows[i]]
        return {key:torch.stack([s[key] for s in samples]) for key in ('input_wifi-csi','output')}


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
    if args.dataset == 'wipose':
        if args.dataset_zip:
            raise ValueError('Extract WiPose into Train/ and Test/ first')
        raw = WiPoseSequenceFrames(args.dataset_root,args.joint_vector_layout,args.sequence_manifest)
        groups = sorted({r[0] for r in raw.records})
        outer_train,test = train_test_split(groups,test_size=.3,random_state=args.split_seed)
        target_format,unit = 'xy_conf','scaled_pixel'
        origin = '70/30 recording groups; frame percentages may differ from 70/30'
    else:
        raw = MMFiSequenceFrames(args)
        outer_train,test = raw.outer_train,raw.test
        target_format,unit = 'xyz','m'
        origin = f'outer train/test sequences from MM-Fi config ({raw.mmfi_protocol}/{raw.mmfi_split}); heldout is test'
    if args.stage == 'develop':
        train,val = train_test_split(sorted(outer_train),test_size=args.validation_fraction,random_state=args.validation_seed)
    else:
        train,val = outer_train,[]
    groups_by_split = {k:sorted(v) for k,v in [('train',train),('val',val),('test',test)]}
    if set(train)&set(val) or set(train)&set(test) or set(val)&set(test):
        raise ValueError('Sequence split overlap')
    sets = {name:SequenceWindows(raw,groups,args.window) for name,groups in groups_by_split.items()}
    full_counts = {name:len(ds) for name,ds in sets.items()}
    if args.mode == 'pilot':
        for name,count in [('train',args.pilot_train_windows),('val',args.pilot_eval_windows)]:
            ds = sets[name]
            rng = np.random.default_rng(args.split_seed+(0 if name=='train' else 1))
            chosen = sorted(rng.choice(len(ds),min(count,len(ds)),replace=False).tolist())
            ds.windows = [ds.windows[i] for i in chosen]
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
    signature = digest(split)
    active = ['train','val'] if args.stage=='develop' else ['train','test']
    if any(not len(sets[k]) for k in active) or len(sets['train']) < args.batch_size:
        raise ValueError('Insufficient complete sequence windows; inspect groups/gaps or reduce batch/window')
    if args.cache == 'mmap' and args.mode != 'preflight':
        indices = sorted({i for k in active for w in sets[k].windows for i in w})
        cached,remap = cache_frames(raw,indices,args.cache_dir,raw.signature)
        for name in active:
            sets[name].windows = [tuple(remap[i] for i in w) for w in sets[name].windows]
            sets[name].frames = cached
    return Bundle(sets['train'],sets['val'] if val else None,sets['test'],target_format,
                  signature,split,args.window,unit)
