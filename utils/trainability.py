"""Sample temporal adapter and decoder health stats, without extra forwards.

The append-only journal includes an attempt ID so resume replay is explicit.
No random draws, input mutation, optimizer changes, or validation/test reads.
"""
import json
import math
from pathlib import Path
import uuid

import torch


def count_active_parameters(model, sample_input):
    """Count total registered parameters vs parameters in modules actually executed in forward().

    Runs one eval-mode no_grad pass without mutating training mode or BatchNorm running stats.
    Provides an honest active-parameter comparison (excluding unused dead layers like skunit4/conv3).
    """
    registered = sum(p.numel() for p in model.parameters())
    active_ids = set()
    handles = []

    def make_hook():
        def _hook(mod, _inp, _out):
            # nn.MultiheadAttention accesses out_proj.weight/bias directly inside F.multi_head_attention_forward
            # without calling out_proj.forward(), so recurse=True on MultiheadAttention counts out_proj honestly.
            recurse = isinstance(mod, torch.nn.MultiheadAttention)
            for p in mod.parameters(recurse=recurse):
                active_ids.add(id(p))
        return _hook

    for mod in model.modules():
        if any(True for _ in mod.parameters(recurse=False)):
            handles.append(mod.register_forward_hook(make_hook()))
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(sample_input)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    seen = set()
    active = 0
    for p in model.parameters():
        pid = id(p)
        if pid in active_ids and pid not in seen:
            seen.add(pid)
            active += p.numel()
    return {
        'registered_params': int(registered),
        'active_params': int(active),
        'unused_params': int(registered - active),
    }


def supports_decoder_health(model):
    """Return True if model exposes an HPE-Li/WideStabilizedDecoder with fc1 and relu."""
    reg = getattr(getattr(model, 'backbone', None), 'regression', None)
    return reg is not None and hasattr(reg, 'fc1') and hasattr(reg, 'relu')


class DecoderHealthTracker:
    """Read-only hook tracking FC1 dead-frame rates during evaluation/preflight."""
    def __init__(self, decoder):
        self.decoder = decoder
        self.hidden_dim = decoder.fc1.out_features
        self.total_frames = 0
        self.pre_all_nonpos = 0
        self.post_all_zero = 0
        self.pos_units_sum = 0
        self._handles = []

    def __enter__(self):
        self._handles = [
            self.decoder.fc1.register_forward_hook(self._hook_pre),
            self.decoder.relu.register_forward_hook(self._hook_post),
        ]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _hook_pre(self, module, inputs, output):
        x = output.detach().float()
        if x.ndim == 2 and x.shape[-1] == self.hidden_dim:
            self.total_frames += int(x.shape[0])
            self.pre_all_nonpos += int((x <= 0).all(dim=-1).sum())
            self.pos_units_sum += int((x > 0).sum())

    def _hook_post(self, module, inputs, output):
        x = output.detach().float()
        if x.ndim == 2 and x.shape[-1] == self.hidden_dim:
            self.post_all_zero += int((x.abs() <= 1e-12).all(dim=-1).sum())

    def summary(self):
        if not self.total_frames:
            return {
                'decoder_fc1_pre_all_nonpos_pct': None,
                'decoder_fc1_post_all_zero_pct': None,
                'decoder_fc1_mean_pos_units': None,
            }
        return {
            'decoder_fc1_pre_all_nonpos_pct': float(self.pre_all_nonpos / self.total_frames * 100.0),
            'decoder_fc1_post_all_zero_pct': float(self.post_all_zero / self.total_frames * 100.0),
            'decoder_fc1_mean_pos_units': float(self.pos_units_sum / self.total_frames),
        }


class TemporalMonitor:
    def __init__(self, module, path, every=100, decoder=None, extra_modules=None):
        self.module, self.path, self.every = module, Path(path), every
        self.decoder = decoder
        self.parameters = dict(module.named_parameters())
        self.initial = {k: p.detach().cpu().clone() for k, p in self.parameters.items()}
        self.attempt = uuid.uuid4().hex
        self.capture = False
        self.handle = module.register_forward_hook(self._hook) if self.parameters and every else None
        self.extra_modules = {}
        self.extra_handles = []
        self.extra_params = {}
        self.extra_initial = {}
        if extra_modules and every:
            for ename, emod in extra_modules.items():
                if emod is None:
                    continue
                ep = dict(emod.named_parameters())
                if not ep:
                    continue
                self.extra_modules[ename] = emod
                self.extra_params[ename] = ep
                self.extra_initial[ename] = {k: p.detach().cpu().clone() for k, p in ep.items()}
                self.extra_handles.append(emod.register_forward_hook(self._make_extra_hook(ename)))
        self.decoder_handles = []
        self._fc1_dim = decoder.fc1.out_features if decoder is not None else 0
        if decoder is not None and every:
            self.decoder_handles = [
                decoder.fc1.register_forward_hook(self._hook_fc1_pre),
                decoder.relu.register_forward_hook(self._hook_fc1_post),
            ]
        self._active = bool((self.handle is not None or self.extra_handles or self.decoder_handles) and every)

    def _make_extra_hook(self, ename):
        def _extra_hook(module, inputs, output):
            if not self.capture:
                return
            x = inputs[0].detach().float()
            out = output.detach().float()
            input_norm = float(torch.linalg.vector_norm(x))
            residual_norm = float(torch.linalg.vector_norm(out - x if out.shape == x.shape else out))
            self.extra_forward[ename] = {
                'input_norm': input_norm,
                'residual_norm': residual_norm,
                'residual_input_ratio': residual_norm / input_norm if input_norm else None,
            }
        return _extra_hook

    def begin(self, step, epoch, last_batch=False):
        self.capture = bool(self._active and (step <= 5 or step % self.every == 0 or last_batch))
        if self.capture:
            self.step, self.epoch = step, epoch
            self.before = {k: p.detach().cpu().clone() for k, p in self.parameters.items()}
            self.extra_before = {
                ename: {k: p.detach().cpu().clone() for k, p in ep.items()}
                for ename, ep in self.extra_params.items()
            }
            self.forward = {}
            self.extra_forward = {}
            self.decoder_forward = {}
            self.decoder_grads = {}

    def _hook(self, module, inputs, output):
        if not self.capture:
            return
        x = inputs[0].detach().float()
        residual = output.detach().float() - x
        input_norm = float(torch.linalg.vector_norm(x))
        residual_norm = float(torch.linalg.vector_norm(residual))
        self.forward = {'input_norm': input_norm, 'residual_norm': residual_norm,
                        'residual_input_ratio': residual_norm / input_norm if input_norm else None}

    def _hook_fc1_pre(self, module, inputs, output):
        if not self.capture:
            return
        x = output.detach().float()
        if x.ndim == 2 and x.shape[-1] == self._fc1_dim and x.shape[0] > 0:
            self.decoder_forward['fc1_pre_all_nonpos_pct'] = float((x <= 0).all(dim=-1).float().mean().item() * 100.0)
            self.decoder_forward['fc1_mean_pos_units'] = float((x > 0).float().sum(dim=-1).mean().item())

    def _hook_fc1_post(self, module, inputs, output):
        if not self.capture:
            return
        x = output.detach().float()
        if x.ndim == 2 and x.shape[-1] == self._fc1_dim and x.shape[0] > 0:
            self.decoder_forward['fc1_post_all_zero_pct'] = float((x.abs() <= 1e-12).all(dim=-1).float().mean().item() * 100.0)

    def gradients(self):
        if self.capture:
            self.grads = {k: p.grad.detach().cpu().clone() if p.grad is not None else None
                          for k, p in self.parameters.items()}
            self.extra_grads = {
                ename: {k: p.grad.detach().cpu().clone() if p.grad is not None else None for k, p in ep.items()}
                for ename, ep in self.extra_params.items()
            }
            if self.decoder is not None:
                for layer_name in ('fc1', 'fc3'):
                    layer = getattr(self.decoder, layer_name, None)
                    if layer is None:
                        continue
                    sq = 0.0
                    has_grad = False
                    for p in layer.parameters():
                        if p.grad is not None:
                            has_grad = True
                            sq += float(p.grad.detach().double().square().sum().cpu())
                    self.decoder_grads[layer_name + '_grad_norm'] = math.sqrt(sq) if has_grad else None

    @staticmethod
    def _summarize_groups(parameters, initial_map, before_map, grad_map):
        groups = {}
        for name, p in parameters.items():
            group = ('gate' if name == 'alpha'
                     else 'projection' if (name.startswith('fusion.2.') or name.startswith('out_proj.'))
                     else 'trunk')
            row = groups.setdefault(group, dict(parameters=0, gradient_sq=0., update_sq=0.,
                initial_sq=0., change_sq=0., changed_elements=0, missing_gradient_tensors=0))
            current = p.detach().cpu()
            initial, before, gradient = initial_map[name], before_map[name], grad_map[name]
            row['parameters'] += p.numel()
            row['initial_sq'] += float(initial.double().square().sum())
            row['change_sq'] += float((current.double() - initial.double()).square().sum())
            row['update_sq'] += float((current.double() - before.double()).square().sum())
            row['changed_elements'] += int((current != before).sum())
            if gradient is None:
                row['missing_gradient_tensors'] += 1
            else:
                row['gradient_sq'] += float(gradient.double().square().sum())
        for row in groups.values():
            for key in ['gradient', 'update', 'initial', 'change']:
                row[key + '_norm'] = math.sqrt(row.pop(key + '_sq'))
            row['relative_change_from_initial'] = row['change_norm'] / row['initial_norm'] if row['initial_norm'] else None
        return groups

    def finish(self):
        if not self.capture:
            return
        groups = self._summarize_groups(self.parameters, self.initial, self.before, self.grads)
        record = {'attempt': self.attempt, 'epoch': self.epoch, 'step': self.step,
                  'scope': 'sampled actual training step; gradient after clipping, before optimizer; update after optimizer',
                  'forward_before_update': self.forward, 'groups': groups}
        if self.extra_modules:
            record['extra_temporal'] = {
                ename: {
                    'forward_before_update': self.extra_forward.get(ename, {}),
                    'groups': self._summarize_groups(
                        self.extra_params[ename], self.extra_initial[ename],
                        self.extra_before[ename], self.extra_grads[ename]),
                }
                for ename in self.extra_modules
            }
        if self.decoder is not None:
            record['decoder_before_update'] = self.decoder_forward
            record['decoder_gradients'] = self.decoder_grads
        if hasattr(self.module, 'alpha'):
            record['alpha_after_update'] = float(self.module.alpha.detach())
        with self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
        self.capture = False

    def close(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        for h in self.extra_handles:
            h.remove()
        self.extra_handles = []
        for h in self.decoder_handles:
            h.remove()
        self.decoder_handles = []
