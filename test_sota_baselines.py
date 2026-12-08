"""Unit and end-to-end tests for contemporary SOTA WiFi-HPE baselines (v8 SOTA benchmark)."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import scipy.io
import torch

from dataset_lib.proposal_data import proposal_bundle
from model import SOTA_ARCHS, STHPE, build_model
from run_full_proposal import make_parser, settings, preflight_model, main
from training import seed_all
from utils.trainability import count_active_parameters, supports_decoder_health


def _make_wipose_fixture(root):
    rng = np.random.default_rng(41)
    for group in range(16):
        split = 'Train' if group < 12 else 'Test'
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        for frame in range(1, 10):
            xy = rng.uniform(100, 400, (2, 18)).astype('float32')
            pose = np.concatenate((xy, np.ones((1, 18), dtype='float32')), axis=0).reshape(-1)
            scipy.io.savemat(
                directory / f'walk_{group:03d}-frame{frame:03d}.mat',
                {'CSI': rng.uniform(1, 30, (5, 30, 3, 3)).astype('float32'), 'SkeletonPoints': pose},
            )


class SOTABaselineTests(unittest.TestCase):
    def test_all_5_sota_forward_backward_active_params_wipose_and_mmfi(self):
        configs = [
            ('wipose', False, (9, 30, 5), (18, 2)),
            ('mmfi', True, (3, 114, 10), (17, 3)),
        ]
        for dataset, direct_3d, in_shape, out_shape in configs:
            x4 = torch.randn(2, *in_shape)
            x5 = torch.randn(2, 3, *in_shape)
            for arch in SOTA_ARCHS:
                with self.subTest(dataset=dataset, arch=arch):
                    seed_all(7)
                    model = build_model(dataset, use_tcn=False, direct_3d=direct_3d,
                                        temporal_axis='csi', model_arch=arch)
                    counts = count_active_parameters(model, x4)
                    self.assertGreater(counts['active_params'], 0)
                    self.assertEqual(counts['unused_params'], 0,
                                     f'{arch} on {dataset} has unused params: {counts}')

                    model.train()
                    pred4, dt4 = model(x4)
                    self.assertEqual(tuple(pred4.shape), (2, *out_shape))
                    self.assertGreaterEqual(dt4, 0.0)
                    self.assertTrue(torch.isfinite(pred4).all())

                    loss = pred4.square().mean()
                    loss.backward()
                    grads = [p.grad for p in model.parameters() if p.requires_grad]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads),
                                    f'{arch} on {dataset} has missing/nonfinite grad')
                    self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0)

                    model.eval()
                    with torch.no_grad():
                        pred5, _ = model(x5)
                    self.assertEqual(tuple(pred5.shape), (2, 3, *out_shape))
                    self.assertTrue(torch.isfinite(pred5).all())

        # Check decoder health helper accurately distinguishes FC1-based vs Conv/ViT heads.
        self.assertTrue(supports_decoder_health(build_model('wipose', model_arch='basic_cnn')))
        self.assertTrue(supports_decoder_health(build_model('wipose', model_arch='sknet_trans')))
        self.assertFalse(supports_decoder_health(build_model('wipose', model_arch='metafi_pp')))
        self.assertFalse(supports_decoder_health(build_model('wipose', model_arch='perunet')))
        self.assertFalse(supports_decoder_health(build_model('wipose', model_arch='dt_pose')))

    def test_sota_fair_contract_matches_original_fair_64_and_preserves_sthpe(self):
        parser = make_parser()
        args = parser.parse_args([
            '--dataset', 'wipose', '--wipose-split', 'official', '--recipe', 'v8',
            '--stage', 'final', '--mode', 'train', '--dataset-root', '.',
            '--variants', 'sota_wipose',
        ])
        fair_cfg = settings(args, 'original_fair_64', 0)
        self.assertEqual(fair_cfg.model_arch, 'sthpe')
        for arch in SOTA_ARCHS:
            cfg = settings(args, arch, 0)
            self.assertEqual(cfg.model_arch, arch)
            self.assertTrue(cfg.frame_level_train)
            self.assertEqual(cfg.batch_size, fair_cfg.batch_size)
            self.assertEqual(cfg.optimizer, fair_cfg.optimizer)
            self.assertEqual(cfg.lr, fair_cfg.lr)
            self.assertEqual(cfg.weight_decay, fair_cfg.weight_decay)
            self.assertEqual(cfg.schedule, fair_cfg.schedule)
            self.assertEqual(cfg.lr_warmup_epochs, fair_cfg.lr_warmup_epochs)
            self.assertEqual(cfg.epochs, fair_cfg.epochs)
            self.assertEqual(cfg.grad_clip, fair_cfg.grad_clip)
            self.assertEqual(cfg.objective_mode, fair_cfg.objective_mode)
            self.assertEqual(cfg.selection_policy, fair_cfg.selection_policy)
            self.assertEqual(cfg.eval_coverage, 'full')

        # Ensure build_model(..., model_arch='sthpe') matches STHPE bit-for-bit.
        seed_all(13)
        a = STHPE('wipose', use_tcn=False, direct_3d=False, temporal_axis='csi').eval()
        seed_all(13)
        b = build_model('wipose', use_tcn=False, direct_3d=False, temporal_axis='csi', model_arch='sthpe').eval()
        x = torch.randn(2, 9, 30, 5)
        with torch.no_grad():
            torch.testing.assert_close(a(x)[0], b(x)[0], rtol=0, atol=0)

    def test_sota_end_to_end_preflight_train_and_split_parity_with_official_v8(self):
        tmp = Path(tempfile.mkdtemp(prefix='sota_e2e_'))
        try:
            data_dir = tmp / 'wipose'
            out_sota = tmp / 'out_sota'
            out_v8 = tmp / 'out_v8'
            cache_dir = tmp / 'cache'
            _make_wipose_fixture(data_dir)

            # Preflight all 5 SOTA baselines.
            rc = main([
                '--dataset', 'wipose', '--wipose-split', 'official', '--recipe', 'v8',
                '--stage', 'final', '--mode', 'preflight', '--dataset-root', str(data_dir),
                '--variants', 'sota_wipose', '--batch-size', '2', '--window', '4',
                '--eval-batch-size', '2', '--device', 'cpu', '--cache', 'off',
                '--output', str(out_sota),
            ])
            self.assertEqual(rc, 0)
            pre_suite = next(out_sota.glob('preflight_wipose_final_*'))
            pre = json.loads((pre_suite / 'preflight.json').read_text(encoding='utf-8'))
            self.assertEqual(pre['status'], 'pass')
            self.assertEqual([r['variant'] for r in pre['results']], list(SOTA_ARCHS))
            for r in pre['results']:
                self.assertEqual(r['backward'], 'pass')
                self.assertEqual(r['unused_params'], 0)

            # Preflight official_v8 on the exact same dataset and verify split.json is 100% identical!
            rc_v8 = main([
                '--dataset', 'wipose', '--wipose-split', 'official', '--recipe', 'v8',
                '--stage', 'final', '--mode', 'preflight', '--dataset-root', str(data_dir),
                '--variants', 'official_v8', '--batch-size', '2', '--window', '4',
                '--eval-batch-size', '2', '--device', 'cpu', '--cache', 'off',
                '--output', str(out_v8),
            ])
            self.assertEqual(rc_v8, 0)
            v8_suite = next(out_v8.glob('preflight_wipose_final_*'))
            self.assertEqual(
                (pre_suite / 'split.json').read_text(encoding='utf-8'),
                (v8_suite / 'split.json').read_text(encoding='utf-8'),
                'split.json must be 100% bit-identical between sota_wipose and official_v8!',
            )

            # Full 2-epoch train + 100% test eval + comparison.csv on lightweight + transformer SOTA pair.
            rc_train = main([
                '--dataset', 'wipose', '--wipose-split', 'official', '--recipe', 'v8',
                '--stage', 'final', '--mode', 'train', '--dataset-root', str(data_dir),
                '--variants', 'basic_cnn', 'dt_pose', '--seeds', '0', '--epochs', '2',
                '--batch-size', '2', '--window', '4', '--eval-batch-size', '2',
                '--device', 'cpu', '--cache', 'mmap', '--cache-dir', str(cache_dir),
                '--output', str(out_sota),
            ])
            self.assertEqual(rc_train, 0)
            tr_suite = next(out_sota.glob('train_wipose_final_*'))
            comp = json.loads((tr_suite / 'comparison.json').read_text(encoding='utf-8'))
            self.assertEqual(comp['status'], 'complete')
            self.assertEqual(len(comp['rows']), 2)
            for row in comp['rows']:
                self.assertEqual(row['evaluated_frames'], 36)  # 4 Test groups * 9 frames = 100%
                self.assertGreater(row['active_params'], 0)
                self.assertIn('split50_MPJPE_xy_px', row)
                self.assertIn('velocity_xy_px_per_frame', row)
                self.assertIsNotNone(row['eval_fps'])
            with (tr_suite / 'comparison.csv').open(encoding='utf-8-sig') as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
