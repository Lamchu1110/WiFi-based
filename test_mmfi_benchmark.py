"""Unit and end-to-end integration tests for the MM-Fi 3D official dual-split benchmark."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import scipy.io
import torch
import yaml

from dataset_lib.proposal_data import proposal_bundle
from dataset_lib.training_data import decode_mmfi_config
from model import STHPE, build_model
from model.tcn_block import IntraFrameCSIAggregator, ResidualDSKStage
from model.wide_decoder import SkeletonCouplingHead
from run_full_proposal import apply_recipe, main, make_parser, preflight_model, settings
from training import fit, seed_all
from utils.losses import KinematicPoseLoss
from utils.trainability import count_active_parameters


def _make_mmfi_fixture(root, n_frames=20, scale=1.0):
    """Create a realistic synthetic MM-Fi directory (6 subjects x 2 actions, 17x3 metres)."""
    rng = np.random.default_rng(123)
    # Construct human-scale 17-joint base skeleton (~0.75 m pelvis-to-head) in metres.
    base = np.zeros((17, 3), dtype=np.float32)
    base[0] = [0.0, 0.0, 2.5]       # Pelvis (root)
    base[1] = [-0.12, 0.0, 2.5]     # L.Hip
    base[2] = [-0.14, -0.42, 2.5]   # L.Knee
    base[3] = [-0.14, -0.84, 2.5]   # L.Foot
    base[4] = [0.12, 0.0, 2.5]      # R.Hip
    base[5] = [0.14, -0.42, 2.5]    # R.Knee
    base[6] = [0.14, -0.84, 2.5]    # R.Foot
    base[7] = [0.0, 0.25, 2.5]      # Center Torso
    base[8] = [0.0, 0.50, 2.5]      # Upper Torso
    base[9] = [0.0, 0.60, 2.5]      # Neck Base
    base[10] = [0.0, 0.75, 2.5]     # Center Head
    base[11] = [0.20, 0.48, 2.5]    # R.Shoulder
    base[12] = [0.35, 0.25, 2.4]    # R.Elbow
    base[13] = [0.45, 0.05, 2.3]    # R.Hand
    base[14] = [-0.20, 0.48, 2.5]   # L.Shoulder
    base[15] = [-0.35, 0.25, 2.4]   # L.Elbow
    base[16] = [-0.45, 0.05, 2.3]   # L.Hand

    for subj_idx in range(1, 7):
        scene = 'E01'
        subj = f'S{subj_idx:02d}'
        for act in ('A01', 'A02'):
            seq_dir = root / scene / subj / act
            (seq_dir / 'wifi-csi').mkdir(parents=True, exist_ok=True)
            gt = np.stack([
                base + rng.normal(0.0, 0.03, size=(17, 3)).astype(np.float32)
                for _ in range(n_frames)
            ], axis=0) * np.float32(scale)
            np.save(seq_dir / 'ground_truth.npy', gt)
            for f_idx in range(1, n_frames + 1):
                csi = rng.uniform(5.0, 45.0, size=(3, 114, 10)).astype(np.float32)
                scipy.io.savemat(seq_dir / 'wifi-csi' / f'frame{f_idx:03d}.mat', {'CSIamp': csi})


def _make_mmfi_yaml(path, train_subjs, val_subjs, actions=('A01', 'A02')):
    cfg = {
        'modality': 'wifi-csi',
        'protocol': 'protocol3',
        'data_unit': 'frame',
        'split_to_use': 'cross_subject_split',
        'cross_subject_split': {
            'train_dataset': {'split': 'training', 'scenes': None, 'subjects': list(train_subjs), 'actions': 'all'},
            'val_dataset': {'split': 'validation', 'scenes': None, 'subjects': list(val_subjs), 'actions': 'all'},
        },
        'manual_split': {
            'train_dataset': {'split': 'training', 'scenes': None, 'subjects': list(train_subjs), 'actions': list(actions)},
            'val_dataset': {'split': 'validation', 'scenes': None, 'subjects': list(val_subjs), 'actions': list(actions)},
        },
        'random_split': {'ratio': 0.7, 'random_seed': 0},
    }
    path.write_text(yaml.safe_dump(cfg), encoding='utf-8')


class MMFiBenchmarkTests(unittest.TestCase):
    def test_stage3_csi_aggregator_2layer_gcn_and_identity_init(self):
        # 1. IntraFrameCSIAggregator must match mean(dim=-1) exactly at step 0.
        agg = IntraFrameCSIAggregator(256).eval()
        feat = torch.randn(2, 256, 28, 5)
        with torch.no_grad():
            torch.testing.assert_close(agg(feat), feat.mean(dim=-1, keepdim=True), rtol=0, atol=1e-6)
        # Zero unused params in ResidualDSKStage and IntraFrameCSIAggregator.
        stage3 = ResidualDSKStage(128, 256, dim1=28, M=3, groups=4, r=4).eval()
        self.assertEqual(count_active_parameters(stage3, torch.randn(2, 128, 28, 5))['unused_params'], 0)
        self.assertEqual(count_active_parameters(agg, feat)['unused_params'], 0)

        # 2. MM-Fi tailored ST-DSKPose: exact initial identity between mmfi_dsk_dec and mmfi_mse.
        seed_all(19)
        m_dec = STHPE(
            'mmfi', use_tcn=False, direct_3d=True, temporal_axis='pose',
            dsk_layout='corrected', pooling_mode='standard', temporal_block='legacy',
            decoder_type='wide_ln_v8', decoder_hidden_dim=256, sk_residual=True,
            mmfi_stage3=True, temporal_dilations=(1, 2, 4),
            skeleton_joint_dim=32, skeleton_num_layers=2,
        ).eval()
        seed_all(19)
        m_full = STHPE(
            'mmfi', use_tcn=True, direct_3d=True, temporal_axis='pose',
            dsk_layout='corrected', pooling_mode='standard', temporal_block='pose_subcarrier_v8',
            decoder_type='wide_ln_v8', decoder_hidden_dim=256, sk_residual=True,
            mmfi_stage3=True, temporal_dilations=(1, 2, 4),
            skeleton_joint_dim=32, skeleton_num_layers=2,
        ).eval()

        x16 = torch.randn(2, 16, 3, 114, 10)
        with torch.no_grad():
            torch.testing.assert_close(m_dec(x16)[0], m_full(x16)[0], rtol=0, atol=1e-6)
            for width in (1, 2, 7, 16):
                y = m_full(torch.randn(2, width, 3, 114, 10))[0]
                self.assertEqual(y.shape, (2, width, 17, 3))
                self.assertTrue(torch.isfinite(y).all())

        # Active parameter budget must remain compact (< 4.0M active params).
        counts = count_active_parameters(m_full, x16[:1, :4])
        self.assertGreater(counts['active_params'], 2_500_000)
        self.assertLess(counts['active_params'], 4_000_000)

        # 3. 2-step gradient flow into EVERY new MM-Fi module (Stage 3, CSI Agg, TCN, Attn, Refiner, 2-layer GCN).
        m_full.train()
        opt = torch.optim.AdamW(m_full.parameters(), lr=1e-3, weight_decay=1e-4)
        target = torch.rand(2, 16, 17, 3)
        lossfn = KinematicPoseLoss(
            'mmfi', lambda_bone=0.04, lambda_smooth=0.08, lambda_sym=0.015,
            warmup_epochs=1, aux_loss_type='charbonnier', lambda_rel=0.12,
            primary_loss='charbonnier_mpjpe', primary_eps=1e-3, primary_conf_floor=1.0,
            lambda_bvec=0.08,
        )
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            pred = m_full(x16)[0]
            loss, parts = lossfn(pred, target, epoch=1, return_components=True)
            self.assertIn('L_primary', parts)
            self.assertIn('L_bvec', parts)
            self.assertIn('L_rel', parts)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if step == 1:
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in m_full.mmfi_stage3_block.parameters()), 0.0)
                self.assertGreater(float(m_full.mmfi_csi_agg.dw_time.weight.grad.abs().sum()), 0.0)
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in m_full.tcn.branches.parameters()), 0.0)
                self.assertGreater(float(m_full.backbone.regression.temporal_attn.qkv.weight.grad.abs().sum()), 0.0)
                self.assertGreater(
                    sum(float(p.grad.abs().sum()) for p in m_full.backbone.regression.skeleton_head.extra_gcn.parameters()),
                    0.0,
                )
            opt.step()

        # 4. WiPose single-hop SkeletonCouplingHead backward compatibility check.
        sk1 = SkeletonCouplingHead(160, 'wipose', coords=2, joint_dim=24, num_layers=1)
        self.assertEqual(len(sk1.extra_gcn), 0)

    def test_3d_bone_vector_loss_catches_orientation_error_missed_by_bone_length(self):
        torch.manual_seed(7)
        target = torch.zeros(1, 4, 17, 3)
        # Put right forearm (12 -> 13) pointing along +X of length 0.30 m.
        target[:, :, 12, :] = torch.tensor([0.3, 0.2, 2.5])
        target[:, :, 13, :] = torch.tensor([0.6, 0.2, 2.5])

        # Rotate right hand (13) by 90 deg to point along +Z with the EXACT same bone length 0.30 m!
        pred_rot = target.clone()
        pred_rot[:, :, 13, :] = torch.tensor([0.3, 0.2, 2.8])

        fn = KinematicPoseLoss(
            'mmfi', lambda_bone=0.04, lambda_smooth=0.08, lambda_sym=0.015,
            warmup_epochs=1, aux_loss_type='charbonnier', lambda_rel=0.12,
            primary_loss='charbonnier_mpjpe', primary_eps=1e-3, lambda_bvec=0.08,
        )
        _, parts_exact = fn(target, target, epoch=1, return_components=True)
        _, parts_shift = fn(target + torch.tensor([1.2, -0.7, 0.5]), target, epoch=1, return_components=True)
        _, parts_rot = fn(pred_rot, target, epoch=1, return_components=True)

        # Translation invariance of L_bvec.
        torch.testing.assert_close(parts_exact['L_bvec'], parts_shift['L_bvec'], rtol=0, atol=1e-6)
        # Length error is ~eps (0.001) on 90-deg rotation, while directed bone vector error jumps strongly!
        self.assertLess(float(parts_rot['L_bone']), 0.002)
        self.assertGreater(float(parts_rot['L_bvec']), 0.025)

    def test_headless_decode_mmfi_config_protocols_and_splits(self):
        cfg = yaml.safe_load((Path(__file__).resolve().parent / 'dataset_lib/config.yaml').read_text(encoding='utf-8'))
        for split_mode, expected_train_seqs, expected_val_seqs in (
            ('random_split', 756, 324),
            ('cross_subject_split', 32 * 27, 8 * 27),
            ('cross_scene_split', 30 * 27, 10 * 27),
        ):
            c = dict(cfg, protocol='protocol3', split_to_use=split_mode)
            forms = decode_mmfi_config(c)
            tr = {(s, a) for s, acts in forms['train_dataset']['data_form'].items() for a in acts}
            va = {(s, a) for s, acts in forms['val_dataset']['data_form'].items() for a in acts}
            self.assertEqual(len(tr), expected_train_seqs)
            self.assertEqual(len(va), expected_val_seqs)
            self.assertEqual(len(tr & va), 0)

    def test_shared_mmap_cache_unit_guard_and_official_mmfi_e2e(self):
        tmp = Path(tempfile.mkdtemp(prefix='mmfi_e2e_'))
        try:
            data_dir = tmp / 'mmfi_m'
            _make_mmfi_fixture(data_dir, n_frames=20, scale=1.0)
            cfg_a = tmp / 'split_a.yaml'
            cfg_b = tmp / 'split_b.yaml'
            _make_mmfi_yaml(cfg_a, ['S01', 'S02', 'S03', 'S04'], ['S05', 'S06'])
            _make_mmfi_yaml(cfg_b, ['S01', 'S02', 'S05', 'S06'], ['S03', 'S04'])

            # 1. Verify unit sanity guard catches mm labels passed as metres.
            bad_dir = tmp / 'mmfi_bad_mm'
            _make_mmfi_fixture(bad_dir, n_frames=6, scale=1000.0)
            bad_args = make_parser().parse_args([
                '--recipe', 'mmfi', '--dataset', 'mmfi', '--dataset-root', str(bad_dir),
                '--config', str(cfg_a), '--mmfi-split', 'manual_split', '--mmfi-label-unit', 'm',
                '--mode', 'preflight', '--stage', 'final', '--window', '4', '--batch-size', '2',
            ])
            apply_recipe(bad_args)
            with self.assertRaises(ValueError):
                proposal_bundle(bad_args)

            # 2. Verify TWO different MM-Fi splits share the EXACT SAME canonical mmap cache!
            cache_dir = tmp / 'shared_cache'
            args_a = make_parser().parse_args([
                '--recipe', 'mmfi', '--dataset', 'mmfi', '--dataset-root', str(data_dir),
                '--config', str(cfg_a), '--mmfi-split', 'manual_split', '--mmfi-label-unit', 'm',
                '--mode', 'train', '--stage', 'final', '--variants', 'official_mmfi',
                '--window', '4', '--batch-size', '2', '--eval-batch-size', '2',
                '--cache', 'mmap', '--cache-dir', str(cache_dir),
            ])
            apply_recipe(args_a)
            bundle_a = proposal_bundle(args_a)

            args_b = make_parser().parse_args([
                '--recipe', 'mmfi', '--dataset', 'mmfi', '--dataset-root', str(data_dir),
                '--config', str(cfg_b), '--mmfi-split', 'manual_split', '--mmfi-label-unit', 'm',
                '--mode', 'train', '--stage', 'final', '--variants', 'official_mmfi',
                '--window', '4', '--batch-size', '2', '--eval-batch-size', '2',
                '--cache', 'mmap', '--cache-dir', str(cache_dir),
            ])
            apply_recipe(args_b)
            bundle_b = proposal_bundle(args_b)

            cache_entries = [p for p in cache_dir.iterdir() if p.is_dir()]
            self.assertEqual(len(cache_entries), 1, f'Expected 1 shared mmap cache across splits, found {cache_entries}')
            self.assertNotEqual(bundle_a.fingerprint, bundle_b.fingerprint)

            # 3. Verify official_mmfi settings contracts (verbatim main.py vs fair 3D vs mmfi_mse vs mmfi_full).
            s_paper = settings(args_a, 'original_paper_exact', 0)
            s_fair3d = settings(args_a, 'original_xyz_fair_64', 0)
            s_mse = settings(args_a, 'mmfi_mse', 0)
            s_full = settings(args_a, 'mmfi_full', 0)

            self.assertEqual((s_paper.optimizer, s_paper.lr, s_paper.momentum, s_paper.batch_size, s_paper.keep_last_batch),
                             ('sgd', 0.001, 0.0, 16, False))
            self.assertTrue(s_paper.legacy_objective)
            self.assertEqual(s_paper.selection_policy, 'att_mmfi_val50')
            self.assertEqual((s_fair3d.optimizer, s_fair3d.schedule, s_fair3d.batch_size, s_fair3d.selection_policy),
                             ('adamw', 'warmup_cosine', 8, 'final'))
            self.assertTrue(s_mse.mmfi_stage3 and s_full.mmfi_stage3)
            self.assertEqual((s_mse.lambda_bone, s_mse.lambda_bvec), (0.0, 0.0))
            self.assertEqual((s_full.lambda_bone, s_full.lambda_bvec, s_full.lambda_rel), (0.04, 0.08, 0.12))

            # 4. End-to-end 4-variant official_mmfi run (stage=final, 100% Test + split50).
            out_dir = tmp / 'runs'
            rc = main([
                '--recipe', 'mmfi', '--dataset', 'mmfi', '--dataset-root', str(data_dir),
                '--config', str(cfg_a), '--mmfi-split', 'manual_split', '--mmfi-label-unit', 'm',
                '--mode', 'train', '--stage', 'final', '--variants', 'official_mmfi',
                '--epochs', '2', '--seeds', '0', '--window', '4', '--batch-size', '2',
                '--eval-batch-size', '2', '--warmup-epochs', '1', '--lr-warmup-epochs', '1',
                '--device', 'cpu', '--cache', 'mmap', '--cache-dir', str(cache_dir),
                '--output', str(out_dir), '--trainability-every', '1',
            ])
            self.assertEqual(rc, 0)
            suite = next(out_dir.glob('train_mmfi_manual_split_final_*'))
            comp = json.loads((suite / 'comparison.json').read_text(encoding='utf-8'))
            self.assertEqual(comp['status'], 'complete')
            self.assertEqual([r['variant'] for r in comp['rows']],
                             ['original_paper_exact', 'original_xyz_fair_64', 'mmfi_mse', 'mmfi_full'])

            expected_test_frames = 2 * 2 * 20  # 2 val subjects x 2 actions x 20 frames = 80
            for row in comp['rows']:
                self.assertEqual(row['evaluated_frames'], expected_test_frames)
                self.assertEqual(row['split50_evaluated_frames'], expected_test_frames // 2)
                for k in ('MPJPE_xy_mm', 'PA_MPJPE_xy_mm', 'PCK5', 'PCK20', 'PCK50',
                          'velocity_xy_mm_per_frame', 'split50_MPJPE_xy_mm', 'split50_PCK20'):
                    self.assertIsNotNone(row.get(k), f'{row["variant"]} missing {k}')
                if row['variant'] == 'original_paper_exact':
                    self.assertIsNone(row.get('MPJPE_xyz_mm'))
                else:
                    self.assertIsNotNone(row.get('MPJPE_xyz_mm'))
                    self.assertIsNotNone(row.get('PA_MPJPE_xyz_mm'))
                    self.assertIsNotNone(row.get('velocity_xyz_mm_per_frame'))
                    self.assertIsNotNone(row.get('split50_MPJPE_xyz_mm'))

            # Verify trainability log tracked csi_agg, attn, refiner, skeleton_head and metrics.csv logged L_bvec.
            trace = [json.loads(line) for line in (suite / 'seed_0/mmfi_full/trainability.jsonl').read_text(encoding='utf-8').splitlines()]
            for key in ('csi_agg', 'attn', 'refiner', 'skeleton_head'):
                self.assertIn(key, trace[-1]['extra_temporal'])
            with (suite / 'seed_0/mmfi_full/metrics.csv').open(encoding='utf-8') as f:
                mrows = list(csv.DictReader(f))
            self.assertIn('L_bvec', mrows[1])
            self.assertGreater(float(mrows[1]['weighted_L_bvec']), 0.0)

            # 5. Verify bit-identical mid-epoch resume for mmfi_full.
            wdir, rdir = tmp / 'whole', tmp / 'resumed'
            wdir.mkdir(); rdir.mkdir()
            ra = make_parser().parse_args([
                '--recipe', 'mmfi', '--dataset', 'mmfi', '--dataset-root', str(data_dir),
                '--config', str(cfg_a), '--mmfi-split', 'manual_split', '--mmfi-label-unit', 'm',
                '--mode', 'train', '--stage', 'develop', '--epochs', '2', '--window', '4',
                '--batch-size', '2', '--eval-batch-size', '2', '--warmup-epochs', '1',
                '--lr-warmup-epochs', '1', '--device', 'cpu', '--cache', 'off',
                '--checkpoint-every', '2', '--trainability-every', '1',
            ])
            ra.seeds = [0]; ra.source_fingerprint = 'test-mmfi-resume'; apply_recipe(ra)
            rb = proposal_bundle(ra)
            self.assertEqual(fit(settings(ra, 'mmfi_full', 0), 'mmfi', 'full', rb, wdir), 'complete')
            short = settings(ra, 'mmfi_full', 0); short.max_steps = 2
            self.assertEqual(fit(short, 'mmfi', 'full', rb, rdir), 'interrupted')
            self.assertEqual(fit(settings(ra, 'mmfi_full', 0, rdir / 'last.pt'), 'mmfi', 'full', rb, rdir), 'complete')
            xw, xr = [torch.load(p / 'last.pt', weights_only=True) for p in (wdir, rdir)]
            self.assertEqual(xw['cursor'], xr['cursor'])
            for k in xw['model']:
                torch.testing.assert_close(xw['model'][k], xr['model'][k], rtol=0, atol=0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
