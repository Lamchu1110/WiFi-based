"""Scientific contracts: full loss/temporal path, original baseline, split and resume."""
import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import scipy.io
import torch
import yaml

from dataset_lib.proposal_data import SequenceWindows, WiPoseSequenceFrames, proposal_bundle
from model import STHPE
from model.HPE_Wipose import HPEWiPoseModel
from model.HPE_no_denoiser import OriginalHPE
from model.tcn_block import (
    MultiScaleDilatedTCN, PoseMultiScaleTCNv7, PoseEmbeddingRefiner,
    PoseSubcarrierTCNv8, TemporalSelfAttentionBlock,
)
from model.wide_decoder import WideStabilizedDecoder, SkeletonCouplingHead
from run_full_proposal import make_parser, settings, preflight_model, main, apply_recipe
from training import fit, seed_all, apply_csi_augmentation
from utils.losses import KinematicPoseLoss
from utils.trainability import DecoderHealthTracker, count_active_parameters

ARTIFACTS = Path(__file__).resolve().parent/'validation'/('full_test_artifacts_'+datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S_%f'))


def fixture(root):
    rng = np.random.default_rng(41)
    for group in range(20):
        split = 'Train' if group<15 else 'Test'
        directory = root/split;directory.mkdir(exist_ok=True)
        for frame in range(1,9):
            xy = rng.uniform(100,400,(2,18)).astype('float32')
            pose = np.concatenate((xy,np.ones((1,18),dtype='float32')),axis=0).reshape(-1)
            scipy.io.savemat(directory/f'walk_{group:03d}-frame{frame:03d}.mat',
                            {'CSI':rng.uniform(1,30,(5,30,3,3)).astype('float32'),'SkeletonPoints':pose})


class ArchitectureTests(unittest.TestCase):
    def test_original_forward_and_gradients_match_frame_backbone(self):
        for dataset,cls,shape,joints in [('wipose',HPEWiPoseModel,(9,30,5),18),('mmfi',OriginalHPE,(3,114,10),17)]:
            seed_all(7);original=cls().train()
            seed_all(7);wrapped=STHPE(dataset,False,False,'pose',pooling_mode='standard').train()
            x=torch.randn(2,2,*shape)
            torch.manual_seed(99);a=original(x.flatten(0,1))[0].reshape(2,2,joints,2)
            torch.manual_seed(99);b=wrapped(x)[0]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            a.square().mean().backward();b.square().mean().backward()
            for (n,p),(m,q) in zip(original.named_parameters(),wrapped.backbone.named_parameters()):
                self.assertEqual(n,m);self.assertEqual(p.grad is None,q.grad is None)
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)

    def test_complete_forward_backward_xy_and_xyz_and_initial_identity(self):
        for dataset,shape,joints,xyz in [('wipose',(9,30,5),18,False),('mmfi',(3,114,10),17,True)]:
            torch.manual_seed(5);control=STHPE(dataset,False,xyz,'pose',pooling_mode='standard').eval()
            torch.manual_seed(5);model=STHPE(dataset,True,xyz,'pose',pooling_mode='standard',temporal_block='pose_multiscale').eval()
            x=torch.randn(2,8,*shape)
            with torch.no_grad():torch.testing.assert_close(control(x)[0],model(x)[0],rtol=0,atol=0)
            del control
            target=torch.rand(2,8,joints,3 if xyz else 2)
            lossfn=KinematicPoseLoss(dataset,warmup_epochs=1)
            opt=torch.optim.SGD(model.parameters(),lr=.001,momentum=.9)
            model.train()
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                pred=model(x)[0]
                self.assertEqual(pred.shape,target.shape)
                loss,parts=lossfn(pred,target,epoch=1,return_components=True)
                self.assertEqual(set(parts),{'L_mse','L_bone','L_smooth','L_sym'})
                self.assertTrue(all(torch.isfinite(v) and v>=0 for v in parts.values()))
                loss.backward()
                self.assertGreater(float(model.tcn.fusion[-1].weight.grad.norm()),0)
                branch_grad=sum(float(p.grad.abs().sum()) for p in model.tcn.branches.parameters())
                if step==0:self.assertEqual(branch_grad,0)
                else:self.assertGreater(branch_grad,0)
                opt.step()

    def test_temporal_context_uses_other_pose_frames_not_batch_order(self):
        torch.manual_seed(2)
        block=MultiScaleDilatedTCN(4,3).eval()
        x=torch.randn(2,4,8);y=x.clone();y[0,:,4]+=2
        a,b=block(x),block(y)
        self.assertFalse(torch.equal(a[0,:,3],b[0,:,3]))
        torch.testing.assert_close(a[1],b[1],rtol=0,atol=0)

    def test_loss_zero_warmup_and_velocity_matches_gt_not_stationarity(self):
        for dataset,joints,dims in [('wipose',18,2),('mmfi',17,3)]:
            y=torch.randn(2,8,joints,dims)
            fn=KinematicPoseLoss(dataset,warmup_epochs=10)
            zero,parts=fn(y,y,10,True)
            self.assertEqual(float(zero),0)
            # Constant global translation changes coordinates, not velocity/bones.
            p=y+3
            loss,c=fn(p,y,0,True)
            torch.testing.assert_close(loss,c['L_mse'])
            self.assertLess(float(c['L_smooth']),1e-10)
            full,c=fn(p,y,10,True)
            expected=c['L_mse']+.1*c['L_bone']+.05*c['L_smooth']+.02*c['L_sym']
            torch.testing.assert_close(full,expected)
            _,wrong=fn(torch.flip(y,[1]),y,10,True)
            self.assertGreater(float(wrong['L_smooth']),0)

    def test_decoder_leaky_relu_prevents_dying_relu_collapse_and_preserves_init(self):
        for dataset,shape in [('wipose',(9,30,5)),('mmfi',(3,114,10))]:
            xyz = (dataset == 'mmfi')
            seed_all(11);m_relu=STHPE(dataset,True,xyz,'pose',pooling_mode='standard',
                                      temporal_block='pose_multiscale',decoder_activation='relu')
            seed_all(11);m_leaky=STHPE(dataset,True,xyz,'pose',pooling_mode='standard',
                                       temporal_block='pose_multiscale',decoder_activation='leaky_relu',
                                       decoder_negative_slope=0.1)
            self.assertEqual(sum(p.numel() for p in m_relu.parameters()),
                             sum(p.numel() for p in m_leaky.parameters()))
            for (n1,p1),(n2,p2) in zip(m_relu.state_dict().items(),m_leaky.state_dict().items()):
                self.assertEqual(n1,n2)
                torch.testing.assert_close(p1,p2,rtol=0,atol=0)
            # Simulate severe FC1 negative shift (seed-1 dying-ReLU collapse).
            with torch.no_grad():
                m_relu.backbone.regression.fc1.bias.fill_(-5.0)
                m_leaky.backbone.regression.fc1.bias.fill_(-5.0)
            x=torch.randn(2,4,*shape)
            x[1]=x[0]+5.0
            m_relu.eval();m_leaky.eval()
            with torch.no_grad():
                with DecoderHealthTracker(m_relu.backbone.regression) as tr_relu:
                    p_relu=m_relu(x)[0]
                with DecoderHealthTracker(m_leaky.backbone.regression) as tr_leaky:
                    p_leaky=m_leaky(x)[0]
            self.assertEqual(tr_relu.summary()['decoder_fc1_post_all_zero_pct'],100.0)
            self.assertEqual(tr_leaky.summary()['decoder_fc1_post_all_zero_pct'],0.0)
            # Under ReLU, completely different CSI windows collapse to the identical constant pose.
            torch.testing.assert_close(p_relu[0],p_relu[1],rtol=0,atol=1e-7)
            # Under LeakyReLU, outputs remain strictly distinct across inputs.
            self.assertGreater(float((p_leaky[0]-p_leaky[1]).abs().max()),1e-6)
            # Check gradient flow back to FC1 and backbone when all pre-activations are negative.
            m_relu.train();m_leaky.train()
            m_relu.zero_grad(set_to_none=True);m_leaky.zero_grad(set_to_none=True)
            m_relu(x)[0].square().mean().backward()
            m_leaky(x)[0].square().mean().backward()
            self.assertEqual(float(m_relu.backbone.regression.fc1.weight.grad.norm()),0.0)
            self.assertGreater(float(m_leaky.backbone.regression.fc1.weight.grad.norm()),0.0)
            self.assertGreater(float(m_leaky.tcn.fusion[-1].weight.grad.norm()),0.0)
        with self.assertRaises(ValueError):
            STHPE('wipose',False,False,'pose',decoder_activation='invalid')
        with self.assertRaises(ValueError):
            STHPE('wipose',False,False,'pose',decoder_activation='leaky_relu',decoder_negative_slope=0.0)
        with self.assertRaises(ValueError):
            STHPE('wipose',False,False,'pose',decoder_activation='leaky_relu',decoder_negative_slope=1.0)

    def test_smooth_l1_and_confidence_weighted_aux_loss(self):
        torch.manual_seed(19)
        y=torch.rand(2,8,18,2)*0.4+0.1
        pred=y+0.02*torch.randn_like(y)
        conf_clean=torch.ones(2,8,18)
        fn_unw=KinematicPoseLoss('wipose',0.02,0.02,0.005,warmup_epochs=10,
                                 aux_loss_type='smooth_l1',aux_beta=0.05,aux_confidence_weighting=False)
        fn_w=KinematicPoseLoss('wipose',0.02,0.02,0.005,warmup_epochs=10,
                               aux_loss_type='smooth_l1',aux_beta=0.05,aux_confidence_weighting=True)
        # Zero loss at exact match.
        z,_=fn_w(y,y,epoch=10,return_components=True,confidence=conf_clean)
        self.assertEqual(float(z),0.0)
        # Epoch 0 warm-up is MSE-only.
        l0,c0=fn_w(pred,y,epoch=0,return_components=True,confidence=conf_clean)
        torch.testing.assert_close(l0,c0['L_mse'])
        # Inject a 400px noisy outlier jump on L.Ear (joint 17) with low confidence 0.01.
        y_noisy=y.clone()
        y_noisy[:,1::2,17,:]+=0.40
        conf_noisy=conf_clean.clone()
        conf_noisy[:,:,17]=0.01
        _,c_unw=fn_unw(pred,y_noisy,epoch=10,return_components=True,confidence=conf_noisy)
        _,c_w=fn_w(pred,y_noisy,epoch=10,return_components=True,confidence=conf_noisy)
        # Primary MSE stays strictly unweighted (identical regardless of confidence).
        torch.testing.assert_close(c_unw['L_mse'],c_w['L_mse'],rtol=0,atol=0)
        # Auxiliary terms downweight the noisy low-confidence outlier.
        self.assertLess(float(c_w['L_bone']),float(c_unw['L_bone']))
        self.assertLess(float(c_w['L_smooth']),float(c_unw['L_smooth']))
        self.assertLess(float(c_w['L_sym']),float(c_unw['L_sym']))
        # MM-Fi XYZ works cleanly with smooth_l1 and confidence=None.
        ym=torch.randn(2,8,17,3)
        pm=ym+0.03*torch.randn_like(ym)
        fn_mmfi=KinematicPoseLoss('mmfi',0.02,0.02,0.005,warmup_epochs=10,
                                  aux_loss_type='smooth_l1',aux_beta=0.05,aux_confidence_weighting=True)
        lm,cm=fn_mmfi(pm,ym,epoch=10,return_components=True,confidence=None)
        self.assertTrue(torch.isfinite(lm) and all(torch.isfinite(v) for v in cm.values()))
        # Validation guards.
        with self.assertRaises(ValueError):
            fn_w(pred,y,epoch=10,confidence=-torch.ones(2,8,18))
        with self.assertRaises(ValueError):
            fn_w(pred,y,epoch=10,confidence=torch.ones(2,8,17))
        with self.assertRaises(ValueError):
            KinematicPoseLoss('wipose',aux_loss_type='unknown')
        with self.assertRaises(ValueError):
            KinematicPoseLoss('wipose',aux_loss_type='smooth_l1',aux_beta=0.0)

    def test_v7_wide_decoder_and_temporal_refiner_identity_and_grads(self):
        for dataset, shape, joints, xyz in [('wipose', (9, 30, 5), 18, False), ('mmfi', (3, 114, 10), 17, True)]:
            seed_all(13)
            control = STHPE(dataset, False, xyz, 'pose', dsk_layout='corrected', pooling_mode='standard',
                            decoder_type='wide_ln', decoder_hidden_dim=128).eval()
            seed_all(13)
            model = STHPE(dataset, True, xyz, 'pose', dsk_layout='corrected', pooling_mode='standard',
                          temporal_block='pose_multiscale_v7', decoder_type='wide_ln', decoder_hidden_dim=128).eval()
            self.assertIsInstance(model.backbone.regression, WideStabilizedDecoder)
            self.assertIsInstance(model.tcn, PoseMultiScaleTCNv7)
            self.assertIsInstance(model.backbone.regression.temporal_refiner, PoseEmbeddingRefiner)
            # Ensure no BatchNorm1d remains inside the v7 decoder.
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm1d) for m in model.backbone.regression.modules()))
            x = torch.randn(2, 8, *shape)
            with torch.no_grad():
                torch.testing.assert_close(control(x)[0], model(x)[0], rtol=0, atol=0)
            # DecoderHealthTracker must count strictly B*W frames (no FC2 double counting).
            with DecoderHealthTracker(model.backbone.regression) as tr:
                with torch.no_grad():
                    _ = model(x)[0]
            self.assertEqual(tr.total_frames, 16)
            self.assertEqual(tr.summary()['decoder_fc1_post_all_zero_pct'], 0.0)
            # Active parameter accounting must distinguish active vs dead backbone params.
            counts = count_active_parameters(model, x)
            self.assertGreater(counts['active_params'], 0)
            self.assertLessEqual(counts['active_params'], counts['registered_params'])
            if dataset == 'wipose':
                self.assertGreater(counts['unused_params'], 2_000_000)
            # Verify 2-step AdamW updates both Feature-TCN and PoseEmbeddingRefiner cleanly.
            target = torch.rand(2, 8, joints, 3 if xyz else 2)
            lossfn = KinematicPoseLoss(dataset, 0.02, 0.04, 0.005, warmup_epochs=1,
                                       aux_loss_type='smooth_l1', aux_beta=0.05, lambda_rel=0.05)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            model.train()
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                pred = model(x)[0]
                self.assertEqual(pred.shape, target.shape)
                loss, parts = lossfn(pred, target, epoch=1, return_components=True)
                self.assertEqual(set(parts), {'L_mse', 'L_bone', 'L_smooth', 'L_sym', 'L_rel'})
                loss.backward()
                self.assertGreater(float(model.tcn.fusion[-1].weight.grad.norm()), 0)
                self.assertGreater(float(model.backbone.regression.temporal_refiner.fusion[-1].weight.grad.norm()), 0)
                tcn_branch_grad = sum(float(p.grad.abs().sum()) for p in model.tcn.branches.parameters())
                ref_branch_grad = sum(float(p.grad.abs().sum()) for p in model.backbone.regression.temporal_refiner.branches.parameters())
                if step == 0:
                    self.assertEqual(tcn_branch_grad, 0)
                    self.assertEqual(ref_branch_grad, 0)
                else:
                    self.assertGreater(tcn_branch_grad, 0)
                    self.assertGreater(ref_branch_grad, 0)
                opt.step()

    def test_v7_root_relative_loss_and_confidence_weighting(self):
        torch.manual_seed(23)
        y = torch.rand(2, 8, 18, 2) * 0.4 + 0.1
        fn = KinematicPoseLoss('wipose', 0.02, 0.04, 0.005, warmup_epochs=5,
                               aux_loss_type='smooth_l1', aux_beta=0.05,
                               aux_confidence_weighting=True, lambda_rel=0.05)
        conf = torch.ones(2, 8, 18)
        # Zero at exact match and invariant to global translation.
        z, cz = fn(y, y, epoch=5, return_components=True, confidence=conf)
        self.assertEqual(float(z), 0.0)
        self.assertEqual(float(cz['L_rel']), 0.0)
        _, ct = fn(y + 0.25, y, epoch=5, return_components=True, confidence=conf)
        self.assertLess(float(ct['L_rel']), 1e-10)
        # Downweights noisy low-confidence joint relative error.
        pred = y + 0.02 * torch.randn_like(y)
        y_noisy = y.clone(); y_noisy[:, :, 17, :] += 0.35
        conf_low = conf.clone(); conf_low[:, :, 17] = 0.01
        fn_unw = KinematicPoseLoss('wipose', 0.02, 0.04, 0.005, warmup_epochs=5,
                                   aux_loss_type='smooth_l1', aux_beta=0.05,
                                   aux_confidence_weighting=False, lambda_rel=0.05)
        _, c_unw = fn_unw(pred, y_noisy, epoch=5, return_components=True, confidence=conf_low)
        _, c_w = fn(pred, y_noisy, epoch=5, return_components=True, confidence=conf_low)
        self.assertLess(float(c_w['L_rel']), float(c_unw['L_rel']))
        torch.testing.assert_close(c_unw['L_mse'], c_w['L_mse'], rtol=0, atol=0)

    def test_v7_mild_csi_augmentation_deterministic_and_finite(self):
        torch.manual_seed(7)
        x = torch.randn(2, 4, 9, 30, 5)
        torch.testing.assert_close(apply_csi_augmentation(x, 'off'), x, rtol=0, atol=0)
        aug = apply_csi_augmentation(x, 'mild')
        self.assertEqual(aug.shape, x.shape)
        self.assertTrue(torch.isfinite(aug).all())
        self.assertGreater(float((aug - x).abs().max()), 1e-4)


class DataAndRunTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.data=self.root/'data';self.data.mkdir();fixture(self.data)

    def tearDown(self):
        # Preserve integration checkpoints/logs even though generated fixtures
        # can be recreated from the test seed. Never overwrite prior attempts.
        for name in ('whole','resumed','runs'):
            source=self.root/name
            if source.exists():shutil.copytree(source,ARTIFACTS/self._testMethodName/name)
        self.temp.cleanup()

    def args(self,cache='off'):
        a=make_parser().parse_args(['--dataset-root',str(self.data),'--mode','pilot','--window','4',
            '--batch-size','2','--eval-batch-size','2','--epochs','2','--warmup-epochs','1',
            '--pilot-train-windows','4','--pilot-eval-windows','2','--device','cpu','--cache',cache,
            '--cache-dir',str(self.root/'cache'),'--checkpoint-every','2','--trainability-every','1'])
        a.seeds=[0];a.source_fingerprint='test-fixture'
        return a

    def test_disjoint_sequences_contiguous_windows_and_cache_matches(self):
        a=self.args();b=proposal_bundle(a)
        groups=b.split['groups']
        for first,second in [('train','val'),('train','test'),('val','test')]:
            self.assertFalse(set(groups[first])&set(groups[second]))
        for split,windows in b.split['windows'].items():
            seen=set()
            for w in windows:
                self.assertFalse(seen.intersection(w));seen.update(w)
                nums=[int(Path(n).stem.split('frame')[-1]) for n in w]
                self.assertEqual(nums,list(range(nums[0],nums[0]+4)))
        c=proposal_bundle(self.args('mmap'))
        self.assertEqual(b.fingerprint,c.fingerprint)
        for key,value in b.train[0].items():torch.testing.assert_close(value,c.train[0][key],rtol=0,atol=0)
        cache_meta=json.loads(next((self.root/'cache').glob('*/complete.json')).read_text())
        self.assertEqual(cache_meta['count'],(len(b.train)+len(b.val))*4)

    def test_reject_unknown_names_and_duplicate_frame(self):
        p=self.data/'Train/walk_000-frame001.mat'
        bad=p.with_name('arbitrary.mat');p.rename(bad)
        with self.assertRaisesRegex(ValueError,'schema'):WiPoseSequenceFrames(self.data)
        bad.rename(p)
        (self.data/'Test'/p.name).write_bytes(p.read_bytes())
        with self.assertRaisesRegex(ValueError,'Duplicate'):WiPoseSequenceFrames(self.data)

    def test_gaps_restart_windows_and_never_bridge(self):
        frames=type('Frames',(),{'records':[('a',n,str(n)) for n in [0,1,3,4,5,6,7,8,9,10]]})()
        ds=SequenceWindows(frames,['a'],4)
        self.assertEqual([[frames.records[i][1] for i in w] for w in ds.windows],[[3,4,5,6],[7,8,9,10]])
        self.assertEqual(ds.dropped_frames,2)

    def test_full_training_resume_and_auxiliary_logging(self):
        a=self.args();bundle=proposal_bundle(a)
        whole,resumed=self.root/'whole',self.root/'resumed';whole.mkdir();resumed.mkdir()
        cfg=settings(a,'full',0)
        self.assertEqual(fit(cfg,'wipose','xy_full',bundle,whole),'complete')
        short=settings(a,'full',0);short.max_steps=1
        self.assertEqual(fit(short,'wipose','xy_full',bundle,resumed),'interrupted')
        cfg=settings(a,'full',0,resumed/'last.pt')
        self.assertEqual(fit(cfg,'wipose','xy_full',bundle,resumed),'complete')
        x,y=[torch.load(p/'last.pt',weights_only=True) for p in (whole,resumed)]
        self.assertEqual(x['cursor'],y['cursor'])
        for k in x['model']:torch.testing.assert_close(x['model'][k],y['model'][k],rtol=0,atol=0)
        with (whole/'metrics.csv').open(encoding='utf-8') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(float(rows[0]['aux_scale']),0)
        self.assertEqual(float(rows[1]['aux_scale']),1)
        for key in ('weighted_L_bone','weighted_L_smooth','weighted_L_sym'):
            self.assertGreater(float(rows[1][key]),0)
        self.assertFalse((whole/'test_metrics.json').exists())
        m=json.loads((whole/'validation_metrics.json').read_text())
        self.assertIsNotNone(m['velocity_xy_px_per_frame'])
        self.assertIsNotNone(m['acceleration_xy_px_per_frame2'])
        self.assertIsNone(m['MPJPE_xyz_px'])

    def test_runner_main_comparison_and_reproducibility_artifacts(self):
        result=main(['--dataset-root',str(self.data),'--mode','pilot','--window','4','--batch-size','2',
            '--eval-batch-size','2','--pilot-train-windows','4','--pilot-eval-windows','2','--warmup-epochs','1',
            '--device','cpu','--cache','off','--output',str(self.root/'runs'),'--trainability-every','1'])
        self.assertEqual(result,0)
        suite=next((self.root/'runs').iterdir())
        c=json.loads((suite/'comparison.json').read_text())
        self.assertEqual(c['status'],'complete');self.assertEqual(len(c['rows']),2)
        for name in ['source_manifest.json','source_snapshot.zip','environment.json','command.json','split.json','suite_config.json']:
            self.assertTrue((suite/name).exists())

    def test_mmfi_full_loader_preflight_with_verified_unit(self):
        root=self.root/'mmfi';rng=np.random.default_rng(4)
        for subject in range(1,7):
            d=root/f'E01/S{subject:02d}/A01';(d/'wifi-csi').mkdir(parents=True)
            np.save(d/'ground_truth.npy',rng.normal(size=(8,17,3)).astype('float32')*1000)
            for i in range(1,9):scipy.io.savemat(d/f'wifi-csi/frame{i:03d}.mat',{'CSIamp':rng.random((3,114,10)).astype('float32')})
        config={'modality':'wifi-csi','data_unit':'frame','protocol':'protocol3','split_to_use':'manual_split',
            'manual_split':{'train_dataset':{'subjects':['S01','S02','S03','S04'],'actions':['A01']},
                            'val_dataset':{'subjects':['S05','S06'],'actions':['A01']}}}
        p=self.root/'mmfi.yaml';p.write_text(yaml.safe_dump(config))
        a=self.args();a.dataset='mmfi';a.dataset_root=root;a.config=p;a.mmfi_label_unit='mm';a.window=4;a.mode='preflight'
        b=proposal_bundle(a);self.assertEqual(b.target_format,'xyz');self.assertEqual(b.coordinate_unit,'m')
        row=preflight_model(a,'full',b);self.assertEqual(row['output_shape'],[2,4,17,3])
        self.assertEqual(row['decoder_activation'],'leaky_relu')
        self.assertEqual(row['aux_loss_type'],'smooth_l1')
        self.assertFalse(row['aux_confidence_weighting'])
        self.assertIsNotNone(row['grad_balance_at_pred']['aux_over_mse_pred_grad_ratio'])
        a.mmfi_label_unit=None
        with self.assertRaisesRegex(ValueError,'label-unit'):proposal_bundle(a)

    def test_v6_ablation_isolation_health_logging_and_contract_guard(self):
        a=self.args()
        s_orig=settings(a,'original',0)
        s_v5=settings(a,'full_v5',0)
        s_dec=settings(a,'decoder_fix',0)
        s_loss=settings(a,'loss_fix',0)
        s_v6=settings(a,'full_v6',0)
        self.assertEqual((s_orig.dsk_layout,s_orig.decoder_type,s_orig.decoder_activation),('legacy','legacy','relu'))
        self.assertEqual((s_orig.lambda_bone,s_orig.lambda_smooth,s_orig.lambda_sym,s_orig.lambda_rel),(0.0,0.0,0.0,0.0))
        self.assertEqual((s_v5.decoder_activation,s_v5.aux_loss_type,s_v5.aux_confidence_weighting,s_v5.lambda_bone),
                         ('relu','l1_mse',False,0.1))
        self.assertEqual((s_dec.decoder_activation,s_dec.aux_loss_type,s_dec.aux_confidence_weighting,s_dec.lambda_bone),
                         ('leaky_relu','l1_mse',False,0.1))
        self.assertEqual((s_loss.decoder_activation,s_loss.aux_loss_type,s_loss.aux_confidence_weighting,s_loss.lambda_bone),
                         ('relu','smooth_l1',True,0.02))
        self.assertEqual((s_v6.dsk_layout,s_v6.decoder_type,s_v6.decoder_activation,s_v6.aux_loss_type,s_v6.lambda_bone,s_v6.lambda_rel),
                         ('legacy','legacy','leaky_relu','smooth_l1',0.02,0.0))
        # Run ablation_v6 preset end-to-end and verify decoder health metrics + trainability log.
        rc=main(['--recipe','v6_sgd','--dataset-root',str(self.data),'--mode','pilot','--variants','ablation_v6','--window','4',
                 '--batch-size','2','--eval-batch-size','2','--pilot-train-windows','4','--pilot-eval-windows','2',
                 '--warmup-epochs','1','--device','cpu','--cache','off','--output',str(self.root/'runs'),
                 '--trainability-every','1'])
        self.assertEqual(rc,0)
        suite=next((self.root/'runs').iterdir())
        comp=json.loads((suite/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(comp['status'],'complete')
        self.assertEqual([r['variant'] for r in comp['rows']],['decoder_fix','loss_fix','full_v6'])
        for row in comp['rows']:
            self.assertIn('decoder_fc1_post_all_zero_pct',row)
            self.assertIn('decoder_fc1_mean_pos_units',row)
            self.assertIn('pred_pose_std_px',row)
            self.assertTrue(np.isfinite(row['pred_pose_std_px']))
        full_trace=[json.loads(line) for line in (suite/'seed_0/full_v6/trainability.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('decoder_before_update',full_trace[0])
        self.assertIn('fc1_grad_norm',full_trace[0]['decoder_gradients'])
        # Contract guard must refuse resuming checkpoint with a different decoder activation.
        bundle=proposal_bundle(a)
        a_v6=make_parser().parse_args(['--recipe','v6_sgd','--dataset-root',str(self.data),'--mode','pilot','--window','4',
            '--batch-size','2','--eval-batch-size','2','--epochs','2','--warmup-epochs','1',
            '--pilot-train-windows','4','--pilot-eval-windows','2','--device','cpu','--cache','off',
            '--cache-dir',str(self.root/'cache'),'--checkpoint-every','2','--trainability-every','1'])
        a_v6.seeds=[0];a_v6.source_fingerprint=json.loads((suite/'source_manifest.json').read_text())['fingerprint']
        mismatch_cfg=settings(a_v6,'full_v6',0,suite/'seed_0/full_v6/last.pt')
        mismatch_cfg.decoder_activation='relu'
        with self.assertRaisesRegex(ValueError,'Resume contract mismatch'):
            fit(mismatch_cfg,'wipose','xy_full',bundle,suite/'seed_0/full_v6')

    def test_v7_fair_recipe_ablation_preset_and_refiner_monitoring(self):
        # Verify default v7 recipe applies identically to original and v7_full.
        p_train=apply_recipe(make_parser().parse_args(['--dataset-root',str(self.data),'--mode','train']))
        s_orig=settings(p_train,'original',0)
        s_dsk=settings(p_train,'v7_dsk_dec',0)
        s_tcn=settings(p_train,'v7_tcn',0)
        s_kin=settings(p_train,'v7_kinematic',0)
        s_full=settings(p_train,'v7_full',0)
        for shared_key in ('optimizer','lr','weight_decay','schedule','lr_warmup_epochs','epochs','batch_size','grad_clip','csi_aug'):
            self.assertEqual(getattr(s_orig,shared_key),getattr(s_full,shared_key))
        self.assertEqual((s_orig.optimizer,s_orig.schedule,s_orig.epochs,s_orig.batch_size,s_orig.grad_clip),
                         ('adamw','warmup_cosine',60,8,1.0))
        self.assertEqual((s_orig.dsk_layout,s_orig.decoder_type,s_orig.decoder_activation),('legacy','legacy','relu'))
        self.assertEqual((s_dsk.dsk_layout,s_dsk.decoder_type,s_dsk.temporal_block,s_dsk.lambda_bone),
                         ('corrected','wide_ln','legacy',0.0))
        self.assertEqual((s_tcn.dsk_layout,s_tcn.decoder_type,s_tcn.temporal_block,s_tcn.lambda_bone),
                         ('corrected','wide_ln','pose_multiscale_v7',0.0))
        self.assertEqual((s_kin.dsk_layout,s_kin.decoder_type,s_kin.temporal_block,s_kin.lambda_bone,s_kin.lambda_rel),
                         ('corrected','wide_ln','legacy',0.02,0.02))
        self.assertEqual((s_full.dsk_layout,s_full.decoder_type,s_full.temporal_block,s_full.lambda_smooth,s_full.lambda_rel),
                         ('corrected','wide_ln','pose_multiscale_v7',0.04,0.02))
        # End-to-end pilot of ablation_v7 preset (5 variants).
        rc=main(['--dataset-root',str(self.data),'--mode','pilot','--variants','ablation_v7','--window','4',
                 '--batch-size','2','--eval-batch-size','2','--pilot-train-windows','4','--pilot-eval-windows','2',
                 '--warmup-epochs','1','--lr-warmup-epochs','1','--device','cpu','--cache','off',
                 '--output',str(self.root/'runs'),'--trainability-every','1'])
        self.assertEqual(rc,0)
        suite=next((self.root/'runs').iterdir())
        comp=json.loads((suite/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(comp['status'],'complete')
        self.assertEqual([r['variant'] for r in comp['rows']],['original','v7_dsk_dec','v7_tcn','v7_kinematic','v7_full'])
        # Verify refiner temporal monitoring & L_rel logging in v7_full.
        v7_trace=[json.loads(line) for line in (suite/'seed_0/v7_full/trainability.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('extra_temporal',v7_trace[-1])
        self.assertIn('refiner',v7_trace[-1]['extra_temporal'])
        with (suite/'seed_0/v7_full/metrics.csv').open(encoding='utf-8') as stream:
            mrows=list(csv.DictReader(stream))
        self.assertIn('L_rel',mrows[1])
        self.assertGreater(float(mrows[1]['weighted_L_rel']),0.0)
        # Verify warmup_cosine LR schedule progressed cleanly.
        self.assertGreater(float(mrows[0]['lr']),0.0)
        # Verify MM-Fi CLI split override + v7_full preflight active_params.
        mroot=self.root/'mmfi_v7';rng=np.random.default_rng(9)
        for subject in range(1,7):
            d=mroot/f'E01/S{subject:02d}/A01';(d/'wifi-csi').mkdir(parents=True)
            np.save(d/'ground_truth.npy',rng.normal(size=(8,17,3)).astype('float32')*1000)
            for i in range(1,9):
                scipy.io.savemat(d/f'wifi-csi/frame{i:03d}.mat',{'CSIamp':rng.random((3,114,10)).astype('float32')})
        mcfg={'modality':'wifi-csi','data_unit':'frame','protocol':'protocol3','split_to_use':'random_split',
              'manual_split':{'train_dataset':{'subjects':['S01','S02','S03','S04'],'actions':['A01']},
                              'val_dataset':{'subjects':['S05','S06'],'actions':['A01']}}}
        mp=self.root/'mmfi_v7.yaml';mp.write_text(yaml.safe_dump(mcfg))
        ma=make_parser().parse_args(['--dataset','mmfi','--dataset-root',str(mroot),'--config',str(mp),
            '--mmfi-label-unit','mm','--mmfi-split','manual_split','--window','4','--batch-size','2',
            '--mode','preflight','--device','cpu','--cache','off'])
        apply_recipe(ma)
        mb=proposal_bundle(ma)
        self.assertIn('manual_split',mb.split['origin'])
        pf=preflight_model(ma,'v7_full',mb)
        self.assertEqual(pf['output_shape'],[2,4,17,3])
        self.assertEqual(pf['dsk_layout'],'corrected')
        self.assertEqual(pf['decoder_type'],'wide_ln')
        self.assertEqual(pf['temporal_block'],'pose_multiscale_v7')
        self.assertFalse(pf['aux_confidence_weighting'])
        self.assertGreater(pf['active_params'],0)
        self.assertIn('L_rel',pf['components'])


    def test_v8_architecture_residual_subcarrier_tcn_attn_skeleton_and_w1(self):
        for dataset, shape, joints, xyz in [('wipose', (9, 30, 5), 18, False), ('mmfi', (3, 114, 10), 17, True)]:
            seed_all(41)
            m_dec = STHPE(dataset, False, xyz, 'pose', 'corrected', 'standard', 'legacy',
                          decoder_type='wide_ln_v8', decoder_hidden_dim=160, sk_residual=True).eval()
            seed_all(41)
            m_full = STHPE(dataset, True, xyz, 'pose', 'corrected', 'standard', 'pose_subcarrier_v8',
                           decoder_type='wide_ln_v8', decoder_hidden_dim=160, sk_residual=True).eval()
            x8 = torch.randn(2, 8, *shape)
            with torch.no_grad():
                torch.testing.assert_close(m_dec(x8)[0], m_full(x8)[0], rtol=0, atol=0)
                # Supports arbitrary lengths including W=1, 2, 7 for 100% segment eval.
                for width in (1, 2, 7):
                    yw = m_full(torch.randn(2, width, *shape))[0]
                    self.assertEqual(yw.shape, (2, width, joints, 3 if xyz else 2))
                    self.assertTrue(torch.isfinite(yw).all())
            # Verify 2-step gradient flow into TCN, TemporalSelfAttention, Refiner, and SkeletonCouplingHead.
            m_full.train()
            opt = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
            target = torch.rand(2, 8, joints, 3 if xyz else 2)
            lossfn = KinematicPoseLoss(dataset, 0.04, 0.08, 0.015, warmup_epochs=1,
                                       aux_loss_type='charbonnier', aux_confidence_weighting=(dataset == 'wipose'),
                                       lambda_rel=0.12, primary_loss='charbonnier_mpjpe',
                                       primary_eps=1e-3, primary_conf_floor=0.30 if dataset == 'wipose' else 1.0)
            conf = torch.full((2, 8, joints), 0.7) if dataset == 'wipose' else None
            for step in range(2):
                opt.zero_grad(set_to_none=True)
                pred = m_full(x8)[0]
                loss, parts = lossfn(pred, target, epoch=1, return_components=True, confidence=conf)
                self.assertIn('L_primary', parts)
                self.assertIn('L_rel', parts)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                if step == 1:
                    self.assertGreater(sum(float(p.grad.abs().sum()) for p in m_full.tcn.branches.parameters()), 0.0)
                    self.assertGreater(float(m_full.backbone.regression.temporal_attn.qkv.weight.grad.abs().sum()), 0.0)
                    self.assertGreater(float(m_full.backbone.regression.skeleton_head.joint_proj.weight.grad.abs().sum()), 0.0)
                opt.step()

    def test_v8_charbonnier_mpjpe_confidence_floor_and_pck_thresholds(self):
        torch.manual_seed(31)
        y = torch.rand(2, 8, 18, 2) * 0.4 + 0.1
        pred = y + 0.02 * torch.randn_like(y)
        y_noisy = y.clone(); y_noisy[:, :, 17, :] += 0.40
        conf = torch.ones(2, 8, 18); conf[:, :, 17] = 0.05
        fn_unw = KinematicPoseLoss('wipose', 0.04, 0.08, 0.015, warmup_epochs=1,
                                   aux_loss_type='charbonnier', aux_confidence_weighting=False,
                                   lambda_rel=0.12, primary_loss='charbonnier_mpjpe',
                                   primary_eps=1e-3, primary_conf_floor=1.0)
        fn_flr = KinematicPoseLoss('wipose', 0.04, 0.08, 0.015, warmup_epochs=1,
                                   aux_loss_type='charbonnier', aux_confidence_weighting=True,
                                   lambda_rel=0.12, primary_loss='charbonnier_mpjpe',
                                   primary_eps=1e-3, primary_conf_floor=0.30)
        p1 = pred.clone().requires_grad_(True)
        p2 = pred.clone().requires_grad_(True)
        l1, c1 = fn_unw(p1, y_noisy, epoch=1, return_components=True, confidence=conf)
        l2, c2 = fn_flr(p2, y_noisy, epoch=1, return_components=True, confidence=conf)
        self.assertLess(float(c2['L_primary']), float(c1['L_primary']))
        l2.backward()
        # Floor=0.30 guarantees noisy joint still gets clean nonzero gradient (never abandoned).
        self.assertGreater(float(p2.grad[:, :, 17, :].abs().sum()), 0.0)

    def test_v8_official_wipose_split_100pct_coverage_and_resume(self):
        # Build fixture with multi-action Train/ & Test/ including short segments (L=1 and L=3) to stress 100% eval!
        odata = self.root/'official_wipose'; odata.mkdir()
        rng = np.random.default_rng(77)
        actions = ['walk', 'bend']
        for gi in range(16):
            act = actions[gi % 2]
            split = 'Train' if gi < 12 else 'Test'
            d = odata/split; d.mkdir(exist_ok=True)
            # Include short segment L=1 and gap inside Test to verify 100.00% coverage!
            if gi == 14:
                frames = [1]  # L=1 isolated segment!
            elif gi == 15:
                frames = [1, 2, 3, 10, 11, 12, 13, 14, 15]  # L=3 + gap + L=6!
            else:
                frames = list(range(1, 11))  # L=10
            for f in frames:
                xy = rng.uniform(100, 400, (2, 18)).astype('float32')
                conf = rng.uniform(0.2, 1.0, (1, 18)).astype('float32')
                pose = np.concatenate((xy, conf), axis=0).reshape(-1)
                scipy.io.savemat(d/f'{act}_{gi:03d}-frame{f:03d}.mat',
                                 {'CSI': rng.uniform(1, 30, (5, 30, 3, 3)).astype('float32'), 'SkeletonPoints': pose})
        expected_test_frames = 10 + 10 + 1 + 9  # 30 frames total across 4 Test groups
        # 1. End-to-end official_v8 4-row home-turf benchmark in stage final!
        rc = main(['--recipe', 'v8', '--wipose-split', 'official', '--dataset-root', str(odata),
                   '--mode', 'train', '--stage', 'final', '--variants', 'official_v8',
                   '--epochs', '2', '--seeds', '0', '--window', '4', '--batch-size', '2',
                   '--eval-batch-size', '2', '--warmup-epochs', '1', '--lr-warmup-epochs', '1',
                   '--device', 'cpu', '--cache', 'mmap', '--cache-dir', str(self.root/'ocache'),
                   '--output', str(self.root/'oruns'), '--trainability-every', '1'])
        self.assertEqual(rc, 0)
        suite = next((self.root/'oruns').iterdir())
        comp = json.loads((suite/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(comp['status'], 'complete')
        self.assertEqual([r['variant'] for r in comp['rows']],
                         ['original_paper_exact', 'original_fair_64', 'v8_mse', 'v8_full'])
        for row in comp['rows']:
            self.assertEqual(row['evaluated_frames'], expected_test_frames)
            self.assertEqual(row['split50_evaluated_frames'], expected_test_frames // 2)
            for k in ('MPJPE_xy_px', 'PA_MPJPE_xy_px', 'PCK5', 'PCK10', 'PCK20', 'PCK50',
                      'velocity_xy_px_per_frame', 'acceleration_xy_px_per_frame2',
                      'split50_MPJPE_xy_px', 'split50_PCK20'):
                self.assertIsNotNone(row.get(k), f'{row["variant"]} missing {k}')
                self.assertTrue(np.isfinite(row[k]), f'{row["variant"]} nonfinite {k}')
        # Verify v8_full trainability tracked attn, refiner, skeleton_head.
        v8_trace = [json.loads(line) for line in (suite/'seed_0/v8_full/trainability.jsonl').read_text(encoding='utf-8').splitlines()]
        for key in ('attn', 'refiner', 'skeleton_head'):
            self.assertIn(key, v8_trace[-1]['extra_temporal'])
        # 2. Verify RandomOffsetSequenceWindows deterministic mid-epoch resume bit-parity!
        a = make_parser().parse_args(['--recipe', 'v8', '--wipose-split', 'official',
            '--dataset-root', str(odata), '--mode', 'train', '--stage', 'develop',
            '--window', '4', '--batch-size', '2', '--eval-batch-size', '2', '--epochs', '2',
            '--warmup-epochs', '1', '--lr-warmup-epochs', '1', '--device', 'cpu', '--cache', 'off',
            '--checkpoint-every', '2', '--trainability-every', '1'])
        a.seeds = [0]; a.source_fingerprint = 'test-v8-resume'; apply_recipe(a)
        b_full = proposal_bundle(a)
        wdir, rdir = self.root/'v8_whole', self.root/'v8_resumed'; wdir.mkdir(); rdir.mkdir()
        self.assertEqual(fit(settings(a, 'v8_full', 0), 'wipose', 'xy_full', b_full, wdir), 'complete')
        short = settings(a, 'v8_full', 0); short.max_steps = 2
        self.assertEqual(fit(short, 'wipose', 'xy_full', b_full, rdir), 'interrupted')
        self.assertEqual(fit(settings(a, 'v8_full', 0, rdir/'last.pt'), 'wipose', 'xy_full', b_full, rdir), 'complete')
        xw, xr = [torch.load(p/'last.pt', weights_only=True) for p in (wdir, rdir)]
        self.assertEqual(xw['cursor'], xr['cursor'])
        for k in xw['model']:
            torch.testing.assert_close(xw['model'][k], xr['model'][k], rtol=0, atol=0)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
