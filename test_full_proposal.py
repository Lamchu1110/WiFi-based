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
from model.tcn_block import MultiScaleDilatedTCN
from run_full_proposal import make_parser, settings, preflight_model, main
from training import fit, seed_all
from utils.losses import KinematicPoseLoss
from utils.trainability import DecoderHealthTracker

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
        s_full=settings(a,'full',0)
        self.assertEqual(s_orig.decoder_activation,'relu')
        self.assertEqual((s_orig.lambda_bone,s_orig.lambda_smooth,s_orig.lambda_sym),(0.0,0.0,0.0))
        self.assertEqual((s_v5.decoder_activation,s_v5.aux_loss_type,s_v5.aux_confidence_weighting,s_v5.lambda_bone),
                         ('relu','l1_mse',False,0.1))
        self.assertEqual((s_dec.decoder_activation,s_dec.aux_loss_type,s_dec.aux_confidence_weighting,s_dec.lambda_bone),
                         ('leaky_relu','l1_mse',False,0.1))
        self.assertEqual((s_loss.decoder_activation,s_loss.aux_loss_type,s_loss.aux_confidence_weighting,s_loss.lambda_bone),
                         ('relu','smooth_l1',True,0.02))
        self.assertEqual((s_full.decoder_activation,s_full.aux_loss_type,s_full.aux_confidence_weighting,s_full.lambda_bone),
                         ('leaky_relu','smooth_l1',True,0.02))
        # Run ablation_v6 preset end-to-end and verify decoder health metrics + trainability log.
        rc=main(['--dataset-root',str(self.data),'--mode','pilot','--variants','ablation_v6','--window','4',
                 '--batch-size','2','--eval-batch-size','2','--pilot-train-windows','4','--pilot-eval-windows','2',
                 '--warmup-epochs','1','--device','cpu','--cache','off','--output',str(self.root/'runs'),
                 '--trainability-every','1'])
        self.assertEqual(rc,0)
        suite=next((self.root/'runs').iterdir())
        comp=json.loads((suite/'comparison.json').read_text(encoding='utf-8'))
        self.assertEqual(comp['status'],'complete')
        self.assertEqual([r['variant'] for r in comp['rows']],['decoder_fix','loss_fix','full'])
        for row in comp['rows']:
            self.assertIn('decoder_fc1_post_all_zero_pct',row)
            self.assertIn('decoder_fc1_mean_pos_units',row)
            self.assertIn('pred_pose_std_px',row)
            self.assertTrue(np.isfinite(row['pred_pose_std_px']))
        full_trace=[json.loads(line) for line in (suite/'seed_0/full/trainability.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertIn('decoder_before_update',full_trace[0])
        self.assertIn('fc1_grad_norm',full_trace[0]['decoder_gradients'])
        # Contract guard must refuse resuming full checkpoint with a different decoder activation.
        bundle=proposal_bundle(a)
        mismatch_cfg=settings(a,'full',0,suite/'seed_0/full/last.pt')
        mismatch_cfg.decoder_activation='relu'
        with self.assertRaisesRegex(ValueError,'Resume contract mismatch'):
            fit(mismatch_cfg,'wipose','xy_full',bundle,suite/'seed_0/full')


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
