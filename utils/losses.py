"""Kinematic objectives. Velocity is defined only over explicit pose sequences."""
import torch
import math
from torch import nn
from torch.nn import functional as F


class KinematicPoseLoss(nn.Module):
    def __init__(self, dataset="mmfi", lambda_bone=0.1, lambda_smooth=0.05,
                 lambda_sym=0.02, warmup_epochs=10, symmetry_mode="target",
                 aux_loss_type="l1_mse", aux_beta=0.05, aux_confidence_weighting=False,
                 lambda_rel=0.0, primary_loss="mse", primary_eps=1e-3,
                 primary_conf_floor=1.0, lambda_bvec=0.0):
        super().__init__()
        if dataset == "mmfi":
            bones = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),
                     (8,9),(9,10),(8,11),(11,12),(12,13),(8,14),(14,15),(15,16)]
            symmetric = [(0,3),(1,4),(2,5),(10,13),(11,14),(12,15)]
            self.joints = 17
            self.root_joint = 0  # Pelvis hub
        elif dataset == "wipose":
            bones = [(1,2),(2,3),(3,4),(1,5),(5,6),(6,7),(1,8),(8,9),
                     (9,10),(1,11),(11,12),(12,13),(1,0),(0,14),(14,16),(0,15),(15,17)]
            symmetric = [(0,3),(1,4),(2,5),(6,9),(7,10),(8,11),(13,15),(14,16)]
            self.joints = 18
            self.root_joint = 1  # Neck hub (high-confidence anatomical root)
        else:
            raise ValueError("dataset must be mmfi or wipose")
        if not all(math.isfinite(v) and v >= 0 for v in (warmup_epochs, lambda_bone, lambda_smooth, lambda_sym, lambda_rel, lambda_bvec)):
            raise ValueError("Weights and warmup_epochs must be nonnegative")
        if symmetry_mode not in ("target", "prior"):
            raise ValueError("symmetry_mode must be target or prior")
        if primary_loss not in ("mse", "charbonnier_mpjpe"):
            raise ValueError("primary_loss must be mse or charbonnier_mpjpe")
        if aux_loss_type not in ("l1_mse", "smooth_l1", "charbonnier"):
            raise ValueError("aux_loss_type must be l1_mse, smooth_l1, or charbonnier")
        if not math.isfinite(aux_beta) or aux_beta <= 0:
            raise ValueError("aux_beta must be finite and positive")
        if not math.isfinite(primary_eps) or primary_eps <= 0:
            raise ValueError("primary_eps must be finite and positive")
        if not math.isfinite(primary_conf_floor) or not (0.0 <= primary_conf_floor <= 1.0):
            raise ValueError("primary_conf_floor must be finite and in [0, 1]")
        self.symmetry_mode = symmetry_mode
        self.primary_loss = primary_loss
        self.primary_eps = float(primary_eps)
        self.primary_conf_floor = float(primary_conf_floor)
        self.aux_loss_type = aux_loss_type
        self.aux_beta = float(aux_beta)
        self.aux_confidence_weighting = bool(aux_confidence_weighting)
        self.lambda_rel = float(lambda_rel)
        self.lambda_bvec = float(lambda_bvec)
        self.register_buffer("bones", torch.tensor(bones, dtype=torch.long))
        self.register_buffer("symmetric", torch.tensor(symmetric, dtype=torch.long))
        self.weights = (lambda_bone, lambda_smooth, lambda_sym)
        self.warmup_epochs = warmup_epochs

    @staticmethod
    def _weighted_mean(values, weight):
        if weight is None:
            return values.mean()
        w = weight.expand_as(values)
        denom = w.sum()
        if float(denom.detach()) <= 0.0:
            return values.sum() * 0.0
        return (values * w).sum() / denom

    def forward(self, pred, target, epoch=0, return_components=False, confidence=None):
        if pred.shape != target.shape or pred.ndim not in (3, 4):
            raise ValueError("Matching [B,J,D] or [B,W,J,D] poses required")
        if pred.shape[-2] != self.joints or pred.shape[-1] not in (2, 3):
            raise ValueError("Expected dataset joint count and XY or XYZ coordinates; never pass confidence as Z")
        if not math.isfinite(epoch) or epoch < 0:
            raise ValueError("epoch must be nonnegative")
        pred, target = pred.float(), target.float()
        if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
            raise ValueError("Pose loss received NaN/Inf")
        need_conf = (confidence is not None) and (
            self.aux_confidence_weighting or (self.primary_loss == "charbonnier_mpjpe" and self.primary_conf_floor < 1.0)
        )
        conf = None
        if need_conf:
            conf = confidence.float()
            if conf.shape != pred.shape[:-1]:
                raise ValueError(f"Confidence shape mismatch: expected {tuple(pred.shape[:-1])}, got {tuple(conf.shape)}")
            if not torch.isfinite(conf).all() or (conf < 0).any():
                raise ValueError("Confidence must be finite and nonnegative")
        w_bone = w_sym = w_vel = w_rel = None
        if self.aux_confidence_weighting and conf is not None:
            # Clamp score to [0, 1] without hard threshold drops; scores slightly >1 saturate at 1.
            w = conf.clamp(0.0, 1.0)
            w_bone = torch.minimum(w[..., self.bones[:, 0]], w[..., self.bones[:, 1]])
            w_sym = torch.minimum(w_bone[..., self.symmetric[:, 0]], w_bone[..., self.symmetric[:, 1]])
            if pred.ndim == 4 and pred.shape[1] > 1:
                w_vel = torch.minimum(w[:, 1:], w[:, :-1])
                if self.aux_loss_type != "charbonnier":
                    w_vel = w_vel.unsqueeze(-1)
            if self.lambda_rel > 0.0:
                w_root = w[..., self.root_joint:self.root_joint + 1]
                w_rel = torch.minimum(w, w_root)
                if self.aux_loss_type != "charbonnier":
                    w_rel = w_rel.unsqueeze(-1)
        def lengths(pose):
            diff = pose[..., self.bones[:, 0], :] - pose[..., self.bones[:, 1], :]
            if self.aux_loss_type == "charbonnier":
                return torch.sqrt(diff.square().sum(dim=-1) + 1e-8)
            return torch.linalg.vector_norm(diff, dim=-1)
        predicted, actual = lengths(pred), lengths(target)
        sym_pred = predicted[..., self.symmetric[:, 0]] - predicted[..., self.symmetric[:, 1]]
        sym_actual = (actual[..., self.symmetric[:, 0]] - actual[..., self.symmetric[:, 1]]
                      if self.symmetry_mode == "target" else torch.zeros_like(actual[..., self.symmetric[:, 0]]))
        zero = pred.sum() * 0
        has_vel = pred.ndim == 4 and pred.shape[1] > 1
        eps2 = self.primary_eps * self.primary_eps
        if self.aux_loss_type == "l1_mse":
            bone_err = (predicted - actual).abs()
            sym_err = (sym_pred - sym_actual).abs()
            vel_err = ((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])).square() if has_vel else None
        elif self.aux_loss_type == "charbonnier":
            bone_err = torch.sqrt((predicted - actual).square() + eps2)
            sym_err = torch.sqrt((sym_pred - sym_actual).square() + eps2)
            vel_err = (torch.sqrt(((pred[:, 1:] - pred[:, :-1]) - (target[:, 1:] - target[:, :-1])).square().sum(dim=-1) + eps2)
                       if has_vel else None)
        else:
            bone_err = F.smooth_l1_loss(predicted, actual, beta=self.aux_beta, reduction="none")
            sym_err = F.smooth_l1_loss(sym_pred, sym_actual, beta=self.aux_beta, reduction="none")
            vel_err = (F.smooth_l1_loss(pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1],
                                        beta=self.aux_beta, reduction="none") if has_vel else None)
        mse_val = F.mse_loss(pred, target)
        if self.primary_loss == "charbonnier_mpjpe":
            joint_dist = torch.sqrt((pred - target).square().sum(dim=-1) + eps2)
            w_pri = conf.clamp(self.primary_conf_floor, 1.0) if (conf is not None and self.primary_conf_floor < 1.0) else None
            primary_val = self._weighted_mean(joint_dist, w_pri)
            components = {
                "L_primary": primary_val,
                "L_mse": mse_val.detach(),
                "L_bone": self._weighted_mean(bone_err, w_bone),
                "L_smooth": self._weighted_mean(vel_err, w_vel) if has_vel else zero,
                "L_sym": self._weighted_mean(sym_err, w_sym),
            }
        else:
            primary_val = mse_val
            components = {
                "L_mse": mse_val,
                "L_bone": self._weighted_mean(bone_err, w_bone),
                "L_smooth": self._weighted_mean(vel_err, w_vel) if has_vel else zero,
                "L_sym": self._weighted_mean(sym_err, w_sym),
            }
        if self.lambda_rel > 0.0:
            rel_pred = pred - pred[..., self.root_joint:self.root_joint + 1, :]
            rel_targ = target - target[..., self.root_joint:self.root_joint + 1, :]
            if self.aux_loss_type == "l1_mse":
                rel_err = (rel_pred - rel_targ).square()
            elif self.aux_loss_type == "charbonnier":
                rel_err = torch.sqrt((rel_pred - rel_targ).square().sum(dim=-1) + eps2)
            else:
                rel_err = F.smooth_l1_loss(rel_pred, rel_targ, beta=self.aux_beta, reduction="none")
            components["L_rel"] = self._weighted_mean(rel_err, w_rel)
        if self.lambda_bvec > 0.0:
            bvec_pred = pred[..., self.bones[:, 0], :] - pred[..., self.bones[:, 1], :]
            bvec_targ = target[..., self.bones[:, 0], :] - target[..., self.bones[:, 1], :]
            if self.aux_loss_type == "l1_mse":
                bvec_err = (bvec_pred - bvec_targ).square()
                w_bvec = w_bone.unsqueeze(-1) if w_bone is not None else None
            elif self.aux_loss_type == "charbonnier":
                bvec_err = torch.sqrt((bvec_pred - bvec_targ).square().sum(dim=-1) + eps2)
                w_bvec = w_bone
            else:
                bvec_err = F.smooth_l1_loss(bvec_pred, bvec_targ, beta=self.aux_beta, reduction="none")
                w_bvec = w_bone.unsqueeze(-1) if w_bone is not None else None
            components["L_bvec"] = self._weighted_mean(bvec_err, w_bvec)
        # Epoch 0 is primary-only; ramp auxiliary terms to full strength by epoch warmup_epochs.
        scale = min(epoch / self.warmup_epochs, 1.0) if self.warmup_epochs else 1.0
        aux_total = (self.weights[0] * components["L_bone"]
                     + self.weights[1] * components["L_smooth"]
                     + self.weights[2] * components["L_sym"])
        if self.lambda_rel > 0.0:
            aux_total = aux_total + self.lambda_rel * components["L_rel"]
        if self.lambda_bvec > 0.0:
            aux_total = aux_total + self.lambda_bvec * components["L_bvec"]
        total = primary_val + scale * aux_total
        return (total, components) if return_components else total
