"""Three independently quantized temporal VQ-VAEs; no diffusion contact-AE reuse."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ...geometry import matrix_to_rotation6d, rotation6d_to_matrix
from .. import ARCHITECTURE, MODALITIES
from ..body import beta_count, human_dim
from ..canonical import restore_scene, to_canonical
from ..contact_offset import CONTACT_DIM, contact_active, contact_weight, project_contact_offset


@dataclass
class CodecConfig:
    dataset: str = "omomo"
    codebook_size: int = 512
    latent_dim: int = 128
    width: int = 256
    stride: int = 2
    # T2M-GPT defaults: commitment ≈ 0.02, velocity α = 0.5.
    commitment_weight: float = .02
    velocity_weight: float = .5
    canonical_scene: bool = False
    # MoMask-style explicit root-relative joint supervision (meters), added to the human loss.
    joint_weight: float = .5
    body_weight: float = .1
    pelvis_position_weight: float = 0.
    pelvis_velocity_weight: float = 0.
    joint_velocity_weight: float = 0.
    hand_object_weight: float = 0.
    hand_contact_boost: float = 0.
    network: str = "legacy"
    quantizer: str = "gradient"
    depth: int = 3
    dilation_growth: int = 3
    ema_decay: float = .99
    ema_reset_threshold: float = 1.

    def __post_init__(self):
        if self.dataset not in ("behave", "omomo", "grab"):
            raise ValueError("Unknown dataset")
        if min(self.codebook_size, self.latent_dim, self.width, self.stride) < 1:
            raise ValueError("Codec dimensions must be positive")
        if self.network not in ("legacy", "residual") or self.quantizer not in ("gradient", "ema"):
            raise ValueError("Unknown VQ network/quantizer")
        if self.depth < 1 or self.dilation_growth < 1 or not 0 < self.ema_decay < 1:
            raise ValueError("Invalid residual/EMA configuration")
        if self.ema_reset_threshold < 0:
            raise ValueError("EMA reset threshold must be nonnegative")
        # Residual CNN: stride 2 → 2× downsample (legacy); stride 4 → T2M-GPT-style 4×.
        if self.network == "residual" and self.stride not in (2, 4):
            raise ValueError("Residual tokenizer requires stride=2 or stride=4")
        if self.canonical_scene and (self.network != "residual" or self.quantizer != "ema"):
            raise ValueError("Canonical scene training uses the residual EMA tokenizer")
        if self.joint_weight < 0 or self.body_weight < 0:
            raise ValueError("Joint and body loss weights must be nonnegative")
        if any(not math.isfinite(w) or w < 0 for w in self.trajectory_weights):
            raise ValueError("Human trajectory loss weights must be finite and nonnegative")
        if any(self.trajectory_weights) and not self.canonical_scene:
            raise ValueError("Human trajectory losses require canonical scene training")
        if any(not math.isfinite(w) or w < 0 for w in (self.velocity_weight, self.hand_object_weight,
                                                        self.hand_contact_boost)):
            raise ValueError("Hand/object and velocity weights must be finite and nonnegative")
        if self.hand_object_weight and not self.canonical_scene:
            raise ValueError("Hand/object supervision requires canonical scene training")
        if self.hand_contact_boost and not self.hand_object_weight:
            raise ValueError("hand_contact_boost requires hand_object_weight")

    @property
    def trajectory_weights(self):
        return (self.pelvis_position_weight, self.pelvis_velocity_weight, self.joint_velocity_weight)


class TemporalResidual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(nn.ReLU(), nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
                                    nn.ReLU(), nn.Conv1d(width, width, 1))

    def forward(self, values):
        return values + self.layers(values)


def valid_lengths(valid):
    lengths = valid.long().sum(-1)
    expected = torch.arange(valid.shape[1], device=valid.device)[None] < lengths[:, None]
    if (lengths < 1).any() or not torch.equal(valid.bool(), expected):
        raise ValueError("Require nonempty, contiguous valid frames followed by padding")
    return lengths.tolist()


class MotionVQVAE(nn.Module):
    def __init__(self, dim, config, contact=False, role="generic"):
        super().__init__()
        self.config, self.contact, self.role = config, contact, role
        w, d, s = config.width, config.latent_dim, config.stride
        self.encoder = nn.Sequential(nn.Conv1d(dim, w, s, stride=s), nn.GELU(),
                                     nn.Conv1d(w, w, 3, padding=1), nn.GELU(), nn.Conv1d(w, d, 1))
        self.decoder = nn.Sequential(nn.Conv1d(d, w, 3, padding=1), nn.GELU(),
                                     nn.ConvTranspose1d(w, dim, s, stride=s))
        if config.network == "residual":
            rates = [config.dilation_growth ** i for i in range(config.depth)]
            downs = {2: 1, 4: 2}[config.stride]
            encoder = [nn.Conv1d(dim, w, 3, padding=1), nn.ReLU()]
            encoder.extend(nn.Conv1d(w, w, 4, stride=2, padding=1) for _ in range(downs))
            encoder.extend(TemporalResidual(w, r) for r in rates)
            encoder.append(nn.Conv1d(w, d, 1))
            self.encoder = nn.Sequential(*encoder)
            decoder = [nn.Conv1d(d, w, 1), *(TemporalResidual(w, r) for r in reversed(rates))]
            for _ in range(downs):
                decoder.extend((nn.Upsample(scale_factor=2, mode="nearest"),
                                nn.Conv1d(w, w, 3, padding=1), nn.ReLU()))
            decoder.append(nn.Conv1d(w, dim, 3, padding=1))
            self.decoder = nn.Sequential(*decoder)
        self.codebook = nn.Embedding(config.codebook_size, d)
        nn.init.normal_(self.codebook.weight, std=.1)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("usage", torch.zeros(config.codebook_size))
        self.register_buffer("initialized", torch.tensor(False))
        if config.quantizer == "ema":
            self.codebook.weight.requires_grad_(False)
            self.register_buffer("ema_sum", torch.zeros(config.codebook_size, d))
            self.register_buffer("ema_count", torch.zeros(config.codebook_size))

    def _latent(self, values):
        x = ((values - self.mean) / self.std).T[None]
        extra = (-values.shape[0]) % self.config.stride
        if extra:
            x = F.pad(x, (0, extra), mode="replicate")
        return self.encoder(x)[0].T

    def _nearest(self, z):
        # Compute distance in fp32, even under a caller's autocast context.
        with torch.autocast(device_type=z.device.type, enabled=False):
            x, book = z.float(), self.codebook.weight.float()
            return (x.square().sum(-1, keepdim=True) + book.square().sum(-1)[None]
                    - 2 * x @ book.T).argmin(-1)

    def _decode(self, z, length):
        value = self.decoder(z.T[None])[0].T[:length]
        return value * self.std + self.mean

    @torch.no_grad()
    def encode(self, values, valid):
        # Crop BEFORE convolution: padded frames must never influence valid tokens.
        return [self._nearest(self._latent(x[:n])) for x, n in zip(values, valid_lengths(valid))]

    def decode(self, indices, length):
        if indices.ndim != 1 or len(indices) != (length + self.config.stride - 1) // self.config.stride:
            raise ValueError("Token count does not match requested frame length")
        value = self._decode(self.codebook(indices), length)
        return project_contact_offset(value) if self.contact else value

    def loss(self, values, valid, gender=None, geometry=None, anchor=None, object_pose=None, hand_contact=None):
        if self.config.network == "residual" or self.config.quantizer == "ema":
            return self._grouped_loss(values, valid, gender=gender, geometry=geometry, anchor=anchor,
                                      object_pose=object_pose, hand_contact=hand_contact)
        if self.config.canonical_scene:
            raise ValueError("Canonical scene training uses the residual EMA tokenizer")
        latent = [self._latent(x[:n]) for x, n in zip(values, valid_lengths(valid))]
        flat = torch.cat(latent)
        if self.training and not bool(self.initialized):
            with torch.no_grad():
                index = torch.arange(self.config.codebook_size, device=flat.device) % len(flat)
                self.codebook.weight.copy_(flat[index] + .01 * torch.randn_like(flat[index]))
                self.initialized.fill_(True)
        ids = [self._nearest(z) for z in latent]
        if self.training:
            with torch.no_grad():
                self.usage.add_(torch.bincount(torch.cat(ids), minlength=self.config.codebook_size))
        rec, quant, velocity = [], [], []
        for x, n, z, indices in zip(values, valid_lengths(valid), latent, ids):
            q = self.codebook(indices)
            quant.append(F.mse_loss(q, z.detach()) + self.config.commitment_weight * F.mse_loss(z, q.detach()))
            pred = self._decode(z + (q - z).detach(), n)
            target = x[:n]
            if self.contact:
                rec.append(self._contact_reconstruction(pred[None], target[None])[0])
                if self.config.velocity_weight and n > 1:
                    velocity.append(self._contact_velocity(pred[None], target[None])[0])
            else:
                rec.append(((pred - target) / self.std).square().mean())
                if self.config.velocity_weight and n > 1:
                    velocity.append(((pred.diff(dim=0) - target.diff(dim=0)) / self.std).square().mean())
        reconstruction, vq = torch.stack(rec).mean(), torch.stack(quant).mean()
        vel = torch.stack(velocity).mean() if velocity else reconstruction * 0
        counts = torch.bincount(torch.cat(ids), minlength=self.config.codebook_size).float()
        probabilities = counts / counts.sum()
        perplexity = (-(probabilities * probabilities.clamp_min(1e-9).log()).sum()).exp()
        loss = reconstruction + vq + self.config.velocity_weight * vel
        return loss, {"reconstruction": reconstruction, "vq": vq, "velocity": vel, "perplexity": perplexity}

    def _contact_reconstruction(self, pred, target):
        weight = contact_weight(target)
        error = ((pred - target) / self.std).square()
        return (error * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)

    def _contact_velocity(self, pred, target):
        weight = contact_weight(target)[:, 1:]
        delta = ((pred.diff(dim=1) - target.diff(dim=1)) / self.std).square()
        return (delta * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)

    def _rotation_angle(self, pred, target):
        relative = rotation6d_to_matrix(pred).transpose(-1, -2) @ rotation6d_to_matrix(target)
        cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5
        return torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))

    def _delta_angle(self, rot6):
        rotation = rotation6d_to_matrix(rot6)
        relative = rotation[:, 1:] @ rotation[:, :-1].transpose(-1, -2)
        cosine = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5
        return torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6))

    def _human_motion_loss(self, normalized_pred, normalized_target):
        """T2M-GPT human objective on parametric channels (beta excluded).

        Smooth L1 on the pose vector, plus Smooth L1 on its frame difference.
        """
        start = beta_count(self.config.dataset)
        pred, target = normalized_pred[..., start:], normalized_target[..., start:]
        reconstruction = F.smooth_l1_loss(pred, target, reduction="none").mean((1, 2))
        if self.config.velocity_weight and pred.shape[1] > 1:
            velocity = F.smooth_l1_loss(pred.diff(dim=1), target.diff(dim=1), reduction="none").mean((1, 2))
        else:
            velocity = reconstruction.new_zeros(reconstruction.shape)
        return reconstruction, velocity

    def _human_joint_loss(self, pred, target, gender, geometry):
        """MoMask-style explicit root-relative joint loss in meters (differentiable LBS)."""
        if geometry is None or gender is None:
            return pred.new_zeros(pred.shape[0])
        # Subsample frames for memory; endpoints stay when T is large enough.
        step = 4 if pred.shape[1] >= 8 else 1
        _, predicted = geometry(pred[:, ::step], gender)
        _, truth = geometry(target[:, ::step], gender)
        predicted = predicted - predicted[..., :1, :]
        truth = truth - truth[..., :1, :]
        return (predicted - truth).abs().mean((1, 2, 3))

    def _hand_object_loss(self, predicted, truth, obj, contact):
        """Mean distance in observed object coordinates, weighted separately per hand."""
        rotation = rotation6d_to_matrix(obj[..., 3:])
        center = obj[..., None, :3]
        local = (predicted - center) @ rotation
        reference = (truth - center) @ rotation
        error = (local - reference).norm(dim=-1)
        if not self.config.hand_contact_boost:
            return error.mean((1, 2))
        weight = 1 + self.config.hand_contact_boost * contact.to(error.dtype)
        return (error * weight).sum((1, 2)) / weight.sum((1, 2))

    def _human_trajectory_losses(self, pred, target, gender, geometry, anchor, object_pose, hand_contact):
        """Scene-frame body and hand supervision. The object input is in the native frame."""
        hands = bool(self.config.hand_object_weight)
        predicted = geometry.scene_body_joints(pred, gender, anchor, include_hands=hands)
        with torch.no_grad():
            truth = geometry.scene_body_joints(target, gender, anchor, include_hands=hands)
        error = predicted[..., :22, :] - truth[..., :22, :]
        losses = {"pelvis_position_cm": error[..., 0, :].norm(dim=-1).mean(1)}
        if self.config.pelvis_velocity_weight or self.config.joint_velocity_weight:
            if error.shape[1] > 1:
                speed = error.diff(dim=1).norm(dim=-1)
                losses["pelvis_velocity_cm_per_frame"] = speed[..., 0].mean(1)
                losses["joint_velocity_cm_per_frame"] = speed[..., 1:].mean((1, 2))
            else:
                zeros = error.new_zeros(len(pred))
                losses.update(pelvis_velocity_cm_per_frame=zeros, joint_velocity_cm_per_frame=zeros)
        if hands:
            losses["hand_object_cm"] = self._hand_object_loss(
                predicted[..., -2:, :], truth[..., -2:, :], object_pose, hand_contact)
        return losses

    @torch.no_grad()
    def _human_readout(self, pred, target, gender, geometry):
        """Detached geometry for logs and checkpoint selection."""
        n = beta_count(self.config.dataset)
        root = self._rotation_angle(pred[..., n:n + 6], target[..., n:n + 6]).mean()
        body = self._rotation_angle(pred[..., n + 6:n + 132].reshape(*pred.shape[:2], 21, 6),
                                    target[..., n + 6:n + 132].reshape(*target.shape[:2], 21, 6)).mean()
        translation = (pred[..., -3:] - target[..., -3:]).norm(dim=-1).mean()
        joints = pred.new_zeros(())
        if geometry is not None and gender is not None:
            _, predicted = geometry(pred[:, ::4], gender)
            _, truth = geometry(target[:, ::4], gender)
            delta = (predicted - predicted[..., :1, :]) - (truth - truth[..., :1, :])
            joints = delta.norm(dim=-1).mean()
        return {"root_deg": torch.rad2deg(root), "body_deg": torch.rad2deg(body),
                "trans_cm": translation * 100, "joint_cm": joints * 100}

    def _scene_errors(self, pred, target):
        """Object reconstruction: rotation angle plus translation, with one velocity term."""
        if self.config.velocity_weight and pred.shape[1] > 1:
            pred_translation_delta = pred[..., :3].diff(dim=1)
            target_translation_delta = target[..., :3].diff(dim=1)
            speed = (pred_translation_delta - target_translation_delta).norm(dim=-1).mean(1)
            speed = speed + (self._delta_angle(pred[..., 3:]) - self._delta_angle(target[..., 3:])).abs().mean(1)
        else:
            speed = pred.new_zeros(pred.shape[0])
        angle = self._rotation_angle(pred[..., 3:], target[..., 3:]).mean(1)
        translation = (pred[..., :3] - target[..., :3]).norm(dim=-1).mean(1)
        extra = {"rot_deg": torch.rad2deg(angle.mean()), "trans_cm": translation.mean() * 100}
        return angle + translation, speed, extra

    def _grouped_loss(self, values, valid, gender=None, geometry=None, anchor=None,
                      object_pose=None, hand_contact=None):
        # Group by exact valid length: convolutions never see padded frames. Full windows
        # share one batched convolution instead of 128 separate forward graphs.
        hands = self.role == "human" and bool(self.config.hand_object_weight)
        supervise_trajectory = hands or (self.role == "human" and any(self.config.trajectory_weights))
        if supervise_trajectory and (gender is None or geometry is None):
            raise ValueError("Human trajectory supervision needs body geometry and gender")
        if hands and (anchor is None or object_pose is None or object_pose.shape != (*valid.shape, 9)):
            raise ValueError("Hand loss needs the scene anchor and observed object trajectory [B,T,9]")
        if hands and self.config.hand_contact_boost and (hand_contact is None or hand_contact.shape != (*valid.shape, 2)):
            raise ValueError("Contact weighting needs per-hand GT labels [B,T,2]")
        lengths = valid_lengths(valid)
        groups = []
        for n in sorted(set(lengths)):
            index = [i for i, length in enumerate(lengths) if length == n]
            target = values[index, :n]
            x = ((target - self.mean) / self.std).transpose(1, 2)
            if n % self.config.stride:
                x = F.pad(x, (0, (-n) % self.config.stride), mode="replicate")
            z = self.encoder(x).transpose(1, 2)
            groups.append((target, z, n, index))
        flat = torch.cat([z.reshape(-1, z.shape[-1]) for _, z, _, _ in groups])
        if self.training and not bool(self.initialized):
            with torch.no_grad():
                if _rank0():
                    indices = torch.randperm(len(flat), device=flat.device)
                    indices = indices.repeat((self.config.codebook_size + len(indices) - 1) // len(indices))
                    initial = flat[indices[:self.config.codebook_size]].float()
                    initial = initial + .01 / self.config.latent_dim ** .5 * torch.randn_like(initial)
                    self.codebook.weight.copy_(initial)
                    if self.config.quantizer == "ema":
                        self.ema_sum.copy_(initial)
                        self.ema_count.fill_(1.)
                    self.initialized.fill_(True)
                _broadcast(self.codebook.weight)
                if self.config.quantizer == "ema":
                    _broadcast(self.ema_sum)
                    _broadcast(self.ema_count)
                flag = self.initialized.float()
                _broadcast(flag)
                self.initialized.copy_(flag.bool())
        flat_ids = self._nearest(flat)
        rec, quant, velocity, offset = [], [], [], 0
        extras, contact_counts = [], []
        trajectory = []
        for target, z, n, index in groups:
            count = z.shape[0] * z.shape[1]
            q = self.codebook(flat_ids[offset:offset + count]).reshape_as(z)
            offset += count
            commit = (z - q.detach()).square().mean((1, 2)) * self.config.commitment_weight
            if self.config.quantizer == "gradient":
                commit = commit + (q - z.detach()).square().mean((1, 2))
            quant.append(commit)
            pred = self.decoder((z + (q - z).detach()).transpose(1, 2)).transpose(1, 2)[:, :n]
            if self.contact:
                restored = pred * self.std + self.mean
                rec.append(self._contact_reconstruction(restored, target))
                if self.config.velocity_weight and n > 1:
                    velocity.append(self._contact_velocity(restored, target))
                predicted, positive = contact_active(restored), contact_active(target)
                contact_counts.append(((predicted & positive).sum(), (predicted & ~positive).sum(),
                                       (~predicted & positive).sum()))
            elif self.config.canonical_scene and self.role == "human":
                normalized_target = (target - self.mean) / self.std
                term, speed = self._human_motion_loss(pred, normalized_target)
                restored = pred * self.std + self.mean
                gender_group = None if gender is None else gender[index]
                joint = self._human_joint_loss(restored, target, gender_group, geometry)
                # Pose-space recon + explicit joint recon (MoMask); velocity weighted outside.
                rec.append(term + self.config.joint_weight * joint)
                velocity.append(speed)
                extras.append(self._human_readout(restored.detach(), target, gender_group, geometry))
                extras[-1]["joint_loss"] = joint.mean().detach()
                if supervise_trajectory:
                    group_anchor = None if anchor is None else {key: value[index] for key, value in anchor.items()}
                    trajectory.append(self._human_trajectory_losses(
                        restored, target, gender_group, geometry, group_anchor,
                        object_pose[index, :n] if hands else None,
                        hand_contact[index, :n] if hands and hand_contact is not None else None))
            elif self.config.canonical_scene and self.role == "object":
                restored = pred * self.std + self.mean
                term, speed, extra = self._scene_errors(restored, target)
                rec.append(term)
                velocity.append(speed)
                extras.append(extra)
            else:
                pred = pred * self.std + self.mean
                rec.append(((pred - target) / self.std).square().mean((1, 2)))
                if self.config.velocity_weight and n > 1:
                    velocity.append(((pred.diff(dim=1) - target.diff(dim=1)) / self.std).square().mean((1, 2)))
        reconstruction, vq = torch.cat(rec).mean(), torch.cat(quant).mean()
        vel = torch.cat(velocity).mean() if velocity else reconstruction * 0
        counts = _world_sum(torch.bincount(flat_ids, minlength=self.config.codebook_size).float())
        probabilities = counts / counts.sum()
        perplexity = (-(probabilities * probabilities.clamp_min(1e-9).log()).sum()).exp()
        resets = 0
        if self.training:
            self.usage.add_(counts)
            if self.config.quantizer == "ema":
                resets = self._update_ema(flat.detach(), flat_ids, counts)
        # Match T2M-GPT: L_re + α L_vel + commitment (commitment already inside vq).
        loss = reconstruction + vq + self.config.velocity_weight * vel
        detail = {"reconstruction": reconstruction, "vq": vq, "velocity": vel,
                  "perplexity": perplexity, "resets": loss.new_tensor(resets)}
        if trajectory:
            weights = dict(pelvis_position_cm=self.config.pelvis_position_weight,
                           pelvis_velocity_cm_per_frame=self.config.pelvis_velocity_weight,
                           joint_velocity_cm_per_frame=self.config.joint_velocity_weight,
                           hand_object_cm=self.config.hand_object_weight)
            for name in trajectory[0]:
                value = torch.cat([part[name] for part in trajectory]).mean()
                loss = loss + weights[name] * value
                detail[name] = value.detach() * 100
        if extras:
            for key in extras[0]:
                detail[key] = torch.stack([item[key] for item in extras]).mean().detach()
        if contact_counts:
            tp, fp, fn = [torch.stack(part).sum() for part in zip(*contact_counts)]
            tp, fp, fn = _world_sum(torch.stack((tp, fp, fn)))
            detail["f1"] = (2 * tp) / (2 * tp + fp + fn).clamp_min(1)
        return loss, detail

    @torch.no_grad()
    def _update_ema(self, flat, ids, counts):
        sums = _world_sum(torch.zeros_like(self.ema_sum).index_add_(0, ids, flat.float()))
        decay = self.config.ema_decay
        self.ema_count.mul_(decay).add_(counts, alpha=1 - decay)
        self.ema_sum.mul_(decay).add_(sums, alpha=1 - decay)
        dead = self.ema_count < self.config.ema_reset_threshold
        count = int(dead.sum())
        if count:
            if _rank0():
                replacement = flat[torch.randint(len(flat), (count,), device=flat.device)].float()
                replacement = replacement + .01 / self.config.latent_dim ** .5 * torch.randn_like(replacement)
            else:
                replacement = torch.empty(count, flat.shape[-1], device=flat.device)
            _broadcast(replacement)
            self.ema_count[dead] = max(self.config.ema_reset_threshold, 1.)
            self.ema_sum[dead] = replacement * self.ema_count[dead, None]
        self.codebook.weight.copy_(self.ema_sum / self.ema_count.clamp_min(1e-5)[:, None])
        return count

    @torch.no_grad()
    def reset_unused(self, values, valid):
        if self.config.quantizer == "ema":
            raise ValueError("EMA performs count-based reset during its update; do not apply gradient-codebook reset")
        z = torch.cat([self._latent(x[:n]) for x, n in zip(values, valid_lengths(valid))])
        unused = self.usage == 0
        count = int(unused.sum())
        if count:
            index = torch.randint(len(z), (count,), device=z.device)
            self.codebook.weight[unused] = z[index] + .01 * torch.randn_like(z[index])
        self.usage.zero_()
        return count


class CodecBundle(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dims = {"human": human_dim(config.dataset), "object": 9, "contact": CONTACT_DIM}
        self.models = nn.ModuleDict({k: MotionVQVAE(dim, config, k == "contact", role=k) for k, dim in dims.items()})

    def canonical_view(self, batch):
        if not self.config.canonical_scene:
            return batch, None
        human, obj, anchor = to_canonical(batch["human"], batch["object"], self.config.dataset)
        view = dict(batch)
        view["human"], view["object"] = human, obj
        return view, anchor

    def restore(self, human, obj, anchor):
        human, obj = restore_scene(human, obj, anchor, self.config.dataset)
        return canonicalize(human, obj, self.config.dataset)

    @torch.no_grad()
    def fit_normalization(self, dataset):
        count, sums, squares = 0, {}, {}
        if self.config.canonical_scene:
            batches = self._canonical_windows(dataset)
        else:
            batches = dataset.normalization_batches()
        for batch in batches:
            count += int(batch["valid_frames"].sum())
            for key in ("human", "object", "contact"):
                values = batch[key][batch["valid_frames"]].double()
                sums[key] = sums.get(key, 0) + values.sum(0)
                squares[key] = squares.get(key, 0) + values.square().sum(0)
        if not count:
            raise ValueError("Empty train split")
        for key in sums:
            mean = sums[key] / count
            floor = .001 if key == "contact" else .05
            self.models[key].mean.copy_(mean.float())
            self.models[key].std.copy_((squares[key] / count - mean.square()).clamp_min(0).sqrt().clamp_min(floor).float())

    def _canonical_windows(self, dataset):
        """One training frame once, in the same per-window frame the tokenizer sees."""
        if dataset.split != "train":
            raise ValueError("Normalization may only use training records")
        for index in range(len(dataset)):
            _, start, end = dataset.windows[index]
            item = dataset[index]
            n = end - start
            human, obj, _ = to_canonical(item["human"][:n][None], item["object"][:n][None], self.config.dataset)
            yield {"human": human, "object": obj, "contact": item["contact"][:n][None],
                   "valid_frames": torch.ones(1, n, dtype=torch.bool)}

    def encode_view(self, view):
        return {k: self.models[k].encode(view[k], view["valid_frames"]) for k in MODALITIES}

    @torch.no_grad()
    def encode(self, batch):
        view, _ = self.canonical_view(batch)
        return self.encode_view(view)

    def loss(self, batch, geometry=None):
        view, anchor = self.canonical_view(batch)
        total, stats = 0, {}
        for key in MODALITIES:
            gender = view["gender"] if key == "human" and "gender" in view else None
            value, detail = self.models[key].loss(view[key], view["valid_frames"], gender=gender,
                                                   geometry=geometry if key == "human" else None,
                                                   anchor=anchor if key == "human" else None,
                                                   object_pose=batch["object"] if key == "human" else None,
                                                   hand_contact=batch.get("hand_contact") if key == "human" else None)
            total = total + value
            stats.update({key + "_" + k: float(v.detach()) for k, v in detail.items()})
        return total, stats


def canonicalize(human, obj, dataset):
    """Project generated rotations onto orthonormal 6D and average shape. Hand poses stay."""
    n = beta_count(dataset)
    pose = matrix_to_rotation6d(rotation6d_to_matrix(human[:, n:-3].reshape(-1, 52, 6)))
    human = torch.cat((human[:, :n].mean(0, keepdim=True).expand(len(human), -1),
                       pose.flatten(1), human[:, -3:]), -1)
    obj = torch.cat((obj[:, :3], matrix_to_rotation6d(rotation6d_to_matrix(obj[:, 3:]))), -1)
    return human, obj


def _world_sum(tensor):
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def _broadcast(tensor):
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast(tensor, src=0)


def _rank0():
    import torch.distributed as dist
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def load_codecs(path, dataset=None, support_hash=None, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("architecture") != ARCHITECTURE or saved.get("kind") != "vq_codecs":
        raise ValueError("Expected token_ar VQ checkpoint, not diffusion/contact AE weights")
    config = CodecConfig(**saved["codec_config"])
    if (dataset and dataset != config.dataset) or (support_hash and saved["support_sha256"] != support_hash):
        raise ValueError("VQ checkpoint dataset/contact support mismatch")
    codec = CodecBundle(config)
    codec.load_state_dict(saved["model"])
    return codec.to(device).eval().requires_grad_(False), saved


def codec_payload(codec, metadata):
    return {"architecture": ARCHITECTURE, "kind": "vq_codecs", "codec_config": asdict(codec.config),
            "model": codec.state_dict(), **metadata}
