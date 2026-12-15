"""Paired training rewards. Ground truth defines phases only for scoring completed rollouts."""
from functools import lru_cache
import math

import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from ...mesh_geometry import load_mesh_asset
from ..contact_offset import CONTACT_CAP
from ..metrics import OMOMO_JOINTS
from ..refinement import object_local, object_vertex_mse

FREE, APPROACH, TOUCH, HOLD, RELEASE = range(5)
PHASES = ("free", "approach", "touch", "hold", "release")
VARIANTS = ("plain", "base", "phase", "fine")


def phases(active, horizon):
    """Independent [time, hand] labels. A re-grasp can start a new approach."""
    # A window that begins during a grasp has no observed contact onset.
    previous = torch.cat((active[:1], active[:-1]), 0)
    start = active & ~previous
    stop = previous & ~active
    labels = torch.where(active, HOLD, FREE)
    labels[start] = TOUCH
    # Paint distant events first so the nearest transition wins.
    for k in range(min(horizon, len(active) - 1), 0, -1):
        labels[:-k].masked_fill_(~active[:-k] & start[k:], APPROACH)
        labels[k:].masked_fill_(~active[k:] & stop[:-k], RELEASE)
    labels[stop] = RELEASE
    return labels


@lru_cache(maxsize=12)
def _tree(path, scale):
    vertices, _ = load_mesh_asset(path)
    return cKDTree(vertices * scale)


def _distance(tree, local):
    distances = tree.query(local.cpu().numpy().reshape(-1, 3), workers=1)[0]
    return torch.as_tensor(distances, device=local.device, dtype=local.dtype).reshape(local.shape[:-1])


def _balanced(values, active):
    """Equal weight to near and far support vertices when both are present."""
    means = []
    for mask in (active, ~active):
        means.append((values * mask).sum(-1) / mask.sum(-1).clamp_min(1))
    return sum(means) / (1 + (active.any(-1) & (~active).any(-1)).float())


def hand_rewards(pred, actual, local, target_local, fps, seconds):
    # All distances are metres. Preserve GT sliding during pushes instead of locking every grasp.
    labels = phases(actual < CONTACT_CAP, max(1, round(seconds * fps)))
    soft = torch.sigmoid((CONTACT_CAP - pred) / .012)
    correct = torch.where(actual < CONTACT_CAP, soft, 1 - soft)
    distance = torch.exp(-abs(pred - actual) / .12)
    speed_error = ((local.diff(dim=1) - target_local.diff(dim=0)) * fps).norm(dim=-1)
    motion = torch.cat((distance[:, :1], torch.exp(-speed_error / .4)), 1)
    # Free: avoid false positives. Approach: follow the closing gap.
    # Touch: make contact. Hold: maintain relative motion. Release: separate.
    phase_scores = torch.stack([correct, distance, (correct + distance) / 2,
                                (correct + motion) / 2, (correct + distance + motion) / 3], -1)
    scores = phase_scores.gather(-1, labels[None, ..., None].expand(len(pred), -1, -1, 1)).squeeze(-1)
    # Upweight short events without allowing a single noisy transition to dominate.
    counts = F.one_hot(labels, len(PHASES)).sum((0, 1)).float()
    weights = (labels.numel() / counts[labels]).sqrt().clamp_max(5)
    return (correct + distance).mean(-1) / 2, (scores * weights / weights.mean()).mean(-1), labels


@torch.no_grad()
def score_group(values, view, geometry, mode, seconds):
    """Inputs [group, frames, dim] and one canonical training example. Never score padding."""
    group, n = values["human"].shape[:2]
    obj = values["object"]
    gt_obj = view["object"][0, :n]
    gender = view["gender"]
    vertices, joints = geometry(values["human"], gender.expand(group))
    _, target = geometry(view["human"][:, :n], gender)
    target = target[0, :, OMOMO_JOINTS, :]
    joints = joints[:, :, OMOMO_JOINTS, :]
    tree = _tree(view["object_mesh_path"][0], float(view["object_mesh_scale"][0]))
    local = object_local(torch.cat([joints[:, :, -2:], vertices], 2).flatten(0, 1),
                         obj.flatten(0, 1)).reshape(group, n, -1, 3)
    dist = _distance(tree, local)
    gt_local = object_local(target[:, -2:], gt_obj)
    hand, phase, labels = hand_rewards(dist[:, :, :2], _distance(tree, gt_local), local[:, :, :2],
                                       gt_local, float(view["fps"][0]), seconds)
    predicted = values["contact"].reshape(group, n, -1, 4)[..., 3]
    actual = view["contact"][0, :n].reshape(n, -1, 4)[..., 3]
    measured = dist[:, :, 2:].clamp_max(CONTACT_CAP)
    active = actual < CONTACT_CAP
    consistency = _balanced(1 - abs(predicted - measured) / CONTACT_CAP, active)
    contact = _balanced(1 - abs(predicted - actual) / CONTACT_CAP, active)
    streams = {"contact": contact}
    if mode[0] == "1":
        error = joints - target
        pose = (error - error[:, :, :1]).norm(dim=-1).mean(-1)
        global_hand = error[:, :, -2:].norm(dim=-1).mean(-1)
        streams["human"] = (torch.exp(-pose / .25) + torch.exp(-global_hand / .4)) / 2
    if mode[1] == "1":
        mesh = torch.as_tensor(tree.data, device=obj.device, dtype=obj.dtype)
        mse = object_vertex_mse(obj.flatten(0, 1), gt_obj.repeat(group, 1), mesh, per_frame=True)
        streams["object"] = torch.exp(-mse.clamp_min(0).sqrt().reshape(group, n) / .4)
    return streams, hand, consistency, phase, labels


def normalize(values):
    centered = values - values.mean(0, keepdim=True)
    spread = values.std(0, correction=0, keepdim=True)
    return torch.where(spread == 0, 0., centered / spread.clamp_min(1e-5))


def credit(streams, hand, consistency, phase, order, stride, variant, local_weight):
    """Base and phase use one group advantage per sequence. Fine keeps the same scalar reward."""
    if variant not in VARIANTS or not 0 <= local_weight <= 1:
        raise ValueError("Unknown reward variant or local weight")
    keys = list(dict.fromkeys(order))
    if variant == "plain":
        scores = torch.stack([streams[k] for k in keys if k != "contact"]).mean((0, 2))
        return scores, normalize(scores)[:, None].expand(-1, len(order))
    common = hand + consistency
    if variant != "base":
        common = common + phase
    divisor = 3 if variant == "base" else 4
    rewards = torch.stack([(streams[key] + common) / divisor for key in keys], -1)
    scores = rewards.mean((1, 2))
    global_adv = normalize(scores)[:, None].expand(-1, len(order))
    if variant != "fine":
        return scores, global_adv
    # Temporal VQ bins in H/O/C order. Include the final partial bin without padding its mean.
    bins = F.avg_pool1d(rewards.transpose(1, 2), stride, stride, ceil_mode=True, count_include_pad=False)
    local = F.avg_pool1d(bins, 3, 1, padding=1, count_include_pad=False).transpose(1, 2).flatten(1)
    if order != keys * math.ceil(hand.shape[1] / stride):
        raise ValueError("Unexpected time/modality order")
    return scores, global_adv.lerp(normalize(local), local_weight)
