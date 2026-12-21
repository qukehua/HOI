"""Experiment D. Continuous poses and moving mesh features for observed objects."""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from ...geometry import rotation6d_to_matrix
from ...mesh_geometry import BPS_COUNT, basis_points, load_mesh_asset


@lru_cache(maxsize=32)
def _surface(path, scale):
    vertices, _ = load_mesh_asset(path)
    vertices = vertices.astype(np.float64) * scale
    return vertices.mean(0), cKDTree(vertices)


@lru_cache(maxsize=1)
def _dynamic_features(pose_bytes, path, scale):
    """Reuse the same moving mesh for both text settings of a validation window."""
    pose = np.frombuffer(pose_bytes, dtype=np.float32).reshape(-1, 9).copy()
    center, tree = _surface(path, scale)
    rotation = rotation6d_to_matrix(torch.from_numpy(pose[:, 3:])).numpy().astype(np.float64)
    # Inverse-transform the scene-aligned basis to query the fixed local mesh.
    local = center + basis_points() @ rotation
    nearest = tree.query(local, workers=1)[1]
    delta = (tree.data[nearest] - local) @ rotation.transpose(0, 2, 1)
    centroid = pose[:, :3] + rotation @ center
    return np.column_stack((pose, centroid, delta.reshape(len(pose), -1))).astype(np.float32)


@torch.no_grad()
def object_condition(view, modes):
    """Do not expose an unknown object, padded frames or human/contact targets."""
    if "101" not in modes:
        return None
    obj = view["object"]
    lengths = [int(view["valid_frames"][i].sum()) if m == "101" else 0 for i, m in enumerate(modes)]
    features = np.zeros((len(modes), max(lengths), 12 + 3 * BPS_COUNT), np.float32)
    for i, n in enumerate(lengths):
        if n:
            pose = obj[i, :n].detach().float().cpu().numpy()
            features[i, :n] = _dynamic_features(pose.tobytes(), view["object_mesh_path"][i],
                                                float(view["object_mesh_scale"][i]))
    return torch.from_numpy(features).to(obj.device), torch.tensor(lengths, device=obj.device)


class ObjectMotionEncoder(nn.Module):
    """One additive residual at each existing object code position, including the last partial bin."""
    def __init__(self, hidden, stride, width=256):
        super().__init__()
        self.stride = stride
        self.enabled = True
        self.pose = nn.Sequential(nn.Linear(12, width), nn.GELU())
        self.surface = nn.Sequential(nn.Linear(3 * BPS_COUNT, width), nn.GELU())
        self.temporal = nn.Conv1d(2 * width, width, stride, stride=stride)
        self.context = nn.Conv1d(width, width, 3, padding=1)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, hidden, bias=False)
        # Installing D on a pretrained model must not perturb its first predictions.
        nn.init.zeros_(self.out.weight)

    def forward(self, features, lengths):
        features = features.to(self.pose[0].weight.dtype)
        valid = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
        features = features.masked_fill(~valid[..., None], 0)
        x = torch.cat((self.pose(features[..., :12]), self.surface(features[..., 12:])), -1)
        x = x.masked_fill(~valid[..., None], 0).transpose(1, 2)
        x = self.temporal(F.pad(x, (0, -x.shape[2] % self.stride)))
        keep = valid[:, ::self.stride]
        x = x.masked_fill(~keep[:, None], 0)
        x = x + self.context(F.gelu(x))
        return self.out(self.norm(x.transpose(1, 2)))[keep]
