"""Full-rate object prefix and time-aligned contact-first prediction for mode 101."""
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


class AlignedPrediction(nn.Module):
    """Local cross-attention scores for C_t and H_t, in addition to global Qwen scores."""
    def __init__(self, hidden, width, stride, codebook_size):
        super().__init__()
        self.stride = stride
        self.size = codebook_size
        self.heads = 4
        self.frame_position = nn.Parameter(torch.randn(stride, 2 * width) * .02)
        self.kv = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, 2 * width))
        self.state = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        # The extra entry is the query for C_t, before its value is known.
        self.contact = nn.Embedding(codebook_size + 1, width)
        self.query = nn.Linear(2 * width, width)
        self.scores = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(),
                                    nn.Linear(width, 2 * codebook_size))

    def memory(self, x, valid):
        # Partition before temporal convolution. The local branch cannot read
        # neighboring bins, while the separate Qwen prefix sees the whole trajectory.
        pad = -x.shape[1] % self.stride
        bins = F.pad(x, (0, 0, 0, pad)).unflatten(1, (-1, self.stride))
        mask = F.pad(valid, (0, pad), value=False).unflatten(1, (-1, self.stride))
        keys, values = self.kv(bins + self.frame_position).chunk(2, -1)
        return keys, values, mask

    def forward(self, state, keys, values, mask, contact_ids):
        # Each row is one action, with only its own [stride] frames available.
        state = self.state(state.to(self.state[0].weight.dtype))
        contact = self.contact(contact_ids)
        query = self.query(torch.cat((state, contact), -1))
        q = query.unflatten(-1, (self.heads, -1))
        k = keys.unflatten(-1, (self.heads, -1))
        v = values.unflatten(-1, (self.heads, -1))
        weights = (k * q[:, None]).sum(-1).float() * q.shape[-1] ** -.5
        weights = weights.masked_fill(~mask[..., None], -torch.inf).softmax(1)
        context = (weights.to(v.dtype)[..., None] * v).sum(1).flatten(1)
        # Feed the actual current contact directly to the human classifier as
        # well as to its query. No next-token labels are read by this module.
        scores = self.scores(torch.cat((state, context, contact), -1))
        c, h = scores.chunk(2, -1)
        return torch.where((contact_ids == self.size)[:, None], c, h)


class ObjectMotionEncoder(nn.Module):
    """Encode the observed trajectory at full frame rate, independently of VQ embeddings."""
    def __init__(self, hidden, stride, codebook_size, width=256):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(12, width), nn.GELU())
        self.surface = nn.Sequential(nn.Linear(3 * BPS_COUNT, width), nn.GELU())
        self.temporal = nn.Conv1d(2 * width, width, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, hidden, bias=False)
        self.aligned = AlignedPrediction(hidden, width, stride, codebook_size)

    def forward(self, features, lengths):
        features = features.to(self.pose[0].weight.dtype)
        valid = torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]
        features = features.masked_fill(~valid[..., None], 0)
        x = torch.cat((self.pose(features[..., :12]), self.surface(features[..., 12:])), -1)
        x = x.masked_fill(~valid[..., None], 0)
        frames = self.temporal(x.transpose(1, 2)).transpose(1, 2)[valid]
        return self.out(self.norm(frames)), self.aligned.memory(x, valid)
