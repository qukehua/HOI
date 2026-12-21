"""Stackable LoRA branches. Only the outermost branch belongs to the current run."""
import math
from contextlib import contextmanager

import torch
from torch import nn

from ..stage1.object_condition import ObjectMotionEncoder


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.scale = alpha / rank
        self.enabled = True
        device = next(base.parameters()).device
        self.down = nn.Linear(self.in_features, rank, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(rank, self.out_features, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = self.up(self.down(x.to(self.down.weight.dtype)))
        return y + (delta * self.scale).to(y.dtype)


def attach(model, rank, alpha, targets, *, object_stride=None):
    """Freeze the entire parent, including any Stage 2 adapters and HOI heads."""
    if not isinstance(rank, int) or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid LoRA rank/alpha")
    if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
        raise ValueError("Supply a nonempty list of distinct projection names")
    layers = {}
    for path, layer in model.backbone.named_modules():
        if path.split(".")[-1] in targets and isinstance(layer, (nn.Linear, LoRALinear)):
            layers[path] = layer
    missing = set(targets) - {k.split(".")[-1] for k in layers}
    if missing:
        raise ValueError(f"LoRA targets not found in backbone: {sorted(missing)}")
    model.requires_grad_(False)
    for path, layer in layers.items():
        branch = LoRALinear(layer, rank, alpha)
        model.backbone.set_submodule(path, branch)
        layers[path] = branch
    if object_stride is not None:
        if model.object_encoder is None:
            model.object_encoder = ObjectMotionEncoder(model.backbone.config.hidden_size, object_stride)
        model.object_encoder.to(device=model.motion_head.weight.device, dtype=torch.float32).requires_grad_(True)
        layers["object_encoder"] = model.object_encoder
    return layers


@contextmanager
def reference_policy(layers):
    """Temporarily evaluate the frozen parent without copying a second backbone."""
    try:
        for layer in layers.values():
            layer.enabled = False
        with torch.no_grad():
            yield
    finally:
        for layer in layers.values():
            layer.enabled = True


def parameters_by_name(layers):
    params = {}
    for name, layer in layers.items():
        if isinstance(layer, ObjectMotionEncoder):
            params.update({f"{name}.{k}": p for k, p in layer.named_parameters()})
        else:
            for side in ("down", "up"):
                params[f"{name}.{side}"] = getattr(layer, side).weight
    return params


@torch.no_grad()
def restore(layers, state):
    expected = parameters_by_name(layers)
    if expected.keys() != state.keys():
        raise ValueError("Adapter projection names do not match its parent")
    for key, param in expected.items():
        if state[key].shape != param.shape:
            raise ValueError(f"Incorrect adapter shape: {key}")
        param.copy_(state[key])
