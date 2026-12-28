"""Full Stage 1 checkpoints and immutable parent-linked task adapters."""
import json
from pathlib import Path

import torch

from . import ARCHITECTURE, OBJECT_INPUT
from .body import digest_file
from .vae.codecs import CodecConfig
from .stage1.model import build_model
from .stage1.sequence import SequenceBuilder


def read_metadata(path):
    path = Path(path)
    if not (path / "COMPLETE").is_file():
        raise ValueError("Incomplete or non-token_ar checkpoint directory")
    saved = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if saved.get("architecture") != ARCHITECTURE:
        raise ValueError("Diffusion checkpoints are not interchangeable with token_ar")
    if saved.get("config", {}).get("object_input") != OBJECT_INPUT:
        raise ValueError("Incompatible HOI checkpoint. Contact-first alignment requires a fresh Stage 1 checkpoint.")
    return saved


def parent_path(path, saved):
    parent = (Path(path) / saved["parent"]).resolve()
    if digest_file(parent / "metadata.json") != saved["parent_sha256"]:
        raise ValueError("Changed parent checkpoint metadata")
    base = read_metadata(parent)
    if (base.get("stage", 1) not in range(1, saved["stage"])
            or base.get("mode", saved["mode"]) != saved["mode"]
            or any(base[k] != saved[k] for k in ("codec_sha256", "manifest_sha256", "support_sha256"))):
        raise ValueError("Invalid adapter lineage")
    return parent


def codec_path(path):
    saved = read_metadata(path)
    if saved.get("stage", 1) == 1:
        return Path(path) / "codecs.pt"
    return codec_path(parent_path(path, saved))


def load_run(path, device="cpu", dtype="float32"):
    from transformers import AutoTokenizer
    path = Path(path)
    saved = read_metadata(path)
    if saved.get("stage", 1) in (2, 3):
        from .stage2.lora import attach, restore
        if digest_file(path / "adapter.pt") != saved["adapter_sha256"]:
            raise ValueError("Changed LoRA adapter")
        model, builder, _ = load_run(parent_path(path, saved), device, dtype)
        layers = attach(model, **saved["lora"], train_encoder=saved["adapter_object_encoder"])
        restore(layers, torch.load(path / "adapter.pt", weights_only=True, map_location="cpu"))
        return model.eval().requires_grad_(False), builder, saved
    if digest_file(path / "codecs.pt") != saved["codec_sha256"]:
        raise ValueError("Checkpoint VQ codebook changed")
    # Build directly in the requested precision. DDP workers otherwise each allocate
    # a separate full fp32 copy of the backbone before transferring it to the device.
    model, _ = build_model({**saved["config"], "load_dtype": dtype},
                           CodecConfig(**saved["codec_config"]), saved["backbone_config"])
    if (path / "model.safetensors").is_file():
        from safetensors.torch import load_model
        load_model(model, str(path / "model.safetensors"), strict=True)
    elif (path / "pytorch_model_fsdp.bin").is_file():
        model.load_state_dict(torch.load(path / "pytorch_model_fsdp.bin", map_location="cpu",
                                         mmap=True, weights_only=True))
    else:
        raise ValueError("Expected full Accelerate/FSDP state; sharded state requires consolidation")
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True, trust_remote_code=False)
    model.to(device=device, dtype=getattr(torch, dtype)).eval()
    builder = SequenceBuilder(tokenizer, model.vocab, saved["config"].get("max_text_tokens", 128),
                              saved["config"].get("max_sequence_tokens", 1024),
                              stride=saved["codec_config"]["stride"])
    return model, builder, saved
