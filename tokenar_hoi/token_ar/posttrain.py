"""Shared single-task trainer. torchrun uses one frozen backbone replica per rank."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import default_collate
import yaml

from ..runtime import move_batch, save_checkpoint, seed_everything, write_json
from . import MODES
from .body import digest_file
from .checkpoint import codec_path, load_run, parent_path, read_metadata
from .data import MotionDataset
from .evaluation_protocol import OMOMO_PROTOCOL
from .hand_lock import LOCK_METHOD
from .motion_text import EvaluatorDataset, load_evaluator
from .posttrain_dist import sync_adapter_cpu, trace
from .stage1.validation_metrics import PaperValidator
from .stage2.lora import attach, parameters_by_name, restore
from .stage3.rewards import VARIANTS
from .tasks import TASK_OF_MODE
from .vae.codecs import load_codecs
from .vae.train import finish_swanlab, init_swanlab, log_swanlab


def validate_config(stage, cfg):
    if cfg["stage"] != stage or cfg["mode"] not in MODES:
        raise ValueError("Stage mismatch or invalid quoted H/O/C mask")
    if cfg["dtype"] not in ("bfloat16", "float32") or not 0 <= cfg["text_dropout"] <= 1:
        raise ValueError("Invalid dtype or text_dropout")
    for k in ("max_steps", "batch_size", "validate_every", "log_every", "validation_windows"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    if cfg["validation_windows"] < 2 or not 0 < cfg["learning_rate"] < 1 or cfg["gradient_clip"] <= 0:
        raise ValueError("Need at least two validation windows, positive learning rate and gradient clip")
    if stage == 3:
        if type(cfg.get("cpu_sync", False)) is not bool:
            raise ValueError("cpu_sync must be a boolean")
        if (cfg["batch_size"] != 1 or type(cfg["group_size"]) is not int or cfg["group_size"] < 2
                or type(cfg["updates_per_group"]) is not int or cfg["updates_per_group"] < 1
                or cfg["variant"] not in VARIANTS or not 0 < cfg["clip"] < 1
                or not 0 < cfg["temperature"] < math.inf or not 0 <= cfg["kl_beta"] < math.inf
                or not 0 < cfg["phase_seconds"] < math.inf or not 0 <= cfg["local_weight"] <= 1):
            raise ValueError("Invalid GRPO parameters. Use one prompt and at least two samples per rank")


def resolve_checkpoint(path, mode):
    path = Path(path).resolve()
    if not (path / "COMPLETE").exists():
        pointer = path / f"best_{TASK_OF_MODE[mode]}.json"
        if not pointer.is_file():
            pointer = path / "best.json"
        path = path / json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
    return path


def _datasets(base, cfg, device):
    c = base["config"]
    if (digest_file(c["manifest"]) != base["manifest_sha256"]
            or digest_file(c["contact_support"]) != base["support_sha256"]):
        raise ValueError("Dataset or contact support changed since Stage 1")
    kwargs = dict(manifest=c["manifest"], dataset=c["dataset"], support_hash=base["support_sha256"],
                  window=c.get("window", 120), contact_support=c["contact_support"],
                  body_models=c.get("body_models", "data/smplx_models"))
    train = MotionDataset(split="train", stride=c.get("stride", 60), **kwargs)
    if cfg["mode"] == "111" or (cfg["mode"] == "101" and cfg["text_dropout"] == 0):
        train.windows = [(i, a, b) for i, a, b in train.windows if train.records[i].get("text", "").strip()
                         or any(v["text"].strip() for v in train.records[i].get("text_variants", []))]
    if not len(train):
        raise ValueError("No eligible training windows")
    val = EvaluatorDataset(split="val", include_geometry=True, **kwargs)
    evaluator = None
    if cfg["mode"] == "111":
        evaluator, _ = load_evaluator(c["motion_text_evaluator"], c["dataset"], base["support_sha256"],
                                      val.records, device)
    validator = PaperValidator({**c, "validation_windows": cfg["validation_windows"]}, val, evaluator,
                               base["support_sha256"], device)
    return train, validator


def save(output, parent, base, cfg, layers, optimizer, step, world, tasks, score, best):
    dest = output / f"checkpoint-{step:07d}"
    dest.mkdir(parents=True, exist_ok=False)
    save_checkpoint(dest / "adapter.pt", {k: v.detach().cpu() for k, v in parameters_by_name(layers).items()})
    save_checkpoint(dest / "optimizer.pt", optimizer.state_dict())
    metadata = {k: base[k] for k in ("architecture", "config", "codec_config", "backbone_config",
                                      "manifest_sha256", "support_sha256", "codec_sha256")}
    metadata.update(stage=cfg["stage"], mode=cfg["mode"], lora=cfg["lora"], posttrain=cfg,
                    hand_lock=LOCK_METHOD if cfg["mode"] == "101" else None,
                    dynamic_object=("object_encoder" in layers or
                                    base.get("dynamic_object", base["config"].get("dynamic_object", False))),
                    adapter_object_encoder="object_encoder" in layers,
                    step=step, num_processes=world, parent=Path(os.path.relpath(parent, dest)).as_posix(),
                    parent_sha256=digest_file(parent / "metadata.json"), adapter_sha256=digest_file(dest / "adapter.pt"),
                    validation=tasks, best_val=min(best, score), object_to_human_protocol=OMOMO_PROTOCOL,
                    trainable_parameters=sum(v.numel() for v in parameters_by_name(layers).values()))
    write_json(dest / "metadata.json", metadata)
    (dest / "COMPLETE").write_text(metadata["architecture"], encoding="utf-8")
    pointer = {"checkpoint": dest.name, "score": score, "step": step}
    write_json(output / "last.json", pointer)
    if score < best:
        write_json(output / "best.json", pointer)
        write_json(output / f"best_{TASK_OF_MODE[cfg['mode']]}.json", pointer)


def _batch(dataset, size, offset, seed, device):
    # Counter-based epoch shuffling makes restart independent of loader/validation RNG draws.
    n = len(dataset)
    items = []
    while len(items) < size:
        epoch, start = divmod(offset, n)
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed + epoch))
        indices = permutation[start:start + size - len(items)].tolist()
        items.extend(dataset[i] for i in indices)
        offset += len(indices)
    return move_batch(default_collate(items), device)


def _run(cfg, step_fn, source, output, resume, device, rank, world):
    mode, stage = cfg["mode"], cfg["stage"]
    step, best = 0, float("inf")
    if resume:
        old = read_metadata(resume)
        if old.get("stage", 1) != stage:
            raise ValueError("Resume requires a checkpoint from the same training stage")
        source = parent_path(resume, old)
        step, best = old["step"], old["best_val"]
        if mode == "101" and old.get("hand_lock") != LOCK_METHOD:
            best = float("inf")
        if ((old["posttrain"] | {"max_steps": cfg["max_steps"]}) != cfg or old["num_processes"] != world
                or digest_file(resume / "adapter.pt") != old["adapter_sha256"]
                or old["object_to_human_protocol"] != OMOMO_PROTOCOL or cfg["max_steps"] <= step
                or json.loads((output / "last.json").read_text())["checkpoint"] != resume.name):
            raise ValueError("Resume the latest complete checkpoint with matching settings and a larger budget")
    else:
        source = resolve_checkpoint(source, mode)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Use a fresh run directory or --resume")
    base = read_metadata(source)
    if base.get("stage", 1) not in range(1, stage) or base.get("mode", mode) != mode:
        raise ValueError("Stage 2 requires Stage 1. Stage 3 requires Stage 1 or same-task Stage 2")
    seed_everything(cfg["seed"])
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    model, builder, _ = load_run(source, device, cfg["dtype"])
    # SFT trains D plus LoRA. RL freezes a learned D, or installs a zero residual
    # on legacy parents so disabling the new branches recovers the reference.
    train_encoder = mode == "101" and (stage == 2 or model.object_encoder is None)
    if resume:
        train_encoder = old.get("adapter_object_encoder", False)
    stride = base["codec_config"]["stride"] if train_encoder else None
    layers = attach(model, **cfg["lora"], object_stride=stride)
    builder.dynamic_object = model.object_encoder is not None
    if resume:
        restore(layers, torch.load(resume / "adapter.pt", map_location="cpu", weights_only=True))
    if stage == 2 and cfg.get("gradient_checkpointing", False):
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(parameters_by_name(layers).values())
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", 0.))
    if resume:
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=True))
    cpu_sync = world > 1 and cfg.get("cpu_sync", False)
    policy = model
    if cpu_sync:
        trace("broadcast initial trainable adapter weights via Gloo")
        sync_adapter_cpu(params, gradients=False)
    elif world > 1:
        policy = DistributedDataParallel(model, broadcast_buffers=False)
    codecs, payload = load_codecs(codec_path(source), base["config"]["dataset"], base["support_sha256"], device)
    if payload["manifest_sha256"] != base["manifest_sha256"]:
        raise ValueError("VQ manifest mismatch")
    del payload
    train, validator = _datasets(base, cfg, device)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", {"parent": str(source), **cfg,
                                           "dynamic_object": builder.dynamic_object,
                                           "adapter_object_encoder": train_encoder})
        print(f"Stage {stage} {mode}, parent {source}, trainable {sum(p.numel() for p in params):,}", flush=True)
        if mode == "101":
            print(f"Hand lock {LOCK_METHOD}, dynamic object encoder={builder.dynamic_object}, "
                  f"train encoder={train_encoder}", flush=True)
    if world > 1:
        trace("waiting for dataset setup on all ranks")
        dist.barrier()
    swan = init_swanlab(cfg, output) if rank == 0 else None
    try:
        if not resume and rank == 0:
            trace("initial validation")
            baseline, _ = validator(model, codecs, builder, cfg["seed"], modes=[mode])
            record(output, swan, 0, "val", baseline)
        if world > 1:
            trace("waiting for initial validation barrier")
            dist.barrier()
        while step < cfg["max_steps"]:
            trace(f"step={step + 1} loading batch")
            seed = cfg["seed"] + step * world + rank
            seed_everything(seed)
            size = cfg["batch_size"]
            batch = _batch(train, size, (step * world + rank) * size, cfg["seed"], device)
            updates = step_fn(policy, model, layers, batch, builder, codecs, validator.geometry, cfg, seed)
            for update, (loss, stats) in enumerate(updates, 1):
                label = f"step={step + 1} update={update}"
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite post-training loss")
                optimizer.zero_grad(set_to_none=True)
                trace(f"{label} backward" + (" + DDP sync" if policy is not model else ""))
                loss.backward()
                if cpu_sync:
                    trace(f"{label} Gloo gradient sync")
                    sync_adapter_cpu(params, gradients=True)
                trace(f"{label} clipping and optimizer")
                grad = torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                trace(f"{label} optimizer complete")
            step += 1
            if step == 1 or step % cfg["log_every"] == 0 or step == cfg["max_steps"]:
                stats.update(loss=loss.detach(), grad_norm=grad)
                values = torch.stack(list(stats.values()))
                if world > 1:
                    trace(f"step={step} metric sync")
                    if cpu_sync:
                        values = values.cpu()
                    dist.all_reduce(values)
                if rank == 0:
                    metrics = dict(zip(stats, (values / world).tolist()))
                    record(output, swan, step, "train", metrics)
            if step % cfg["validate_every"] == 0 or step == cfg["max_steps"]:
                if rank == 0:
                    trace(f"step={step} validation")
                    tasks, scores = validator(model, codecs, builder, cfg["seed"], modes=[mode])
                    score = scores[TASK_OF_MODE[mode]]
                    trace(f"step={step} saving checkpoint")
                    save(output, source, base, cfg, layers, optimizer, step, world, tasks, score, best)
                    best = min(best, score)
                    record(output, swan, step, "val", tasks)
                if world > 1:
                    trace(f"step={step} waiting for validation barrier")
                    dist.barrier()
        trace("training complete")
    finally:
        finish_swanlab(swan)


def record(output, swan, step, section, metrics):
    line = json.dumps({"step": step, section: metrics}, allow_nan=False)
    print(line, flush=True)
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        print(line, file=stream)

    def flatten(data, prefix):
        for key, value in data.items():
            if isinstance(value, dict):
                yield from flatten(value, f"{prefix}/{key}")
            elif isinstance(value, (int, float)):
                yield f"{prefix}/{key}", value
    log_swanlab(swan, dict(flatten(metrics, section)), step)


def launch(stage, step_fn):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=f"config/stage{stage}.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--source", type=Path, help="Parent checkpoint or run directory")
    group.add_argument("--resume", type=Path, help="Latest adapter checkpoint")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--dtype", choices=["float32", "bfloat16"])
    parser.add_argument("--workers", type=int, default=1, help="Local ranks when launching without torchrun")
    if stage == 3:
        parser.add_argument("--variant", choices=VARIANTS)
        parser.add_argument("--validation-windows", type=int, help="Validation subset size (at least 2)")
        parser.add_argument("--cpu-sync", action="store_true", default=None,
                            help="Keep model computation on GPU, synchronize LoRA gradients via CPU Gloo")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for k in ("mode", "max_steps", "dtype", "variant", "validation_windows", "cpu_sync"):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    validate_config(stage, cfg)
    if not args.resume and not args.output:
        parser.error("--source requires --output")
    if args.resume and args.output:
        parser.error("--resume writes into the same run")
    output = (args.resume.parent if args.resume else args.output).resolve()
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if args.workers < 1 or (args.workers > 1 and world > 1):
        parser.error("Choose positive local --workers or an external distributed launcher")
    if args.workers > 1:
        if torch.cuda.is_available() and args.workers > torch.cuda.device_count():
            parser.error("--workers exceeds visible GPUs")
        # File rendezvous also supports Windows PyTorch wheels built without libuv.
        with TemporaryDirectory() as tmp:
            url = (Path(tmp).resolve() / "rendezvous").as_uri()
            torch.multiprocessing.spawn(_worker, nprocs=args.workers,
                                        args=(args.workers, url, cfg, step_fn, args.source, output, args.resume))
    else:
        _worker(rank, world, "env://", cfg, step_fn, args.source, output, args.resume)


def _worker(rank, world, url, cfg, step_fn, source, output, resume):
    os.environ["RANK"] = str(rank)
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", rank)) if url == "env://" else rank)
        torch.cuda.set_device(device)
    if world > 1:
        nccl = device.type == "cuda" and not cfg.get("cpu_sync", False) and dist.is_nccl_available()
        backend = "nccl" if nccl else "gloo"
        trace(f"initializing {backend} world={world} device={device}")
        dist.init_process_group(backend, init_method=url, rank=rank, world_size=world, timeout=timedelta(hours=2))
    try:
        _run(cfg, step_fn, source, output, resume, device, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()
