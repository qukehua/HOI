"""One AR model for text-to-HOI, object-to-human and human-to-object; no per-task LoRA."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

import torch
from torch.utils.data import DataLoader
import yaml

from ...runtime import move_batch, write_json
from .. import ARCHITECTURE, MODALITIES, OBJECT_INPUT
from ..body import digest_file
from ..checkpoint import read_metadata
from ..vae.codecs import load_codecs
from ..data import MotionDataset
from ..evaluation_protocol import OMOMO_PROTOCOL
from ..hand_lock import LOCK_METHOD
from .model import build_model
from .sequence import SequenceBuilder, build_training_batch
from ..tasks import (TASK_MODES, choose_mode, condition_key, require_task_modes, task_mean,
                    validation_conditions)
from ..vae.train import finish_swanlab, init_swanlab, log_swanlab

_LOGGING = {
    "use_swanlab", "swanlab_project", "swanlab_run_name", "swanlab_mode",
    "swanlab_workspace", "swanlab_id", "swanlab_resume", "swanlab_api_key",
}


def take_batch(batch, indices):
    if not indices:
        raise ValueError("Empty batch subset")
    index = list(indices)
    subset = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            subset[key] = value[index]
        elif isinstance(value, (list, tuple)):
            subset[key] = [value[i] for i in index]
        else:
            subset[key] = value
    return subset


@torch.no_grad()
def validate(model, codecs, builder, dataset, config, accelerator, modes):
    model.eval()
    loader = DataLoader(dataset, batch_size=config.get("batch_size", 1), shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(config.get("seed", 42)))
    # Identical fixed validation windows on all ranks keep FSDP forward collectives aligned.
    conditions = validation_conditions(modes)
    sums = {condition_key(mode, condition): [0., 0] for mode, condition in conditions}
    for index, batch in enumerate(loader):
        if index >= config.get("validation_batches", 8):
            break
        batch = move_batch(batch, accelerator.device)
        for mode, condition in conditions:
            texts = ["" if condition == "without_text" else text for text in batch["text"]]
            chosen = list(range(len(texts)))
            if mode == "111":
                chosen = [i for i, text in enumerate(texts) if str(text).strip()]
                if not chosen:
                    continue
            part = take_batch(batch, chosen)
            packed = build_training_batch(part, codecs, builder, [mode] * len(chosen),
                                          texts=[texts[i] for i in chosen])
            with accelerator.autocast():
                result = model(**packed, object_bps=part["object_bps"])
            key = condition_key(mode, condition)
            sums[key][0] += float(result["loss_sum"])
            sums[key][1] += int(result["token_count"])
    scores = {}
    for key, (loss, count) in sums.items():
        if count:
            scores[key] = loss / count
        elif not key.startswith("object_to_human.with_text") and key != "text_to_hoi.with_text":
            raise ValueError(f"Validation condition {key} saw no tokens")
    if "text_to_hoi.with_text" not in scores:
        raise ValueError("Text-to-HOI validation needs captioned windows")
    if not any(key.startswith("object_to_human.") for key in scores):
        raise ValueError("Object-to-human validation saw no tokens")
    mean, per_task = task_mean(scores)
    details = dict(scores)
    details.update({f"task.{name}": value for name, value in per_task.items()})
    return mean, details


@torch.no_grad()
def validate_figure(model, codecs, builder, dataset, evaluator, config, accelerator):
    """Text-to-HOI generation scored with the same FID / R-precision / Diversity table as VQ."""
    from ..evaluate_motion_text import figure_table, score_motion_pairs
    from ..sample import complete
    model.eval()
    # Every rank walks the same windows, so FSDP layer all-gathers stay aligned.
    loader = DataLoader(dataset, batch_sampler=[[i] for i in range(len(dataset))],
                        generator=torch.Generator().manual_seed(0))
    pairs = []
    for index, batch in enumerate(loader):
        batch = move_batch(batch, accelerator.device)
        values, _ = complete(model, codecs, builder, batch, "111", seed=config.get("seed", 42) + index,
                             temperature=0., top_k=0)
        n = int(batch["valid_frames"].sum())
        predicted = {k: values[k][None] for k in MODALITIES}
        predicted.update(valid_frames=torch.ones(1, n, dtype=torch.bool, device=accelerator.device), fps=batch["fps"])
        reference, _ = codecs.canonical_view(batch)
        pairs.append((reference, predicted))
    figure = figure_table(score_motion_pairs(evaluator, pairs, accelerator.device, seed=config.get("seed", 42)),
                          config.get("fid_view", "joint"))
    return figure["FID"], figure


def run(config, resume=None):
    from accelerate import Accelerator
    from accelerate.utils import GradientAccumulationPlugin, set_seed
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Use a token_ar training configuration")
    if config.get("object_input") != OBJECT_INPUT:
        raise ValueError(f"Use an aligned Stage 1 preset with object_input: {OBJECT_INPUT}")
    modes = require_task_modes(config.get("allowed_modes", list(TASK_MODES)))
    dropout = float(config.get("text_dropout", 0.5))
    if not 0 <= dropout <= 1:
        raise ValueError("text_dropout must be in [0, 1]")
    if config.get("validation_text_condition", True) is False:
        raise ValueError("Text conditions belong to each task and cannot be blanked globally")
    if min(config["max_steps"], config.get("batch_size", 1), config.get("validation_batches", 8)) < 1:
        raise ValueError("Training and validation budgets must be positive")
    output = Path(config["output"])
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError("Choose a new AR output directory or explicitly resume")
    # FSDP no_sync retains full, unsharded gradients across microbatches. Synchronizing
    # each microbatch keeps them sharded while still accumulating before optimizer.step.
    accumulation = GradientAccumulationPlugin(num_steps=config.get("gradient_accumulation_steps", 8),
                                               sync_each_batch=config.get("sync_each_batch", False))
    accelerator = Accelerator(gradient_accumulation_plugin=accumulation,
                              mixed_precision=config.get("mixed_precision", "bf16"))
    torch.set_num_threads(config.get("cpu_threads", 4))
    set_seed(config.get("seed", 42))
    support_hash = digest_file(config["contact_support"])
    codecs, codec_saved = load_codecs(config["codecs"], config["dataset"], support_hash, accelerator.device)
    manifest_hash = digest_file(config["manifest"])
    if codec_saved["manifest_sha256"] != manifest_hash:
        raise ValueError("VQ training manifest differs from AR training manifest; verify splits explicitly")
    kwargs = dict(manifest=config["manifest"], dataset=config["dataset"], support_hash=support_hash,
                  window=config.get("window", 120), contact_support=config["contact_support"],
                  body_models=config.get("body_models", "data/smplx_models"))
    train = MotionDataset(split="train", stride=config.get("stride", 60), **kwargs)
    val = MotionDataset(split="val", **kwargs)
    if not len(train) or not len(val):
        raise ValueError("Need nonempty train and validation splits")
    selection = config.get("selection_metric", "token_ce")
    if selection not in ("token_ce", "fid", "paper"):
        raise ValueError("selection_metric must be token_ce, fid or paper")
    fid_selection = selection == "fid"
    paper_selection = selection == "paper"
    fid_data, evaluator = None, None
    if fid_selection or paper_selection:
        from ..motion_text import VIEWS, EvaluatorDataset, load_evaluator
        if config.get("fid_view", "joint") not in VIEWS:
            raise ValueError(f"fid_view must be one of {VIEWS}")
        if not config.get("motion_text_evaluator"):
            raise ValueError("FID selection needs motion_text_evaluator")
        fid_data = EvaluatorDataset(config["manifest"], "val", config["dataset"], support_hash,
                                    config.get("window", 120), include_geometry=True)
        if len(fid_data) < 2:
            raise ValueError("FID selection needs at least two captioned validation windows")
        evaluator, _ = load_evaluator(config["motion_text_evaluator"], config["dataset"], support_hash,
                                      fid_data.records, accelerator.device)
    old = read_metadata(resume) if resume else None
    if old:
        if old.get("stage", 1) != 1:
            raise ValueError("Resume task adapters using their own stage trainer")
        from transformers import AutoTokenizer
        model, _ = build_model(config, codecs.config, old["backbone_config"])
        tokenizer = AutoTokenizer.from_pretrained(Path(resume) / "tokenizer", local_files_only=True)
    else:
        model, tokenizer = build_model(config, codecs.config)
    model.configure_training(config.get("train_scope", "full"), config.get("last_layers", 4),
                             config.get("gradient_checkpointing", True))
    builder = SequenceBuilder(tokenizer, model.vocab, config.get("max_text_tokens", 128),
                              config.get("max_sequence_tokens", 1024), stride=codecs.config.stride)
    metadata = {"architecture": ARCHITECTURE, "stage": 1, "config": config, "codec_config": asdict(codecs.config),
                "codec_sha256": digest_file(config["codecs"]), "support_sha256": support_hash,
                "manifest_sha256": manifest_hash, "backbone_config": model.backbone.config.to_dict(),
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "selection_metric": ("lowest_validation_fid_rprecision_diversity"
                                    if fid_selection else
                                    "mean_over_tasks_of_primary_paper_metric_relative_to_first_validation"
                                    if paper_selection else
                                    "mean_of_three_task_teacher_forced_token_cross_entropies"),
                "num_processes": accelerator.num_processes}
    if codecs.config.canonical_scene and (fid_selection or paper_selection):
        metadata["validation_coordinate_frame"] = "human_canonical_v1"
    if paper_selection:
        metadata["object_to_human_protocol"] = OMOMO_PROTOCOL
        metadata["object_to_human_coordinate_frame"] = "native"
        metadata["hand_lock"] = LOCK_METHOD
    if old:
        for key in ("codec_sha256", "manifest_sha256", "support_sha256", "num_processes"):
            if old[key] != metadata[key]:
                raise ValueError(f"Resume changed {key}")
        allowed_changes = {"max_steps", "output", *_LOGGING}
        if ({k: v for k, v in old["config"].items() if k not in allowed_changes}
                != {k: v for k, v in config.items() if k not in allowed_changes}):
            raise ValueError("Resume changed AR training semantics")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=config.get("learning_rate", 2e-5), weight_decay=config.get("weight_decay", .01))
    generator = torch.Generator().manual_seed(config.get("seed", 42))
    loader = DataLoader(train, batch_size=config.get("batch_size", 1), shuffle=True,
                        num_workers=0, generator=generator)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    baseline, task_best, validator = {}, {}, None
    if old:
        accelerator.load_state(str(resume))
        step, epoch, skip, best = old["step"], old["epoch"], old["next_batch"], old["best_val"]
        baseline, task_best = dict(old.get("val_baseline") or {}), dict(old.get("task_best") or {})
        if old.get("validation_coordinate_frame") != metadata.get("validation_coordinate_frame"):
            best = float("inf")
            baseline.clear()
            task_best.pop("text_to_hoi", None)
            task_best.pop("object_to_human", None)
            accelerator.print("Resetting affected validation best scores for canonical-frame evaluation", flush=True)
        if paper_selection and (old.get("object_to_human_protocol") != OMOMO_PROTOCOL
                                or old.get("hand_lock") != LOCK_METHOD):
            best = float("inf")
            baseline.clear()
            task_best.pop("object_to_human", None)
            accelerator.print("Resetting composite and object-to-human scores for OMOMO evaluation", flush=True)
    else:
        step, epoch, skip, best = 0, 0, 0, float("inf")
        set_seed(config.get("seed", 42), device_specific=True)
    if paper_selection:
        from .validation_metrics import PaperValidator
        validator = PaperValidator(config, fid_data, evaluator, support_hash, accelerator.device)
    swan = None
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "config.json", config)
        write_json(output / "run_info.json", metadata)
        swan = init_swanlab(config, output)
    accelerator.wait_for_everyone()
    optimizer.zero_grad(set_to_none=True)
    try:
        while step < config["max_steps"]:
            generator.manual_seed(config.get("seed", 42) + epoch)
            if hasattr(loader, "set_epoch"):
                loader.set_epoch(epoch)
            active = accelerator.skip_first_batches(loader, skip) if skip else loader
            for index, batch in enumerate(active, start=skip):
                model.train()
                with accelerator.accumulate(model):
                    batch = move_batch(batch, accelerator.device)
                    selected = [choose_mode(modes, text) for text in batch["text"]]
                    packed = build_training_batch(batch, codecs, builder, selected, dropout)
                    with accelerator.autocast():
                        result = model(**packed, object_bps=batch["object_bps"])
                    global_count = accelerator.reduce(result["token_count"].detach(), reduction="sum")
                    loss = result["loss_sum"] * accelerator.num_processes / global_count
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite AR loss")
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), config.get("gradient_clip", 1.))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if not accelerator.sync_gradients:
                    continue
                step += 1
                if step % config.get("log_every", 20) == 0 or step == 1:
                    logged_loss = accelerator.reduce(result["loss_sum"].detach(), reduction="sum") / global_count
                    token_ce = float(logged_loss)
                    accelerator.print(json.dumps({"step": step, "token_ce": token_ce}), flush=True)
                    log_swanlab(swan, {"train/token_ce": token_ce}, step)
                if step % config.get("validate_every", 1000) == 0 or step == config["max_steps"]:
                    task_improved = {}
                    if fid_selection:
                        score, details = validate_figure(model, codecs, builder, fid_data, evaluator, config, accelerator)
                    elif paper_selection:
                        from .validation_metrics import flatten
                        tasks, primary = validator(model, codecs, builder, config.get("seed", 42))
                        for name, value in primary.items():
                            baseline.setdefault(name, value)
                        score = sum(primary[n] / max(baseline[n], 1e-12) for n in primary) / len(primary)
                        for name, value in primary.items():
                            task_improved[name] = value < task_best.get(name, float("inf"))
                            task_best[name] = min(value, task_best.get(name, float("inf")))
                        # Teacher-forced CE is logged for reference only; it does not pick checkpoints.
                        token_ce, ce_details = validate(model, codecs, builder, val, config, accelerator, modes)
                        details = {"tasks": tasks, "primary": primary, "baseline": dict(baseline),
                                   "token_ce": token_ce, "token_ce_conditions": ce_details}
                    else:
                        score, details = validate(model, codecs, builder, val, config, accelerator, modes)
                    improved = score < best
                    best = min(best, score)
                    destination = output / f"checkpoint-{step:07d}"
                    if destination.exists():
                        raise FileExistsError(destination)
                    # All ranks must finish the existence check before any rank creates the directory.
                    accelerator.wait_for_everyone()
                    accelerator.save_state(str(destination), safe_serialization=True)
                    if accelerator.is_main_process:
                        tokenizer.save_pretrained(destination / "tokenizer")
                        shutil.copyfile(config["codecs"], destination / "codecs.pt")
                        write_json(destination / "metadata.json", {**metadata, "step": step, "epoch": epoch,
                                                                   "next_batch": index + 1, "best_val": best,
                                                                   "val_baseline": baseline, "task_best": task_best,
                                                                   "validation": details})
                        (destination / "COMPLETE").write_text(ARCHITECTURE, encoding="utf-8")
                        write_json(output / "last.json", {"checkpoint": destination.name, "step": step})
                        if improved:
                            write_json(output / "best.json", {"checkpoint": destination.name, "step": step,
                                                              "score": score})
                        for name, flag in task_improved.items():
                            if flag:
                                write_json(output / f"best_{name}.json",
                                           {"checkpoint": destination.name, "step": step,
                                            "score": details["primary"][name]})
                    accelerator.wait_for_everyone()
                    if fid_selection:
                        accelerator.print(json.dumps({"step": step, "FID": details["FID"],
                                                      "R_Precision": details["R_Precision"],
                                                      "Diversity": details["Diversity"],
                                                      "Diversity_real": details["Diversity_real"],
                                                      "view": details["view"],
                                                      "views": {name: {key: item[key] for key in
                                                                       ("FID", "R_Precision", "Diversity",
                                                                        "Diversity_real")}
                                                                for name, item in details["views"].items()}}),
                                          flush=True)
                        log_swanlab(swan, {"val/FID": details["FID"], "val/R_Precision": details["R_Precision"],
                                           "val/Diversity": details["Diversity"],
                                           "val/Diversity_real": details["Diversity_real"],
                                           "val/best": best}, step)
                    elif paper_selection:
                        accelerator.print(json.dumps({"step": step, "score": score, "primary": details["primary"],
                                                      "val_token_ce": details["token_ce"],
                                                      "tasks": details["tasks"]}), flush=True)
                        log_swanlab(swan, {"val/score": score, "val/best": best,
                                           "val/token_ce": details["token_ce"],
                                           **{f"val/primary/{n}": v for n, v in details["primary"].items()},
                                           **flatten(details["tasks"])}, step)
                    else:
                        accelerator.print(json.dumps({"step": step, "val_token_ce": score, "conditions": details}),
                                          flush=True)
                        log_swanlab(swan, {"val/token_ce": score, "val/best": best,
                                           **{f"val/{mode}": value for mode, value in details.items()}}, step)
                if step >= config["max_steps"]:
                    break
            epoch, skip = epoch + 1, 0
    finally:
        finish_swanlab(swan)
    accelerator.end_training()
    return {"output": str(output), "step": step}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="Complete token_ar checkpoint directory")
    parser.add_argument("--backbone")
    parser.add_argument("--codecs", help="Override the preset's frozen VQ checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("backbone", "codecs", "output", "max_steps"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    print(run(config, args.resume))


if __name__ == "__main__":
    main()
