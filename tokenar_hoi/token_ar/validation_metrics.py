"""Validation on the paper's three result tables, computed from generated rollouts.

- text_to_hoi:      FID, R-Precision Top-1/2/3, Diversity            (table 1)
- object_to_human:  HandJPE, MPJPE, C_prec, C_rec, C_acc, c%         (table 2, without and with text)
- human_to_object:  Ec, Ev2v                                         (table 3)

Every rank walks the same windows in the same order, so FSDP generation collectives stay aligned.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..mesh_geometry import load_mesh_asset
from ..runtime import move_batch
from . import MODALITIES
from .body import BodyGeometry
from .evaluate import ProbabilityDecoder
from .evaluate_motion_text import figure_table, score_motion_pairs
from .evaluation_protocol import aggregate_reports, frame_plan, window_selection
from .metrics import reconstruction
from .sample import complete
from .tasks import (TASK_MODES, evaluation_settings, human_to_object_row, object_to_human_row,
                    report_key, text_to_hoi_row)

TASK_NAMES = ("text_to_hoi", "object_to_human", "human_to_object")


def evenly_spaced(total, count):
    """`count` indices spread over the whole split, so one sequence cannot dominate validation."""
    if total < 1 or count < 1:
        raise ValueError("Validation needs a nonempty split and a positive window count")
    return sorted(set(np.linspace(0, total - 1, min(count, total)).round().astype(int).tolist()))


def task_scores(tasks):
    """One lower-is-better scalar per task, used only to pick checkpoints.

    text_to_hoi: FID. object_to_human: mean of HandJPE and MPJPE over both text conditions.
    human_to_object: mean of Ec and Ev2v.
    """
    human = tasks["object_to_human"]
    rows = [human[c] for c in ("without_text", "with_text")]
    obj = tasks["human_to_object"]
    return {
        "text_to_hoi": float(tasks["text_to_hoi"]["FID"]),
        "object_to_human": float(np.mean([row[k] for row in rows for k in ("HandJPE", "MPJPE")])),
        "human_to_object": float(np.mean([obj["Ec"], obj["Ev2v"]])),
    }


def flatten(tasks):
    """Flat `val/...` keys for logging."""
    out = {}
    text = tasks["text_to_hoi"]
    out["val/text_to_hoi/FID"] = text["FID"]
    for name, value in text["R_Precision"].items():
        out[f"val/text_to_hoi/R_Precision_{name}"] = value
    out["val/text_to_hoi/Diversity"] = text["Diversity"]
    out["val/text_to_hoi/Diversity_real"] = text["Diversity_real"]
    for condition in ("without_text", "with_text"):
        row = tasks["object_to_human"][condition]
        for name in ("HandJPE", "MPJPE", "C_prec", "C_rec", "C_acc", "c_percent"):
            out[f"val/object_to_human/{condition}/{name}"] = row[name]
    for name in ("Ec", "Ev2v"):
        out[f"val/human_to_object/{name}"] = tasks["human_to_object"][name]
    return {key: float(value) for key, value in out.items()}


class PaperValidator:
    def __init__(self, config, dataset, evaluator, support_hash, device):
        """`dataset` is the captioned validation EvaluatorDataset (geometry included)."""
        self.config = config
        self.dataset = dataset
        self.evaluator = evaluator
        self.device = device
        self.indices = evenly_spaced(len(dataset), int(config.get("validation_windows", 32)))
        if len(self.indices) < 2:
            raise ValueError("Paper validation needs at least two captioned validation windows")
        self.geometry = BodyGeometry(config["dataset"], config["contact_support"],
                                     config.get("body_models", "data/smplx_models")).to(device)
        if self.geometry.support_hash != support_hash:
            raise ValueError("Contact support changed during validation setup")
        self.plan = frame_plan(dataset.records, float(config.get("validation_eval_fps", 1.)))
        self.view = config.get("fid_view", "joint")
        self.meshes = {}

    def _vertices(self, entry):
        path = str(entry["object_mesh_path"])
        if path not in self.meshes:
            from pathlib import Path
            vertices, _ = load_mesh_asset(str(Path(path).resolve()))
            self.meshes[path] = vertices * entry["object_mesh_scale"]
        return self.meshes[path]

    @torch.no_grad()
    def __call__(self, model, codecs, builder, seed=42):
        model.eval()
        device = self.device
        loader = DataLoader(self.dataset, batch_sampler=[[i] for i in self.indices],
                            generator=torch.Generator().manual_seed(0))
        reports, figure_pairs = {}, []
        for order, batch in enumerate(loader):
            index = self.indices[order]
            record_index, start, end = self.dataset.windows[index]
            selected, _ = window_selection(self.plan[record_index], start, end)
            if not len(selected):
                continue
            batch = move_batch(batch, device)
            entry = self.dataset.records[record_index]
            vertices = self._vertices(entry)
            n = end - start
            target = {"human": batch["human"][:, :n], "object": batch["object"][:, :n],
                      "surface_contact": batch["contact"][:, :n], "gender": batch["gender"],
                      "valid_frames": torch.ones(1, n, dtype=torch.bool, device=device)}
            caption = batch["text"][0]
            for mode in TASK_MODES:
                for task, condition, prompt in evaluation_settings(mode, caption):
                    values, _ = complete(model, codecs, builder, batch, mode, prompt,
                                         seed + index * 1009 + (0 if condition == "with_text" else 17),
                                         temperature=0., top_k=0)
                    if task == "text_to_hoi":
                        predicted = {k: values[k][None] for k in MODALITIES}
                        predicted.update(valid_frames=torch.ones(1, n, dtype=torch.bool, device=device),
                                         fps=batch["fps"])
                        figure_pairs.append((batch, predicted))
                        continue
                    states = {k: values[k][None] for k in MODALITIES}
                    report = reconstruction(states, target, self.geometry, mode, vertices,
                                            ProbabilityDecoder(), .5, selected)
                    reports.setdefault(report_key(mode, condition), []).append(report)
        if len(figure_pairs) < 2 or not all(key in reports for key in ("101/without_text", "101/with_text", "011")):
            raise ValueError("Paper validation saw too few usable windows; raise validation_windows "
                             "or lower validation_eval_fps")
        figure = figure_table(score_motion_pairs(self.evaluator, figure_pairs, device, seed=seed), self.view)
        aggregated = {}
        for key, rows in reports.items():
            _, primary, micro = aggregate_reports(rows)
            aggregated[key] = {"primary": primary, "micro": micro, "windows": len(rows),
                               "frames": int(sum(row["frames"] for row in rows))}
        tasks = {
            "text_to_hoi": text_to_hoi_row({**figure, "evaluated_windows": len(figure_pairs)}),
            "object_to_human": {c: object_to_human_row(aggregated[f"101/{c}"])
                                for c in ("without_text", "with_text")},
            "human_to_object": human_to_object_row(aggregated["011"]),
        }
        return tasks, task_scores(tasks)
