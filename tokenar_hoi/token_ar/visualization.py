"""HOI mesh visualization for VQ codecs and AR backbone samples.

Follows InterAct object convention: mean-center rest meshes, then ``V @ R.T + t``.

Examples:
  # VQ reconstruction (GT | recon)
  python -m tokenar_hoi.token_ar.visualization vq \\
    --checkpoint runs/token_ar/behave/vae12.1/best.pt \\
    --output runs/vis/behave_vq --count 4 --device cuda:0

  # Backbone generation (GT | sample)
  python -m tokenar_hoi.token_ar.visualization backbone \\
    --checkpoint runs/token_ar/behave/qwen35_4b_tasks3/checkpoint-XXXXXXX \\
    --output runs/vis/behave_backbone --task text_to_hoi --count 4 \\
    --device cuda:0 --dtype bfloat16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from ..body_metadata import DATASET_MODELS
from ..geometry import rotation6d_to_matrix
from ..runtime import move_batch
from . import MODALITIES, MODES
from .body import decode_full, digest_file
from .vae.codecs import canonicalize, load_codecs
from .data import MotionDataset
from .interact_convert import load_object_vertices
from .tasks import TASKS, TASK_OF_MODE


# ---------------------------------------------------------------------------
# Shared InterAct-style geometry + rendering
# ---------------------------------------------------------------------------

def center_object_mesh(vertices_local):
    """Match InterAct process_behave: object rest meshes are mean-centered."""
    points = np.asarray(vertices_local, np.float32)
    return points - points.mean(axis=0, keepdims=True)


def object_world(vertices_local, pose, *, center=True):
    """Object-local vertices -> world. InterAct: ``V @ R.T + t`` after optional centering."""
    pose = np.asarray(pose, np.float32)
    points = np.asarray(vertices_local, np.float32)
    if center:
        points = center_object_mesh(points)
    rotation = rotation6d_to_matrix(torch.as_tensor(pose[:, 3:])).numpy().astype(np.float32)
    return points @ np.transpose(rotation, (0, 2, 1)) + pose[:, None, :3]


def pick_windows(dataset, count, seed):
    """One window per unique sequence_id, deterministic under seed."""
    rng = np.random.default_rng(seed)
    by_seq = {}
    for index, (record_index, start, end) in enumerate(dataset.windows):
        seq = str(dataset.records[record_index]["sequence_id"])
        by_seq.setdefault(seq, []).append(index)
    sequences = sorted(by_seq)
    if not sequences:
        raise ValueError("No windows in the requested split")
    chosen = list(sequences) if count >= len(sequences) else list(rng.choice(sequences, size=count, replace=False))
    chosen.sort()
    return [int(by_seq[seq][int(rng.integers(len(by_seq[seq])))]) for seq in chosen]


def _camera_basis(points):
    center = points.mean(0)
    radius = max(float(np.linalg.norm(points - center, axis=-1).max()), 0.25)
    forward = np.asarray([1.0, 0.35, 1.0], np.float32)
    forward /= np.linalg.norm(forward)
    world_up = np.asarray([0.0, 1.0, 0.0], np.float32)
    right = np.cross(world_up, forward)
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(forward, right)
    return center, radius, np.stack((right, up, forward), 0)


def _project(points, center, radius, axes, width, height, margin=0.1):
    local = (points - center) @ axes.T
    scale = (1.0 - 2 * margin) * min(width, height) / (2.0 * radius)
    xy = np.empty((len(points), 2), np.float32)
    xy[:, 0] = width * 0.5 + local[:, 0] * scale
    xy[:, 1] = height * 0.5 - local[:, 1] * scale
    return xy, local[:, 2]


def _limit_faces(faces, max_faces, seed):
    faces = np.asarray(faces, np.int64)
    if max_faces is None or len(faces) <= max_faces:
        return faces
    rng = np.random.default_rng(seed)
    return faces[np.sort(rng.choice(len(faces), max_faces, replace=False))]


def _shade(normal, light, base):
    intensity = float(np.clip(0.25 + 0.75 * max(0.0, normal @ light), 0.0, 1.0))
    return tuple(int(np.clip(c * intensity, 0, 255)) for c in base)


def draw_mesh_panel(draw, body_v, body_f, object_v, object_f, center, radius, axes, origin, size,
                    body_color, object_color, light):
    x0, y0 = origin
    w, h = size
    draw.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], outline=(70, 70, 70), width=1)
    for vertices, faces, color in (
        (object_v, object_f, object_color),
        (body_v, body_f, body_color),
    ):
        if vertices is None or faces is None or not len(faces):
            continue
        xy, depth = _project(vertices, center, radius, axes, w, h)
        tri = vertices[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = np.linalg.norm(normals, axis=-1)
        keep = areas > 1e-10
        if not np.any(keep):
            continue
        faces = faces[keep]
        normals = normals[keep] / areas[keep, None]
        visible = normals @ axes[2] < 0
        faces, normals = faces[visible], normals[visible]
        if not len(faces):
            continue
        order = np.argsort(depth[faces].mean(axis=1))
        for index in order:
            face = faces[index]
            poly = [(x0 + xy[face[i], 0], y0 + xy[face[i], 1]) for i in range(3)]
            draw.polygon(poly, fill=_shade(normals[index], light, color))


def render_side_by_side(path, left_body, right_body, body_faces, left_object, right_object, object_faces,
                        fps, title, caption, left_label, right_label, max_object_faces=8000, seed=0):
    """Write a two-panel mesh video (left vs right)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = min(len(left_body), len(right_body))
    width, height = 1280, 720
    panel = (620, 620)
    left_origin, right_origin = (10, 70), (650, 70)
    body_faces = np.asarray(body_faces, np.int64)
    object_faces_draw = None if object_faces is None else _limit_faces(object_faces, max_object_faces, seed)
    parts = [left_body[:frames].reshape(-1, 3), right_body[:frames].reshape(-1, 3)]
    if left_object is not None:
        parts.append(left_object[:frames].reshape(-1, 3))
    if right_object is not None:
        parts.append(right_object[:frames].reshape(-1, 3))
    center, radius, axes = _camera_basis(np.concatenate(parts, 0))
    light = axes[2] * -0.35 + axes[1] * 0.55 + axes[0] * 0.25
    light = light / max(np.linalg.norm(light), 1e-6)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    writer = imageio.get_writer(str(path), fps=max(float(fps), 1.0), codec="libx264", quality=8,
                               pixelformat="yuv420p", macro_block_size=None)
    try:
        for t in range(frames):
            image = Image.new("RGB", (width, height), (18, 18, 22))
            draw = ImageDraw.Draw(image)
            draw.text((16, 16), title, fill=(230, 230, 230), font=font)
            draw.text((16, 40), (caption or "")[:110], fill=(160, 160, 160), font=small)
            draw.text((left_origin[0] + 8, left_origin[1] - 22), left_label, fill=(120, 200, 255), font=small)
            draw.text((right_origin[0] + 8, right_origin[1] - 22), right_label, fill=(255, 170, 110), font=small)
            draw_mesh_panel(draw, left_body[t], body_faces,
                            None if left_object is None else left_object[t], object_faces_draw,
                            center, radius, axes, left_origin, panel, (170, 205, 235), (120, 170, 120), light)
            draw_mesh_panel(draw, right_body[t], body_faces,
                            None if right_object is None else right_object[t], object_faces_draw,
                            center, radius, axes, right_origin, panel, (235, 185, 140), (120, 170, 120), light)
            draw.text((16, height - 28), f"frame {t + 1}/{frames}", fill=(140, 140, 140), font=small)
            writer.append_data(np.asarray(image))
    finally:
        writer.close()
    return str(path.resolve())


def load_object_rest_mesh(path, scale=1.0, cache=None):
    key = (str(Path(path).resolve()), float(scale))
    if cache is not None and key in cache:
        return cache[key]
    vertices, faces = load_object_vertices(key[0])
    if faces is None:
        raise ValueError(f"Object mesh needs triangle faces for visualization: {key[0]}")
    payload = (np.asarray(vertices, np.float32) * key[1], np.asarray(faces, np.int64))
    if cache is not None:
        cache[key] = payload
    return payload


def save_mesh_pair(output_stem, dataset, gender, body_model_type, fps, sequence_id,
                   body_faces, gt_body, pred_body, gt_object, pred_object, object_faces,
                   *, pred_tag="pred"):
    gt_mesh = Path(f"{output_stem}_gt_mesh.npz")
    pred_mesh = Path(f"{output_stem}_{pred_tag}_mesh.npz")
    meta = dict(dataset=dataset, gender=gender, body_model_type=body_model_type,
                representation="mesh_v1", fps=fps, sequence_id=str(sequence_id), object_centered=True)
    np.savez_compressed(gt_mesh, vertices=gt_body, faces=body_faces,
                        object_vertices=gt_object, object_faces=object_faces, **meta)
    np.savez_compressed(pred_mesh, vertices=pred_body, faces=body_faces,
                        object_vertices=pred_object, object_faces=object_faces, **meta)
    return gt_mesh, pred_mesh


# ---------------------------------------------------------------------------
# VQ reconstruction
# ---------------------------------------------------------------------------

@torch.no_grad()
def reconstruct_window(codecs, batch, body_models):
    n = int(batch["valid_frames"][0].sum())
    view, anchor = codecs.canonical_view(batch)
    encoded = codecs.encode_view(view)
    decoded = {k: codecs.models[k].decode(encoded[k][0], n) for k in MODALITIES}
    if anchor is None:
        decoded["human"], decoded["object"] = canonicalize(decoded["human"], decoded["object"], codecs.config.dataset)
    else:
        decoded["human"], decoded["object"] = codecs.restore(decoded["human"], decoded["object"], anchor)
    if any(not torch.isfinite(v).all() for v in decoded.values()):
        raise FloatingPointError("Nonfinite VQ reconstruction")
    gender = "male" if int(batch["gender"][0]) else "female"
    dataset = codecs.config.dataset
    gt_human = batch["human"][0, :n].detach().cpu()
    pred_human = decoded["human"].detach().cpu()
    gt_body, body_faces, _ = decode_full(gt_human, dataset, gender, models=body_models)
    pred_body, _, _ = decode_full(pred_human, dataset, gender, models=body_models)
    return {
        "gt_human": gt_human,
        "pred_human": pred_human,
        "gt_object": batch["object"][0, :n].detach().cpu(),
        "pred_object": decoded["object"].detach().cpu(),
        "gt_body": gt_body.astype(np.float32),
        "pred_body": pred_body.astype(np.float32),
        "body_faces": body_faces.astype(np.int64),
        "tokens": {k: encoded[k][0].detach().cpu().numpy().astype(np.int64) for k in MODALITIES},
        "frames": n,
        "fps": float(batch["fps"][0]),
        "gender": gender,
        "body_model_type": DATASET_MODELS[dataset],
        "text": batch["text"][0],
        "dataset": dataset,
    }


def visualize_vq(checkpoint, output, *, split="val", count=4, seed=0, window=120, device="cuda:0",
                 manifest=None, contact_support=None, body_models="data/smplx_models",
                 max_object_faces=8000):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    codecs, saved = load_codecs(checkpoint, device=device)
    dataset_name = codecs.config.dataset
    config = saved.get("config", {})
    manifest = manifest or config.get("manifest")
    contact_support = contact_support or config.get("contact_support") or (
        f"data/parametric_assets/{dataset_name}/contact_support.npz")
    if not manifest:
        raise ValueError("Checkpoint has no manifest; pass --manifest")
    support_hash = digest_file(contact_support)
    if saved.get("support_sha256") and saved["support_sha256"] != support_hash:
        raise ValueError("VQ checkpoint/contact support mismatch")
    dataset = MotionDataset(manifest, split, dataset_name, support_hash, window,
                             contact_support=contact_support, body_models=body_models)
    indices = pick_windows(dataset, count, seed)
    mesh_cache, catalog = {}, []
    for rank, index in enumerate(indices):
        record_index, start, end = dataset.windows[index]
        entry = dataset.records[record_index]
        batch = move_batch(next(iter(DataLoader(dataset, batch_sampler=[[index]]))), device)
        result = reconstruct_window(codecs, batch, body_models)
        local, object_faces = load_object_rest_mesh(entry["object_mesh_path"],
                                                    entry.get("object_mesh_scale", 1.0), mesh_cache)
        gt_object = object_world(local, result["gt_object"].numpy())
        pred_object = object_world(local, result["pred_object"].numpy())
        stem = f"{rank:02d}_{entry['sequence_id']}_f{start}-{end}"
        video = output / f"{stem}.mp4"
        npz = output / f"{stem}.npz"
        title = f"vq  {dataset_name}/{result['body_model_type']}  {entry['sequence_id']}  f{start}-{end}"
        render_side_by_side(video, result["gt_body"], result["pred_body"], result["body_faces"],
                            gt_object, pred_object, object_faces, result["fps"], title, result["text"],
                            "GT mesh", "VQ recon", max_object_faces, seed + rank)
        np.savez_compressed(
            npz,
            human_params=result["pred_human"].numpy(), object=result["pred_object"].numpy(),
            gt_human_params=result["gt_human"].numpy(), gt_object=result["gt_object"].numpy(),
            human_tokens=result["tokens"]["human"], object_tokens=result["tokens"]["object"],
            contact_tokens=result["tokens"]["contact"],
            dataset=dataset_name, sequence_id=str(entry["sequence_id"]), split=split,
            window_start=start, window_end=end, fps=result["fps"], gender=result["gender"],
            body_model_type=result["body_model_type"], text=result["text"],
            checkpoint=str(Path(checkpoint).resolve()), representation="parametric_v1",
            object_mesh_path=str(Path(entry["object_mesh_path"]).resolve()),
            object_mesh_scale=float(entry.get("object_mesh_scale", 1.0)), object_centered=True,
            kind="vq_reconstruction",
        )
        gt_mesh, pred_mesh = save_mesh_pair(
            output / stem, dataset_name, result["gender"], result["body_model_type"], result["fps"],
            entry["sequence_id"], result["body_faces"], result["gt_body"], result["pred_body"],
            gt_object, pred_object, object_faces, pred_tag="recon")
        row = dict(index=rank, window_index=index, sequence_id=entry["sequence_id"], start=start, end=end,
                   fps=result["fps"], body_model_type=result["body_model_type"], text=result["text"],
                   video=str(video.resolve()), npz=str(npz.resolve()),
                   gt_mesh=str(gt_mesh.resolve()), recon_mesh=str(pred_mesh.resolve()))
        catalog.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = dict(kind="vq", checkpoint=str(Path(checkpoint).resolve()), dataset=dataset_name,
                   split=split, count=len(catalog), seed=seed, window=window,
                   body_model_type=DATASET_MODELS[dataset_name], object_centered=True, clips=catalog)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------------------
# Backbone AR generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_window(model, codecs, builder, batch, mode, body_models, *, text=None,
                    seed=42, temperature=1.0, top_k=50, refiner=None, saved=None,
                    checkpoint=None, geometry=None):
    from .sample import complete, output_frame
    from .refinement import check_sampler, load_refiner
    from ..mesh_geometry import load_mesh_asset

    values, tokens = complete(model, codecs, builder, batch, mode, text, seed, temperature, top_k, geometry=geometry)
    if refiner:
        if saved is None or checkpoint is None or geometry is None:
            raise ValueError("Refiner visualization needs checkpoint metadata and BodyGeometry")
        correction, refinement_saved = load_refiner(
            refiner, saved, digest_file(Path(checkpoint) / "metadata.json"), geometry, batch["human"].device)
        check_sampler(refinement_saved, temperature, top_k, bool((text or "").strip()))
        entry_mesh = batch.get("object_mesh_path")
        # Prefer mesh from batch metadata if present; otherwise caller should pass geometry-ready verts.
        mesh_path = entry_mesh[0] if isinstance(entry_mesh, (list, tuple)) else None
        if mesh_path is None:
            raise ValueError("Refiner path requires object_mesh_path on the batch")
        mesh, _ = load_mesh_asset(str(Path(mesh_path).resolve()))
        scale = float(batch.get("object_mesh_scale", [1.0])[0]) if "object_mesh_scale" in batch else 1.0
        vertices = torch.tensor(mesh * scale, device=batch["human"].device, dtype=torch.float32)
        values, _ = correction(values, mode, batch["object_bps"][0], batch["gender"][0],
                               float(batch["fps"][0]), geometry, vertices)
        if mode == "101":
            from .hand_lock import lock_prediction
            values = lock_prediction(values, batch, geometry)

    n = int(batch["valid_frames"][0].sum())
    gender = "male" if int(batch["gender"][0]) else "female"
    dataset = codecs.config.dataset
    reference = batch
    if output_frame(codecs, mode) == "human_canonical":
        reference, _ = codecs.canonical_view(batch)
    gt_human = reference["human"][0, :n].detach().cpu()
    pred_human = values["human"].detach().cpu()
    gt_object = reference["object"][0, :n].detach().cpu()
    pred_object = values["object"].detach().cpu()
    gt_body, body_faces, _ = decode_full(gt_human, dataset, gender, models=body_models)
    pred_body, _, _ = decode_full(pred_human, dataset, gender, models=body_models)
    return {
        "gt_human": gt_human,
        "pred_human": pred_human,
        "gt_object": gt_object,
        "pred_object": pred_object,
        "gt_body": gt_body.astype(np.float32),
        "pred_body": pred_body.astype(np.float32),
        "body_faces": body_faces.astype(np.int64),
        "tokens": {k: np.asarray(tokens[k], np.int64) for k in MODALITIES},
        "frames": n,
        "fps": float(batch["fps"][0]),
        "gender": gender,
        "body_model_type": DATASET_MODELS[dataset],
        "text": batch["text"][0] if text is None else text,
        "dataset": dataset,
        "mode": mode,
    }


def visualize_backbone(checkpoint, output, *, task=None, mode=None, split="val", count=4, seed=0,
                       window=120, device="cuda:0", dtype="bfloat16", temperature=1.0, top_k=50,
                       text_conditioned=None, text=None, manifest=None, contact_support=None,
                       body_models="data/smplx_models", max_object_faces=8000, refiner=None):
    from .checkpoint import codec_path, load_run
    from .body import BodyGeometry

    if task and mode and TASKS[task] != mode:
        raise ValueError("--task and --mode disagree")
    if not task and not mode:
        raise ValueError("Specify --task or --mode for backbone visualization")
    if task:
        mode = TASKS[task]
        if task == "human_to_object":
            if text or text_conditioned:
                raise ValueError("human-to-object does not use text")
            text = ""
            text_conditioned = False
        elif task == "text_to_hoi" and text is None and text_conditioned is None:
            text_conditioned = True
    task_name = TASK_OF_MODE[mode]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device_t = torch.device(device)
    model, builder, saved = load_run(checkpoint, device, dtype)
    dataset_name = saved["config"]["dataset"]
    support = contact_support or saved["config"]["contact_support"]
    if digest_file(support) != saved["support_sha256"]:
        raise ValueError("Contact surface support changed")
    manifest = manifest or saved["config"].get("manifest")
    if not manifest:
        raise ValueError("Checkpoint has no manifest; pass --manifest")
    codecs, _ = load_codecs(codec_path(checkpoint), dataset_name, saved["support_sha256"], device)
    geometry = BodyGeometry(dataset_name, support, body_models).to(device_t)
    dataset = MotionDataset(manifest, split, dataset_name, geometry.support_hash, window,
                             contact_support=support, body_models=body_models)
    indices = pick_windows(dataset, count, seed)
    mesh_cache, catalog = {}, []
    for rank, index in enumerate(indices):
        record_index, start, end = dataset.windows[index]
        entry = dataset.records[record_index]
        batch = move_batch(next(iter(DataLoader(dataset, batch_sampler=[[index]]))), device_t)
        prompt = text
        if prompt is None:
            prompt = batch["text"][0] if text_conditioned else ""
            if text_conditioned and not str(prompt).strip():
                raise ValueError(f"Missing text condition for {entry['sequence_id']}")
        if refiner:
            batch["object_mesh_path"] = [str(Path(entry["object_mesh_path"]).resolve())]
            batch["object_mesh_scale"] = [float(entry.get("object_mesh_scale", 1.0))]
        result = generate_window(
            model, codecs, builder, batch, mode, body_models, text=prompt, seed=seed + rank,
            temperature=temperature, top_k=top_k, refiner=refiner, saved=saved,
            checkpoint=checkpoint, geometry=geometry)
        local, object_faces = load_object_rest_mesh(entry["object_mesh_path"],
                                                    entry.get("object_mesh_scale", 1.0), mesh_cache)
        gt_object = object_world(local, result["gt_object"].numpy())
        pred_object = object_world(local, result["pred_object"].numpy())
        stem = f"{rank:02d}_{entry['sequence_id']}_{task_name}_f{start}-{end}"
        video = output / f"{stem}.mp4"
        npz = output / f"{stem}.npz"
        title = (f"backbone/{task_name}  {dataset_name}/{result['body_model_type']}  "
                 f"{entry['sequence_id']}  f{start}-{end}")
        render_side_by_side(video, result["gt_body"], result["pred_body"], result["body_faces"],
                            gt_object, pred_object, object_faces, result["fps"], title, result["text"],
                            "GT mesh", f"backbone {task_name}", max_object_faces, seed + rank)
        np.savez_compressed(
            npz,
            human_params=result["pred_human"].numpy(), object=result["pred_object"].numpy(),
            gt_human_params=result["gt_human"].numpy(), gt_object=result["gt_object"].numpy(),
            human_tokens=result["tokens"]["human"], object_tokens=result["tokens"]["object"],
            contact_tokens=result["tokens"]["contact"],
            dataset=dataset_name, sequence_id=str(entry["sequence_id"]), split=split,
            window_start=start, window_end=end, fps=result["fps"], gender=result["gender"],
            body_model_type=result["body_model_type"], text=result["text"], mode=mode, task=task_name,
            checkpoint=str(Path(checkpoint).resolve()), representation="parametric_v1",
            object_mesh_path=str(Path(entry["object_mesh_path"]).resolve()),
            object_mesh_scale=float(entry.get("object_mesh_scale", 1.0)), object_centered=True,
            temperature=temperature, top_k=top_k, seed=seed + rank, kind="backbone_sample",
        )
        gt_mesh, pred_mesh = save_mesh_pair(
            output / stem, dataset_name, result["gender"], result["body_model_type"], result["fps"],
            entry["sequence_id"], result["body_faces"], result["gt_body"], result["pred_body"],
            gt_object, pred_object, object_faces)
        row = dict(index=rank, window_index=index, sequence_id=entry["sequence_id"], start=start, end=end,
                   task=task_name, mode=mode, fps=result["fps"], body_model_type=result["body_model_type"],
                   text=result["text"], video=str(video.resolve()), npz=str(npz.resolve()),
                   gt_mesh=str(gt_mesh.resolve()), pred_mesh=str(pred_mesh.resolve()))
        catalog.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = dict(kind="backbone", checkpoint=str(Path(checkpoint).resolve()), dataset=dataset_name,
                   split=split, count=len(catalog), seed=seed, window=window, task=task_name, mode=mode,
                   body_model_type=DATASET_MODELS[dataset_name], object_centered=True, clips=catalog)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _detect_kind(checkpoint):
    path = Path(checkpoint)
    if path.is_dir() and (path / "metadata.json").is_file():
        return "backbone"
    if path.is_file() and path.suffix == ".pt":
        return "vq"
    raise ValueError(f"Cannot detect checkpoint kind for {checkpoint}")


def _add_shared_args(parser):
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="val", choices=("val", "test", "train"))
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest")
    parser.add_argument("--contact-support")
    parser.add_argument("--body-models", default="data/smplx_models")
    parser.add_argument("--max-object-faces", type=int, default=8000)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)

    vq = sub.add_parser("vq", help="VQ-VAE encode/decode reconstruction visualization")
    _add_shared_args(vq)

    bb = sub.add_parser("backbone", help="AR backbone sample visualization")
    _add_shared_args(bb)
    bb.add_argument("--task", choices=tuple(TASKS))
    bb.add_argument("--mode", choices=MODES)
    bb.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    bb.add_argument("--temperature", type=float, default=1.0)
    bb.add_argument("--top-k", type=int, default=50)
    bb.add_argument("--text-conditioned", action="store_true")
    bb.add_argument("--text")
    bb.add_argument("--refiner", help="Optional continuous refiner best.pt")

    auto = sub.add_parser("auto", help="Detect VQ .pt vs backbone checkpoint directory")
    _add_shared_args(auto)
    auto.add_argument("--task", choices=tuple(TASKS))
    auto.add_argument("--mode", choices=MODES)
    auto.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    auto.add_argument("--temperature", type=float, default=1.0)
    auto.add_argument("--top-k", type=int, default=50)
    auto.add_argument("--text-conditioned", action="store_true")
    auto.add_argument("--text")
    auto.add_argument("--refiner")

    args = parser.parse_args(argv)
    if args.count < 1 or args.window < 1 or args.max_object_faces < 32:
        parser.error("count/window/max-object-faces must be positive")
    torch.set_num_threads(4)

    kind = args.kind if args.kind != "auto" else _detect_kind(args.checkpoint)
    payload = {k: v for k, v in vars(args).items() if k != "kind"}
    if kind == "vq":
        for key in ("task", "mode", "dtype", "temperature", "top_k", "text_conditioned", "text", "refiner"):
            payload.pop(key, None)
        summary = visualize_vq(**payload)
    elif kind == "backbone":
        summary = visualize_backbone(**payload)
    else:
        raise ValueError(f"Unknown visualization kind: {kind}")
    print(json.dumps({"kind": summary["kind"], "output": args.output, "clips": len(summary["clips"]),
                      "body_model_type": summary["body_model_type"]}, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
