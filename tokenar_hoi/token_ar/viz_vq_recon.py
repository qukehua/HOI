"""Sample val windows, VQ-reconstruct with best.pt, and write SMPL-H/X + object mesh videos.

Example:
  python -m tokenar_hoi.token_ar.viz_vq_recon \\
    --checkpoint runs/token_ar/behave/vq_correct/best.pt \\
    --output runs/vis/behave_vq_val_mesh --count 4 --device cuda:0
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
from . import MODALITIES
from .body import decode_full, digest_file
from .codecs import canonicalize, load_codecs
from .data import MotionDataset
from .interact_convert import load_object_vertices


def _pick_windows(dataset, count, seed):
    """One window per unique sequence_id, deterministic under seed."""
    rng = np.random.default_rng(seed)
    by_seq = {}
    for index, (record_index, start, end) in enumerate(dataset.windows):
        seq = str(dataset.records[record_index]["sequence_id"])
        by_seq.setdefault(seq, []).append(index)
    sequences = sorted(by_seq)
    if not sequences:
        raise ValueError("No val windows")
    chosen = list(sequences) if count >= len(sequences) else list(rng.choice(sequences, size=count, replace=False))
    chosen.sort()
    return [int(by_seq[seq][int(rng.integers(len(by_seq[seq])))]) for seq in chosen]


def _object_world(vertices_local, pose):
    """Object-local vertices -> world using transl + rotation6d (first two rows)."""
    pose = np.asarray(pose, np.float32)
    points = np.asarray(vertices_local, np.float32)
    rotation = rotation6d_to_matrix(torch.as_tensor(pose[:, 3:])).numpy().astype(np.float32)
    return points @ np.transpose(rotation, (0, 2, 1)) + pose[:, None, :3]


def _camera_basis(points):
    center = points.mean(0)
    radius = float(np.linalg.norm(points - center, axis=-1).max())
    radius = max(radius, 0.25)
    forward = np.asarray([1.0, 0.35, 1.0], np.float32)
    forward /= np.linalg.norm(forward)
    world_up = np.asarray([0.0, 1.0, 0.0], np.float32)
    right = np.cross(world_up, forward)
    right /= max(np.linalg.norm(right), 1e-6)
    up = np.cross(forward, right)
    # Camera looks along +forward; depth increases away from camera.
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


def _draw_mesh_panel(draw, body_v, body_f, object_v, object_f, center, radius, axes, origin, size,
                     body_color, object_color, light):
    x0, y0 = origin
    w, h = size
    draw.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], outline=(70, 70, 70), width=1)
    parts = []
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
        # Back-face cull against camera forward (+axes[2]).
        visible = normals @ axes[2] < 0
        faces = faces[visible]
        normals = normals[visible]
        if not len(faces):
            continue
        centroid_depth = depth[faces].mean(axis=1)
        order = np.argsort(centroid_depth)  # far to near
        for index in order:
            face = faces[index]
            poly = [(x0 + xy[face[0], 0], y0 + xy[face[0], 1]),
                    (x0 + xy[face[1], 0], y0 + xy[face[1], 1]),
                    (x0 + xy[face[2], 0], y0 + xy[face[2], 1])]
            draw.polygon(poly, fill=_shade(normals[index], light, color))


def _render_video(path, gt_body, recon_body, body_faces, gt_object, recon_object, object_faces,
                  fps, title, caption, max_object_faces, seed):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = len(gt_body)
    width, height = 1280, 720
    panel = (620, 620)
    left_origin = (10, 70)
    right_origin = (650, 70)
    body_faces = np.asarray(body_faces, np.int64)
    object_faces_full = None if object_faces is None else np.asarray(object_faces, np.int64)
    object_faces_draw = None if object_faces_full is None else _limit_faces(object_faces_full, max_object_faces, seed)
    all_pts = [gt_body.reshape(-1, 3), recon_body.reshape(-1, 3)]
    if gt_object is not None:
        all_pts.append(gt_object.reshape(-1, 3))
    if recon_object is not None:
        all_pts.append(recon_object.reshape(-1, 3))
    center, radius, axes = _camera_basis(np.concatenate(all_pts, 0))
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
            draw.text((left_origin[0] + 8, left_origin[1] - 22), "GT mesh", fill=(120, 200, 255), font=small)
            draw.text((right_origin[0] + 8, right_origin[1] - 22), "VQ recon mesh", fill=(255, 170, 110), font=small)
            _draw_mesh_panel(draw, gt_body[t], body_faces,
                             None if gt_object is None else gt_object[t], object_faces_draw,
                             center, radius, axes, left_origin, panel, (170, 205, 235), (120, 170, 120), light)
            _draw_mesh_panel(draw, recon_body[t], body_faces,
                             None if recon_object is None else recon_object[t], object_faces_draw,
                             center, radius, axes, right_origin, panel, (235, 185, 140), (120, 170, 120), light)
            draw.text((16, height - 28), f"frame {t + 1}/{frames}", fill=(140, 140, 140), font=small)
            writer.append_data(np.asarray(image))
    finally:
        writer.close()
    return str(path.resolve())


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
    recon_human = decoded["human"].detach().cpu()
    gt_body, body_faces, gt_joints = decode_full(gt_human, dataset, gender, models=body_models)
    recon_body, _, recon_joints = decode_full(recon_human, dataset, gender, models=body_models)
    return {
        "gt_human": gt_human,
        "recon_human": recon_human,
        "gt_object": batch["object"][0, :n].detach().cpu(),
        "recon_object": decoded["object"].detach().cpu(),
        "gt_body_vertices": gt_body.astype(np.float32),
        "recon_body_vertices": recon_body.astype(np.float32),
        "body_faces": body_faces.astype(np.int64),
        "gt_joints": gt_joints.astype(np.float32),
        "recon_joints": recon_joints.astype(np.float32),
        "tokens": {k: encoded[k][0].detach().cpu().numpy().astype(np.int64) for k in MODALITIES},
        "frames": n,
        "fps": float(batch["fps"][0]),
        "gender": gender,
        "body_model_type": DATASET_MODELS[dataset],
        "text": batch["text"][0],
    }


def visualize(checkpoint, output, *, split="val", count=4, seed=0, window=120, device="cuda:0",
              manifest=None, contact_support=None, body_models="data/smplx_models",
              max_object_faces=12000):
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
    indices = _pick_windows(dataset, count, seed)
    mesh_cache = {}
    catalog = []
    for rank, index in enumerate(indices):
        record_index, start, end = dataset.windows[index]
        entry = dataset.records[record_index]
        batch = move_batch(next(iter(DataLoader(dataset, batch_sampler=[[index]]))), device)
        result = reconstruct_window(codecs, batch, body_models)
        mesh_key = (str(Path(entry["object_mesh_path"]).resolve()), float(entry.get("object_mesh_scale", 1.0)))
        if mesh_key not in mesh_cache:
            vertices, faces = load_object_vertices(mesh_key[0])
            if faces is None:
                raise ValueError(f"Object mesh needs faces for mesh video: {mesh_key[0]}")
            mesh_cache[mesh_key] = (np.asarray(vertices, np.float32) * mesh_key[1], np.asarray(faces, np.int64))
        local_vertices, object_faces = mesh_cache[mesh_key]
        gt_object = _object_world(local_vertices, result["gt_object"].numpy())
        recon_object = _object_world(local_vertices, result["recon_object"].numpy())
        stem = f"{rank:02d}_{entry['sequence_id']}_f{start}-{end}"
        video = output / f"{stem}.mp4"
        npz = output / f"{stem}.npz"
        gt_mesh = output / f"{stem}_gt_mesh.npz"
        recon_mesh = output / f"{stem}_recon_mesh.npz"
        title = (f"{dataset_name}/{result['body_model_type']}  "
                 f"{entry['sequence_id']}  frames {start}-{end}")
        _render_video(video, result["gt_body_vertices"], result["recon_body_vertices"], result["body_faces"],
                      gt_object, recon_object, object_faces, result["fps"], title, result["text"],
                      max_object_faces, seed + rank)
        np.savez_compressed(
            npz,
            human_params=result["recon_human"].numpy(),
            object=result["recon_object"].numpy(),
            gt_human_params=result["gt_human"].numpy(),
            gt_object=result["gt_object"].numpy(),
            human_tokens=result["tokens"]["human"],
            object_tokens=result["tokens"]["object"],
            contact_tokens=result["tokens"]["contact"],
            dataset=dataset_name, sequence_id=str(entry["sequence_id"]),
            split=split, window_start=start, window_end=end, fps=result["fps"],
            gender=result["gender"], body_model_type=result["body_model_type"],
            text=result["text"], checkpoint=str(Path(checkpoint).resolve()),
            representation="parametric_v1",
            object_mesh_path=mesh_key[0], object_mesh_scale=mesh_key[1],
        )
        np.savez_compressed(
            gt_mesh,
            vertices=result["gt_body_vertices"], faces=result["body_faces"],
            object_vertices=gt_object, object_faces=object_faces,
            dataset=dataset_name, gender=result["gender"],
            body_model_type=result["body_model_type"], representation="mesh_v1",
            fps=result["fps"], sequence_id=str(entry["sequence_id"]),
        )
        np.savez_compressed(
            recon_mesh,
            vertices=result["recon_body_vertices"], faces=result["body_faces"],
            object_vertices=recon_object, object_faces=object_faces,
            dataset=dataset_name, gender=result["gender"],
            body_model_type=result["body_model_type"], representation="mesh_v1",
            fps=result["fps"], sequence_id=str(entry["sequence_id"]),
        )
        row = dict(index=rank, window_index=index, sequence_id=entry["sequence_id"], start=start, end=end,
                   fps=result["fps"], body_model_type=result["body_model_type"], text=result["text"],
                   video=str(video.resolve()), npz=str(npz.resolve()),
                   gt_mesh=str(gt_mesh.resolve()), recon_mesh=str(recon_mesh.resolve()))
        catalog.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = dict(checkpoint=str(Path(checkpoint).resolve()), dataset=dataset_name, split=split,
                   count=len(catalog), seed=seed, window=window, body_model_type=DATASET_MODELS[dataset_name],
                   clips=catalog)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="VQ best.pt / last.pt")
    parser.add_argument("--output", required=True, help="Output directory for mp4/npz/summary.json")
    parser.add_argument("--split", default="val", choices=("val", "test", "train"))
    parser.add_argument("--count", type=int, default=4, help="Number of unique sequences")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest")
    parser.add_argument("--contact-support")
    parser.add_argument("--body-models", default="data/smplx_models")
    parser.add_argument("--max-object-faces", type=int, default=12000,
                        help="Cap object faces used for video shading; full mesh is still saved in *_mesh.npz")
    args = parser.parse_args()
    if args.count < 1 or args.window < 1 or args.max_object_faces < 32:
        parser.error("count/window/max-object-faces must be positive")
    torch.set_num_threads(4)
    summary = visualize(**vars(args))
    print(json.dumps({"output": args.output, "clips": len(summary["clips"]),
                      "body_model_type": summary["body_model_type"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
