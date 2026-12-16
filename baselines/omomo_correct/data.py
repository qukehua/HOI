"""OMOMO features for the corrected parametric records. All geometry is in metres."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from tokenar_hoi.data import read_manifest
from tokenar_hoi.geometry import SMPL_PARENTS, matrix_to_rotation6d, rotation6d_to_matrix
from tokenar_hoi.mesh_geometry import load_mesh_asset
from tokenar_hoi.runtime import save_checkpoint
from tokenar_hoi.token_ar.body import BodyGeometry, digest_file, split_human
from tokenar_hoi.token_ar.canonical import to_canonical
from tokenar_hoi.token_ar.data import load_record
from tokenar_hoi.token_ar.evaluation_protocol import fingerprint, frame_plan
from tokenar_hoi.token_ar.metrics import OMOMO_JOINTS, human_joint_features

WINDOW = 120
STRIDE = 60
BASIS = Path(__file__).resolve().parents[2] / "external/omomo_release/manip/data/bps.pt"
HANDS = slice(66, 72)


@lru_cache(maxsize=1)
def basis():
    return torch.load(BASIS, map_location="cpu", weights_only=True)["obj"].reshape(1024, 3).numpy()


@lru_cache(maxsize=32)
def mesh(path, scale):
    vertices = load_mesh_asset(str(Path(path).resolve()))[0] * scale
    return vertices, cKDTree(vertices)


def object_features(obj, surface, workers=1):
    """OMOMO's 1024 world-oriented BPS deltas about the moving mesh centroid."""
    vertices, tree = surface
    rotation = rotation6d_to_matrix(obj[:, 3:]).numpy()
    center = vertices.mean(0)
    local = center + basis() @ rotation
    nearest = tree.query(local, workers=workers)[1]
    delta = (vertices[nearest] - local) @ rotation.transpose(0, 2, 1)
    com = obj[:, :3].numpy() + rotation @ center
    return torch.from_numpy(np.column_stack((com, delta.reshape(len(obj), -1))).astype(np.float32))


def global_pose(local):
    rotations = [local[:, 0]]
    for i, parent in enumerate(SMPL_PARENTS[1:], 1):
        rotations.append(rotations[parent] @ local[:, i])
    return matrix_to_rotation6d(torch.stack(rotations, 1)).flatten(1)


def local_pose(global6):
    rotation = rotation6d_to_matrix(global6.reshape(-1, 22, 6))
    relative = rotation[:, SMPL_PARENTS[1:]].transpose(-1, -2) @ rotation[:, 1:]
    return matrix_to_rotation6d(torch.cat((rotation[:, :1], relative), 1)).flatten(1)


def training_records(manifest):
    rows = read_manifest(manifest)
    if {r["dataset"] for r in rows} != {"omomo"}:
        raise ValueError("Expected an OMOMO-only manifest")
    return [r for r in rows if r["split"] == "train"]


def signature(args, geometry):
    return dict(format="omomo_correct_v1", manifest=digest_file(args.manifest),
                support=geometry.support_hash, basis=digest_file(BASIS),
                bodies={g: layer.asset_hash for g, layer in geometry.layers.items()},
                window=WINDOW, stride=STRIDE)


@torch.no_grad()
def prepare(args):
    """Stream training records once. Do not keep the full contact dataset in RAM."""
    rows = training_records(args.manifest)
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("Empty training split")
    geometry = BodyGeometry("omomo", args.support, args.body_models)
    source = signature(args, geometry)
    source["limit_train_sequences"] = args.limit
    plan = frame_plan(rows, 10.)
    metadata = args.cache / "source.pt"
    if args.resume:
        if torch.load(metadata, map_location="cpu", weights_only=True) != source:
            raise ValueError("Cannot reuse windows from different training data")
    else:
        args.cache.mkdir(parents=True, exist_ok=False)
        save_checkpoint(metadata, source)
    lo, hi = torch.full((72,), torch.inf), torch.full((72,), -torch.inf)
    shapes = {"male": [], "female": []}
    train_features, ids = [], []
    count = 0
    for i, (row, frames) in enumerate(zip(rows, plan)):
        r = load_record(row["path"], "omomo", geometry.support_hash)
        gender = str(r["gender"])
        if str(r["body_model_sha256"]) != geometry.layers[gender].asset_hash:
            raise ValueError(f"Body model mismatch in {row['sequence_id']}")
        human = torch.as_tensor(r["human_params"], dtype=torch.float32)
        obj = torch.as_tensor(r["object"], dtype=torch.float32)
        surface = mesh(row.get("object_mesh_path") or str(r["object_mesh_path"]),
                       float(row.get("object_mesh_scale", r.get("object_mesh_scale", 1.))))
        shapes[gender].append(split_human(human, "omomo")[0].mean(0))
        gender_id = torch.tensor([int(gender == "male")])
        # Native 10 Hz reference for the benchmark's auxiliary distribution scores.
        selected = frames["indices"]
        if len(selected):
            joints = geometry(human[None, selected], gender_id)[1][0]
            train_features.append(human_joint_features(joints.numpy()))
            ids.extend(frames["frame_ids"].values())
        for start in range(0, len(human), STRIDE):
            dest = args.cache / f"{count}.npy"
            count += 1
            if args.resume and dest.exists():
                pos = torch.from_numpy(np.load(dest, mmap_mode="r")[:, :72].copy())
                lo = torch.minimum(lo, pos.amin(0))
                hi = torch.maximum(hi, pos.amax(0))
                continue
            sl = slice(start, start + WINDOW)
            h, o, _ = to_canonical(human[sl], obj[sl], "omomo")
            pos = geometry(h[None], gender_id)[1][0, :, OMOMO_JOINTS].flatten(1)
            pose = split_human(h, "omomo")[1][:, :22]
            rotations = global_pose(rotation6d_to_matrix(pose))
            lo = torch.minimum(lo, pos.amin(0))
            hi = torch.maximum(hi, pos.amax(0))
            condition = object_features(o, surface, args.workers)
            partial = dest.with_suffix(".partial.npy")
            np.save(partial, torch.cat((pos, rotations, condition), 1).numpy())
            partial.replace(dest)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"Prepared {i+1}/{len(rows)} sequences, {count} windows", flush=True)
    # A small debug subset can omit one gender.
    mean = torch.stack(shapes["female"] + shapes["male"]).mean(0)
    betas = {g: torch.stack(values).mean(0) if values else mean for g, values in shapes.items()}
    np.save(args.cache / "reference.npy", np.concatenate(train_features))
    save_checkpoint(args.cache / "stats.pt", dict(source=source, count=count, lo=lo,
                    span=(hi - lo).clamp_min(1e-6), betas=betas, train_hash=fingerprint(sorted(ids))))


def padded(values):
    return torch.nn.functional.pad(values, (0, 0, 0, WINDOW - len(values)))


def padding_mask(lengths):
    # Time step zero is the diffusion noise token.
    return torch.arange(WINDOW + 1, device=lengths.device)[None, None, :] <= lengths[:, None, None]


class TrainingWindows(torch.utils.data.Dataset):
    def __init__(self, cache, stats, stage):
        self.cache, self.stats, self.stage = cache, stats, stage

    def __len__(self):
        return self.stats["count"]

    def __getitem__(self, index):
        data = np.load(self.cache / f"{index}.npy", mmap_mode="r")
        width = 204 if self.stage == 2 else data.shape[1]
        x = torch.from_numpy(data[:, :width].copy())
        x[:, :72] = 2 * (x[:, :72] - self.stats["lo"]) / self.stats["span"] - 1
        if self.stage == 1:
            x = torch.cat((x[:, HANDS], x[:, 204:]), 1)
        return padded(x), len(x)
