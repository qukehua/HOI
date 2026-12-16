"""Single-rollout object-to-human benchmark using the native Token-AR scorer."""
import hashlib
import json

import numpy as np
import torch

from tokenar_hoi.geometry import rotation6d_to_matrix
from tokenar_hoi.runtime import write_json
from tokenar_hoi.token_ar import MODALITIES
from tokenar_hoi.token_ar.body import BodyGeometry, digest_file
from tokenar_hoi.token_ar.canonical import restore_scene, to_canonical
from tokenar_hoi.token_ar.data import MotionDataset
from tokenar_hoi.token_ar.evaluation_protocol import (
    MODE_DESCRIPTIONS, OMOMO_PROTOCOL, aggregate_reports, fingerprint, frame_plan,
    protocol_options, window_selection,
)
from tokenar_hoi.token_ar.metrics import generation_metrics, human_joint_features, reconstruction
from tokenar_hoi.token_ar.tasks import build_task_summary, report_key
from .data import HANDS, WINDOW, local_pose, mesh, object_features, padded, padding_mask, signature
from .model import condition_mask, load, load_stage


def lock_hands(hands, obj, tree):
    """Upstream 3 cm hand processing. Keep the first grasp fixed in object space."""
    rotation = rotation6d_to_matrix(obj[:, 3:])
    local = (hands - obj[:, None, :3]) @ rotation
    contact = tree.query(local.numpy())[0] < .03
    for side in range(2):
        hits = np.flatnonzero(contact[:, side])
        if len(hits):
            first = hits[0]
            local[first:, side] = local[first, side].clone()
    return local @ rotation.transpose(1, 2) + obj[:, None, :3]


def fix_tail(body, hands):
    # The official --add_hand_processing freezes a static tail. Never index padding.
    for t in range(max(1, len(body) - 6), len(body) - 1):
        if ((hands[t] - hands[t - 1]).abs() < .001).all(-1).any():
            body[t:] = body[t - 1].clone()
            break


def sample(models, observations, stats, args):
    """The samplers receive only object trajectories, meshes and valid lengths."""
    hand_model, body_model = models
    lengths = torch.tensor([len(o) for o, _ in observations], device=args.device)
    mask = padding_mask(lengths)
    cond = torch.stack([padded(object_features(o, surface, args.workers))
                        for o, surface in observations]).to(args.device)
    hands = hand_model.sample(torch.zeros_like(cond[..., :6]), cond, padding_mask=mask).cpu()
    if not args.no_hand_processing:
        lo, span = stats["lo"][HANDS], stats["span"][HANDS]
        for i, (obj, (_, tree)) in enumerate(observations):
            valid = hands[i, :len(obj)]
            pos = (lo + .5 * (valid + 1) * span).reshape(-1, 2, 3)
            valid[:] = 2 * (lock_hands(pos, obj, tree).flatten(1) - lo) / span - 1
    x = torch.zeros(len(hands), WINDOW, 204)
    x[..., HANDS] = hands
    x = x.to(args.device)
    bodies = body_model.sample(x, condition_mask(x), padding_mask=mask).cpu()
    if not args.no_hand_processing:
        for i, (obj, _) in enumerate(observations):
            fix_tail(bodies[i, :len(obj)], hands[i, :len(obj)].reshape(-1, 2, 3))
    return bodies


def decode(body, obj, anchor, gender, geometry, stats):
    """Recover SMPL-X from predicted pelvis and global rotations, never GT poses/betas."""
    name = "male" if gender else "female"
    beta = stats["betas"][name].expand(len(obj), -1)
    pelvis = stats["lo"][:3] + .5 * (body[:, :3] + 1) * stats["span"][:3]
    trans = pelvis - geometry.layers[name].root_rest(beta)
    fingers = body.new_tensor([1, 0, 0, 0, 1, 0]).repeat(len(obj), 30)
    human = torch.cat((beta, local_pose(body[:, 72:]), fingers, trans), 1)
    return restore_scene(human, obj, anchor, "omomo")[0]


@torch.no_grad()
def evaluate(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    stats = load(args.cache / "stats.pt")
    geometry = BodyGeometry("omomo", args.support, args.body_models)
    source = stats["source"]
    if any(source[k] != v for k, v in signature(args, geometry).items()):
        raise ValueError("Evaluation data/assets disagree with the training cache")
    first, cfg1 = load_stage(args.stage1, 1, args.device, stats)
    second, cfg2 = load_stage(args.stage2, 2, args.device, stats)
    data = MotionDataset(args.manifest, args.split, "omomo", geometry.support_hash, WINDOW,
                         include_geometry=False, contact_support=args.support, body_models=args.body_models)
    protocol = protocol_options(eval_fps=args.eval_fps)
    fps = args.eval_fps or 0.
    protocol["object_to_human"] = dict(version=OMOMO_PROTOCOL, evaluation_joints=24, eval_fps=fps,
                                       aggregation="macro_mean_per_window", joint_error_unit="cm")
    coverage = frame_plan(data.records, fps)
    plan = frame_plan(data.records, protocol["eval_fps"]) if args.eval_fps is None else coverage
    total = min(args.limit or len(data), len(data))
    args.output.mkdir(parents=True)
    reports, ids, generated, reference = [], [], [], []
    digest = hashlib.sha256()
    mesh_hashes = {}
    with (args.output / "per_clip.jsonl").open("w", encoding="utf-8") as stream:
        for base in range(0, total, args.batch_size):
            observations, windows = [], []
            for index in range(base, min(total, base + args.batch_size)):
                record, start, end = data.windows[index]
                scoring, frame_ids = window_selection(coverage[record], start, end)
                if not len(scoring):
                    continue
                ids.extend(frame_ids)
                selected, _ = window_selection(plan[record], start, end)
                item = data[index]
                path, scale = item["object_mesh_path"], item["object_mesh_scale"]
                if path not in mesh_hashes:
                    mesh_hashes[path] = digest_file(path)
                digest.update(fingerprint([mesh_hashes[path], scale]).encode())
                for key in MODALITIES:
                    digest.update(item[key][scoring].numpy().astype("<f4").tobytes())
                n = end - start
                _, obj, anchor = to_canonical(item["human"][:n], item["object"][:n], "omomo")
                observations.append((obj, mesh(path, scale)))
                windows.append((item, anchor, scoring, selected))
            if not windows:
                continue
            torch.manual_seed(args.seed + base * 1009 + 17)
            bodies = sample((first, second), observations, stats, args)
            for body, (obj, (vertices, _)), (item, anchor, scoring, selected) in zip(bodies, observations, windows):
                n = len(obj)
                pred = decode(body[:n], obj, anchor, item["gender"], geometry, stats)
                target = {k: item[k][None, :n] for k in ("human", "object", "valid_frames")}
                target["gender"] = item["gender"][None]
                states = dict(human=pred[None], object=target["object"])
                report = reconstruction(states, target, geometry, "101", vertices, frame_indices=scoring)
                report.update(mode="101", condition="without_text", task="object_to_human",
                              coordinate_frame="native", text_condition=False, refined=False,
                              mode_description=MODE_DESCRIPTIONS["101"], sequence_id=item["sequence_id"],
                              window_start=item["window_start"], input_frames=n,
                              selected_local_indices=scoring.tolist())
                reports.append(report)
                stream.write(json.dumps(report, allow_nan=False) + "\n")
                if len(selected):
                    for values, bag in ((states, generated), (target, reference)):
                        joints = geometry(values["human"][:, selected], target["gender"])[1][0]
                        bag.append(human_joint_features(joints.numpy()))
            stream.flush()
            print(f"Evaluated {len(reports)} windows ({len(ids)} frames)", flush=True)
    metrics, primary, micro = aggregate_reports(reports)
    key = report_key("101", "without_text")
    tasks = build_task_summary({key: dict(primary=primary, micro=micro, windows=len(reports), frames=len(ids))})
    summary = dict(dataset="omomo", split=args.split, sampler="omomo_ddpm", stage1=cfg1, stage2=cfg2,
                   training_data=source, seed=args.seed, batch_size=args.batch_size, window=WINDOW,
                   hand_processing=not args.no_hand_processing, shape="train_mean_by_gender",
                   limit_windows=args.limit, evaluated_frames=len(ids), evaluation_frames_sha256=fingerprint(sorted(ids)),
                   reference_values_sha256=digest.hexdigest(), support_sha256=geometry.support_hash,
                   protocol=protocol, metrics={key: metrics}, reconstruction={key: primary},
                   contact_micro={key: micro}, tasks=tasks, generation={})
    if generated:
        scores = generation_metrics(np.concatenate(generated), np.concatenate(reference),
                                    np.load(args.cache / "reference.npy"))
        scores.update(feature_kind="human_joints", mode_description=MODE_DESCRIPTIONS["101"], coordinate_frame="native")
        summary["generation"][key] = scores
        summary["reference_train_frames_sha256"] = stats["train_hash"]
    write_json(args.output / "summary.json", summary)
    print(json.dumps(tasks["object_to_human"], indent=2))
