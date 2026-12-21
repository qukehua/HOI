"""Autoregressively complete missing H/O/C modalities, then decode motion VQ tokens."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import read_manifest
from ..mesh_geometry import load_mesh_asset
from ..runtime import move_batch
from . import ARCHITECTURE, MODALITIES, MODES
from .tasks import TASKS
from .body import BodyGeometry, digest_file, standard_parameters
from .checkpoint import codec_path, load_run
from .canonical import restore_scene
from .vae.codecs import canonicalize, load_codecs
from .contact_offset import CONTACT_CAP, contact_active, contact_decode_threshold
from .data import MotionDataset, load_record
from .hand_lock import LOCK_METRES, lock_hands
from .refinement import check_sampler, load_refiner


def output_frame(codecs, mode):
    if codecs.config.canonical_scene and mode == "111":
        return "human_canonical"
    return "native"


@torch.no_grad()
def generation_prompt(codecs, builder, batch, mode, text=None):
    if mode not in MODES or len(batch["valid_frames"]) != 1:
        raise ValueError("Sampling expects one window and a valid H/O/C mask")
    n = int(batch["valid_frames"][0].sum())
    token_count = (n + codecs.config.stride - 1) // codecs.config.stride
    # Text-to-HOI has no observed human motion. The decoder already outputs in its training frame.
    # For object-to-human, encode the observed object in the GT human's first-frame coordinates.
    view, anchor = (batch, None) if mode == "111" else codecs.canonical_view(batch)
    # Do not even run the encoders on unavailable ground-truth modalities.
    known = {k: codecs.models[k].encode(view[k], view["valid_frames"])[0].tolist()
             for k, bit in zip(MODALITIES, mode) if bit == "0"}
    prompt = batch["text"][0] if text is None else text
    example, order = builder.example(known, mode, prompt, n, float(batch["fps"][0]),
                                     "male" if batch["gender"][0] else "female", codecs.config.dataset,
                                     training=False, token_count=token_count)
    return example["input_ids"], order, known, view, anchor, n


@torch.no_grad()
def complete(model, codecs, builder, batch, mode, text=None, seed=42, temperature=1., top_k=50, *,
             canonical_output=False):
    prefix, order, known, view, anchor, n = generation_prompt(codecs, builder, batch, mode, text)
    observed = view if canonical_output else batch
    request = (prefix, order, batch["object_bps"], seed, temperature, top_k)
    # Root embeddings stay sharded until FSDP enters forward. A direct generate_codes
    # call sees a 1-D flat shard and F.embedding rejects it.
    generated = (model(generation=request) if hasattr(model, "_fsdp_wrapped_module")
                 else model.generate_codes(*request))
    values = {}
    for k, bit in zip(MODALITIES, mode):
        values[k] = (codecs.models[k].decode(torch.tensor(generated[k], device=batch["valid_frames"].device), n)
                     if bit == "1" else observed[k][0, :n].clone())
    if anchor is not None and not canonical_output:
        human_in = values["human"] if mode[0] == "1" else view["human"][0, :n]
        obj_in = values["object"] if mode[1] == "1" else view["object"][0, :n]
        human_w, obj_w = restore_scene(human_in[None], obj_in[None], anchor, codecs.config.dataset)
        if mode[0] == "1":
            values["human"] = human_w[0]
        if mode[1] == "1":
            values["object"] = obj_w[0]
    h, o = canonicalize(values["human"], values["object"], codecs.config.dataset)
    if mode[0] == "1":
        values["human"] = h
    if mode[1] == "1":
        values["object"] = o
    return values, {k: generated[k] if mode[i] == "1" else known[k] for i, k in enumerate(MODALITIES)}


def sample(checkpoint, manifest, reference, output, mode, frames=120, start=0, seed=42,
           device="cpu", dtype="float32", text_conditioned=False, text=None, temperature=1., top_k=50,
           contact_support=None, body_models="data/smplx_models", refiner=None, hand_lock=False):
    if hand_lock and mode != "101":
        raise ValueError("--hand-lock requires object-to-human mode 101")
    destination = Path(output)
    if destination.suffix != ".npz" or destination.exists():
        raise ValueError("Choose a new .npz output file")
    if frames < 1 or start < 0:
        raise ValueError("Invalid window")
    model, builder, saved = load_run(checkpoint, device, dtype)
    dataset_name = saved["config"]["dataset"]
    support = contact_support or saved["config"]["contact_support"]
    if digest_file(support) != saved["support_sha256"]:
        raise ValueError("Contact surface support changed")
    codecs, _ = load_codecs(codec_path(checkpoint), dataset_name, saved["support_sha256"], device)
    geometry = BodyGeometry(dataset_name, support, body_models).to(device)
    entry = next((r for r in read_manifest(manifest) if Path(r["path"]).resolve() == Path(reference).resolve()), None)
    if entry is None:
        raise ValueError("Reference must belong to the native manifest")
    dataset = MotionDataset(manifest, entry["split"], dataset_name, geometry.support_hash, frames,
                             contact_support=support, body_models=body_models)
    record = load_record(reference, dataset_name, geometry.support_hash, contact_support=support,
                         body_models=body_models, fps=entry.get("fps"), object_mesh=entry.get("object_mesh_path"),
                         object_mesh_scale=entry.get("object_mesh_scale", 1.), sequence_id=entry.get("sequence_id"))
    if geometry.layers[str(record["gender"])].asset_hash != str(record["body_model_sha256"]):
        raise ValueError("Body assets do not match the native reference")
    end = min(start + frames, len(record["human_params"]))
    if end <= start:
        raise ValueError("Window outside reference sequence")
    index = next(i for i, row in enumerate(dataset.records) if Path(row["path"]).resolve() == Path(reference).resolve())
    dataset.windows = [(index, start, end)]
    batch = move_batch(next(iter(DataLoader(dataset, batch_size=1))), device)
    if text is None:
        text = batch["text"][0] if text_conditioned else ""
        if text_conditioned and not text.strip():
            raise ValueError("Requested text condition is missing")
    values, tokens = complete(model, codecs, builder, batch, mode, text, seed, temperature, top_k)
    coarse = None
    if refiner:
        correction, refinement_saved = load_refiner(refiner, saved, digest_file(Path(checkpoint) / "metadata.json"),
                                                    geometry, device)
        check_sampler(refinement_saved, temperature, top_k, bool(text.strip()))
        mesh, _ = load_mesh_asset(str(Path(entry["object_mesh_path"]).resolve()))
        vertices = torch.tensor(mesh * entry["object_mesh_scale"], device=device, dtype=torch.float32)
        coarse = values
        with torch.no_grad():
            values, _ = correction(coarse, mode, batch["object_bps"][0], batch["gender"][0],
                                    float(batch["fps"][0]), geometry, vertices)
    if hand_lock:
        mesh, _ = load_mesh_asset(batch["object_mesh_path"][0])
        previous = values["human"]
        corrected, lock_stats = lock_hands(previous, values["object"], mesh * float(batch["object_mesh_scale"][0]),
                                            batch["gender"], geometry)
        values = {**values, "human": corrected}
    with torch.no_grad():
        vertices, joints = geometry(values["human"][None], batch["gender"])
    contact = values["contact"].cpu().numpy()
    contact_threshold = contact_decode_threshold(dataset_name) if mode[2] == "1" else CONTACT_CAP
    arrays = {"human_params": values["human"].cpu().numpy(), "object": values["object"].cpu().numpy(),
              "contact_offset": contact,
              "contact_vertices": vertices[0].cpu().numpy(), "joints73": joints[0].cpu().numpy()}
    if refiner:
        arrays.update(refiner_sha256=digest_file(refiner), refiner_path=str(refiner),
                      tokens_describe="coarse_vq_output",
                      **{"coarse_" + k: v.cpu().numpy() for k, v in coarse.items()})
    if hand_lock:
        arrays.update(hand_lock_threshold_m=LOCK_METRES, hand_lock_first_frame=lock_stats["first_frame"],
                      hand_lock_unreachable_frames=lock_stats["unreachable_hand_frames"],
                      before_hand_lock_human_params=previous.cpu().numpy(), tokens_describe="coarse_vq_output")
    for key, bit in zip(MODALITIES, mode):
        arrays[key + "_tokens"] = np.asarray(tokens[key], np.int64)
        arrays[key + "_mask"] = np.full(values[key].shape, bit == "0", bool)
        arrays[key + "_observed"] = batch[key][0, :end - start].cpu().numpy() if bit == "0" else np.zeros(values[key].shape, np.float32)
    arrays.update(standard_parameters(arrays["human_params"], dataset_name))
    arrays.update(architecture=ARCHITECTURE, representation="parametric_v1", dataset=dataset_name, mode=mode,
                  coordinate_frame=output_frame(codecs, mode),
                  gender=record["gender"], fps=record["fps"], timestamps=record["timestamps"][start:end],
                  body_model_type=record["body_model_type"], body_model_sha256=record["body_model_sha256"],
                  support_sha256=geometry.support_hash, codec_sha256=saved["codec_sha256"],
                  sequence_id=record["sequence_id"], window_start=start, hand_source=record["hand_source"],
                  text_prompt=text, seed=seed, temperature=temperature, top_k=top_k,
                  contact_decode_threshold=contact_threshold,
                  contact_decoded_binary=contact_active(contact, threshold=contact_threshold),
                  checkpoint_metadata_sha256=digest_file(Path(checkpoint) / "metadata.json"))
    with np.load(support, allow_pickle=False) as archive:
        arrays["contact_vertex_indices"] = archive["indices"].copy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    return str(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "manifest", "reference", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--task", choices=tuple(TASKS),
                        help="text_to_hoi, object_to_human or human_to_object")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--text-conditioned", action="store_true")
    parser.add_argument("--text", help="Explicit user prompt; overrides the reference caption")
    parser.add_argument("--contact-support")
    parser.add_argument("--body-models", default="data/smplx_models")
    parser.add_argument("--refiner", help="Optional trained continuous refiner best.pt")
    parser.add_argument("--hand-lock", action="store_true", help="Apply first-contact 3 cm arm IK to mode 101")
    torch.set_num_threads(4)
    args = parser.parse_args()
    if args.task and args.mode and TASKS[args.task] != args.mode:
        parser.error("--task and --mode disagree")
    if not args.task and not args.mode:
        parser.error("Specify --task or --mode")
    if args.task:
        args.mode = TASKS[args.task]
        if args.task == "human_to_object":
            if args.text or args.text_conditioned:
                parser.error("human-to-object does not use text")
            args.text = ""
        elif args.task == "text_to_hoi" and args.text is None:
            args.text_conditioned = True
    delattr(args, "task")
    print(sample(**vars(args)))


if __name__ == "__main__":
    main()
