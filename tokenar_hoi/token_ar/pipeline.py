"""Run one HOI training route, optionally reusing an existing parent checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import yaml

from ..runtime import write_json
from . import MODES
from .checkpoint import read_metadata
from .posttrain import resolve_checkpoint
from .stage3.rewards import VARIANTS

ROUTES = {"1": (), "12": (2,), "123": (2, 3), "13": (3,)}


def differences(current, previous):
    """Signed changes, so lower-is-better metrics improve when negative."""
    out = {}
    for key, value in current.items():
        if isinstance(value, dict):
            out[key] = differences(value, previous[key])
        elif isinstance(value, (float, int)) and key not in ("frames", "evaluated_windows"):
            out[key] = value - previous[key]
    return out


def compare(root, variants):
    rows = {}
    signature = None
    starts = {}
    for name in variants:
        run = root / name
        pointer = json.loads((run / "last.json").read_text())
        saved = read_metadata(run / pointer["checkpoint"])
        settings = {k: v for k, v in saved["posttrain"].items() if k != "variant"}
        current = (saved["parent_sha256"], saved["step"], saved["num_processes"], settings)
        if saved["posttrain"]["variant"] != name or (signature is not None and current != signature):
            raise ValueError("Compare runs with the same parent, budget, worker count and settings")
        signature = current
        history = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        val = [entry for entry in history if "val" in entry]
        if not val or val[0]["step"] != 0 or val[-1]["step"] != saved["step"]:
            raise ValueError(f"Incomplete validation history for {name}")
        starts[name] = val[0]["val"]
        rows.setdefault("parent", starts[name])
        rows[name] = val[-1]["val"]
    pairs = list(zip(["parent", *variants], variants))
    report = {"split": "val", "selection": "final_step", "metrics": rows, "step": saved["step"],
              "parent_sha256": saved["parent_sha256"], "initial_metrics": starts,
              "delta": {f"{b}_minus_{a}": differences(rows[b], rows[a]) for a, b in pairs}}
    write_json(root / "comparison.json", report)
    print(f"Validation comparison saved in {root / 'comparison.json'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=ROUTES, required=True)
    p.add_argument("--dataset", choices=("omomo", "behave", "grab"), default="omomo")
    p.add_argument("--size", choices=("4b", "9b"), default="4b")
    start_from = p.add_mutually_exclusive_group()
    start_from.add_argument("--source", type=Path, help="Aligned Stage 1 run/checkpoint or aligned Stage 2 for route 123")
    start_from.add_argument("--codecs", type=Path, help="Use this VQ checkpoint when training a fresh aligned backbone")
    p.add_argument("--output", type=Path, help="New post-training root")
    p.add_argument("--mode", choices=MODES, default="101")
    p.add_argument("--variant", choices=(*VARIANTS, "all"), default="fine")
    p.add_argument("--workers", type=int, default=1, help="Post-training processes, one GPU per rank")
    p.add_argument("--cpu-sync", action="store_true", help="Use CPU Gloo synchronization for Stage 3 only")
    p.add_argument("--stage2-config", default="config/stage2.yaml")
    p.add_argument("--stage3-config", default="config/stage3.yaml")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    stages = ROUTES[args.route]
    if args.cpu_sync and 3 not in stages:
        p.error("--cpu-sync requires a route with Stage 3")

    def run(*command):
        cmd = [sys.executable, "-m", *map(str, command)]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    if args.source:
        source = resolve_checkpoint(args.source, args.mode)
        saved = read_metadata(source)
        start = saved.get("stage", 1)
        if start == 2 and args.route == "123" and saved["mode"] == args.mode:
            stages = (3,)
        elif start != 1:
            p.error("Use Stage 1 or a same-task Stage 2 checkpoint for route 123")
        default_root = source.parent
        print(f"Using {source}", flush=True)
    else:
        config_file = Path(f"config/qwen35_{args.size}_{args.dataset}.yaml")
        config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        source = default_root = Path(config["output"])
        if (source / "best.json").exists():
            p.error(f"Stage 1 already exists. Pass --source {source} to select it explicitly")
        if args.codecs is not None and not args.codecs.is_file():
            p.error(f"VQ checkpoint does not exist: {args.codecs}")
        if args.codecs is None and not Path(config["codecs"]).is_file():
            run("tokenar_hoi.token_ar.vae.train", "--config", f"config/vq_{args.dataset}.yaml")
        if not Path(config["motion_text_evaluator"]).is_file():
            run("tokenar_hoi.token_ar.train_evaluator", "--config", f"config/evaluator_{args.dataset}.yaml")
        run("accelerate.commands.launch", "--config_file", "config/accelerate_qwen35_4gpu.yaml",
            "--module", "tokenar_hoi.token_ar.stage1.train", "--config", config_file,
            *(["--codecs", args.codecs] if args.codecs else []))
    root = args.output or default_root / f"route{args.route}_{args.mode}"
    if 2 in stages:
        run("tokenar_hoi.token_ar.stage2.train", "--workers", args.workers, "--source", source, "--mode", args.mode,
            "--config", args.stage2_config, "--output", root / "stage2")
        source = root / "stage2"
    if 3 in stages:
        variants = VARIANTS if args.variant == "all" else (args.variant,)
        for variant in variants:
            run("tokenar_hoi.token_ar.stage3.train", "--workers", args.workers, "--source", source, "--mode", args.mode,
                "--config", args.stage3_config, "--variant", variant, "--output", root / "stage3" / variant,
                *(["--cpu-sync"] if args.cpu_sync else []))
        if not args.dry_run:
            compare(root / "stage3", variants)


if __name__ == "__main__":
    main()
