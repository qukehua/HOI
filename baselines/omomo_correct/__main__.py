"""Run from the HOI root with python -m baselines.omomo_correct."""
import argparse
from pathlib import Path

import torch

from tokenar_hoi.runtime import seed_everything
from .data import prepare


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--resume", action="store_true", help="Reuse completed feature windows")
    train = actions.add_parser("train")
    evaluate = actions.add_parser("evaluate")
    for command in (prep, train, evaluate):
        command.add_argument("--cache", type=Path, default=Path("runs/omomo_correct/cache"))
        command.add_argument("--threads", type=positive, default=4)
    for command in (prep, evaluate):
        command.add_argument("--manifest", default="data/processed/omomo_correct_evaluator.jsonl")
        command.add_argument("--support", default="data/parametric_assets/omomo/contact_support.npz")
        command.add_argument("--body-models", default="data/smplx_models")
        command.add_argument("--limit", type=positive, help="Training sequences (prepare) or windows (evaluate)")
        command.add_argument("--workers", type=positive, default=4, help="Nearest-vertex query threads")
    for command in (train, evaluate):
        command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--batch-size", type=positive, default=32)
        command.add_argument("--output", type=Path, required=True)
    train.add_argument("--stage", type=int, choices=(1, 2), required=True)
    train.add_argument("--steps", type=positive, default=400000)
    train.add_argument("--timesteps", type=positive, default=1000)
    train.add_argument("--accumulation", type=positive, default=2)
    train.add_argument("--lr", type=float, default=2e-4)
    train.add_argument("--workers", type=int, default=0)
    train.add_argument("--save-every", type=positive, default=5000)
    train.add_argument("--resume", action="store_true")
    evaluate.add_argument("--stage1", type=Path, required=True)
    evaluate.add_argument("--stage2", type=Path, required=True)
    evaluate.add_argument("--split", choices=("val", "test"), default="test")
    evaluate.add_argument("--eval-fps", type=float)
    evaluate.add_argument("--no-hand-processing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.action == "prepare":
        prepare(args)
        return
    seed_everything(args.seed)
    if args.action == "train":
        from .model import train as run
    else:
        from .evaluate import evaluate as run
    run(args)


if __name__ == "__main__":
    main()
