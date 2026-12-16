"""Use both upstream Gaussian diffusion models, with no legacy trainer dependencies."""
from copy import deepcopy

import torch
from torch.utils.data import DataLoader

from external.omomo_release.manip.model.transformer_fullbody_cond_diffusion_model import (
    CondGaussianDiffusion as BodyDiffusion,
)
from external.omomo_release.manip.model.transformer_hand_foot_manip_cond_diffusion_model import (
    CondGaussianDiffusion as HandDiffusion,
)
from tokenar_hoi.runtime import save_checkpoint
from .data import HANDS, WINDOW, TrainingWindows, padding_mask


def diffusion(stage, timesteps):
    cls, dim = (HandDiffusion, 6) if stage == 1 else (BodyDiffusion, 204)
    model = cls(None, d_feats=dim, d_model=512, n_head=4, n_dec_layers=4,
                d_k=256, d_v=256, max_timesteps=WINDOW + 1, out_dim=dim,
                timesteps=timesteps, objective="pred_x0", loss_type="l1")
    model.denoise_fn.motion_transformer.mask_keys = True
    model.denoise_fn.train_bps = stage == 1
    return model


def condition_mask(x):
    mask = torch.ones_like(x)
    mask[..., HANDS] = 0
    return mask


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(args):
    stats = load(args.cache / "stats.pt")
    dataset = TrainingWindows(args.cache, stats, args.stage)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    last = args.output / "last.pt"
    if last.exists() and not args.resume:
        raise FileExistsError(f"{last} exists. Use --resume or another --output.")
    model = diffusion(args.stage, args.timesteps).to(args.device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    step = 0
    config = dict(stage=args.stage, timesteps=args.timesteps, seed=args.seed,
                  batch_size=args.batch_size, accumulation=args.accumulation, lr=args.lr)
    if args.resume:
        state = load(last)
        if state["config"] != config or state["stats"]["source"] != stats["source"]:
            raise ValueError("Resume needs the same data and training settings")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        del state
    iterator = iter(loader)
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(args.accumulation):
            try:
                x, lengths = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                x, lengths = next(iterator)
            x = x.to(args.device)
            mask = padding_mask(lengths.to(args.device))
            if args.stage == 1:
                loss = model(x[..., :6], x[..., 6:], padding_mask=mask)
            else:
                loss = model(x, condition_mask(x), padding_mask=mask)
            loss = loss / args.accumulation
            loss.backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        with torch.no_grad():
            for avg, param in zip(ema.parameters(), model.parameters()):
                avg.lerp_(param, 1. if step == 1 else .005)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"Stage {args.stage} step {step}/{args.steps} loss={total:.6f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(last, dict(config=config, stats=stats, step=step, model=model.state_dict(),
                                       ema=ema.state_dict(), optimizer=optimizer.state_dict()))


def load_stage(path, stage, device, stats):
    state = load(path)
    config = state["config"]
    if config["stage"] != stage or state["stats"]["source"] != stats["source"]:
        raise ValueError(f"{path} does not match stage {stage} or the prepared training data")
    model = diffusion(stage, config["timesteps"])
    model.load_state_dict(state["ema"])
    return model.to(device).eval(), dict(path=str(path), step=state["step"], **config)
