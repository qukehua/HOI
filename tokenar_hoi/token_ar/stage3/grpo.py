"""On-policy, fixed-length group sampling over each modality's own VQ codebook."""
import torch

from .. import MODALITIES
from ..posttrain_dist import trace
from ..sample import generation_prompt
from ..stage2.lora import reference_policy
from ..tasks import condition_text
from ..vae.codecs import canonicalize
from .rewards import PHASES, credit, score_group


def log_distribution(policy, ids, bps, offsets, size, temperature):
    # Last prefix position predicts the first token. No prompt, padding or synthetic EOS in the loss.
    inputs = ids[:, :-1]
    logits = policy(input_ids=inputs, attention_mask=torch.ones_like(inputs), object_bps=bps)["logits"]
    local = offsets[:, None] + torch.arange(size, device=ids.device)
    logits = logits[:, -len(offsets):].gather(2, local.expand(len(ids), -1, -1))
    return (logits.float() / temperature).log_softmax(-1)


@torch.no_grad()
def rollout(model, codecs, builder, batch, geometry, layers, cfg, seed):
    mode, group = cfg["mode"], cfg["group_size"]
    trace("building rollout prompt")
    text = condition_text(mode, batch["text"][0], cfg["text_dropout"])
    prefix, order, _, view, _, n = generation_prompt(codecs, builder, batch, mode, text)
    temp = cfg["temperature"]
    # Full local softmax: truncated top-k would change the support of importance ratios.
    trace(f"sampling group={group} frames={n} prefix={len(prefix)} tokens={len(order)}")
    codes, old = model.generate_group(prefix, order, batch["object_bps"], seed, temp, 0, group)
    trace("VQ decoding and canonicalization")
    values = {}
    for key, bit in zip(MODALITIES, mode):
        if bit == "1":
            values[key] = torch.stack([codecs.models[key].decode(row, n) for row in codes[key]])
        else:
            values[key] = view[key][:, :n].expand(group, -1, -1)
    for i in range(group):
        h, o = canonicalize(values["human"][i], values["object"][i], codecs.config.dataset)
        if mode[0] == "1":
            values["human"][i] = h
        if mode[1] == "1":
            values["object"][i] = o
    # Only here do we introduce paired training targets for the missing modalities.
    if mode == "111":
        view, _ = codecs.canonical_view(batch)
    trace("scoring geometry and rewards")
    streams, hand, consistency, phase, labels = score_group(values, view, geometry, mode, cfg["phase_seconds"])
    scores, advantages = credit(streams, hand, consistency, phase, order, codecs.config.stride,
                                cfg["variant"], cfg["local_weight"])
    if not torch.isfinite(advantages).all():
        raise FloatingPointError("Non-finite group advantages")
    actions = torch.stack([codes[k] for k in dict.fromkeys(order)], -1).flatten(1)
    offsets = actions.new_tensor([builder.vocab.offset(k) for k in order])
    ids = torch.cat([actions.new_tensor(prefix).expand(group, -1),
                     builder.vocab.token(actions + offsets)], 1)
    bps = batch["object_bps"].expand(group, -1, -1)
    args = (ids, bps, offsets, builder.vocab.codebook_size, temp)
    trace("reference forward")
    with reference_policy(layers):
        reference = log_distribution(model, *args)
    stats = {"reward": scores.mean(), "reward_std": scores.std(correction=0),
             "hand": hand.mean(), "consistency": consistency.mean(), "phase": phase.mean(),
             **{f"score_{k}": v.mean() for k, v in streams.items()},
             **{f"fraction_{p}": (labels == j).float().mean() for j, p in enumerate(PHASES)}}
    return (args, actions, old, reference, advantages), stats


def objective(policy, sample, cfg):
    args, actions, old, ref, advantages = sample
    logp = log_distribution(policy, *args)
    selected = logp.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    ratio = (selected - old).exp()
    eps = cfg["clip"]
    clipped = ratio.clamp(1 - eps, 1 + eps)
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)
    # Exact categorical KL to the frozen starting policy on every visited prefix.
    diff = ref - logp
    kl = (logp.exp() * (diff.expm1() - diff)).sum(-1).mean()
    loss = -surrogate.mean() + cfg["kl_beta"] * kl
    return loss, {"kl": kl.detach(), "clip_fraction": (ratio != clipped).float().mean().detach(),
                  "mean_ratio": ratio.mean().detach()}
