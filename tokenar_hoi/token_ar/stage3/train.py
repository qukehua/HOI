"""Group-relative policy optimization on a full Stage 1 or frozen Stage 2 policy."""
from ..posttrain import launch
from ..posttrain_dist import trace
from .grpo import objective, rollout


def rl_step(policy, model, layers, batch, builder, codecs, geometry, config, seed):
    policy.eval()
    sample, stats = rollout(model, codecs, builder, batch, geometry, layers, config, seed)
    for update in range(1, config["updates_per_group"] + 1):
        # The caller steps the optimizer after each yield. Keep old logp and advantages fixed.
        trace(f"update={update} policy forward")
        loss, diagnostics = objective(policy, sample, config)
        yield loss, {**stats, **diagnostics}


def main():
    launch(3, rl_step)


if __name__ == "__main__":
    main()
