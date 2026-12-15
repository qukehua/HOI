"""Group-relative policy optimization on a full Stage 1 or frozen Stage 2 policy."""
from ..posttrain import launch
from .grpo import objective, rollout


def rl_step(policy, model, layers, batch, builder, codecs, geometry, config, seed):
    policy.eval()
    sample, stats = rollout(model, codecs, builder, batch, geometry, layers, config, seed)
    for _ in range(config["updates_per_group"]):
        # The caller steps the optimizer after each yield. Keep old logp and advantages fixed.
        loss, diagnostics = objective(policy, sample, config)
        yield loss, {**stats, **diagnostics}


def main():
    launch(3, rl_step)


if __name__ == "__main__":
    main()
