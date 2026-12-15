"""Single-task supervised adaptation of a full Stage 1 model."""
from ..posttrain import launch
from ..stage1.sequence import build_training_batch


def sft_step(policy, model, layers, batch, builder, codecs, geometry, config, seed):
    policy.train()
    modes = [config["mode"]] * len(batch["text"])
    tokens = build_training_batch(batch, codecs, builder, modes, config["text_dropout"])
    result = policy(**tokens, object_bps=batch["object_bps"])
    yield result["loss"], {"token_ce": result["loss"].detach()}


def main():
    launch(2, sft_step)


if __name__ == "__main__":
    main()
