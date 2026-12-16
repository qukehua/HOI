# OMOMO on omomo_correct

Run from the HOI root in the Token-AR environment. The entry point uses the two
diffusion networks from [OMOMO](https://github.com/lijiaman/omomo_release)
at commit `e9d8c52`. It needs the converted `omomo_correct_evaluator.jsonl`
manifest, parametric archives, contact support, object meshes and the male/female
SMPL-X files listed in the [project README](../../README.md). It reads the
existing split assignments. No original OMOMO pickles, Blender or W&B are needed.

## Fresh machine only

The parent project ignores `external/`. On this machine the following changes
are already applied. On a fresh checkout run these commands once.

```bash
git clone https://github.com/lijiaman/omomo_release.git external/omomo_release
git -C external/omomo_release checkout e9d8c52f41866ed0c07ac574cb8f7f9424b6d1e7
git -C external/omomo_release apply ../../baselines/omomo_correct/upstream.patch
python -m unittest baselines.omomo_correct.test_baseline tokenar_hoi.token_ar.test_omomo_metrics
```

The patch uses native PyTorch tensor operations and relative imports. The corrected
entry point enables gradients to the stage 1 BPS encoder and masks padded keys
in both stages. The upstream trainers retain their original defaults.

## Prepare and train

```bash
python -m baselines.omomo_correct prepare --workers 8
python -m baselines.omomo_correct train --stage 1 --device cuda:0 --output runs/omomo_correct/stage1
python -m baselines.omomo_correct train --stage 2 --device cuda:0 --output runs/omomo_correct/stage2
```

Preparation caches per-window features in `runs/omomo_correct/cache` (about
16.4 GiB for the current split). Each window uses the first human frame's
horizontal origin and yaw. Stage 1 predicts the two middle-finger bases from
the object centroid and the official 1,024 BPS deltas recomputed per frame.
Stage 2 trains independently with reference hand positions, 24 joint positions
and 22 global rotations. Position ranges and mean body shapes use training data
only. The splits contain 4,076 train sequences (15,025 windows at stride 60),
280 validation sequences and 534 test sequences. Windows contain up to 120 frames.

Both stages default to 400,000 optimizer steps, batch size 32, accumulation 2,
Adam at 0.0002, EMA decay 0.995, and 1,000 DDPM steps. Adjust `--batch-size`,
`--accumulation`, `--steps` and `--save-every` as needed. Each stage replaces
`last.pt` every 5,000 steps and at completion. Add `--resume` to the same
prepare or training command to reuse completed cache files or reload weights,
EMA, optimizer and step. Training reshuffles on restart. Use fresh cache and
output directories for changed input files. These checkpoints use a different
data representation and statistics from the upstream pretrained weights.

## Score the object-only condition

```bash
python -m baselines.omomo_correct evaluate --stage1 runs/omomo_correct/stage1/last.pt --stage2 runs/omomo_correct/stage2/last.pt --split val --device cuda:0 --output runs/omomo_correct/val
python -m baselines.omomo_correct evaluate --stage1 runs/omomo_correct/stage1/last.pt --stage2 runs/omomo_correct/stage2/last.pt --split test --device cuda:0 --output runs/omomo_correct/test
```

Use a new evaluation output directory each time. Keep the cache for the training
reference features. The two EMA models generate one rollout per window, with no
caption or GT hand input. Keep seed and batch size fixed for repeatability.
The official 3 cm hand locking and tail correction are on by default. Use
`--no-hand-processing` for an ablation. SMPL-X reconstruction uses the predicted
pelvis and global rotations, neutral finger rotations and training-mean betas
by observed gender. The model does not predict betas or finger articulation.

Predictions return to the native scene for the shared `reconstruction` scorer.
Compare `summary.json → tasks.object_to_human.without_text` with Token-AR mode
`101`. Check `evaluation_frames_sha256` and `reference_values_sha256` against
the same split and window limit. Full validation covers 396 windows / 33,609
frames, test covers 1,028 windows / 88,991 frames. `per_clip.jsonl` contains
each window's scores and selected frame indices.

The shared `omomo_24j_cm_v1` protocol averages windows equally, including partial
tails. HandJPE is uncentered and MPJPE is pelvis-relative over 24 joints, both
in cm. Contact uses either hand strictly within 5 cm of any observed mesh vertex.
The seven primary scores use all valid frames unless `--eval-fps` overrides
the rate. Auxiliary distribution scores use the benchmark defaults of 1 Hz
for generated/test features and 10 Hz for the training reference.

## Quick CPU check

Use separate paths so the small training cache and short diffusion schedule
cannot be mistaken for a full run.

```bash
python -m baselines.omomo_correct prepare --cache runs/omomo_probe/cache --limit 2
python -m baselines.omomo_correct train --stage 1 --cache runs/omomo_probe/cache --steps 1 --timesteps 3 --batch-size 2 --device cpu --output runs/omomo_probe/stage1
python -m baselines.omomo_correct train --stage 2 --cache runs/omomo_probe/cache --steps 1 --timesteps 3 --batch-size 2 --device cpu --output runs/omomo_probe/stage2
python -m baselines.omomo_correct evaluate --cache runs/omomo_probe/cache --stage1 runs/omomo_probe/stage1/last.pt --stage2 runs/omomo_probe/stage2/last.pt --limit 3 --batch-size 3 --device cpu --output runs/omomo_probe/test
```
