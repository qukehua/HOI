# Token-AR for Human–Object Interaction

Token-AR encodes human motion, object motion, and contact with three separate residual VQ-VAEs, then generates the missing modalities with a fully fine-tuned [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base). Training, codebooks, and checkpoints are kept separate for each dataset. All commands run from the repository root.

## Tasks

One backbone per dataset covers all three tasks. BEHAVE uses SMPL-H; OMOMO and GRAB use SMPL-X.

| Dataset | Body | Text-to-interaction | Object-to-human | Human-to-object |
| --- | --- | --- | --- | --- |
| BEHAVE | SMPL-H | ✔ | ✔ | ✔ |
| OMOMO | SMPL-X | ✔ | ✔ | ✔ |
| GRAB | SMPL-X | ✔ | ✔ | ✔ |

VQ-VAE, motion–text evaluator, and Qwen backbone configs are provided for BEHAVE, OMOMO, and GRAB.

## Installation

Training, evaluation, and inference use the `tokenar` environment.

```bash
conda create -n tokenar python=3.12 -y
conda activate tokenar
pip install -r requirements.txt
```

For optional MP4 visualization, also install `pip install "imageio[ffmpeg]"`.

Place the body models under `data/smplx_models/`. SMPL-H is the Extended SMPL+H model from the [MANO download page](https://mano.is.tue.mpg.de/download.php). SMPL-X is from the [SMPL-X download page](https://smpl-x.is.tue.mpg.de/download.php).

```text
data/smplx_models
├── smplh
│   ├── SMPLH_FEMALE.pkl
│   └── SMPLH_MALE.pkl
└── smplx
    ├── SMPLX_FEMALE.npz
    └── SMPLX_MALE.npz
```

## Data

Canonical releases follow the [InterAct](https://github.com/wzyabcas/InterAct) layout: `human.npz` and `object.npz` per sequence. Write one JSONL manifest per dataset. Each line points `path` at a sequence directory (before conversion) or a parametric `.npz` (after conversion) and sets `split` to `train`, `val`, or `test`.

```json
{"path": "data/datasets/behave_correct/sequences_canonical/Date01_Sub01_backpack_back_0", "dataset": "behave", "sequence_id": "Date01_Sub01_backpack_back_0", "split": "train", "fps": 30}
```

VQ, evaluator, and backbone training use the `*_correct_evaluator.jsonl` manifests, which add CLIP text features under `data/parametric_assets/<dataset>/clip_vit_b32/`.

| Dataset | Sequences | Object mesh | Contact support | Manifest |
| --- | --- | --- | --- | --- |
| BEHAVE | `data/datasets/behave_correct/sequences_canonical/<id>/` | `data/datasets/behave_raw/objects/<name>/<name>.obj` | `data/parametric_assets/behave/contact_support.npz` | `data/processed/behave_correct_evaluator.jsonl` |
| OMOMO | `data/datasets/omomo_correct/sequences_canonical/<id>/` | `data/datasets/omomo_correct/objects/<name>/<name>.obj` | `data/parametric_assets/omomo/contact_support.npz` | `data/processed/omomo_correct_evaluator.jsonl` |
| GRAB | `data/datasets/grab_correct/sequences_canonical/<id>/` | `data/datasets/grab_correct/objects/<name>/<name>.obj` | `data/parametric_assets/grab/contact_support.npz` | `data/processed/grab_correct_evaluator.jsonl` |

The BEHAVE corrected release contains poses only; its meshes stay with the original BEHAVE object scans. OMOMO and GRAB corrected releases already include `objects/`. GRAB hand pose is stored as SMPL-X PCA expanded to full articulation (`hand_source=grab_pca24_expanded`).

## Preprocessing

Convert each InterAct sequence into the parametric records used for training. The script rewrites `path` in the manifest to the exported `.npz` and writes `contact_support.npz` under `data/parametric_assets/<dataset>/`.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.interact_convert \
  --manifest data/processed/behave_correct.jsonl \
  --output data/parametric_assets/behave/sequences \
  --workers 16 \
  --body-models data/smplx_models
```

For OMOMO, replace the manifest with `data/processed/omomo_correct.jsonl` and the output with `data/parametric_assets/omomo/sequences`. For GRAB, use `data/processed/grab_correct.jsonl` and `data/parametric_assets/grab/sequences`.

## Training routes

The code lives in `tokenar_hoi/token_ar/`. The old VQ and backbone module names still forward to the new packages.

| Package | Role | Checkpoint |
| --- | --- | --- |
| `vae/` | Human, object, contact VQ models, training and reconstruction evaluation | `best.pt` |
| `stage1/` | Shared Qwen backbone, task sequences and validation | Full AR model, tokenizer, codecs |
| `stage2/` | Teacher-forced LoRA SFT and continuous object encoder training for mode 101 | Adapter referencing Stage 1 |
| `stage3/` | GRPO, interaction phases, temporal and modality-specific credit | New adapter referencing Stage 1 or Stage 2 |

Choose one route. Run from the repository root. Add `--dry-run` to inspect the commands first.

```bash
python -m tokenar_hoi.token_ar.pipeline --route 1   --dataset omomo --size 4b
python -m tokenar_hoi.token_ar.pipeline --route 12  --dataset omomo --size 4b --mode 101
python -m tokenar_hoi.token_ar.pipeline --route 123 --dataset omomo --size 4b --mode 101
python -m tokenar_hoi.token_ar.pipeline --route 13  --dataset omomo --size 4b --mode 101
```

All four routes start with VQ. The digits select which stages follow it. The launcher reuses configured VQ and evaluator weights if present and trains missing ones. Stage 1 uses the existing four-GPU FSDP preset and dataset-specific output directory. Choose `--size 9b` for the larger backbone. For an existing aligned Stage 1 run pass `--source` to skip all preceding training. The source metadata determines dataset and backbone. A run directory selects its task-specific best checkpoint, falling back to `best.json`. A complete checkpoint directory pins a specific step.

### Continue from an aligned checkpoint

```bash
python -m tokenar_hoi.token_ar.pipeline --route 12 --mode 101 --source runs/token_ar/omomo/qwen35_4b_tasks3_aligned --output runs/omomo_sft
python -m tokenar_hoi.token_ar.pipeline --route 123 --mode 101 --source runs/omomo_sft/stage2 --output runs/omomo_sft_rl --variant all
python -m tokenar_hoi.token_ar.pipeline --route 13 --mode 101 --source runs/token_ar/omomo/qwen35_4b_tasks3_aligned --output runs/omomo_rl --variant all
```

`--mode 111` requires captions, `101` uses the Stage 1 object conditioning with optional text, and `011` omits text. Train each task independently. For `101`, set `text_dropout` to 0 for object plus text on captioned windows, 1 for object alone or 0.5 for both. Validation reports both conditions. The frozen parent includes motion embeddings, geometry encoder, head, VQ and any prior adapter. Stage 2 trains the selected low-rank projections and also updates the continuous frame encoder for mode 101. Stage 3 freezes the frame encoder and trains a fresh LoRA. The default rank and alpha are 32 each.

Stage 2 and Stage 3 default to one device. `--workers 4` uses local DDP with a complete frozen model per GPU. Each GPU must fit the full model and activations. For a smaller memory footprint reduce the SFT batch or GRPO group size (minimum 2). The supplied budgets are starting points for experiments. Override the YAMLs with `--stage2-config` and `--stage3-config`. External `torchrun` is supported for individual post-training modules with no extra workers flag.

### Diagnose a Stage 3 stall

Step 0 validates the parent on rank 0. Step 1 is logged after every rank has sampled its group, scored it, finished all updates and synchronized metrics. Use a fresh directory for each probe.

```bash
HOI_TRACE=1 CUDA_VISIBLE_DEVICES=0,1,2,3 python -m tokenar_hoi.token_ar.stage3.train \
  --source runs/omomo_sft/stage2 --mode 101 --variant fine --workers 4 \
  --max-steps 1 --validation-windows 2 --cpu-sync --output runs/omomo_rl_probe
```

`HOI_TRACE=1` waits for local CUDA work at phase boundaries and prints the next operation, rank, elapsed time and memory use. Disable tracing for timing and full runs. To check the default DDP path, omit `--cpu-sync` and change the output directory. A single worker skips distributed communication.

With `--cpu-sync`, Stage 3 keeps the model on each GPU and uses CPU Gloo for barriers, initial adapter broadcast, gradient averaging before clipping and metric reduction. This bypasses NCCL at the cost of extra transfers. The pipeline also accepts `--cpu-sync` for routes `13` and `123`. Keep the flag when resuming such runs. For full training start from the original parent in a fresh directory with the normal validation set and step budget.

### Stage 3 ablations

`--variant all` trains all four variants independently from the same checkpoint. The default is `fine` alone. Stage 3 samples four sequences per prompt per worker, using the full softmax within the requested modality. Each outer step samples fresh groups and performs two clipped updates with fixed old log probabilities and a categorical KL penalty to the frozen parent. Stage 2 counts optimizer updates. Stage 3 counts rollout groups per rank.

| Variant | Optimization signal | Comparison |
| --- | --- | --- |
| `plain` | Sequence-level pose/hand or object trajectory reward for generated motion | GRPO control |
| `base` | Adds decoded contact, hand proximity and agreement between generated geometry and contact distances | Combined geometry rewards vs plain |
| `phase` | Adds phase-specific scores, with one advantage per sequence | Phase awareness vs base |
| `fine` | Same scalar reward as phase, with 60% local and 40% sequence advantage | Credit assignment vs phase |

Training GT hand distances define phases separately for each hand at 5 cm. Approach rewards closing the gap, contact rewards reaching the object, hold rewards following the reference hand velocity in object coordinates, and release rewards separation. Free frames penalize spurious contact. The transition horizon defaults to 0.25 seconds. Geometry uses nearest mesh vertices and the existing 690 contact supports. These are paired kinematic rewards, with no physics simulator or penetration guarantee. GT phase labels are only used in training. In `fine`, frame scores are pooled by VQ stride, smoothed over adjacent bins and assigned in generation order (C,H for 101, H,O,C for 111 and O,C for 011). Each generated modality has a separate score plus shared interaction terms. This is a local credit heuristic.

Each run logs the initial parent validation and subsequent greedy rollouts to `metrics.jsonl`. The launcher writes `stage3/comparison.json` with final-step validation metrics and signed differences between adjacent variants. For errors a negative delta is better. Verify gains on the test split using the same protocol and data for all runs. The per-task best checkpoint follows the Stage 1 primary metric, independent of training rewards.

### Resume and evaluate adapters

Keep each parent checkpoint and its relative location. Moving an entire run tree together preserves relative links. A post-training checkpoint contains `adapter.pt`, `optimizer.pt`, metadata and a completion marker. Resume from the latest complete checkpoint with matching config, mode, variant and worker count. The maximum step budget can increase.

```bash
python -m tokenar_hoi.token_ar.stage2.train --resume runs/omomo_sft/stage2/checkpoint-0005000 --max-steps 6000
python -m tokenar_hoi.token_ar.stage3.train --resume runs/omomo_sft_rl/stage3/fine/checkpoint-0001000 --max-steps 1200
python -m tokenar_hoi.token_ar.benchmark --checkpoint runs/omomo_sft_rl/stage3/fine/checkpoint-0001000 --modes 101 --split test --device cuda:0 --output runs/omomo_test_fine
```

Sampling, benchmarking, visualization and refinement also accept these checkpoint directories. For mode 111 pass the matching evaluator to benchmark. Use the individual training commands below for manual VQ or Stage 1 training.

## Training

**Motion–text evaluator.** Train before VQ selection-by-FID. Configs: `config/evaluator_behave.yaml`, `config/evaluator_omomo.yaml`, `config/evaluator_grab.yaml`.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.train_evaluator --config config/evaluator_behave.yaml
```

Checkpoints land at `runs/token_ar/<dataset>/motion_text_evaluator/last.pt`.

**VQ-VAE.** Each dataset uses three residual EMA tokenizers with temporal stride 2 (`gpus: 1`, `batch_size: 512`, `max_steps: 150000`). The per-modality update limits are set by `modality_steps` in each preset. The supplied presets select `best.pt` by the validation geometry score.

The OMOMO preset retains pose, joint and pelvis position reconstruction. It sets the VQ velocity terms for all three branches, pelvis and joints to zero. Its new `hand_object_weight: 1.0` term measures left and right middle1 joint distances between reconstruction and GT in the observed object's local frame. A rigid transform preserves Euclidean distance. The extra object-specific supervision comes from `hand_contact_boost: 1.0`, which doubles a hand's weight when its GT distance to the mesh is below 5 cm. Weights are normalized over valid frames and hands per window. GT labels are cached in memory once for each train and validation sequence. The loss uses metres. The logs and geometry checkpoint score use the weighted error `human_hand_object_cm` in cm. Other datasets and Stage 3 rewards keep their original settings.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.vae.train --config config/vq_behave.yaml
python -m tokenar_hoi.token_ar.vae.train --config config/vq_omomo.yaml
python -m tokenar_hoi.token_ar.vae.train --config config/vq_grab.yaml
```

The new OMOMO checkpoints are `runs/token_ar/omomo/vae_hand_v1/{last,best}.pt`. BEHAVE and GRAB use `runs/token_ar/<dataset>/vae12.1/{last,best}.pt`. Resume with `--resume` and the matching run's `last.pt`.

**Backbone.** The supplied 4B and 9B presets enable dynamic object conditioning in new `*_tasks3_aligned` runs. The OMOMO presets use `vae_hand_v1/best.pt`. To use another compatible VQ checkpoint, pass `--codecs PATH` to the pipeline or Stage 1, including on resume if the preset differs. Start a fresh Stage 1 for a new codebook. Training is full-parameter on 4 GPUs.

```bash
conda activate tokenar
accelerate launch --config_file config/accelerate_qwen35_4gpu.yaml \
  --module tokenar_hoi.token_ar.stage1.train --config config/qwen35_4b_behave.yaml
```

Swap the config for OMOMO (`config/qwen35_4b_omomo.yaml`) or GRAB (`config/qwen35_4b_grab.yaml`). Resume with `--resume runs/token_ar/<dataset>/<run>/checkpoint-XXXXXXX` and the same process count. Modes `111` / `101` / `011` are trained jointly; `text_dropout: 0.5` applies only to object-to-human.

Backbone validation uses `selection_metric: paper` (needs the dataset's `motion_text_evaluator`). Every `validate_every` steps it generates `validation_windows` captioned val windows and logs the paper tables: text-to-HOI FID / R-Precision Top-1/2/3 / Diversity, object-to-human (with and without text) HandJPE / MPJPE / C_prec / C_rec / C_acc / c%, and human-to-object Ec / Ev2v, plus teacher-forced `val/token_ce` for reference. `best.json` follows a composite score (mean over tasks of the task's primary metric divided by its first-validation value; primary = FID, mean(HandJPE, MPJPE), mean(Ec, Ev2v)). The best checkpoint per task is also written to `best_text_to_hoi.json`, `best_object_to_human.json`, and `best_human_to_object.json`. Generation makes validation much slower than token CE; lower `validation_windows` or raise `validate_every` if needed. `selection_metric: token_ce` and `fid` still work.

The size ablation uses the same tasks, codebooks, and hyperparameters with Qwen3.5-9B-Base (`config/qwen35_9b_behave.yaml`, `config/qwen35_9b_omomo.yaml`, `config/qwen35_9b_grab.yaml`). Qwen3.5 has no 8B release. Launch those configs with the same accelerate file. Both pretrained backbones are read from `data/pretrained/Qwen3.5-4B-Base` and `data/pretrained/Qwen3.5-9B-Base`.

With canonical-scene codecs, text-to-HOI generates directly in canonical coordinates, and the evaluator transforms each ground-truth window into canonical coordinates for scoring. Object-to-human uses the ground-truth human's first-frame horizontal position and yaw to canonicalize the observed object trajectory. Validation and benchmark both restore the generated human to the original scene and apply hand locking with the original observed object before scoring.

**Object-to-human (`101`, both text conditions)** uses the [OMOMO 24-joint evaluation](https://github.com/lijiaman/omomo_release/blob/main/evaluation_metrics.py#L248-L394) with joint errors displayed in **cm** as in Uni-HOI Table 2. [OMOMO's hand points](https://github.com/lijiaman/omomo_release/blob/main/trainer_full_body_manip_diffusion.py#L87-L93) are the middle finger bases (SMPL-X 28 and 43, indices 25 and 40 in our 73 joints). HandJPE uses those two positions without centering. MPJPE subtracts each pose's own pelvis per frame and averages over the 22 body joints and both hand points.

Each frame counts once. Contact means at least one hand point is strictly closer than 5 cm to an observed object vertex. Precision, recall, accuracy and predicted / real contact rates are fractions. Undefined precision or recall is zero. Scores are computed per window and averaged with equal window weight. Validation scores all valid frames for `101`. Offline `--eval-fps` can explicitly override that default. The protocol `omomo_24j_cm_v1` keeps one rollout per condition and window. Resuming a checkpoint from the old protocol resets the composite baseline, composite best and object-to-human best at the next paper validation.

R-Precision and Matching Score use L2-normalized text and motion embeddings. FID and Diversity use raw motion embeddings. Compare text alignment scores from runs that use the same embedding protocol.

## Evaluation

For the two-stage OMOMO diffusion baseline on the corrected split, see
[OMOMO training and object-to-human evaluation](baselines/omomo_correct/README.md).

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.vae.evaluate \
  --checkpoint runs/token_ar/behave/vae12.1/best.pt \
  --evaluator runs/token_ar/behave/motion_text_evaluator/last.pt \
  --split val --device cuda:0 \
  --output runs/eval_behave_vq

python -m tokenar_hoi.token_ar.benchmark \
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3_aligned/checkpoint-XXXXXXX \
  --motion-text-evaluator runs/token_ar/behave/motion_text_evaluator/last.pt \
  --split test --temperature 0 \
  --device cuda:0 --dtype bfloat16 \
  --output runs/eval_behave_backbone
```

`benchmark` reports text-to-HOI, object-to-human, and human-to-object. Replace `behave` with `omomo` or `grab` for the other datasets once the corresponding backbone checkpoint exists. `--output` must be a new directory. Metrics are written to `summary.json`.

### Temporal alignment and contact-first generation for mode 101

Stage 1 starts from the original Qwen3.5 Base weights. It jointly trains Qwen, motion embeddings, prediction head, static geometry and the full-rate continuous encoder on all three tasks. Use the `aligned_contact_first_v1` presets for new training. The target order and prediction head changed, so D4 backbone and adapter checkpoints cannot be resumed with this version. The VQ format is unchanged.

For each observed frame the encoder takes translation, 6D rotation, moving centroid and 1,024 nearest-vertex displacement vectors on a scene-aligned basis around the centroid. Its temporal convolution preserves frame rate. Each encoded frame occupies a dedicated Qwen input position. At stride 2 the object prefix follows the order `code0 frame0 frame1 code1 frame2 frame3 ...`. The final bin contains only valid frames. A 120-frame clip uses 60 discrete object codes plus 120 continuous embeddings. The static shape prefix remains available to all tasks. Only mode 101 receives these frame positions, which are excluded from the target loss.

For a stride of two, the target sequence is `C0 H0 C1 H1 ...`. A four-head cross-attention layer reads the frame features before temporal convolution. The two predictions in bin t can attend locally only to frames 2t and 2t+1. The final bin masks missing frames. Qwen also retains global access to the entire observed trajectory. The local layer scores candidates in the requested codebook and combines its scores with the Qwen logits.

The model first predicts contact C_t. It then uses C_t both in the attention query and in the scoring of human candidates H_t. Teacher forcing uses the shifted contact token. Generation uses the sampled contact and GRPO replays the same sampled actions. Contact supplies a learned constraint on human token probabilities. It does not guarantee physical contact. Human and contact VQ decoders and the 3 cm hand lock are unchanged. Stage 2 for mode 101 updates the local head together with the frame encoder and LoRA. Stage 3 freezes both the frame encoder and local head.

To train Stage 1 only, run this command from the project root.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
  --config_file config/accelerate_qwen35_4gpu.yaml \
  --module tokenar_hoi.token_ar.stage1.train \
  --config config/qwen35_4b_omomo.yaml \
  --codecs runs/token_ar/omomo/vae12.1/best.pt
```

The following command reuses a compatible OMOMO VQ and starts a fresh full-parameter Stage 1 in `runs/token_ar/omomo/qwen35_4b_tasks3_aligned`. It then runs 101 SFT from the best object-to-human checkpoint and fine-grained GRPO from the best SFT checkpoint. Omit `--codecs` to use or train the preset's `vae_hand_v1/best.pt`. The launcher accepts either `--codecs` for fresh training or `--source` for continuing from an aligned model.

All mode 101 predictions use hand locking, including validation, RL rewards, sampling and benchmark. When a predicted hand first comes within 3 cm of a mesh vertex, shoulder and elbow inverse kinematics follow its grasp target in object coordinates until the window ends, up to arm reach. This can prolong a grasp through a natural release. No GT hand positions are used to lock a grasp. The scoring threshold remains 5 cm.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m tokenar_hoi.token_ar.pipeline \
  --route 123 --dataset omomo --size 4b --mode 101 --workers 4 \
  --codecs runs/token_ar/omomo/vae12.1/best.pt \
  --variant fine --cpu-sync --output runs/omomo_aligned

D=runs/omomo_aligned/stage3/fine
BEST=$(python -c "import json; print(json.load(open('$D/best.json'))['checkpoint'])")
python -m tokenar_hoi.token_ar.benchmark --checkpoint "$D/$BEST" --modes 101 \
  --split test --device cuda:0 --output runs/omomo_aligned_test
```

In `summary.json`, check `object_input` and `dynamic_object`, read both text conditions in `tasks.object_to_human` and inspect trigger and reach statistics in `hand_lock.counts`. The sample archive contains the final pose, joints and lock metadata. Contact tokens and offsets remain the model predictions.

Decoded contact distances are binarized with validation-calibrated thresholds of 4.10 cm for BEHAVE, 4.60 cm for GRAB, and 3.75 cm for OMOMO. Sampling exports the applied threshold and binary mask alongside the continuous offsets. Ground-truth contact labels and geometry-based contact metrics use the 5 cm definition.

## Visualization

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.sample \
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3_aligned/checkpoint-XXXXXXX \
  --manifest data/processed/behave_correct_evaluator.jsonl \
  --reference data/parametric_assets/behave/sequences/Date01_Sub01_backpack_back_0.npz \
  --task text_to_hoi --frames 120 \
  --device cuda:0 --dtype bfloat16 \
  --output runs/vis/behave_sample.npz

python -m tokenar_hoi.smpl_mesh \
  --input runs/vis/behave_sample.npz \
  --output runs/vis/behave_sample_mesh.npz
```

`--task` is `text_to_hoi`, `object_to_human`, or `human_to_object`. The mesh archive stores per-frame `vertices` and `faces`.

## Refinement

After an AR checkpoint is available, cache frozen rollouts and train the geometry refiner. The refiner YAML must set `kind: token_ar_refiner_v1`, `cache`, and `output`.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.prepare_refinement \
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3_aligned/checkpoint-XXXXXXX \
  --output runs/token_ar/behave/refinement_cache \
  --device cuda:0 --dtype bfloat16

python -m tokenar_hoi.token_ar.train_refiner --config path/to/refiner.yaml
```

`benchmark` and `sample` accept an optional `--refiner` checkpoint. OMOMO freezes hand-pose residuals in the refiner; BEHAVE and GRAB do not.
