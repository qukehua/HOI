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

## Training

**Motion–text evaluator.** Train before VQ selection-by-FID. Configs: `config/evaluator_behave.yaml`, `config/evaluator_omomo.yaml`, `config/evaluator_grab.yaml`.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.train_evaluator --config config/evaluator_behave.yaml
```

Checkpoints land at `runs/token_ar/<dataset>/motion_text_evaluator/last.pt`.

**VQ-VAE.** Each dataset uses three residual EMA tokenizers with temporal stride 2 (`gpus: 1`, `batch_size: 512`, `max_steps: 150000`). Human / object / contact train for 150k / 100k / 100k steps. The human loss also matches the scene-space pelvis position, its frame-to-frame displacement, and the frame-to-frame displacements of the other 21 body joints. The training and validation logs report these errors in cm or cm/frame. The supplied presets select `best.pt` by the validation geometry score.

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.train_codecs --config config/vq_behave.yaml
python -m tokenar_hoi.token_ar.train_codecs --config config/vq_omomo.yaml
python -m tokenar_hoi.token_ar.train_codecs --config config/vq_grab.yaml
```

Checkpoints are `runs/token_ar/<dataset>/vae12.1/{last,best}.pt`. Resume with `--resume` and that run's `last.pt`.

**Backbone.** To use the new VQ in a fresh AR run, set `manifest` to the corresponding `*_correct_evaluator.jsonl`, `codecs` to `runs/token_ar/<dataset>/vae12.1/best.pt`, and `output` to a fresh run directory in your backbone config. Training is full-parameter on 4 GPUs.

```bash
conda activate tokenar
accelerate launch --config_file config/accelerate_qwen35_4gpu.yaml \
  --module tokenar_hoi.token_ar.train --config config/qwen35_4b_behave.yaml
```

Swap the config for OMOMO (`config/qwen35_4b_omomo.yaml`) or GRAB (`config/qwen35_4b_grab.yaml`). Resume with `--resume runs/token_ar/<dataset>/<run>/checkpoint-XXXXXXX` and the same process count. Modes `111` / `101` / `011` are trained jointly; `text_dropout: 0.5` applies only to object-to-human.

Backbone validation uses `selection_metric: paper` (needs the dataset's `motion_text_evaluator`). Every `validate_every` steps it generates `validation_windows` captioned val windows and logs the paper tables: text-to-HOI FID / R-Precision Top-1/2/3 / Diversity, object-to-human (with and without text) HandJPE / MPJPE / C_prec / C_rec / C_acc / c%, and human-to-object Ec / Ev2v, plus teacher-forced `val/token_ce` for reference. `best.json` follows a composite score (mean over tasks of the task's primary metric divided by its first-validation value; primary = FID, mean(HandJPE, MPJPE), mean(Ec, Ev2v)). The best checkpoint per task is also written to `best_text_to_hoi.json`, `best_object_to_human.json`, and `best_human_to_object.json`. Generation makes validation much slower than token CE; lower `validation_windows` or raise `validate_every` if needed. `selection_metric: token_ce` and `fid` still work.

The size ablation uses the same tasks, codebooks, and hyperparameters with Qwen3.5-9B-Base (`config/qwen35_9b_behave.yaml`, `config/qwen35_9b_omomo.yaml`, `config/qwen35_9b_grab.yaml`). Qwen3.5 has no 8B release. Launch those configs with the same accelerate file. Both pretrained backbones are read from `data/pretrained/Qwen3.5-4B-Base` and `data/pretrained/Qwen3.5-9B-Base`.

With canonical-scene codecs, text-to-HOI generates directly in canonical coordinates, and the evaluator transforms each ground-truth window into canonical coordinates for scoring. Object-to-human uses the ground-truth human's first-frame horizontal position and yaw to canonicalize the observed object trajectory. Training validation scores that task in the same canonical frame. Resuming an older run starts a new composite validation baseline and recomputes the affected best scores.

**Object-to-human (`101`, both text conditions)** uses the [OMOMO 24-joint evaluation](https://github.com/lijiaman/omomo_release/blob/main/evaluation_metrics.py#L248-L394) with joint errors displayed in **cm** as in Uni-HOI Table 2. [OMOMO's hand points](https://github.com/lijiaman/omomo_release/blob/main/trainer_full_body_manip_diffusion.py#L87-L93) are the middle finger bases (SMPL-X 28 and 43, indices 25 and 40 in our 73 joints). HandJPE uses those two positions without centering. MPJPE subtracts each pose's own pelvis per frame and averages over the 22 body joints and both hand points.

Each frame counts once. Contact means at least one hand point is strictly closer than 5 cm to an observed object vertex. Precision, recall, accuracy and predicted / real contact rates are fractions. Undefined precision or recall is zero. Scores are computed per window and averaged with equal window weight. Validation scores all valid frames for `101`. Offline `--eval-fps` can explicitly override that default. The protocol `omomo_24j_cm_v1` keeps one rollout per condition and window. Resuming a checkpoint from the old protocol resets the composite baseline, composite best and object-to-human best at the next paper validation.

R-Precision and Matching Score use L2-normalized text and motion embeddings. FID and Diversity use raw motion embeddings. Compare text alignment scores from runs that use the same embedding protocol.

## Evaluation

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.evaluate_codecs \
  --checkpoint runs/token_ar/behave/vae12.1/best.pt \
  --evaluator runs/token_ar/behave/motion_text_evaluator/last.pt \
  --split val --device cuda:0 \
  --output runs/eval_behave_vq

python -m tokenar_hoi.token_ar.benchmark \
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3/checkpoint-XXXXXXX \
  --motion-text-evaluator runs/token_ar/behave/motion_text_evaluator/last.pt \
  --split test --temperature 0 \
  --device cuda:0 --dtype bfloat16 \
  --output runs/eval_behave_backbone
```

`benchmark` reports text-to-HOI, object-to-human, and human-to-object. Replace `behave` with `omomo` or `grab` for the other datasets once the corresponding backbone checkpoint exists. `--output` must be a new directory. Metrics are written to `summary.json`.

Decoded contact distances are binarized with validation-calibrated thresholds of 4.10 cm for BEHAVE, 4.60 cm for GRAB, and 3.75 cm for OMOMO. Sampling exports the applied threshold and binary mask alongside the continuous offsets. Ground-truth contact labels and geometry-based contact metrics use the 5 cm definition.

## Visualization

```bash
conda activate tokenar
python -m tokenar_hoi.token_ar.sample \
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3/checkpoint-XXXXXXX \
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
  --checkpoint runs/token_ar/behave/qwen35_4b_tasks3/checkpoint-XXXXXXX \
  --output runs/token_ar/behave/refinement_cache \
  --device cuda:0 --dtype bfloat16

python -m tokenar_hoi.token_ar.train_refiner --config path/to/refiner.yaml
```

`benchmark` and `sample` accept an optional `--refiner` checkpoint. OMOMO freezes hand-pose residuals in the refiner; BEHAVE and GRAB do not.
