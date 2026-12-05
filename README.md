# DARE — UCM Main Experiment

This repository contains the **UCM main experiment only**: CLIP ViT-B/32
initialized from GeoRSCLIP RET-2, grounding-guided residual adapters,
unmatched-aware semantic coverage transport (USCT), and direction-aware
density calibration (DDC).

It does **not** contain ablation studies, parameter sweeps, comparison-method
experiments, case-study generation, datasets, grounding caches, pretrained
weights, trained checkpoints, logs or prediction exports.

## 1. Installation

The historical training environment used Python 3.8 and PyTorch 2.0.0. Use
Python **3.10** for this cleaned release, which uses `str.removeprefix`.

```bash
conda create -n dare python=3.10 -y
conda activate dare
pip install -r requirements.txt
```

Install a compatible CUDA build of PyTorch/torchvision for your GPU if the
default wheels do not match your system. The code runs one process on one GPU;
`torchrun`, NCCL setup and distributed launch scripts are not required.

The historical OpenCLIP fork is vendored under `third_party/open_clip/` to
preserve its feature extraction and checkpoint layout. Do not replace it with
an unrelated installed OpenCLIP version. Its BPE vocabulary is included as a
tokenizer resource, **not** a model weight.

## 2. External files (not distributed)

Prepare the following files separately, then edit paths in `configs/ucm.yaml`:

```text
data/UCM_Captions/
    ucm_train.json
    ucm_test.json
    grounded_pseudolabels_v2.pt
    ... image files referenced by the annotations ...
pretrain/
    RS5M_ViT-B-32_RET-2.pt
```

Obtain UCM-Captions under its dataset terms and the RET-2 backbone from the
[GeoRSCLIP / RS5M project](https://github.com/om-ai-lab/RS5M).
No checkpoint is downloaded automatically by the training/evaluation entrypoints.

### Annotation format

The **training** JSON is a list with one caption string per row. Preserve the
original order and split; do not generate a new split:

```json
[
  {"image": "images/example.tif", "image_id": "example", "caption": "a caption for this image"}
]
```

The **test** JSON has one row per image and a list of its five reference captions:

```json
[
  {"image": "images/example.tif", "caption": ["caption one", "caption two", "caption three", "caption four", "caption five"]}
]
```

These snippets specify the schema; they are not experimental samples. The
historical UCM split has 1,680 training images / 8,400 training pairs and
210 test images / 1,050 test captions. Image paths are relative to `image_root`.

### Training-only grounding cache

The grounding cache is an external training artifact, not a learned model
weight. It is deliberately not uploaded. The exact cache used in the historical
run, or its original detector-output shards, is needed to reproduce that
grounding supervision. This release does not substitute a newly invented
detector/heatmap recipe.

`torch.load(cache)` must return:

| Key | Shape / meaning |
|---|---|
| `image_names` | Training image paths in first-occurrence order in `ucm_train.json` |
| `phrase_ids` | int64 `[I, C, 77]`, CLIP-tokenized grounded concepts |
| `masks` | float32 `[I, C, 49]`, nonnegative patch heatmaps |
| `valid` | bool `[I, C]` |
| `confidence` | float32 `[I, C]` |
| `background` | bool `[I, C, 49]`, conservative background patch masks |

If you have the original grounding JSONL shards, pack them using:

```bash
python tools/merge_grounding.py \
  --ann data/UCM_Captions/ucm_train.json \
  --shards /path/to/original_shard0.jsonl /path/to/original_shard1.jsonl \
  --output data/UCM_Captions/grounded_pseudolabels_v2.pt
```

Each JSONL record contains `image`, `concepts` (a list of strings), `masks`,
`confidence` and `background`, in the same concept order. This tool only
packages existing detector outputs; it does not run Grounding-DINO or download
its weights. Supervision is restricted to concepts whose token sequences occur
in the **current paired caption**, with confidence at least 0.15. Inference
requires neither the grounding model nor this cache.

## 3. Train the main experiment

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/ucm.yaml \
  --output outputs/ucm_seed3
```

On Windows, run the same Python command after setting `CUDA_VISIBLE_DEVICES`
with your shell's syntax. `scripts/train_ucm.sh` is an optional Linux wrapper.

The output directory contains the resolved config, epoch metrics,
`checkpoint_best.pth` and `results.json`. Existing runs are not overwritten.
Generated outputs and weights are ignored by Git.

### Main-experiment settings

| Setting | Value |
|---|---|
| Backbone | GeoRSCLIP RET-2, CLIP ViT-B/32; full backbone fine-tuning |
| Input / embedding | 224 × 224 / 512 dimensions |
| Training seed / epochs / batch size | 3 / 30 / 32 |
| Mix-3 | Three image identities contribute two caption entries each; 26 singleton identities fill the other slots |
| Residual adapter bottleneck | 64 |
| USCT entropy coefficient / Sinkhorn iterations | 0.07 / 10 (iterations, not epochs) |
| Local reranking | Union of the bidirectional global Top-64 candidate pairs |
| Fusion / dustbin raw initialization | −4.0 / 3.0 |
| DDC `(tau_I, beta_I, tau_T, beta_T)` initialization | `(0.01, 0.95, 0.012, 0.70)` |
| Grounding temperature / confidence threshold | 0.07 / 0.15 |
| Positive / background response thresholds | 0.15 / 0.01 |
| Calibration margin | 0.05 |
| Grounding / calibration loss weights | 0.2 / 0.1 |
| Optimizer | Historical Transformers AdamW, betas `(0.9, 0.98)`, eps `1e-8` |
| Backbone learning rate | `5e-8` |
| New-module learning rate | `1e-6` (`20 ×` backbone rate) |
| Weight decay | 0.04, with the historical name-based no-decay groups |
| Schedule | Linear warmup over 10% of scheduled steps, then linear decay |

These are the **actual archived main-run settings**, not a later manuscript
hyperparameter description. The archived objective was
`L_ret + 0.2 L_gnd + 0.1 L_cal`; it did not use a shared weight of 0.8.
The independent DDC scalars used the same `1e-6` new-module learning rate:
the historical `1e-4` scalar override matched only unused symmetric-DDC names.

Historical sampling and scheduler behavior are retained: the sampler yields
complete batches using `floor(8400/32)` steps per epoch, whereas the schedule
was configured using `ceil(8400/32)`. Caption pools are cycled as in the source.
Raw local CLIP features are detached before adapter refinement, while global
retrieval still fine-tunes the backbone.

### Checkpoint-selection protocol

The archived experiment evaluated the **test set after each epoch** and saved
the checkpoint with the highest two-decimal test mR, keeping the first maximum.
This release preserves that protocol explicitly as `test_best_mr`; it is **not
validation-set model selection** and should not be described as such.

During inference, DDC estimates density from **all test queries** separately
for I2T and T2I. Training uses the current mini-batch. This repository contains
the original main setting, not the independent-query-bank diagnostic.

## 4. Evaluate a checkpoint

Provide your own main-model checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --config configs/ucm.yaml \
  --checkpoint /path/to/checkpoint_best.pth
```

Optional prediction export:

```bash
python evaluate.py --checkpoint /path/to/checkpoint_best.pth \
  --scores outputs/ucm/scores_test.npz
```

Weights must come from a trusted source. Evaluation uses strict checkpoint
loading and the same preprocessing, lexical-token mask, USCT fusion and DDC
formula as the main experiment. Historical parameter names (`hadt_*`, `usct_*`)
are retained for checkpoint compatibility. New training code does not require
legacy baseline modules.

## 5. Archived main result

| Dataset | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | mR |
|---|---:|---:|---:|---:|---:|---:|---:|
| UCM, seed 3, epoch 23 | 30.48 | 65.24 | 85.71 | 26.29 | 71.81 | 98.48 | 63.00 |

Values are percentages. mR is the mean of the six recalls. This row is an
**archived result from the original checkpoint**, not a claim that the cleaned
release has been retrained or reevaluated with UCM weights. No weights or score
matrices accompany the repository.

## 6. Tests and source cleanup

```bash
pip install -r requirements-test.txt
python -m pytest -q
```

Tests do not need data, weights or internet access. The backbone test constructs
the actual 12-layer ViT-B/32 and text transformer; it is not a reduced model.

Release verification on CPU (Python 3.12, torch 2.5.1+cpu, torchvision
0.20.1+cpu) passed all 11 tests. Additional local comparison against the archived
source checked:

- Identical main objective and parameter gradients on identical feature inputs.
- Identical partial-Sinkhorn output and 30-epoch Mix-3 sampling sequences.
- Identical metric output on the archived UCM prediction export (mR 63.00).

These are implementation checks, not an additional benchmark training run.
The cleaned release was not retrained for 30 epochs and no new UCM checkpoint
was evaluated during packaging.

```text
configs/ucm.yaml       Main settings and portable external paths
train.py              Single-process main training entrypoint
evaluate.py           Main checkpoint evaluation
dare/model.py         Residual adapters, grounding loss, USCT and DDC
dare/data.py          UCM loading, preprocessing and Mix-3 sampling
dare/engine.py        Training, Top-64-union inference and retrieval metrics
dare/optim.py         Historical optimizer groups and schedule
tools/merge_grounding.py  Original detector-shard cache packaging
tests/                Main-code regression tests
third_party/          Historical CLIP code, vocabulary and license notices
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and licensing.
