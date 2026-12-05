# DARE — UCM Main Experiment

This repository contains the **UCM main experiment only**: pretrained
CLIP ViT-B/32, grounding-guided residual adapters,
unmatched-aware semantic coverage transport (USCT), and direction-aware
density calibration (DDC).

It does **not** contain ablation studies, parameter sweeps, comparison-method
experiments, case-study generation, datasets, grounding caches, pretrained
weights, trained checkpoints, logs or prediction exports.

## 1. Installation

Use Python **3.10** and the dependencies below. This release uses
`str.removeprefix` and pins PyTorch 2.0.0 in `requirements.txt`.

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
```

Obtain UCM-Captions under its dataset terms. The configuration selects the
standard pretrained CLIP ViT-B/32 weights using `pretrained: openai`. Training
loads these weights from the backend's cache, downloading them on first use
if necessary. For offline training, `pretrained` can instead point to a local
CLIP ViT-B/32 checkpoint. Model weights are not included in this repository.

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
weight. It is not uploaded. Prepare a cache matching the training annotations,
or package the corresponding original detector-output shards using the tool
below. This release does not substitute a different detector/heatmap recipe.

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
in the **current paired caption**, with confidence at least 0.20. Inference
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
| Backbone | Pretrained CLIP ViT-B/32; full backbone fine-tuning |
| Input / embedding | 224 × 224 / 512 dimensions |
| Training seed / epochs / batch size | 3 / 20 / 32 |
| Mix-3 | Three image identities contribute two caption entries each; 26 singleton identities fill the other slots |
| Residual adapter bottleneck | 64 |
| USCT entropy coefficient / Sinkhorn iterations | 0.10 / 10 (iterations, not epochs) |
| Local reranking | Union of the bidirectional global Top-64 candidate pairs |
| Fusion / dustbin raw initialization | −4.0 / 3.0 |
| DDC `(tau_I, beta_I, tau_T, beta_T)` initialization | `(0.01, 0.95, 0.012, 0.70)` |
| Grounding temperature / confidence threshold | 0.07 / 0.20 |
| Positive / background response thresholds | 0.15 / 0.01 |
| Calibration margin | 0.05 |
| Auxiliary loss weight | `lambda = 0.4`, shared by grounding and calibration |
| Optimizer | Historical Transformers AdamW, betas `(0.9, 0.98)`, eps `1e-8` |
| Initial learning rate | `2e-6` for all trainable parameters (`lr_mult = 1`) |
| Weight decay | 0.04, with the historical name-based no-decay groups |
| Schedule | Linear warmup over 10% of scheduled steps, then linear decay |

The main settings above follow the manuscript. The training objective is
`L_ret + lambda * (L_gnd + L_cal)`, with `lambda = 0.4` controlled by
`local_supervision_weight`. The backbone, residual adapters, USCT and DDC
all use the same initial learning rate of `2e-6`.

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

## 5. Paper-reported result

| Dataset | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | mR |
|---|---:|---:|---:|---:|---:|---:|---:|
| UCM | 30.00 | 62.38 | 85.71 | 26.57 | 72.00 | 98.67 | 62.56 |

Values are percentages. mR is the mean of the six recalls. This row reports
the manuscript's UCM results. The paper-aligned configuration has not been
retrained or benchmarked during this code update. No weights or score matrices
accompany the repository.

## 6. Tests and source cleanup

```bash
pip install -r requirements-test.txt
python -m pytest -q
```

Tests do not need data, weights or internet access. The backbone test constructs
the actual 12-layer ViT-B/32 and text transformer; it is not a reduced model.

CPU regression checks cover the paper-aligned configuration, standard pretrained
weight selection, shared auxiliary-loss weighting, optimizer learning rates,
Mix-3 sampling, partial transport, reranking and retrieval metrics. They are
implementation checks, not additional benchmark training runs. The current
configuration and its reported paper result are kept distinct from a fresh
reproduction measurement.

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
