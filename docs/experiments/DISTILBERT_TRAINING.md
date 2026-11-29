# DistilBERT Training — Reproducibility Guide

This document describes the data preparation, preprocessing, shuffling, training, and evaluation workflow for the DistilBERT model used in the Issue Intent classification project.

It documents the current training workflow and the provenance of the originally recorded model results. The current pipeline supports repeatable data preparation and deterministic training-data shuffling, but it does not recreate the exact historical training order used for the recorded model.

Before running the workflow, install the optional training dependencies from the repository root:

```bash
uv sync --extra training
```

This installs PyTorch, Transformers, and the CUDA 12.6 dependencies configured for Linux x86_64. Core project dependencies remain separate from the training environment.

The project uses the NLBSE 2023 Issue Report Classification dataset with four target classes:

- `bug`
- `documentation`
- `feature`
- `question`

---

## 1. Model Overview

The model is based on:

- **Base model:** `distilbert/distilbert-base-uncased`
- **Task:** Multi-class sequence classification
- **Input:** GitHub issue title and body
- **Number of classes:** 4
- **Primary evaluation metric:** Micro F1
- **Additional metrics:** Macro F1, Weighted F1, and per-class metrics

The training implementation is located in:

```text
src/models/train_transformer.py
```

The model uses a title-aware input construction strategy with a configurable title token budget.

---

## 2. Dataset Preparation

The training pipeline expects the prepared dataset to contain the following columns:

| Column | Description |
|---|---|
| `title` | GitHub issue title |
| `body` | GitHub issue description |
| `labels` | Target classification label |

### 2.1 Download the raw dataset

Download the official NLBSE'23 training and test datasets:

- [Training dataset](https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz)
- [Official test dataset](https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-test.csv.tar.gz)

Create the raw data directory:

```bash
mkdir -p data/raw
```

Download both archives:

```bash
curl -L "https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-train.csv.tar.gz" \
    -o data/raw/train.tar.gz

curl -L "https://tickettagger.blob.core.windows.net/datasets/nlbse23-issue-classification-test.csv.tar.gz" \
    -o data/raw/test.tar.gz
```

Inspect the archive contents before extraction:

```bash
tar -tzf data/raw/train.tar.gz
tar -tzf data/raw/test.tar.gz
```

Extract both archives into `data/raw/`:

```bash
tar -xzf data/raw/train.tar.gz -C data/raw/
tar -xzf data/raw/test.tar.gz -C data/raw/
```

After extraction, ensure the CSV files are available at these expected paths:

```text
data/raw/
├── nlbse23-issue-classification-train.csv
└── nlbse23-issue-classification-test.csv
```

If the extracted filenames differ, rename the files to match the expected paths.

The training preparation script uses the training CSV by default. The official test set is kept separate and is only used for final evaluation.

The dataset contains issue IDs, labels, titles, bodies, and author associations. See the [official NLBSE'23 dataset repository](https://github.com/nlbse2023/issue-report-classification) for dataset details.

### 2.2 Prepare the dataset

The preparation stage processes the original NLBSE 2023 training dataset and applies the project's data-quality and deduplication rules.

Run:

```bash
uv run python -m src.data.prepare
```

The prepared dataset is saved under `data/processed/`.

The preparation process handles duplicate records, conflicting labels, and missing values according to the project's data preparation policy.

### 2.3 Create the train/validation split

Run:

```bash
uv run python -m src.data.split
```

The dataset is split using stratified sampling with a fixed random state.

| Parameter | Value |
|---|---:|
| Training size | 85% |
| Validation size | 15% |
| Random state | 42 |
| Stratification | Enabled |

The resulting datasets are saved as:

```text
data/processed/
├── train.csv
├── validation.csv
└── split_report.json
```

The recorded split contains 1,038,684 training rows and 183,298 validation rows, with no exact text overlap between the two splits.

### 2.4 Structured preprocessing

The transformer training dataset uses the `structured_v1` preprocessing pipeline.

Run:

```bash
uv run python -m src.preprocessing.build_dataset
```

This generates:

```text
data/processed/structured_v1/
├── train.parquet
├── validation.parquet
└── manifest.json
```

The implementation is located in:

```text
src/preprocessing/build_dataset.py
```

The preprocessing implementation and experiment configurations are located in:

```text
src/preprocessing/structured.py
src/preprocessing/experiment_configs.py
```

The selected configuration is **E4**.

#### E4 configuration

| Transformation | Enabled |
|---|---|
| Remove HTML comments | Yes |
| Normalize Markdown | Yes |
| Normalize URLs and absolute paths | Yes |
| Remove empty template placeholders | Yes |
| Compress repeated lines | No |
| Replace fenced code blocks | Yes |
| Normalize whitespace | Yes |
| Selective code compression | No |

Preprocessing is applied to the issue body only. Titles remain unchanged.

Fenced code blocks are replaced with the `CODE` marker under this configuration.

The preprocessing configuration is recorded in `manifest.json`, together with source and output fingerprints.

### Recorded preprocessing statistics

| Dataset | Rows | Body character reduction |
|---|---:|---:|
| Training | 1,038,684 | 50.53% |
| Validation | 183,298 | 51.75% |

These values describe the recorded dataset artifacts, not guaranteed values for a different source dataset or preprocessing implementation.

---

## 3. Training Data Shuffling

The training dataset is shuffled before transformer training using DuckDB.

Implementation:

```text
src/data/shuffle_transformer_train.py
```

Run:

```bash
uv run python -m src.data.shuffle_transformer_train \
    --input data/processed/structured_v1/train.parquet \
    --output data/processed/transformer/train_shuffled.parquet \
    --seed 42 \
    --memory-limit 2GB \
    --row-group-size 10000
```

The shuffle operation uses a seeded ordering to produce a reproducible row sequence for the same input dataset and compatible DuckDB version.

After shuffling, the script verifies data integrity by comparing:

- Total row count.
- Label distribution.
- Aggregate SHA-256 digest sum.
- Aggregate SHA-256 digest XOR.

The output is accepted only when the input and output fingerprints match.

The shuffle report is saved alongside the generated Parquet file:

```text
train_shuffled.shuffle_report.json
```

The report includes the shuffle configuration, DuckDB version, input fingerprint, output fingerprint, and verification status.

---

## 4. Training Configuration

The training implementation is:

```text
src/models/train_transformer.py
```

The following configuration was used for the recorded full training run:

| Parameter | Value |
|---|---:|
| Model | `distilbert/distilbert-base-uncased` |
| Epochs | 3 |
| Batch size | 8 |
| Gradient accumulation | 4 |
| Effective batch size | 32 |
| Maximum sequence length | 256 |
| Title token budget | 48 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Early stopping patience | 2 |
| Random seed | 42 |
| Smoke test | Disabled |

The effective batch size is calculated as:

```text
batch_size × gradient_accumulation
= 8 × 4
= 32
```

The training process evaluates the model on the validation set after each epoch and selects the best checkpoint according to validation Macro F1.

---

## 5. Recorded Run Provenance

The originally reported DistilBERT training run was performed on Kaggle across two sessions. Training was resumed in the second session using the `--resume` option.

The recorded run used an earlier version of the training-data shuffle implementation. That implementation assigned row numbers using `row_number() OVER ()` without an explicit ordering before applying the seeded shuffle.

The current implementation uses a deterministic ordering based on `title`, `body`, and `labels` before applying the seeded hash-based shuffle.

Consequently, the current shuffle implementation produces a different training-data order from the historical run. Although the current workflow improves reproducibility, it does not recreate the exact training sequence used to obtain the originally reported model results.

The recorded validation and official-test metrics therefore refer to the original saved run artifacts, not to a newly executed run of the current pipeline.

The original training checkpoint and generated datasets are not included in the Git repository. Resuming the historical run requires access to its original training checkpoint and matching dataset artifacts.

---

## 6. Running Training

Run the following command from the repository root after preparing and shuffling the datasets:

```bash
uv run python -m src.models.train_transformer \
    --train data/processed/transformer/train_shuffled.parquet \
    --validation data/processed/structured_v1/validation.parquet \
    --output-dir data/processed/transformer/distilbert \
    --epochs 3 \
    --batch-size 8 \
    --grad-accum 4 \
    --max-length 256 \
    --title-budget 48 \
    --lr 2e-5 \
    --weight-decay 0.01 \
    --warmup-ratio 0.1 \
    --patience 2 \
    --seed 42
```

This command starts a fresh training run.

**Important:** Do not add `--resume` when starting a new experiment.

### 6.1 Resume an interrupted run

To resume training from a previously saved checkpoint, use the same output directory and add:

```bash
--resume
```

For example:

```bash
uv run python -m src.models.train_transformer \
    --train data/processed/transformer/train_shuffled.parquet \
    --validation data/processed/structured_v1/validation.parquet \
    --output-dir data/processed/transformer/distilbert \
    --epochs 3 \
    --batch-size 8 \
    --grad-accum 4 \
    --max-length 256 \
    --title-budget 48 \
    --lr 2e-5 \
    --weight-decay 0.01 \
    --warmup-ratio 0.1 \
    --patience 2 \
    --seed 42 \
    --resume
```

A resumed run should use the same training configuration, input datasets, and compatible software environment as the original run.

The `--resume` option restores the training state from `last.pt` in the specified output directory. The best inference checkpoint under `best/` is not used as a training-resume checkpoint.

The training configuration and dataset inputs should remain unchanged when resuming an existing run.

The training checkpoint stores:

- Model state.
- Optimizer state.
- Learning-rate scheduler state.
- Mixed-precision scaler state, when applicable.
- Completed epoch.
- Best validation Macro F1.
- Early stopping state.
- Training history.
- Random number generator states.

The checkpoint is saved after every completed epoch.

### 6.2 Stop after a specific epoch

The optional argument:

```bash
--stop-after-epoch 1
```

can be used to stop after a specified number of completed epochs.

This is useful for controlled experiments and staged training.

---

## 7. Training Artifacts

The training output directory contains the following artifacts:

```text
distilbert/
├── best/
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer files
├── last.pt
├── history.json
└── run_config.json
```

| Artifact | Purpose |
|---|---|
| `best/` | Best validation checkpoint for inference |
| `last.pt` | Training checkpoint used for resuming |
| `history.json` | Epoch-level training and validation metrics |
| `run_config.json` | Training configuration and execution status |

The run configuration records the current run status:

- `running`
- `completed`
- `stopped`
- `early_stopped`
- `failed`

The configuration is updated during training, allowing the execution state to be inspected even if training does not finish normally.

### Important distinction

The `best/` directory is intended for model inference and evaluation.

The `last.pt` checkpoint is intended for training resumption.

Saving the best inference model does not replace the need to retain the training checkpoint.

### Published Model Artifacts

The trained DistilBERT artifacts are available in the project's [Hugging Face repository](https://huggingface.co/mazenalasas/issue-intent-onnx).

The repository includes:

- `pytorch/`: Best model weights and tokenizer files for inference and evaluation.
- `training/last.pt`: Full training checkpoint for resuming training.
- `training/history.json`: Recorded training and validation history.
- `training/run_config.json`: Recorded training configuration and run status.

The PyTorch inference checkpoint can be downloaded from the `pytorch/` directory. The training checkpoint is stored separately under `training/last.pt`.

---

## 8. Official Test Evaluation

The official test set is prepared separately from the training and validation datasets.

### 8.1 Prepare the official test dataset

After downloading and extracting the official test CSV, run:

```bash
uv run python -m src.preprocessing.prepare_official_test \
    --source data/raw/nlbse23-issue-classification-test.csv \
    --output data/processed/official_test_e4.parquet
```

This applies the E4 structured preprocessing configuration to the issue bodies and generates a Parquet dataset for evaluation.

### 8.2 Evaluate a trained checkpoint

Run the evaluation script using the best saved inference checkpoint:

```bash
uv run python -m src.models.evaluate_transformer \
    --test data/processed/official_test_e4.parquet \
    --checkpoint data/processed/transformer/distilbert/best \
    --output-dir data/processed/evaluation/official_test \
    --batch-size 16 \
    --max-length 256 \
    --title-budget 48 \
    --seed 42 \
    --device auto
```

The output directory must not already exist.

The evaluation generates:

- `test_predictions.parquet`
- `test_metrics.json`
- `test_classification_report.csv`
- `test_confusion_matrix.csv`

The evaluation script reports Micro F1, Macro F1, Weighted F1, accuracy, per-class metrics, and inference time.

**Note:** This command documents how to evaluate an available checkpoint. It is not required to reproduce the historical results, and the original checkpoint must be available before running it.

---

## 9. Recorded Training Results

The recorded full training run achieved its best validation Macro F1 at epoch 3.

### Validation history

| Epoch | Train Loss | Validation Loss | Micro F1 | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 0.41255 | 0.35825 | 0.88063 | 0.77339 | 0.87710 |
| 2 | 0.32933 | 0.34179 | 0.88515 | 0.78453 | 0.88201 |
| 3 | 0.28209 | 0.35377 | 0.88367 | **0.78836** | 0.88184 |

### Best validation result

| Metric | Score |
|---|---:|
| Micro F1 | 88.37% |
| Macro F1 | **78.84%** |
| Weighted F1 | 88.18% |

The best checkpoint was selected using validation Macro F1.

### Official evaluation

The recorded official evaluation results were:

| Metric | Score |
|---|---:|
| Micro F1 | 88.66% |
| Macro F1 | 79.12% |

The official evaluation results are separate from the validation metrics and should not be interpreted as validation performance.

---

## 10. Artifact Storage

Large datasets and model checkpoints are not tracked in Git.

The following artifacts should be retained outside the repository:

```text
data/
├── processed/
│   ├── train.csv
│   ├── validation.csv
│   ├── split_report.json
│   ├── preparation_report.json
│   ├── structured_v1/
│   │   ├── train.parquet
│   │   ├── validation.parquet
│   │   └── manifest.json
│   └── transformer/
│       ├── train_shuffled.parquet
│       ├── train_shuffled.shuffle_report.json
│       └── distilbert/
│           ├── best/
│           ├── last.pt
│           ├── history.json
│           └── run_config.json
```

The exact storage location may differ between local development and cloud training environments.

The repository should contain the code and documentation required to regenerate these artifacts, not the large generated files themselves.

---

## 11. Reproducibility Considerations

The current training workflow uses explicit random seeds for dataset splitting, data shuffling, model initialization, and transformer data loading.

Reproducibility applies to the documented data preparation and ordering procedures under compatible inputs and software versions. It does not guarantee bit-for-bit identical model weights or evaluation scores across different hardware and execution environments.

Training checkpoints preserve the model, optimizer, scheduler, and random number generator states to support resuming interrupted runs.

For reproducible experiments, retain the following information:

- Git commit hash.
- Python and dependency versions.
- CUDA and hardware information.
- Dataset fingerprints.
- DuckDB version and shuffle configuration.
- Training configuration.
- Training and validation metrics.

Dataset manifests and shuffle reports provide fingerprints for verifying generated datasets.

**Historical run limitation:** The originally recorded DistilBERT run used an earlier non-deterministic shuffle implementation on Kaggle. The current deterministic shuffle implementation produces a different row order. Therefore, the current workflow should not be described as an exact reproduction of the historical training run or its reported metrics.

Exact numerical reproducibility may also vary across hardware, CUDA versions, library versions, and execution environments.

---

## 12. End-to-End Workflow

The complete workflow is:

```text
NLBSE Raw Dataset
        |
        v
Dataset Preparation
        |
        v
Train / Validation Split
        |
        v
Structured Preprocessing (E4)
        |
        v
Parquet Datasets
        |
        v
Shuffle Training Dataset
        |
        v
Fingerprint Verification
        |
        v
DistilBERT Training
        |
        v
Validation Evaluation
        |
        v
Best Model + Training Checkpoints
        |
        v
Official Test Preprocessing
        |
        v
Official Test Evaluation
        |
        v
Final Evaluation Reports
```

Run the stages in order:

1. Prepare the raw dataset.
2. Generate the train/validation split.
3. Build the `structured_v1` datasets.
4. Shuffle the training Parquet dataset.
5. Verify the shuffle report.
6. Train DistilBERT.
7. Retain the best model and training checkpoints.
8. Prepare the official test dataset and evaluate the selected checkpoint using the official evaluation script.

This workflow provides a documented path from the prepared source data to the final trained DistilBERT model.