# Weakly-Supervised Score Alignment (`dDTW`)

Weakly-supervised audio-to-score alignment on the **[QuartSet](https://doi.org/10.5281/zenodo.17551000)** string quartet corpus using Differentiable Dynamic Time Warping (`dDTW`), comparing a strictly local 2D ResNet with `PerFrameGroupNorm` against a `librosa.feature.chroma_cqt` DSP baseline on full-movement subsequence localization (`subSDTW`).

## Repository Structure

- `model/` — Local 2D ResNet with `PerFrameGroupNorm` (`resnet.py`)
- `src/` — QuartSet dataset loading, 288-bin log-CQT extraction, and `.krn` score parsing (`quartset_data.py`)
- `configs/` — YAML experiment configs (e.g., `resnet_local_dedup_80epoch.yaml`)
- `train.py` — Weakly-supervised `SDTW` training loop (zero-mean $\ell_2$-normalized MSE, score deduplication, diagonal warmup)
- `scripts/` — Cache preparation (`prepare_cache.py`), strict & repeat-aware full-movement evaluation (`eval_strict_all.py`, `eval_repeat_all.py`), and plotting (`plot_model_vs_cqt.py`)
- `results/` — Evaluation JSON metrics and plots
- `paper/LaTeX_report/` — Final report (`main.tex`, figures, bibliography)

## Setup

1. Install dependencies in a Python 3.12 CUDA environment:
   ```bash
   pip install -r requirements.txt
   ```
2. Prepare the deduplicated feature cache:
   ```bash
   python scripts/prepare_cache.py
   ```

## Running Jobs (SLURM Template)

Save a template script (e.g., `run_job.sbatch`) with your cluster account and container/conda paths:

```bash
#!/bin/bash
#SBATCH --job-name=quartset-ddtw
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --account=<YOUR_SLURM_ACCOUNT>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
conda activate ddtw
cd "<PATH_TO_REPO>"

python "$@"
```

Submit training and evaluation jobs:

```bash
# Train 80-epoch local 2D ResNet (gamma=0.1, deduplicated QuartSet)
sbatch run_job.sbatch train.py --config configs/resnet_local_dedup_80epoch.yaml

# Strict repeat-free evaluation across all 8 unseen test movements (74 clips)
sbatch run_job.sbatch scripts/eval_strict_all.py \
  --checkpoint checkpoints/resnet_local_dedup_80epoch/best.pt \
  --dedup-dataset \
  --out-json results/eval_strict_80ep.json \
  --out-png results/eval_strict_80ep.png

# Repeat-aware evaluation (sweep W_M in {1.0, 2.0, 5.0})
sbatch run_job.sbatch scripts/eval_repeat_all.py \
  --checkpoint checkpoints/resnet_local_dedup_80epoch/best.pt \
  --dedup-dataset \
  --w-m 5.0 \
  --out-json results/eval_repeat_80ep_wm5.0.json \
  --out-png results/eval_repeat_80ep_wm5.0.png
```

## Main Results (`dedup74`, 8 Unseen Test Movements)

| Method / Regime | Hit@0.5 ↑ | Mean IoU ↑ | Median IoU ↑ | Median Err (s) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| CQT-chroma (Strict, $W_M=1.0$) | 67.6% | 0.590 | 0.787 | 0.97 |
| **2D ResNet (Strict, $W_M=1.0$)** | **77.0%** | **0.696** | **0.900** | **0.34** |
| CQT-chroma (Repeat, $W_M=1.0$) | 79.7% | 0.705 | 0.831 | 0.54 |
| **2D ResNet (Repeat, $W_M=1.0$)** | **90.5%** | **0.824** | **0.920** | **0.25** |
| CQT-chroma (Repeat, $W_M=2.0$) | 87.8% | 0.796 | 0.914 | **0.25** |
| **2D ResNet (Repeat, $W_M=2.0$)** | **91.9%** | **0.832** | **0.930** | **0.25** |
| CQT-chroma (Repeat, $W_M=5.0$) | 86.5% | 0.783 | 0.917 | **0.23** |
| **2D ResNet (Repeat, $W_M=5.0$)** | **93.2%** | **0.832** | **0.932** | 0.25 |

## Training Alignment Diagnostics (Sample)

Validation `SDTW` diagnostics (`C`, `D`, `E`, `H` matrices on `1788-0`) showing convergence from Epoch 1 (`loss=0.1361`) to Epoch 80 (`loss=0.0199`):

| Epoch 1 | Epoch 80 |
| :---: | :---: |
| ![Epoch 1](results/train_diag_ep001.png) | ![Epoch 80](results/train_diag_ep080.png) |
