#!/bin/bash
#SBATCH --job-name=tautbench_mace
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/02b_mace_gpu.%j.out
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/genentech_project/tautomer-mlip-bench}"
cd "$REPO_DIR"
mkdir -p logs results

ENV_PREFIX="${ENV_PREFIX:-$HOME/miniforge3/envs/tautbench}"
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"

SCR="/scratch/users/$USER/tautbench_cache"
mkdir -p "$SCR/torch" "$SCR/hf" "$SCR/tmp" "$SCR/mpl" "$SCR/pip"
export TORCH_HOME="$SCR/torch"
export HF_HOME="$SCR/hf"
export TMPDIR="$SCR/tmp"
export MPLCONFIGDIR="$SCR/mpl"
export PIP_CACHE_DIR="$SCR/pip"

echo "=== 1. Ensure PyTorch supports torch.jit.script for MACE-OFF23 ==="
python -c "import torch; assert hasattr(torch.jit, 'script'); print('PyTorch', torch.__version__, 'CUDA:', torch.cuda.is_available())" || \
  pip install "torch==2.6.0"

echo ""
echo "=== 2. Re-curate dataset to attach Chodera B3LYP/aug-cc-pVTZ/SMD DFT reference ==="
tautbench-curate --config configs/benchmark.yaml

echo ""
echo "=== 3. FDA Drugs Panel: MACE-OFF23 (SP) ==="
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/fda_drug_tautomers.csv \
  --methods mace_off \
  --output-dir results/fda_drugs \
  --overwrite
tautbench-eval --config configs/benchmark.yaml --summary results/fda_drugs/benchmark_summary.csv

echo ""
echo "=== 4. Main Benchmark (467 pairs): MACE-OFF23 (SP + Relaxed ablation) ==="
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/tautomer_pairs.csv \
  --methods mace_off \
  --output-dir results \
  --overwrite

tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/tautomer_pairs.csv \
  --methods mace_off \
  --output-dir results \
  --relax \
  --overwrite

echo ""
echo "=== 5. Final evaluation with DFT + MACE-OFF23 + AIMNet2 + GFN2-xTB + MMFF94s ==="
tautbench-eval --config configs/benchmark.yaml --summary results/benchmark_summary.csv

echo "All done! Check results/metrics_table.md, results/top_outliers.csv, and results/figures/"
