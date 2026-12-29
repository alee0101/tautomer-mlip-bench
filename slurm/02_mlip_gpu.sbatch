#!/bin/bash
#SBATCH --job-name=tautbench_mlip
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/02_mlip_gpu.%j.out
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/genentech_project/tautomer-mlip-bench}"
cd "$REPO_DIR"
mkdir -p logs results

ENV_PREFIX="${ENV_PREFIX:-$HOME/miniforge3/envs/tautbench}"
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"

SCR="/scratch/users/$USER/tautbench_cache"
mkdir -p "$SCR/torch" "$SCR/hf" "$SCR/tmp" "$SCR/mpl"
export TORCH_HOME="$SCR/torch"
export HF_HOME="$SCR/hf"
export TMPDIR="$SCR/tmp"
export MPLCONFIGDIR="$SCR/mpl"

python -c "import torch; print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "=== 1. FDA Drug Case-Study Panel: MACE-OFF23 + AIMNet2 ==="
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/fda_drug_tautomers.csv \
  --methods mace_off,aimnet2 \
  --output-dir results/fda_drugs
tautbench-eval --config configs/benchmark.yaml --summary results/fda_drugs/benchmark_summary.csv

echo ""
echo "=== 2. Main Tautobase Benchmark: Single-point MACE-OFF23 + AIMNet2 on xTB(ALPB) geoms ==="
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/tautomer_pairs.csv \
  --methods mace_off,aimnet2 \
  --output-dir results

echo ""
echo "=== 3. Ablation: Full MLIP geometry relaxation (checks proton-transfer / collapse) ==="
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/tautomer_pairs.csv \
  --methods mace_off,aimnet2 \
  --output-dir results \
  --relax

echo ""
echo "=== 4. Running statistical & SBDD evaluation + generating all 5 publication figures ==="
tautbench-eval --config configs/benchmark.yaml --summary results/benchmark_summary.csv

echo "All done! Check results/metrics_table.md, results/top_outliers.csv, results/fda_drugs/, and results/figures/"
