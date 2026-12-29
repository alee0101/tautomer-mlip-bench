#!/bin/bash
#SBATCH --job-name=tautbench_xtb
#SBATCH --partition=normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/01_xtb.%j.out
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/genentech_project/tautomer-mlip-bench}"
cd "$REPO_DIR"
mkdir -p logs results

ENV_PREFIX="${ENV_PREFIX:-$HOME/miniforge3/envs/tautbench}"
export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"

# Keep scratch caches off $HOME
SCR="/scratch/users/$USER/tautbench_cache"
mkdir -p "$SCR/tmp" "$SCR/mpl"
export TMPDIR="$SCR/tmp"
export MPLCONFIGDIR="$SCR/mpl"
export OMP_STACKSIZE=4G

echo "=== 1. Running 6-pair smoke test (includes 2-hydroxypyridine <-> 2-pyridone) ==="
tautbench-curate --config configs/benchmark.yaml --smoke
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/smoke_pairs.csv \
  --methods xtb \
  --output-dir results/smoke \
  --workers 4

echo ""
echo "=== 2. Curating & running FDA Drug Case-Study Panel (10 clinical/MedChem drugs) ==="
tautbench-curate --config configs/benchmark.yaml --drugs
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/fda_drug_tautomers.csv \
  --methods xtb \
  --output-dir results/fda_drugs \
  --workers 4

echo ""
echo "=== 3. Curating full choderalab/tautomer-data benchmark ==="
tautbench-curate --config configs/benchmark.yaml

echo ""
echo "=== 4. Running GFN2-xTB (ALPB water + gas SP) across curated dataset ==="
# 8 workers x 2 OpenMP threads/worker = 16 CPUs
tautbench-run --config configs/benchmark.yaml \
  --dataset data/curated/tautomer_pairs.csv \
  --methods xtb \
  --output-dir results \
  --workers 8

echo "Done! Next step: sbatch slurm/02_mlip_gpu.sbatch"
