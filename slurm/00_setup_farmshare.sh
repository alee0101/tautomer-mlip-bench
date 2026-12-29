#!/bin/bash
# One-time FarmShare environment setup for tautomer-mlip-bench.
# Usage (from ~/genentech_project/tautomer-mlip-bench on FarmShare):
#   bash slurm/00_setup_farmshare.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-tautbench}"
CONDA_BASE="${CONDA_BASE:-$HOME/miniforge3}"
ENV_PREFIX="$CONDA_BASE/envs/$ENV_NAME"

# Keep pip / PyTorch / HuggingFace caches on /scratch to avoid $HOME quota limits
SCR="/scratch/users/$USER/tautbench_cache"
mkdir -p "$SCR/pip" "$SCR/torch" "$SCR/hf" "$SCR/tmp"
export PIP_CACHE_DIR="$SCR/pip"
export TORCH_HOME="$SCR/torch"
export HF_HOME="$SCR/hf"
export TMPDIR="$SCR/tmp"

if [ ! -d "$ENV_PREFIX" ]; then
  echo "Creating conda environment at $ENV_PREFIX ..."
  "$CONDA_BASE/bin/conda" create -y -p "$ENV_PREFIX" \
    -c conda-forge \
    python=3.11 xtb rdkit ase numpy pandas scipy pyyaml matplotlib seaborn pyarrow tqdm pytest
else
  echo "Using existing environment at $ENV_PREFIX"
fi

export PATH="$ENV_PREFIX/bin:$PATH"
export CONDA_PREFIX="$ENV_PREFIX"

echo "Installing PyTorch + MACE-OFF + AIMNet2 + tautbench..."
pip install --upgrade pip
pip install "torch>=2.2" "mace-torch>=0.3.6"
# Install AIMNet2 (supports both neutral & charged organic molecules)
pip install "aimnet[ase]" || pip install "git+https://github.com/isayevlab/aimnetcentral.git" || echo "Note: install AIMNet2 manually if needed."

pip install -e "$REPO_DIR" --no-deps

echo ""
echo "=== Running physics unit tests ==="
cd "$REPO_DIR"
pytest -q

echo ""
echo "=== Verifying tool binaries ==="
which xtb
python -c "import rdkit, ase, mace, torch; print('RDKit, ASE, MACE, Torch OK! CUDA available:', torch.cuda.is_available())"
echo "Setup complete! Next step: sbatch slurm/01_curate_and_xtb.sbatch"
