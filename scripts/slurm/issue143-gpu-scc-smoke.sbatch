#!/bin/bash
#SBATCH --job-name=deepxtb143-adapter-smoke
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:5090:1
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${CODE_CHECKOUT:?}"
: "${LIBRARY:?}"
: "${UV_BIN:?}"
: "${CUDA_LIBRARY_DIR:?}"

test -f "$LIBRARY"
test -x "$UV_BIN"

export PYTHONPATH="$CODE_CHECKOUT"
export LD_LIBRARY_PATH="$CUDA_LIBRARY_DIR:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XTBLOOM_CPU_ISA=baseline
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$CODE_CHECKOUT"
echo "job=$SLURM_JOB_ID host=$(hostname) code=$(git rev-parse HEAD)"
sha256sum "$LIBRARY" uv.lock
timeout 4m srun --ntasks=1 "$UV_BIN" run --locked --no-sync --extra dev \
  python -m pytest -c "$CODE_CHECKOUT/pyproject.toml" --rootdir "$CODE_CHECKOUT" \
  -q tests/test_initial_state.py -k cuda --require-native \
  --native-library "$LIBRARY" --native-cuda-library "$LIBRARY"
