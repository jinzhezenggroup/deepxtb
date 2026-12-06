#!/bin/bash
#SBATCH --job-name=deepxtb143-gpu-scc
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:5090:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${CODE_CHECKOUT:?}"
: "${CODE_COMMIT:?}"
: "${FORK_SOURCE:?}"
: "${FORK_COMMIT:?}"
: "${REFERENCE_PROTOCOL:?}"
: "${GEOMETRY:?}"
: "${LABELS:?}"
: "${BUNDLE:?}"
: "${LIBRARY:?}"
: "${HEADER:?}"
: "${OUTPUT:?}"
: "${UV_BIN:?}"
: "${CUDA_LIBRARY_DIR:?}"

test -x "$UV_BIN"
test -f "$LIBRARY"
test -f "$HEADER"
test ! -e "$OUTPUT"
test "$(git -C "$CODE_CHECKOUT" rev-parse HEAD)" = "$CODE_COMMIT"
test "$(git -C "$FORK_SOURCE" rev-parse HEAD)" = "$FORK_COMMIT"
test -z "$(git -C "$CODE_CHECKOUT" status --porcelain)"
test -z "$(git -C "$FORK_SOURCE" status --porcelain)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XTBLOOM_CPU_ISA=baseline
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export LD_LIBRARY_PATH="$CUDA_LIBRARY_DIR:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$CODE_CHECKOUT"

echo "job=$SLURM_JOB_ID code=$CODE_COMMIT fork=$FORK_COMMIT"
sha256sum "$LIBRARY" "$HEADER" "$CODE_CHECKOUT/uv.lock" "$BUNDLE"

cd "$CODE_CHECKOUT"
timeout 28m srun --ntasks=1 "$UV_BIN" run --locked --no-sync --extra dev \
  python tools/benchmark_issue143_gpu_scc.py \
  --reference-protocol "$REFERENCE_PROTOCOL" \
  --geometry "$GEOMETRY" --labels "$LABELS" --bundle "$BUNDLE" \
  --library "$LIBRARY" --header "$HEADER" --output "$OUTPUT" \
  --code-commit "$CODE_COMMIT" --fork-commit "$FORK_COMMIT" \
  --warmups "${WARMUPS:-2}" --repeats "${REPEATS:-10}"
