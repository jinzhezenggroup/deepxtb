#!/usr/bin/env bash
#SBATCH --job-name=deepxtb136-four-route
#SBATCH --partition=main
#SBATCH --gres=gpu:5090:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail

: "${EXPERIMENT_ROOT:?set the read-only experiment root}"
: "${CODE_CHECKOUT:?set the exact clean DeepXTB checkout}"
: "${LIBRARY:?set the pinned xTBloom shared library}"
: "${HEADER:?set the pinned xTBloom header}"
: "${OUTPUT:?set a new output directory}"
: "${CODE_COMMIT:?set the exact DeepXTB commit}"
: "${FORK_COMMIT:?set the exact xTBloom fork commit}"

test -x "$HOME/.local/bin/uv"
test "$(git -C "$CODE_CHECKOUT" rev-parse HEAD)" = "$CODE_COMMIT"
test -z "$(git -C "$CODE_CHECKOUT" status --porcelain)"
test ! -e "$OUTPUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XTBLOOM_CPU_ISA=baseline CUBLAS_WORKSPACE_CONFIG=:4096:8
printf 'job=%s host=%s code=%s start=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$CODE_COMMIT" "$(date -Is)"
cd "$CODE_CHECKOUT"
srun --ntasks=1 --cpus-per-task=4 "$HOME/.local/bin/uv" run --locked --no-sync \
  python tools/benchmark_issue136_four_routes.py \
  --reference-protocol "$EXPERIMENT_ROOT/diagnostics/pair-10250-11x10/protocol.json" \
  --geometry "$EXPERIMENT_ROOT/inputs/geometry-10250/manifest.json" \
  --labels "$EXPERIMENT_ROOT/labels/pilot-10250-sharded-3554cc0/manifest.json" \
  --bundle "$EXPERIMENT_ROOT/checkout/runs/pilot-10250-e100-b16/best/manifest.json" \
  --library "$LIBRARY" --header "$HEADER" --output "$OUTPUT" \
  --code-commit "$CODE_COMMIT" --fork-commit "$FORK_COMMIT" "$@"
printf 'end=%s\n' "$(date -Is)"
