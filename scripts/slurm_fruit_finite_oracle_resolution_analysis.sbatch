#!/usr/bin/env bash
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${LOW_RUN:?}"
: "${P6_RUN:?}"
: "${P8_RUN:?}"
: "${P10_RUN:?}"
: "${FROZEN_REFERENCE:?}"
: "${OUTPUT:?}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${repository_root}"
extra_args=()
if [[ -n "${LAGUERRE_RUN:-}" ]]; then
  extra_args+=(--laguerre-run "${LAGUERRE_RUN}")
fi
python -m surface.cli.analyze_fruit_finite_oracle_resolution \
  --low-run "${LOW_RUN}" \
  --p6-run "${P6_RUN}" \
  --p8-run "${P8_RUN}" \
  --p10-run "${P10_RUN}" \
  --frozen-reference "${FROZEN_REFERENCE}" \
  --output "${OUTPUT}" \
  --reference-power "${REFERENCE_POWER:-19}" \
  --scrambles "${SCRAMBLES:-4}" \
  --seed "${SEED:-97}" \
  "${extra_args[@]}"
