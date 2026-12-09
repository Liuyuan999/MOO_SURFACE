#!/usr/bin/env bash
#SBATCH --job-name=m4-e2-cachefree
#SBATCH --partition=preempt
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
: "${CONFIG:?Submit with --export=ALL,CONFIG=path/to/config.yaml}"
: "${SOURCE_SNAPSHOT:?Missing immutable source snapshot}"

module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export SURFACE_RECONSTRUCTION_WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
cd "${SOURCE_SNAPSHOT}"
level=$((SLURM_ARRAY_TASK_ID + 2))
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli.run_m4_e2_level \
  --config "${CONFIG}" \
  --partition-level "${level}" \
  --root "${repository_root}" \
  --source-root "${SOURCE_SNAPSHOT}"
