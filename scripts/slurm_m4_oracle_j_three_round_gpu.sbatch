#!/bin/bash
#SBATCH --partition=preempt
#SBATCH --array=0-3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
: "${CONFIG:?missing CONFIG}"
: "${SOURCE_SNAPSHOT:?missing SOURCE_SNAPSHOT}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR}}"
level=$((SLURM_ARRAY_TASK_ID + 3))
cd "${SOURCE_SNAPSHOT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli.run_m4_oracle_j_three_round \
  --config "${CONFIG}" --partition-level "${level}" --root "${repository_root}"
