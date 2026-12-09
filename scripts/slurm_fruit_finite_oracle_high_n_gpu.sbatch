#!/usr/bin/env bash
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${CONFIG:?}"
: "${SOURCE_SNAPSHOT:?}"
: "${PARTITION:?}"
module purge
module load gcc/14.2.0
module load git/2.50.1
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?}}"
cd "${SOURCE_SNAPSHOT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli.run_fruit_tree_finite_oracle_high_n \
  --config "${CONFIG}" --partition "${PARTITION}" \
  --root "${repository_root}" --source-root "${SOURCE_SNAPSHOT}"
