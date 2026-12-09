#!/usr/bin/env bash
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${CONFIG:?Submit through scripts/submit_minecart_conditioned_surface_gpu.sh}"
: "${SOURCE_SNAPSHOT:?Submit through scripts/submit_minecart_conditioned_surface_gpu.sh}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled
export PYTHONPATH="${SOURCE_SNAPSHOT}:${SOURCE_SNAPSHOT}/external/morl-baselines${PYTHONPATH:+:${PYTHONPATH}}"

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
cd "${SOURCE_SNAPSHOT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli.run_minecart_conditioned_surface \
  --config "${CONFIG}" \
  --root "${repository_root}" \
  --source-root "${SOURCE_SNAPSHOT}"
