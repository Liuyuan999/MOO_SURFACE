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
: "${CONFIG:?Submit with --export=ALL,CONFIG=path/to/config.yaml}"
: "${COMMAND:=run}"

case "${COMMAND}" in
  run|sweep-n) ;;
  *) echo "COMMAND must be run or sweep-n" >&2; exit 2 ;;
esac

module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "${SLURM_SUBMIT_DIR:?Submit from the SURFACE repository root}"
echo "CONFIG=${CONFIG}"
echo "COMMAND=${COMMAND}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli "${COMMAND}" --config "${CONFIG}"
