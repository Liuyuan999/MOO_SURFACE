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
: "${CONFIG:?Submit through scripts/submit_mogym_robustness_gpu.sh}"
: "${SOURCE_SNAPSHOT:?Submit through scripts/submit_mogym_robustness_gpu.sh}"

module purge
module load gcc/14.2.0
module load git/2.50.1
module load matlab/r2024b
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
cd "${SOURCE_SNAPSHOT}"
echo "CONFIG=${CONFIG}"
echo "SOURCE_SNAPSHOT=${SOURCE_SNAPSHOT}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -m surface.cli.run_mogym_robustness --config "${CONFIG}" --root "${repository_root}" --source-root "${SOURCE_SNAPSHOT}"
