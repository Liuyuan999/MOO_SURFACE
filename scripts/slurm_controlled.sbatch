#!/usr/bin/env bash
#SBATCH --job-name=surface-controlled
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

: "${CONFIG:?Submit with --export=ALL,CONFIG=path/to/config.yaml}"

module purge
module load gcc/14.2.0
module load slurm

eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

cd "${SLURM_SUBMIT_DIR:?Submit this job from the SURFACE repository root}"
echo "CONFIG=${CONFIG}"
echo "HOST=$(hostname)"
python -m surface.cli run --config "${CONFIG}"
