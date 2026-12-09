#!/bin/bash
#SBATCH --job-name=surface-general-pref-m3
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
: "${CONFIG:?submit with CONFIG=...}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg
cd "${SLURM_SUBMIT_DIR:?submit from repository root}"
python -m surface.experiments.general_preference_m3.driver \
  --config "${CONFIG}" \
  --output "results/general_preference_m3/$(date -u +%Y%m%dT%H%M%SZ)-radial-k1-pure-gaussian-v1"
