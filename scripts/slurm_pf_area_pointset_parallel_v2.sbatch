#!/usr/bin/env bash
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${SUITE:?Submit with --export=ALL,SUITE=...,OUTPUT=...}"
: "${OUTPUT:?Submit with --export=ALL,SUITE=...,OUTPUT=...}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
cd "${repository_root}"
python -m surface.cli.analyze_pf_area_pointsets_parallel \
  --suite "${SUITE}" \
  --output "${OUTPUT}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}"
