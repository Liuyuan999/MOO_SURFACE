#!/usr/bin/env bash
#SBATCH --partition=preempt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${CONFIG:?Submit with --export=ALL,CONFIG=absolute/config.yaml}"
: "${SOURCE_SNAPSHOT:?Submit through scripts/submit_mogym_reference_cpu.sh}"

module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
cd "${SOURCE_SNAPSHOT}"
echo "CONFIG=${CONFIG}"
echo "SOURCE_SNAPSHOT=${SOURCE_SNAPSHOT}"
python -m surface.cli.build_mogym_pf_reference \
  --config "${CONFIG}" \
  --root "${repository_root}" \
  --source-root "${SOURCE_SNAPSHOT}"
