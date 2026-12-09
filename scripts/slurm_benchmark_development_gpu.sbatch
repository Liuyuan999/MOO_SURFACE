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
: "${CONFIG:?Submit with --export=ALL,CONFIG=path/to/development.yaml}"

module purge
module load gcc/14.2.0
module load git/2.50.1
module load slurm
module load matlab/r2024b
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the SURFACE repository root}}"
cd "${repository_root}"
config_source="$(readlink -f "${CONFIG}")"
submitted_source="$(readlink -f "${SOURCE_SNAPSHOT:-${repository_root}}")"
test -d "${submitted_source}/surface"
snapshot_base="${SLURM_TMPDIR:-/tmp}"
source_snapshot="$(mktemp -d "${snapshot_base%/}/surface-source-${SLURM_JOB_ID:-manual}-XXXXXX")"
cp -a "${submitted_source}/surface" "${source_snapshot}/surface"
cp "${config_source}" "${source_snapshot}/config.resolved.input.yaml"
export PYTHONPATH="${source_snapshot}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

echo "CONFIG=${config_source}"
echo "SUBMITTED_SOURCE_SNAPSHOT=${submitted_source}"
echo "SOURCE_SNAPSHOT=${source_snapshot}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
cd "${source_snapshot}"
python -m surface.cli.run_priority_smoke \
  --config "${source_snapshot}/config.resolved.input.yaml" \
  --root "${repository_root}" \
  --source-root "${source_snapshot}"
