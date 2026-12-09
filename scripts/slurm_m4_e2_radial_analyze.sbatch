#!/usr/bin/env bash
#SBATCH --job-name=m4-e2-radial-analyze
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${SOURCE_SNAPSHOT:?Missing immutable source snapshot}"

module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
cd "${SOURCE_SNAPSHOT}"
namespace="${ARTIFACT_NAMESPACE:-controlled_e2_m4_radial_s4}"
analysis_tag="${ANALYSIS_TAG:-dtlz2-m4-e2-radial-s4-v3}"
analysis_name="${ANALYSIS_NAME:-radial-s4-v3}"
expected_levels="${EXPECTED_LEVELS:-2:3:4:5:6}"
expected_levels="${expected_levels//:/ }"
source="${repository_root}/results/${namespace}"
output="${source}/_analysis/$(date -u +%Y%m%dT%H%M%SZ)-${analysis_name}"
# EXPECTED_LEVELS is launcher-controlled numeric input (for example "3 4 5 6").
# Deliberate word splitting passes one argparse integer per level.
# shellcheck disable=SC2086
python -m surface.cli.analyze_m4_e2_cachefree_ladder \
  --source "${source}" \
  --tag "${analysis_tag}" \
  --expected-levels ${expected_levels} \
  --output "${output}" \
  --decision-output "${source}/_analysis/${analysis_name}-launch-decision.json"
echo "ANALYSIS=${output}"
