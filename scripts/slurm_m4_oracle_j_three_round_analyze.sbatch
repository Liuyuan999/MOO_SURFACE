#!/bin/bash
#SBATCH --partition=preempt
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${SOURCE_SNAPSHOT:?missing SOURCE_SNAPSHOT}"
module purge
module load gcc/14.2.0
module load slurm
eval "$(micromamba shell hook -s bash)"
micromamba activate llm_ft311
export PYTHONPATH="${SOURCE_SNAPSHOT}${PYTHONPATH:+:${PYTHONPATH}}"
repository_root="${REPOSITORY_ROOT:-${SLURM_SUBMIT_DIR}}"
cd "${SOURCE_SNAPSHOT}"
python -m surface.cli.analyze_m4_oracle_j_three_round \
  --root "${repository_root}/results/controlled_e2_m4_oracle_j_three_round_v1" \
  --output "${repository_root}/results/controlled_e2_m4_oracle_j_three_round_v1/_analysis/${SLURM_JOB_ID}-oracle-j-three-round-v1"
