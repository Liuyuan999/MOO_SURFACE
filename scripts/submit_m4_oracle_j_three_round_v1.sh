#!/usr/bin/env bash
set -euo pipefail

repository_root="$(pwd -P)"
config="configs/reproduction/dtlz2_m4_oracle_j_three_round_v1.yaml"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
snapshot="${repository_root}/results/source_snapshots/${stamp}-m4-oracle-j-3r-v1"
mkdir -p "${repository_root}/logs" "${snapshot}"
tar --exclude='__pycache__' -cf - surface configs pyproject.toml | tar -xf - -C "${snapshot}"
cp "${config}" "${snapshot}/production.yaml"
find "${snapshot}" -type f -print0 | sort -z | xargs -0 sha256sum > "${snapshot}/SOURCE_SHA256SUMS"
chmod -R a-w "${snapshot}"
array_job="$(sbatch --parsable --job-name=m4-oracle-j-3r-v1 \
  --export="ALL,CONFIG=${snapshot}/production.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root}" \
  scripts/slurm_m4_oracle_j_three_round_gpu.sbatch)"
analysis_job="$(sbatch --parsable --job-name=m4-oracle-j-3r-analyze \
  --dependency="afterok:${array_job}" \
  --export="ALL,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root}" \
  scripts/slurm_m4_oracle_j_three_round_analyze.sbatch)"
printf 'ARRAY_JOB=%s\nANALYSIS_JOB=%s\nSOURCE_SNAPSHOT=%s\n' "${array_job}" "${analysis_job}" "${snapshot}"
