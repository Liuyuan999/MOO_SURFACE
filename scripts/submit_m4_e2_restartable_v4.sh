#!/usr/bin/env bash
set -euo pipefail

config="${1:-configs/reproduction/dtlz2_m4_e2_radial_s4_cuda_restartable_v4.yaml}"
job_name="${2:-surface-e2-m4-radial-v4}"
repository_root="$(pwd -P)"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
snapshot="${repository_root}/results/source_snapshots/${stamp}-${job_name}"

mkdir -p "${repository_root}/logs" "${snapshot}"
tar --exclude='__pycache__' -cf - surface configs pyproject.toml \
  | tar -xf - -C "${snapshot}"
cp "${repository_root}/${config}" "${snapshot}/production.yaml"
find "${snapshot}" -type f -print0 | sort -z | xargs -0 sha256sum \
  > "${snapshot}/SOURCE_SHA256SUMS"
chmod -R a-w "${snapshot}"

array_job="$(sbatch --parsable --job-name="${job_name}" \
  --export="ALL,CONFIG=${snapshot}/production.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root}" \
  "${repository_root}/scripts/slurm_m4_e2_cachefree_levels_gpu.sbatch")"
analysis_job="$(sbatch --parsable --job-name="${job_name}-analyze" \
  --dependency="afterok:${array_job}" \
  --export="ALL,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root},ARTIFACT_NAMESPACE=controlled_e2_m4_radial_s4_v4,ANALYSIS_TAG=dtlz2-m4-e2-radial-s4-cuda-restartable-v4,ANALYSIS_NAME=radial-s4-cuda-restartable-v4" \
  "${repository_root}/scripts/slurm_m4_e2_radial_analyze.sbatch")"

printf 'ARRAY_JOB=%s\nANALYSIS_JOB=%s\nSOURCE_SNAPSHOT=%s\n' \
  "${array_job}" "${analysis_job}" "${snapshot}"
