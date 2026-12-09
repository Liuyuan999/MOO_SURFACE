#!/usr/bin/env bash
set -euo pipefail
config_source="$(readlink -f "${1:?usage: $0 CONFIG [JOB_NAME]}")"
job_name="${2:-fruit-finite-oracle}"
repository_root="$(pwd -P)"
mkdir -p "${repository_root}/logs" "${repository_root}/results/source_snapshots"
snapshot="${repository_root}/results/source_snapshots/$(date -u +%Y%m%dT%H%M%SZ)-${job_name}"
mkdir "${snapshot}"
cp -a "${repository_root}/surface" "${snapshot}/surface"
cp "${config_source}" "${snapshot}/config.yaml"
chmod -R a-w "${snapshot}"
sbatch --job-name="${job_name}" \
  --export="ALL,CONFIG=${snapshot}/config.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root}" \
  "${repository_root}/scripts/slurm_fruit_finite_oracle_gpu.sbatch"
