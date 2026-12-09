#!/usr/bin/env bash
set -euo pipefail
config_source="$(readlink -f "${1:?usage: $0 CONFIG [JOB_PREFIX] [PARTITIONS]}")"
job_prefix="${2:-fruit-finite-high-n}"
partitions="${3:-8 10}"
repository_root="$(pwd -P)"
mkdir -p "${repository_root}/logs" "${repository_root}/results/source_snapshots"
snapshot="${repository_root}/results/source_snapshots/$(date -u +%Y%m%dT%H%M%SZ)-${job_prefix}"
mkdir "${snapshot}"
cp -a "${repository_root}/surface" "${snapshot}/surface"
cp "${config_source}" "${snapshot}/config.yaml"
chmod -R a-w "${snapshot}"
for partition in ${partitions}; do
  sbatch --job-name="${job_prefix}-p${partition}" \
    --export="ALL,CONFIG=${snapshot}/config.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root},PARTITION=${partition}" \
    "${repository_root}/scripts/slurm_fruit_finite_oracle_high_n_gpu.sbatch"
done
