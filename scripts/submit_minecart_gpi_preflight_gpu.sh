#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 CONFIG [JOB_NAME]" >&2
  exit 2
fi

config_source="$(readlink -f "$1")"
job_name="${2:-minecart-gpi-preflight}"
repository_root="$(pwd -P)"
test -f "${config_source}"
test -d "${repository_root}/surface"
test -d "${repository_root}/external/morl-baselines/morl_baselines"
mkdir -p "${repository_root}/logs" "${repository_root}/results/source_snapshots"
snapshot="${repository_root}/results/source_snapshots/$(date -u +%Y%m%dT%H%M%SZ)-${job_name}"
mkdir -p "${snapshot}/external/morl-baselines"
cp -a "${repository_root}/surface" "${snapshot}/surface"
cp -a "${repository_root}/external/morl-baselines/morl_baselines" "${snapshot}/external/morl-baselines/morl_baselines"
cp "${repository_root}/external/morl-baselines/UPSTREAM_REVISION" "${snapshot}/external/morl-baselines/UPSTREAM_REVISION"
cp "${repository_root}/external/morl-baselines/LOCAL_COMPATIBILITY_PATCHES.md" "${snapshot}/external/morl-baselines/LOCAL_COMPATIBILITY_PATCHES.md"
cp "${repository_root}/external/morl-baselines/UPSTREAM_SHA256SUMS" "${snapshot}/external/morl-baselines/UPSTREAM_SHA256SUMS"
cp "${config_source}" "${snapshot}/config.yaml"
find "${snapshot}" -type f -print0 | sort -z | xargs -0 sha256sum > "${snapshot}/SOURCE_SHA256SUMS"
chmod -R a-w "${snapshot}"

sbatch --job-name="${job_name}" \
  --export="ALL,CONFIG=${snapshot}/config.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root}" \
  "${repository_root}/scripts/slurm_minecart_gpi_preflight.sbatch"
echo "SOURCE_SNAPSHOT=${snapshot}"
