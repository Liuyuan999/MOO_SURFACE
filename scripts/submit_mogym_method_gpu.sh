#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "usage: $0 CONFIG [JOB_NAME] [METHOD_OVERRIDE]" >&2
  exit 2
fi

config_source="$(readlink -f "$1")"
job_name="${2:-mogym-method}"
method_override="${3:-}"
repository_root="$(pwd -P)"
test -f "${config_source}"
test -d "${repository_root}/surface"
mkdir -p "${repository_root}/logs" "${repository_root}/results/source_snapshots"
snapshot="${repository_root}/results/source_snapshots/$(date -u +%Y%m%dT%H%M%SZ)-${job_name}"
mkdir "${snapshot}"
cp -a "${repository_root}/surface" "${snapshot}/surface"
cp "${config_source}" "${snapshot}/config.yaml"
chmod -R a-w "${snapshot}"

sbatch --job-name="${job_name}" \
  --export="ALL,CONFIG=${snapshot}/config.yaml,SOURCE_SNAPSHOT=${snapshot},REPOSITORY_ROOT=${repository_root},METHOD_OVERRIDE=${method_override}" \
  "${repository_root}/scripts/slurm_mogym_method_gpu.sbatch"
