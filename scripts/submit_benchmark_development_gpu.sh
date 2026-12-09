#!/usr/bin/env bash
# Freeze source/config at submission time, then submit the shared GPU runner.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 CONFIG [JOB_NAME]" >&2
  exit 2
fi

config="$1"
job_name="${2:-surface-development-gpu}"
repository_root="$(pwd -P)"

if [[ ! -d "${repository_root}/surface" || ! -f "${config}" ]]; then
  echo "run from the SURFACE repository root with an existing config" >&2
  exit 2
fi

config_source="$(readlink -f "${config}")"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
safe_job_name="$(printf '%s' "${job_name}" | sed 's/[^A-Za-z0-9._-]/-/g')"
archive="${repository_root}/results/source_snapshots/${timestamp}-${safe_job_name}"

mkdir -p "${archive}"
cp -a "${repository_root}/surface" "${archive}/surface"
cp "${config_source}" "${archive}/config.resolved.input.yaml"
(
  cd "${archive}"
  find surface -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > SOURCE_SHA256SUMS
)
chmod -R a-w "${archive}"

submit_output="$(
  sbatch \
    --job-name="${job_name}" \
    --export="ALL,CONFIG=${archive}/config.resolved.input.yaml,SOURCE_SNAPSHOT=${archive},REPOSITORY_ROOT=${repository_root}" \
    scripts/slurm_benchmark_development_gpu.sbatch
)"
printf '%s\n' "${submit_output}"
printf 'SOURCE_SNAPSHOT=%s\n' "${archive}"
printf 'CONFIG_SNAPSHOT=%s\n' "${archive}/config.resolved.input.yaml"
