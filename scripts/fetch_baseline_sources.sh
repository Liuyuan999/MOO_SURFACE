#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-external}"
PLATEMO_REVISION="d25e65d1ffba58dbf4d7e1b5259786187d12968a"
GAHSS_REVISION="f460beca5243c1f955f6ffe98990df51bce9d5a9"
REPROBLEMS_REVISION="7876b4e465eac381a256e461d1310b8bb2b92846"

module load git/2.50.1
mkdir -p "$ROOT"

fetch_locked() {
  local url="$1"
  local destination="$2"
  local revision="$3"
  if [[ ! -d "$destination/.git" ]]; then
    git clone --filter=blob:none "$url" "$destination"
  fi
  git -C "$destination" fetch origin "$revision"
  git -C "$destination" checkout --detach "$revision"
  test "$(git -C "$destination" rev-parse HEAD)" = "$revision"
}

fetch_locked https://github.com/BIMK/PlatEMO.git "$ROOT/PlatEMO" "$PLATEMO_REVISION"
fetch_locked https://github.com/HisaoLabSUSTC/GAHSS.git "$ROOT/GAHSS" "$GAHSS_REVISION"
fetch_locked https://github.com/ryojitanabe/reproblems.git "$ROOT/reproblems" "$REPROBLEMS_REVISION"
