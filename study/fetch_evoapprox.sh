#!/usr/bin/env bash
# study/fetch_evoapprox.sh -- download the two EvoApprox libraries used by the
# Phase 3 design pool, at fixed commits, into build/ (ignored by git).
#
#   EvoApprox8b  (Mrazek et al., DATE 2017): 505 8x8 unsigned multipliers with
#                published 45 nm and 180 nm area/delay/power.  MIT licence.
#                https://github.com/ehw-fit/evoapprox8b
#   EvoApproxLib Lite (Mrazek et al., JETCAS 2020): 36 8x8 unsigned
#                multipliers with published 45 nm numbers.  MIT licence.
#                https://github.com/ehw-fit/evoapproxlib
#
# We fetch instead of vendoring because 1,000+ files would swamp the repo;
# the four Milestone 2 baselines stay vendored in baselines/evoapprox/.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)/build"
mkdir -p "$ROOT"

fetch() {   # url commit dir
    if [ -d "$3/.git" ] && [ "$(git -C "$3" rev-parse HEAD)" = "$2" ]; then
        echo "$(basename "$3") already fetched at $2"; return
    fi
    rm -rf "$3"
    git clone -q "$1" "$3"
    git -C "$3" checkout -q "$2"
    echo "$(basename "$3") fetched at $2"
}

fetch https://github.com/ehw-fit/evoapprox8b.git  ad6bb819bed0c641e26c882f06796efcfe406960 "$ROOT/evoapprox8b"   # checked 2026-11-28
fetch https://github.com/ehw-fit/evoapproxlib.git ec28be83bfce1b8e8b92bd456be520d323a568b5 "$ROOT/evoapproxlib"  # same commit as baselines/evoapprox
