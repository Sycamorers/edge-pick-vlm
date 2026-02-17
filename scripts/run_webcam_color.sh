#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python3 demo_pick.py \
  --mode color \
  --source 0 \
  --display \
  --prompt "pick ripe red fruits left to right" \
  "$@"
