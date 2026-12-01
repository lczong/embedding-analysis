#!/usr/bin/env bash
# Paired model comparison; inputs and routes are declared together in the config.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${1:-configs/cazy_held_out.json}"
STEP="${2:-help}"
VERSION="${3:-}"
if [[ "$STEP" == help ]]; then
    echo 'Usage: bash workflows/held-out.sh CONFIG STEP [VERSION]'
    echo 'Steps: metrics; metric-plots; local; local-plots; gallery; all'
    exit 0
fi
if (( $# > 3 )); then echo 'Expected CONFIG STEP [VERSION]' >&2; exit 2; fi
ARGS=(--config "$CONFIG")
if [[ -n "$VERSION" ]]; then ARGS+=(--version "$VERSION"); fi
"${PYTHON:-$ROOT/.venv/bin/python}" workflows/held-out.py "$STEP" "${ARGS[@]}"
