#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MICROMAMBA_BIN="${MICROMAMBA_BIN:-$ROOT_DIR/tools/micromamba/bin/micromamba}"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$ROOT_DIR/.micromamba}"
TUDAT_ENV_NAME="${TUDAT_ENV_NAME:-tudat}"

if [ ! -x "$MICROMAMBA_BIN" ]; then
  echo "micromamba not found at $MICROMAMBA_BIN" >&2
  exit 1
fi

if [ $# -eq 0 ]; then
  echo "Usage: $0 <command> [args...]" >&2
  exit 2
fi

exec env MAMBA_ROOT_PREFIX="$MAMBA_ROOT_PREFIX" "$MICROMAMBA_BIN" run -n "$TUDAT_ENV_NAME" "$@"
