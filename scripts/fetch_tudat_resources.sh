#!/usr/bin/env bash
set -euo pipefail

MODE="release"
TARGET_DIR="${TUDAT_RESOURCE_DIR:-$HOME/.tudat/resource}"
TMP_ROOT="${TMPDIR:-/tmp}"

while [ $# -gt 0 ]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --target)
      TARGET_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  release|repo)
    ;;
  *)
    echo "Unsupported mode: $MODE" >&2
    echo "Expected one of: release, repo" >&2
    exit 2
    ;;
esac

TARGET_PARENT="$(dirname "$TARGET_DIR")"
TARGET_NAME="$(basename "$TARGET_DIR")"
mkdir -p "$TARGET_PARENT"

WORK_DIR="$(mktemp -d "$TMP_ROOT/tudat-resource.XXXXXX")"
cleanup() {
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if [ "$MODE" = "release" ]; then
  ARCHIVE_PATH="$WORK_DIR/resource.tar.gz"
  RESOURCE_URL="https://github.com/tudat-team/tudat-resources/releases/download/v2.4/resource.tar.gz"
  curl -L -C - --output "$ARCHIVE_PATH" "$RESOURCE_URL"
  tar -xzf "$ARCHIVE_PATH" -C "$WORK_DIR"
  SOURCE_DIR="$WORK_DIR/resource"
else
  ARCHIVE_PATH="$WORK_DIR/resource-repo.tar.gz"
  RESOURCE_URL="https://codeload.github.com/tudat-team/tudat-resources/tar.gz/refs/heads/master"
  curl -L --output "$ARCHIVE_PATH" "$RESOURCE_URL"
  tar -xzf "$ARCHIVE_PATH" -C "$WORK_DIR"
  REPO_DIR="$(find "$WORK_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  SOURCE_DIR="$REPO_DIR/resource"
fi

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Expected resource directory missing after download: $SOURCE_DIR" >&2
  exit 1
fi

if [ -d "$TARGET_DIR" ]; then
  mv "$TARGET_DIR" "${TARGET_DIR}.backup.$(date +%Y%m%d%H%M%S)"
fi

mkdir -p "$TARGET_DIR"
cp -a "$SOURCE_DIR"/. "$TARGET_DIR"/

echo "Installed Tudat resources into $TARGET_DIR"
if [ "$MODE" = "repo" ]; then
  echo "Repo mode is lighter, but some standard kernel loads may still require the full release bundle."
fi
