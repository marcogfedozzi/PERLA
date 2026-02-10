#!/usr/bin/env bash
set -euo pipefail

# Usage: ./rm_incomplete_trajectories.sh [DATA_DIR]
# Checks each immediate subdirectory of DATA_DIR for a file named "config.yaml".
# If missing or empty, prints and removes the directory.

ROOT_DIR="${1:-data}"

if [ ! -d "$ROOT_DIR" ]; then
  echo "Directory '$ROOT_DIR' not found" >&2
  exit 1
fi

# Iterate immediate subdirectories of ROOT_DIR safely (handles spaces/newlines)
find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d -print0 |
  while IFS= read -r -d '' dir; do
    # Locate one config.yaml (if any)
    cfg=$(find "$dir" -type f -name 'config.yaml' -print -quit || true)
    if [ -n "$cfg" ]; then
      # If the file exists, ensure it's not empty
      if [ -s "$cfg" ]; then
        : # non-empty, OK
      else
        printf 'Removing %s (empty config.yaml)\n' "$dir"
        rm -rf "$dir"
      fi
    else
      printf 'Removing %s (no config.yaml)\n' "$dir"
      rm -rf "$dir"
    fi
  done
