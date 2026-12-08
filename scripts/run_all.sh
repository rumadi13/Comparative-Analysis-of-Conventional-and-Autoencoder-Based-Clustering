#!/usr/bin/env bash
# Reproduce the full study (Linux / macOS / Git-Bash).
#   scripts/run_all.sh [config] [data_root]
#   config     default configs/default.yaml (configs/quick.yaml: smoke test, about 30 min)
#   data_root  folder with F3_Demo_2023.zip, Penobscot.zip and "volve dataset" (default: $HCCLUST_DATA_ROOT or ./data)
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="${1:-configs/default.yaml}"
if [[ $# -ge 2 ]]; then export HCCLUST_DATA_ROOT="$2"; fi
export PYTHONPATH="$PWD/src" PYTHONWARNINGS=ignore
python -m hcclust inspect --config "$CONFIG"
python -m pytest tests -p no:cacheprovider
python -m hcclust run --config "$CONFIG"
