#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python evaluate.py --config configs/ucm.yaml --checkpoint "$1" "${@:2}"
