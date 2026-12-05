#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python train.py --config configs/ucm.yaml --output outputs/ucm_seed3 "$@"
