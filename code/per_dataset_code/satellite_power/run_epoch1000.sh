#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$PROJECT_ROOT"
python "$SCRIPT_DIR/train_satellite_power_full_input.py" --dataset satellite_power --out_dir runs/full_input_epoch1000_reaudit_20260513/training_results --epochs 1000 --iter 1000 --num_workers 0
