#!/usr/bin/env bash
# Full Week 1 pilot: build the sample, run each precision in its own process, summarize.
set -euo pipefail
CONFIG=${1:-configs/pilot.yaml}

python scripts/build_pilot_set.py --config "$CONFIG"
for precision in 16bit int8 nf4; do
  python scripts/run_inference.py --config "$CONFIG" --precision "$precision"
done
python scripts/summarize.py --config "$CONFIG"
