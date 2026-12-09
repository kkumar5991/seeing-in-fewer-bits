#!/bin/bash
# After the experiment-1 runs: python scripts/exp/analyze_mechanism.py over every outputs/exp_mech_*.
set -uo pipefail
cd "$(dirname "$0")/../.."
source HPC/config.sh
run_in_env "python scripts/exp/analyze_mechanism.py" || { echo "*** analysis FAILED"; exit 1; }
echo "Results: outputs/mechanism/mechanism.md"
