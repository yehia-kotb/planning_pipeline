#!/usr/bin/env bash
# Runs every step on FAKE data (no downloads) and writes all outputs under runs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
bash scripts/smoke_test.sh
python -m omega.ensemble --config configs/toy.yaml
python -m assign.ahp_sweep --config configs/toy_assign.yaml --fig /tmp/smoke_paper/ahp
bash scripts/e2e_demo.sh
echo "FULL CHECK PASSED"
