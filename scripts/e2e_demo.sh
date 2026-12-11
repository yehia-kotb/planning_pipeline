#!/usr/bin/env bash
# Train every module on FAKE data, then run the whole pipeline on one toy
# requirement and print the final assignment. Never report these numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
python scripts/make_toy_data.py --out data/raw/toy_issues.jsonl.gz
python -m omega.data.prepare --config configs/toy_e2e_omega.yaml
python -m omega.train --config configs/toy_e2e_omega.yaml --seeds 1
python -m upsilon.data.pairs --config configs/toy_upsilon.yaml
python -m upsilon.train --config configs/toy_upsilon.yaml --seeds 1
python scripts/make_toy_perf.py --out data/raw/toy_perf_issues.jsonl.gz
python -m perf.data.build --config configs/toy_perf.yaml
python -m perf.train --config configs/toy_perf.yaml --seeds 1
python -m e2e.run --config configs/toy_e2e.yaml --input examples/toy_requirement.yaml
