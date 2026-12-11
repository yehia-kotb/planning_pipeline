#!/usr/bin/env bash
# End-to-end smoke test on FAKE data (no downloads). Checks that every step
# of Ω and Υ runs; the numbers are meaningless and must never be reported.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
python scripts/make_toy_data.py --out data/raw/toy_issues.jsonl.gz

echo "=== Ω ==="
python -m omega.data.prepare --config configs/toy.yaml
python -m omega.train --config configs/toy.yaml
python -m omega.baselines --config configs/toy.yaml
python -m omega.compare runs/toy/seed1/pred_test.jsonl runs/baselines/tfidf_lr/pred_test.jsonl

echo "=== Υ ==="
python -m upsilon.data.pairs --config configs/toy_upsilon.yaml
python -m upsilon.train --config configs/toy_upsilon.yaml
python -m upsilon.baselines --config configs/toy_upsilon.yaml
python -m upsilon.compare runs/toy_upsilon/seed1/pred_test.jsonl runs/upsilon_baselines/gboost/pred_test.jsonl

echo "=== ℵ ==="
python scripts/make_toy_graphs.py --out data/toy_aleph/graphs.jsonl
python -m aleph.train --config configs/toy_aleph.yaml --seeds 1
python -m aleph.train --config configs/toy_aleph.yaml --seeds 1 --residual
python -m aleph.baselines --config configs/toy_aleph.yaml
python -m aleph.compare runs/toy_aleph/seed1/pred.jsonl runs/toy_aleph_baselines/cpm_plan/pred.jsonl

echo "=== Θ + Φ ==="
python scripts/make_toy_perf.py --out data/raw/toy_perf_issues.jsonl.gz
python -m perf.data.build --config configs/toy_perf.yaml
python -m perf.train --config configs/toy_perf.yaml --seeds 1
python -m perf.baselines --config configs/toy_perf.yaml
python -m perf.compare runs/toy_perf/seed1/pred_test.jsonl runs/toy_perf_baselines/full_gbm/pred_test.jsonl

echo "=== M ==="
python -m assign.ahp --config configs/toy_assign.yaml
python -m perf.score_all --config configs/toy_perf.yaml --seed 1 --out data/toy_assign/candidates.jsonl
python -m assign.jira_eval --config configs/toy_assign.yaml
python scripts/make_toy_imopse.py --dir data/toy_imopse
python -m assign.imopse --config configs/toy_assign.yaml

echo "=== figures ==="
python -m figures.make_all --toy --out /tmp/smoke_paper
echo "SMOKE TEST PASSED"
