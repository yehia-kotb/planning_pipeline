# Intelligent Project Management: Hybrid AI-Driven Requirement Definition and Resource Allocation

Code for the paper of the same title (IEEE Access, under review). The pipeline supports the
main steps of software project planning, and each step is a module that can be trained and
evaluated on its own:

| Module | Step | Folder | Data |
|---|---|---|---|
| Ω | Decompose a requirement into task types, story points and task statements | `omega/` | Public Jira Dataset + TAWOS |
| Υ | Predict the dependencies between the tasks | `upsilon/` | Public Jira Dataset + TAWOS |
| ℵ | Estimate the criticality of each task | `aleph/` | Ghent OR&S real projects |
| Θ + Φ | Predict the duration and defects of each developer–task pair | `perf/` | Public Jira Dataset + TAWOS |
| M | Assign the tasks to developers under capacity constraints (AHP weights) | `assign/` | Jira test period, iMOPSE |
| End to end | Run all modules on real requirements (RQ5) | `e2e/` | Public Jira Dataset + TAWOS |

Shared code (data download, data format, statistics) is in `common/`, settings are in
`configs/`, and the figures and LaTeX tables are produced by `figures/make_all.py`.

## Installation

```bash
git clone https://github.com/yehia-kotb/planning_pipeline.git && cd planning_pipeline
pip install -r requirements.txt
export PYTHONPATH=.
```

Ω needs a GPU (an NVIDIA T4 is enough). All other modules run on a CPU.

## Check that everything runs (fake data, about 5 minutes on a CPU)

```bash
bash scripts/smoke_test.sh        # every module and its baselines on toy data
bash scripts/e2e_demo.sh          # one toy requirement through the whole pipeline
```

The toy data only test that the code runs. Their numbers have no meaning.

## Reproducing the paper

### 1. Data

All four datasets are public. One command downloads and converts them, and records every
source in `data/FETCH_LOG.json`:

```bash
python -m common.fetch all        # or: python -m common.fetch jira | tawos | ghent | imopse
```

| Dataset | Source | Time |
|---|---|---|
| Public Jira Dataset (v7) | Zenodo, 5.8 GB, MD5 checked | 2–4 h |
| TAWOS (v1.1) | UCL figshare | 20–40 min |
| Ghent OR&S database (DSLIB v3.4) | GitHub release | about 1 min |
| iMOPSE (36 instances) | github.com/imopse/iMOPSE | seconds |

### 2. Experiments

Each command trains or evaluates one module over five seeds and writes its predictions,
per-seed metrics and a `summary.json` into `runs/`. Finished seeds are skipped when a command
is run again.

| Paper | Commands |
|---|---|
| Table 6 (Ω) | `python -m omega.data.prepare --config configs/omega.yaml`<br>`python -m omega.train --config configs/omega.yaml`<br>`python -m omega.baselines --config configs/omega.yaml`<br>`python -m omega.ensemble --config configs/omega.yaml` |
| Section VIII-B (Υ) | `python -m upsilon.data.pairs --config configs/upsilon.yaml`<br>`python -m upsilon.train --config configs/upsilon.yaml`<br>`python -m upsilon.baselines --config configs/upsilon.yaml` |
| Table 7 (ℵ) | `python -m aleph.train --config configs/aleph.yaml`<br>`python -m aleph.train --config configs/aleph.yaml --arch mlp`<br>`python -m aleph.train --config configs/aleph.yaml --residual`<br>`python -m aleph.baselines --config configs/aleph.yaml` |
| Table 8 (Θ + Φ) | `python -m perf.data.build --config configs/perf.yaml`<br>`python -m perf.train --config configs/perf.yaml`<br>`python -m perf.train --config configs/perf.yaml --arch mlp`<br>`python -m perf.baselines --config configs/perf.yaml` |
| Table 9 (M, Jira) | `python -m assign.ahp --config configs/assign.yaml`<br>`python -m perf.score_all --config configs/perf.yaml --seed 1 --out data/assign/candidates.jsonl`<br>`python -m assign.jira_eval --config configs/assign.yaml` |
| Fig. 4 (M, iMOPSE) | `python -m assign.imopse --config configs/assign.yaml` |
| Fig. S6 (AHP weights) | `python -m assign.ahp_sweep --config configs/assign.yaml` |
| Table 10 (end to end) | `python -m e2e.real_eval --config configs/e2e.yaml --n 30` |
| All figures and tables | `python -m figures.make_all` |

Paired tests between a module and a baseline (Wilcoxon signed-rank, Vargha–Delaney A12,
bootstrap confidence interval) are printed by the `compare` script of each module, for example:

```bash
python -m omega.compare runs/omega/seed1/pred_test.jsonl runs/baselines/tfidf_lr/pred_test.jsonl
python -m aleph.compare runs/aleph/seed1/pred.jsonl runs/aleph_baselines/cpm_plan/pred.jsonl
python -m perf.compare runs/perf/seed1/pred_test.jsonl runs/perf_baselines/full_gbm/pred_test.jsonl
```

### 3. AHP weights

The assignment weights cost, duration and risk with AHP. The paper uses equal weights
(`experts: [["1", "1", "1"]]` in `configs/assign.yaml`). To use the judgments of your own
project managers, replace this line with one row of pairwise judgments per expert
(cost vs duration, cost vs risk, duration vs risk, on Saaty's 1–9 scale).

## Running on Google Colab

Open `colab/planning_pipeline_colab.ipynb` in Colab, choose *Runtime → Change runtime type →
T4 GPU*, and run the cells from top to bottom. The notebook clones this repository into Google
Drive, so downloaded data and results survive a disconnect. After a disconnect, run the setup
cells again and then the interrupted cell: Ω resumes from its last finished epoch, and finished
seeds and datasets are skipped.

## Running one requirement through the pipeline

Write the requirement, the project and the planning date into `examples/requirement.yaml`
and run:

```bash
python -m e2e.run --config configs/e2e.yaml --input examples/requirement.yaml
```

The plan, with the predicted tasks, dependencies, assignees and schedule, is written to
`runs/e2e/requirement/report.md`.

## Folder layout

```
common/     data download (fetch.py), Jira and TAWOS converters, statistics, shared helpers
omega/      Ω: model, training, baselines, Ω + TF-IDF combination, paired tests
upsilon/    Υ: candidate pairs, model, training, baselines, paired tests
aleph/      ℵ: Ghent reader, CPM targets, GAT, baselines, paired tests
perf/       Θ + Φ: planning windows, bipartite GAT, baselines, candidate scores for M
assign/     M: AHP, greedy / Hungarian / MILP solvers, Jira and iMOPSE evaluation, weight sweep
e2e/        end-to-end run of one requirement and the evaluation on real requirements
figures/    all figures and LaTeX tables of the paper
configs/    settings of every module (toy_*.yaml: fake-data versions)
scripts/    toy data generators and the smoke tests
colab/      Google Colab notebook
```

## License

MIT (see `LICENSE`). The datasets keep the licenses of their original sources.

## Citation

If you use this code, please cite the paper:

```
Y. Kotb, N. Ahmed, N. ElSamra, N. AlSehali, N. AlMutairi, M. Alotaibi, M. Kotb, and M. Haddara,
"Intelligent Project Management: Hybrid AI-Driven Requirement Definition and Resource Allocation,"
IEEE Access, under review.
```
