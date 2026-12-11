"""Publication figures (PDF + PNG) and LaTeX tables for every module.

    python -m figures.make_all                       # real runs (configs/*.yaml)
    python -m figures.make_all --toy                 # the toy runs of the smoke test / demo

Reads whatever is in runs/ and SKIPS modules that have not finished yet, so
it can be re-run at any time. Output: paper/figures/*.pdf|png, paper/tables/*.tex
(\\input{} them from the LaTeX source; tables need \\usepackage{booktabs}).

Conventions: IEEE Access column widths (3.5 in single, 7.16 in double), 8 pt
serif text; trained models are shown as mean ± std over seeds, deterministic
baselines as points. Method names are axis labels (no colour needed for
identity); colour + marker shape encode the TEST SET (time-based test vs
held-out projects) and are validated colour-blind safe (dataviz palette slots
1-3: blue, orange, aqua; ΔE ≥ 12.6 under CVD).
"""
from __future__ import annotations

import argparse
import glob
import json
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SPLITS = [("test", "Time-based test", BLUE, "o"), ("test_project", "Held-out projects", ORANGE, "s")]
ONE, TWO = 3.5, 7.16

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

OUT_FIG, OUT_TAB = Path("paper/figures"), Path("paper/tables")
made, skipped = [], []


# ---------------------------------------------------------------------------
def jload(p):
    return json.load(open(p))


def save(fig, name):
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG / f"{name}.pdf")
    fig.savefig(OUT_FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    made.append(f"figures/{name}.pdf")


def table(name, caption, label, header, rows, note=None):
    """booktabs table; rows = list of lists of strings."""
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    cols = "l" + "c" * (len(header) - 1)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule",
             " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [rf"\\[2pt]\parbox{{\columnwidth}}{{\scriptsize {note}}}"]
    lines += [r"\end{table}"]
    (OUT_TAB / f"{name}.tex").write_text("\n".join(lines) + "\n")
    made.append(f"tables/{name}.tex")


def seeds(run_dir):
    return [jload(p) for p in sorted(glob.glob(f"{run_dir}/seed*/metrics.json"))]


def agg(vals):
    v = np.array([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))], dtype=float)
    return (float(v.mean()), float(v.std()), len(v)) if len(v) else (np.nan, np.nan, 0)


def fmt(m, s=None, n=None, d=3):
    if m is None or np.isnan(m):
        return "--"
    return f"{m:.{d}f}" + (rf" $\pm$ {s:.{d}f}" if s is not None and n and n > 1 else "")


def dotplot(ax, methods, values, title, xlabel=None, xlim=None, ours=()):
    """values[method][split] = (mean, std, n). One row per method, one marker per test set."""
    y = np.arange(len(methods))[::-1]
    for k, (sp, lab, col, mk) in enumerate(SPLITS):
        off = 0.14 if k == 0 else -0.14
        for yi, m in zip(y, methods):
            v = values.get(m, {}).get(sp)
            if v is None or np.isnan(v[0]):
                continue
            mean, std, n = v
            if n > 1:
                ax.errorbar(mean, yi + off, xerr=std, fmt="none", ecolor=col, elinewidth=1.2, capsize=2)
            ax.plot(mean, yi + off, mk, color=col, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6,
                    label=lab if yi == y[0] or not any(l.get_label() == lab for l in ax.lines) else None)
    ax.set_yticks(y)
    ax.set_yticklabels(methods)
    for t, m in zip(ax.get_yticklabels(), methods):
        if m in ours:
            t.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left", color=INK)
    if xlabel:
        ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)


def legend_below(fig, axes):
    h, l = [], []
    for ax in np.atleast_1d(axes):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh), l.append(ll)
    if h:
        fig.legend(h, l, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, -0.02))
        fig.subplots_adjust(bottom=0.2)


def guarded(fn):
    def run(*a, **k):
        try:
            fn(*a, **k)
        except FileNotFoundError as e:
            skipped.append(f"{fn.__name__}: missing {Path(e.filename).as_posix() if e.filename else e}")
        except Exception as e:  # noqa: BLE001 - keep going with the other figures
            skipped.append(f"{fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
    run.__name__ = fn.__name__
    return run


# ---------------------------------------------------------------------------
# Ω
# ---------------------------------------------------------------------------
@guarded
def omega(cfg):
    run = cfg["train"]["out_dir"]
    S = seeds(run)
    if not S:
        raise FileNotFoundError(f"{run}/seed*/metrics.json")
    base = jload(Path(run).parent / "baselines" / "baseline_metrics.json")
    names = {"Ω (Flan-T5)": None, "TF-IDF + LR": "tfidf_lr", "Top-n frequent": "trivial_topn", "Predict none": "trivial_none"}
    llm = Path(run).parent / "baselines" / "llm" / "metrics_test.json"
    metrics = [("micro_F1", "Micro-F1"), ("macro_F1", "Macro-F1"), ("jaccard", "Jaccard")]
    vals = {}
    for disp, key in names.items():
        vals[disp] = {}
        for sp, *_ in SPLITS:
            vals[disp][sp] = {}
            for mk, _ in metrics:
                if key is None:
                    vals[disp][sp][mk] = agg([s[sp][mk] for s in S if sp in s])
                elif sp in base.get(key, {}):
                    vals[disp][sp][mk] = (base[key][sp][mk], np.nan, 1)
    if llm.exists():
        L = jload(llm)
        vals["Prompted LLM"] = {"test": {mk: (L[mk], np.nan, 1) for mk, _ in metrics}}
    methods = list(vals)
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 1.9), sharey=True)
    for ax, (mk, title) in zip(axes, metrics):
        dotplot(ax, methods, {m: {sp: vals[m].get(sp, {}).get(mk) for sp, *_ in SPLITS if vals[m].get(sp, {}).get(mk)}
                              for m in methods}, title, xlim=(0, 1), ours=("Ω (Flan-T5)",))
    legend_below(fig, axes)
    save(fig, "omega_methods")

    rows = []
    for m in methods:
        r = [m.replace("Ω", r"$\Omega$")]
        for sp, *_ in SPLITS:
            for mk, _ in metrics:
                v = vals[m].get(sp, {}).get(mk)
                r.append(fmt(*v) if v else "--")
        rows.append(r)
    table("tab_omega", r"Requirement decomposition ($\Omega$): task-presence results. Models: mean $\pm$ std over "
          f"{len(S)} seeds.", "tab:res_omega",
          ["Method", "Mi-F1", "Ma-F1", "Jacc.", "Mi-F1", "Ma-F1", "Jacc."], rows,
          note="Left: time-based test set; right: held-out projects.")

    # per-type F1 (seed mean) vs TF-IDF
    pt = {}
    for s in S:
        for k, v in s["test"]["per_type_F1"].items():
            pt.setdefault(k, []).append(v)
    om = {k: np.mean(v) for k, v in pt.items()}
    tf = base.get("tfidf_lr", {}).get("test", {}).get("per_type_F1", {})
    types = sorted(om, key=lambda k: om[k])
    fig, ax = plt.subplots(figsize=(ONE, 0.16 * len(types) + 0.6))
    y = np.arange(len(types))
    ax.plot([om[t] for t in types], y, "o", color=BLUE, markersize=4, label="Ω (Flan-T5)")
    if tf:
        ax.plot([tf.get(t, np.nan) for t in types], y, "s", color=ORANGE, markersize=4, label="TF-IDF + LR")
    ax.set_yticks(y)
    ax.set_yticklabels([t.split(":", 1)[-1][:28] for t in types], fontsize=6)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 per task type (time-based test)")
    ax.legend(loc="lower right")
    save(fig, "omega_per_type_f1")

    # learning curves
    fig, ax = plt.subplots(figsize=(ONE, 1.8))
    for s in S:
        h = s.get("history") or []
        ax.plot([e["epoch"] for e in h], [e["val_micro_F1"] for e in h], color=BLUE, alpha=0.7, linewidth=1.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation micro-F1")
    ax.set_title(f"Ω training ({len(S)} seeds)", loc="left")
    save(fig, "omega_learning_curves")


# ---------------------------------------------------------------------------
# Υ
# ---------------------------------------------------------------------------
@guarded
def upsilon(cfg):
    run = cfg["train"]["out_dir"]
    S = seeds(run)
    if not S:
        raise FileNotFoundError(f"{run}/seed*/metrics.json")
    base = jload(Path(run).parent / "upsilon_baselines" / "baseline_metrics.json")
    meta = jload(Path(cfg["data"]["processed_dir"]) / "meta.json")
    names = {"Υ (MLP)": None, "Gradient boosting": "gboost", "Logistic regression": "logreg",
             "Title-pair lookup": "title_pair_lookup", "Majority class": "majority"}
    metrics = [("macro_F1", "Macro-F1"), ("dependency_F1", "Dependency F1"), ("dependency_AP", "Dependency AP")]
    vals = {}
    for disp, key in names.items():
        vals[disp] = {}
        for sp, *_ in SPLITS:
            if key is None:
                vals[disp][sp] = {mk: agg([s[sp].get(mk) for s in S if sp in s]) for mk, _ in metrics}
            elif sp in base.get(key, {}):
                vals[disp][sp] = {mk: (base[key][sp].get(mk, np.nan), np.nan, 1) for mk, _ in metrics}
    methods = list(vals)
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.0), sharey=True)
    for ax, (mk, title) in zip(axes, metrics):
        dotplot(ax, methods, {m: {sp: vals[m][sp][mk] for sp in vals[m]} for m in methods}, title,
                xlim=(0, 1), ours=("Υ (MLP)",))
    legend_below(fig, axes)
    save(fig, "upsilon_methods")

    rows = [[m.replace("Υ", r"$\Upsilon$")] + [fmt(*vals[m][sp][mk]) if sp in vals[m] else "--"
                                               for sp, *_ in SPLITS for mk, _ in metrics] for m in methods]
    table("tab_upsilon", r"Dependency prediction ($\Upsilon$). Models: mean $\pm$ std over "
          f"{len(S)} seeds; scores after symmetrisation.", "tab:res_upsilon",
          ["Method", "Ma-F1", "Dep-F1", "Dep-AP", "Ma-F1", "Dep-F1", "Dep-AP"], rows,
          note="Left: time-based test set; right: held-out projects.")

    # confusion matrix (seed 1, test), row-normalised, sequential blue
    s1 = S[0]["test"]
    C = np.array(s1["confusion"], dtype=float)
    Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
    cls = meta["classes"]
    fig, ax = plt.subplots(figsize=(ONE * 0.9 if len(cls) <= 3 else ONE, ONE * 0.75 if len(cls) <= 3 else ONE))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", ["#f4f9ff", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    im = ax.imshow(Cn, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cls)):
        for j in range(len(cls)):
            ax.text(j, i, f"{Cn[i, j]:.2f}\n({int(C[i, j])})", ha="center", va="center", fontsize=6,
                    color="white" if Cn[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cls)), cls, rotation=30, ha="right")
    ax.set_yticks(range(len(cls)), cls)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true class")
    save(fig, "upsilon_confusion")

    # memorisation check: all pairs vs unseen title pairs
    fig, ax = plt.subplots(figsize=(ONE, 1.4))
    m_all = agg([s["test"]["macro_F1"] for s in S])
    m_un = agg([s["test"].get("unseen_macro_F1") for s in S])
    lk = base.get("title_pair_lookup", {}).get("test", {})
    rows_ = [("Υ (MLP)", m_all, m_un), ("Title-pair lookup", (lk.get("macro_F1", np.nan), 0, 1),
                                         (lk.get("unseen_macro_F1", np.nan), 0, 1))]
    y = np.arange(len(rows_))[::-1]
    for yi, (n, a, u) in zip(y, rows_):
        ax.plot([a[0], u[0]], [yi, yi], color=GRID, linewidth=2, zorder=1)
        ax.plot(a[0], yi, "o", color=BLUE, markersize=5, label="All test pairs" if yi == y[0] else None)
        ax.plot(u[0], yi, "D", color=AQUA, markersize=5, label="Title pair unseen in training" if yi == y[0] else None)
    ax.set_yticks(y, [r[0] for r in rows_])
    ax.set_ylim(-0.6, len(rows_) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro-F1 (time-based test)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "upsilon_seen_unseen")


# ---------------------------------------------------------------------------
# ℵ
# ---------------------------------------------------------------------------
def per_project(pred_file, key="spearman"):
    from aleph.metrics import project_scores
    rows = [json.loads(l) for l in open(pred_file)]
    return [v[key] for v in project_scores(rows).values() if not np.isnan(v[key])], rows


@guarded
def aleph(cfg):
    run = cfg["train"]["out_dir"]
    S = seeds(run)
    if not S:
        raise FileNotFoundError(f"{run}/seed*/metrics.json")
    tgt = cfg["targets"]["target"]
    mlp_dir = f"{run}_mlp_{tgt}"
    M = seeds(mlp_dir)
    R = seeds(f"{run}_residual")
    base = jload(Path(run).parent / f"{Path(run).name}_baselines" / "baseline_metrics.json")
    names = [("ℵ GAT, residual on CPM plan", R, None), ("ℵ GAT", S, None), ("Same without graph (MLP)", M, None),
             ("Random forest, residual on CPM plan", None, "rforest_residual"), ("CPM on planned schedule", None, "cpm_plan"),
             ("CPM on learned durations", None, "cpm_learned"), ("Random forest", None, "rforest"),
             ("Linear regression", None, "linreg"), ("Paper's longest-path formula", None, "longest_path"),
             ("Mean", None, "mean")]
    metrics = [("spearman_per_project", "Spearman per project", (0, 1)), ("MAE", "MAE (lower is better)", None),
               ("critical_AP", "AP for critical activities", (0, 1))]
    vals = {}
    for disp, runs_, key in names:
        if runs_ is not None and runs_:
            vals[disp] = {mk: agg([r.get(mk) for r in runs_]) for mk, *_ in metrics}
        elif key and key in base:
            vals[disp] = {mk: (base[key].get(mk, np.nan), np.nan, 1) for mk, *_ in metrics}
    methods = list(vals)
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.3), sharey=True)
    for ax, (mk, title, xl) in zip(axes, metrics):
        y = np.arange(len(methods))[::-1]
        for yi, m in zip(y, methods):
            mean, std, n = vals[m][mk]
            if np.isnan(mean):
                continue
            if n > 1:
                ax.errorbar(mean, yi, xerr=std, fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=2)
            ax.plot(mean, yi, "o", color=BLUE, markersize=4.5, markeredgecolor="white", markeredgewidth=0.6)
        ax.set_yticks(y, methods)
        for t in ax.get_yticklabels():
            if t.get_text().startswith("ℵ"):
                t.set_fontweight("bold")
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left")
        if xl:
            ax.set_xlim(*xl)
    fig.text(0.01, -0.02, f"Ghent projects, project-level 5-fold cross-validation; target: {tgt.replace('_', ' ')}. "
             f"Models: mean ± std over {len(S)} seeds.", fontsize=6.5, color=INK2)
    save(fig, "aleph_methods")
    rows = [[m.replace("ℵ", r"$\aleph$")] + [fmt(*vals[m][mk]) for mk, *_ in metrics] for m in methods]
    table("tab_aleph", r"Criticality estimation ($\aleph$) on the Ghent projects (project-level 5-fold CV). "
          r"Models: mean $\pm$ std over seeds.", "tab:res_aleph",
          ["Method", r"Spearman/proj.", "MAE", "AP (critical)"], rows)

    # per-project distribution
    dists = []
    for disp, path in [("ℵ GAT, residual", f"{run}_residual/seed1/pred.jsonl"),
                       ("ℵ GAT", f"{run}/seed1/pred.jsonl"), ("Same without graph (MLP)", f"{mlp_dir}/seed1/pred.jsonl"),
                       ("CPM on planned schedule", f"{Path(run).parent}/{Path(run).name}_baselines/cpm_plan/pred.jsonl"),
                       ("Random forest", f"{Path(run).parent}/{Path(run).name}_baselines/rforest/pred.jsonl")]:
        if Path(path).exists():
            dists.append((disp, per_project(path)[0]))
    fig, ax = plt.subplots(figsize=(ONE, 0.42 * len(dists) + 0.5))
    bp = ax.boxplot([d for _, d in dists][::-1], vert=False, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.2})
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor=BLUE, linewidth=1)
    for k, (_, d) in enumerate(dists[::-1]):
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(d))
        ax.plot(d, np.full(len(d), k + 1) + jit, ".", color=BLUE, alpha=0.35, markersize=2.5)
    ax.set_yticks(range(1, len(dists) + 1), [n for n, _ in dists][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Spearman correlation per project (seed 1)")
    save(fig, "aleph_per_project")

    # predicted vs actual
    panels = [("ℵ GAT, residual", f"{run}_residual/seed1/pred.jsonl"), ("ℵ GAT", f"{run}/seed1/pred.jsonl"),
              ("CPM on planned schedule", f"{Path(run).parent}/{Path(run).name}_baselines/cpm_plan/pred.jsonl")]
    panels = [p for p in panels if Path(p[1]).exists()]
    fig, axes = plt.subplots(1, len(panels), figsize=(TWO * 0.62, 2.2), sharey=True)
    for ax, (n, path) in zip(np.atleast_1d(axes), panels):
        rows = [json.loads(l) for l in open(path)]
        y = np.array([r["y"] for r in rows])
        p = np.array([r["pred"] for r in rows])
        ax.hexbin(y, p, gridsize=30, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"]), mincnt=1, bins="log", linewidths=0)
        ax.plot([0, 1], [0, 1], color=INK2, linewidth=0.8, linestyle="--")
        ax.set_title(n, loc="left")
        ax.set_xlabel("Actual criticality")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("Predicted criticality")
    save(fig, "aleph_pred_vs_actual")


# ---------------------------------------------------------------------------
# Θ + Φ
# ---------------------------------------------------------------------------
@guarded
def perf(cfg):
    run = cfg["train"]["out_dir"]
    S = seeds(run)
    if not S:
        raise FileNotFoundError(f"{run}/seed*/metrics.json")
    M = seeds(run + "_mlp")
    base = jload(run + "_baselines/baseline_metrics.json")
    t0 = cfg["targets"]["names"][0]
    names = [("Θ+Φ bipartite GAT", S, None), ("Same without graph (MLP)", M, None), ("GBM, same features", None, "full_gbm"),
             ("GBM, task features only", None, "task_only_gbm"), ("Employee's type mean", None, "employee_type_mean"),
             ("Employee's mean", None, "employee_mean"), ("Global mean", None, "global_mean")]
    metrics = [(t0, "MAE_log", "Duration: MAE of log(1+hours)", None), (t0, "R2", "Duration: $R^2$", None),
               ("defects", "MAE", "Defects: MAE", None)]
    vals = {}
    for disp, runs_, key in names:
        src = runs_ if runs_ else ([base[key]] if key in base else None)
        if not src:
            continue
        vals[disp] = {sp: {(t, k): agg([r[sp][t][k] for r in src if sp in r]) for t, k, *_ in metrics}
                      for sp, *_ in SPLITS if any(sp in r for r in src)}
    methods = list(vals)
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.3), sharey=True)
    for ax, (t, k, title, xl) in zip(axes, metrics):
        dotplot(ax, methods, {m: {sp: vals[m][sp][(t, k)] for sp in vals[m]} for m in methods}, title, xlim=xl,
                ours=("Θ+Φ bipartite GAT",))
    legend_below(fig, axes)
    save(fig, "perf_methods")
    rows = [[m.replace("Θ+Φ", r"$\Theta$+$\Phi$")] + [fmt(*vals[m][sp][(t, k)]) if sp in vals[m] else "--"
                                                      for sp, *_ in SPLITS for t, k, *_ in metrics] for m in methods]
    table("tab_perf", r"Performance estimation ($\Theta$+$\Phi$). Models: mean $\pm$ std over seeds.", "tab:res_perf",
          ["Method", "Dur MAE", "Dur $R^2$", "Def MAE", "Dur MAE", "Dur $R^2$", "Def MAE"], rows,
          note="Duration on log(1+hours). Left: time-based test set; right: held-out projects (all employees unseen).")

    # warm vs cold employees
    fig, ax = plt.subplots(figsize=(ONE, 1.5))
    sel = [m for m in ("Θ+Φ bipartite GAT", "GBM, same features", "Employee's mean") if m in vals]
    y = np.arange(len(sel))[::-1]
    for yi, m in zip(y, sel):
        src = S if m.startswith("Θ") else [base[{"GBM, same features": "full_gbm", "Employee's mean": "employee_mean"}[m]]]
        w = agg([r["test"][t0].get("warm", {}).get("MAE_log") for r in src])
        c = agg([r["test"][t0].get("cold", {}).get("MAE_log") for r in src])
        ax.plot([w[0], c[0]], [yi, yi], color=GRID, linewidth=2, zorder=1)
        ax.plot(w[0], yi, "o", color=BLUE, markersize=5, label="Employees with history" if yi == y[0] else None)
        ax.plot(c[0], yi, "D", color=AQUA, markersize=5, label="New employees (no history)" if yi == y[0] else None)
    ax.set_yticks(y, sel)
    for tl in ax.get_yticklabels():
        if tl.get_text().startswith("Θ"):
            tl.set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Duration MAE, log(1+hours), time-based test (lower is better)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "perf_warm_cold")

    # predicted vs actual duration
    panels = [("Θ+Φ bipartite GAT", f"{run}/seed1/pred_test.jsonl"),
              ("GBM, same features", f"{run}_baselines/full_gbm/pred_test.jsonl")]
    panels = [p for p in panels if Path(p[1]).exists()]
    fig, axes = plt.subplots(1, len(panels), figsize=(TWO * 0.62, 2.2), sharey=True)
    lo, hi = None, None
    data = []
    for n, path in panels:
        rows = [json.loads(l) for l in open(path)]
        y = np.array([r["y"][0] for r in rows])
        p = np.array([r["pred"][0] for r in rows])
        data.append((n, y, p))
        lo = min(lo if lo is not None else 1e9, y.min(), p.min())
        hi = max(hi if hi is not None else -1e9, y.max(), p.max())
    for ax, (n, y, p) in zip(np.atleast_1d(axes), data):
        ax.hexbin(y, p, gridsize=35, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"]), mincnt=1, bins="log", linewidths=0,
            extent=(lo, hi, lo, hi))
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=0.8, linestyle="--")
        ax.set_title(n, loc="left")
        ax.set_xlabel("Actual log(1+hours)")
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("Predicted log(1+hours)")
    save(fig, "perf_pred_vs_actual")


# ---------------------------------------------------------------------------
# M
# ---------------------------------------------------------------------------
@guarded
def assign(cfg):
    out = Path(cfg["out_dir"])
    J = jload(out / "jira_assignment.json")
    labels = {"historical": "Historical (real)", "random": "Random", "recommend_only": "Recommend-only",
              "fixed_hungarian": "Fixed-skill Hungarian", "greedy": "Φ + AHP greedy (paper)",
              "hungarian": "Φ + AHP Hungarian", "milp": "Φ + AHP MILP (balance)"}
    order = ["historical", "random", "recommend_only", "fixed_hungarian", "greedy", "hungarian", "milp"]
    metrics = [("pred_hours_per_task", "Predicted hours / task"), ("pred_cost_per_task", "Predicted cost / task"),
               ("pred_defects_per_task", "Predicted defects / task"), ("load_cv", "Workload CV (lower = balanced)")]
    sp = "test" if "test" in J["methods"] else next(iter(J["methods"]))
    ms = [m for m in order if m in J["methods"][sp]]
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 2.1), sharey=True)
    for ax, (mk, title) in zip(axes, metrics):
        vals = {labels[m]: {s: (J["methods"][s][m][mk], np.nan, 1) for s, *_ in SPLITS if s in J["methods"]} for m in ms}
        dotplot(ax, [labels[m] for m in ms], vals, title, ours=tuple(labels[m] for m in ("greedy", "hungarian", "milp")))
    legend_below(fig, axes)
    save(fig, "assign_methods")
    rows = []
    for m in ms:
        v = J["methods"][sp][m]
        rows.append([labels[m].replace("Φ", r"$\Phi$"), f"{v['pred_hours_per_task']:.1f}", f"{v['pred_cost_per_task']:.0f}",
                     f"{v['pred_defects_per_task']:.3f}", f"{v['agreement_with_real_assignee']:.3f}",
                     f"{v['capacity_violations_per_window']:.2f}", f"{v['load_cv']:.2f}"])
    table("tab_assign", r"Task assignment ($\mathcal{M}$) on the Jira test period. Outcomes are $\Phi$'s predictions "
          "(counterfactual).", "tab:res_assign",
          ["Method", "Hours", "Cost", "Defects", "=Real", "Viol./win.", "Load CV"], rows)

    # ranking quality: Φ vs past averages
    R = J["ranking"].get(sp, {})
    if R:
        keys = [("hit@1", "Hit@1"), ("hit@3", "Hit@3"), ("MRR", "MRR"), ("rank_outcome_spearman", "Rank–outcome ρ")]
        fig, ax = plt.subplots(figsize=(ONE, 1.6))
        x = np.arange(len(keys))
        for k, (src, lab, col, mk) in enumerate([("phi", "Φ predictions", BLUE, "o"), ("fixed", "Past averages", ORANGE, "s")]):
            if src in R:
                ax.plot(x + (0.12 if k else -0.12), [R[src][kk] for kk, _ in keys], mk, color=col, markersize=5, label=lab)
        ax.set_xticks(x, [l for _, l in keys])
        ax.axhline(0, color=INK2, linewidth=0.6)
        ax.set_ylabel("Score (higher is better)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        save(fig, "assign_ranking")


@guarded
def imopse(cfg):
    out = Path(cfg["out_dir"])
    D = jload(out / "imopse_results.json")
    inst = D["instances"]
    ref = "earliest_finish"
    rel = lambda r, m, k: r[m][k] / r[ref][k]  # noqa: E731
    fig, ax = plt.subplots(figsize=(ONE, 2.4))
    betas = sorted([m for m in inst[0] if m.startswith("beta_cost=")], key=lambda s: float(s.split("=")[1]))
    bx = [np.mean([rel(r, b, "cost") for r in inst]) for b in betas]
    by = [np.mean([rel(r, b, "duration") for r in inst]) for b in betas]
    ax.plot(bx, by, "-", color=BLUE, linewidth=1.5, label="Weight sweep (β = cost weight)")
    ax.plot(bx, by, "o", color=BLUE, markersize=4)
    n_b = len(betas)
    for k, (b, xx, yy) in enumerate(zip(betas, bx, by)):
        # first point (β=0, near earliest-finish): below; last (β=1, near cheapest): to the right; others: above
        off, ha = ((0, -12), "center") if k == 0 else (((8, -3), "left") if k == n_b - 1 else ((0, 6), "center"))
        ax.annotate(f"β={b.split('=')[1]}", (xx, yy), textcoords="offset points", xytext=off, fontsize=6,
                    color=INK2, ha=ha)
    pts = [("cheapest", "Cheapest resource", "s", ORANGE), ("earliest_finish", "Earliest finish", "^", AQUA),
           ("ahp", "Default (equal) weights", "D", "#0e3d7e"), ("random", "Random", "x", INK2)]
    for m, lab, mk, col in pts:
        ax.plot(np.mean([rel(r, m, "cost") for r in inst]), np.mean([rel(r, m, "duration") for r in inst]), mk,
                color=col, markersize=6, label=lab, markeredgewidth=1.2)
    ax.margins(y=0.1)
    ax.set_xlabel("Total cost (relative to earliest-finish)")
    ax.set_ylabel("Makespan (relative to earliest-finish)")
    ax.legend(loc="upper right", fontsize=6)
    ax.set_title(f"iMOPSE, mean over {len(inst)} instances", loc="left")
    save(fig, "imopse_tradeoff")
    rows = []
    for m, lab in [("random", "Random"), ("cheapest", "Cheapest resource"), ("earliest_finish", "Earliest finish"),
                   ("ahp", "Default (equal) weights")]:
        d = np.mean([r[m]["duration"] for r in inst])
        c = np.mean([r[m]["cost"] for r in inst])
        g = [r[m].get("gap_duration_%") for r in inst if "gap_duration_%" in r[m]]  # needs best_known_csv
        rows.append([lab, f"{d:.0f}", f"{c:.0f}", f"{np.mean(g):.1f}" if g else "--"])
    table("tab_imopse", f"Assignment on the iMOPSE benchmark (mean over {len(inst)} instances).", "tab:res_imopse",
          ["Method", "Makespan", "Cost", "Gap to best (\\%)"], rows)


@guarded
def e2e(cfg):
    files = sorted(glob.glob(f"{cfg['out_dir']}/*/result.json"))
    if not files:
        raise FileNotFoundError(f"{cfg['out_dir']}/*/result.json")
    R = jload(files[0])
    plans = R["assign"]["plans"]
    pname = "milp (exact)" if "milp (exact)" in plans else next(iter(plans))
    items = sorted(plans[pname]["items"], key=lambda i: i["start_h"])
    emps = list(dict.fromkeys(i["employee"] for i in items))
    col = {e: SERIES[k % len(SERIES)] for k, e in enumerate(emps)}
    fig, ax = plt.subplots(figsize=(TWO, 0.3 * len(items) + 0.8))
    for k, it in enumerate(items):
        y = len(items) - 1 - k
        ax.barh(y, it["finish_h"] - it["start_h"], left=it["start_h"], height=0.55, color=col[it["employee"]],
                edgecolor="white", linewidth=1)
        ax.text(it["finish_h"] + 1, y, f"{it['employee']} ({it['experience']})", va="center", fontsize=6, color=INK)
    lab = [f"{i['task']}: " + (i['statement'] if len(i['statement']) <= 52 else i['statement'][:50] + "…") for i in items]
    ax.set_yticks(range(len(items)), lab[::-1], fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hours from plan start")
    nice = {"milp (exact)": "exact MILP assignment", "greedy (paper)": "greedy assignment (paper)"}.get(pname, pname)
    ax.set_title(f"End-to-end plan: {R['input'].get('title', '')} ({nice}); each bar is labelled with its employee",
                 loc="left")
    ax.set_xlim(0, max(i["finish_h"] for i in items) * 1.22)
    save(fig, "e2e_gantt")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", action="store_true", help="use the toy configs (smoke test / demo runs)")
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    global OUT_FIG, OUT_TAB
    OUT_FIG, OUT_TAB = Path(a.out) / "figures", Path(a.out) / "tables"
    c = (lambda real, toy: yaml.safe_load(open(f"configs/{toy if a.toy else real}.yaml")))
    omega(c("omega", "toy"))
    upsilon(c("upsilon", "toy_upsilon"))
    aleph(c("aleph", "toy_aleph"))
    perf(c("perf", "toy_perf"))
    assign(c("assign", "toy_assign"))
    imopse(c("assign", "toy_assign"))
    e2e(c("e2e", "toy_e2e"))
    print(f"\nmade {len(made)} files in {a.out}/:")
    for m in made:
        print("  ", m)
    if skipped:
        print("\nskipped (not finished yet, or missing):")
        for s in skipped:
            print("  ", s)


if __name__ == "__main__":
    main()
