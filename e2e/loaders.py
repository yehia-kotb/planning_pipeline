"""Load trained models for inference on NEW inputs (end-to-end runs)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Ω
# ---------------------------------------------------------------------------
class OmegaPredictor:
    def __init__(self, config: str, seed: int):
        from transformers import AutoTokenizer, PreTrainedTokenizerFast, T5EncoderModel

        from omega.model import OmegaModel, tiny_t5_config
        cfg = yaml.safe_load(open(config))
        self.cfg, mc = cfg, cfg["model"]
        run = Path(cfg["train"]["out_dir"]) / f"seed{seed}"
        inv = json.load(open(Path(cfg["data"]["processed_dir"]) / "inventory.json"))
        self.names, K = inv["names"], inv["K"]
        self.tau = json.load(open(run / "metrics.json"))["tau"]
        if mc["backbone"] == "tiny-random":
            self.tok = PreTrainedTokenizerFast.from_pretrained(run / "tokenizer")
            enc = T5EncoderModel(tiny_t5_config(len(self.tok)))
        else:
            self.tok = AutoTokenizer.from_pretrained(run / "tokenizer")
            enc = T5EncoderModel.from_pretrained(mc["backbone"])
        self.model = OmegaModel(enc, K, len(self.tok), mc)
        self.model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, text: str) -> list[dict]:
        ids = self.tok(text, truncation=True, max_length=self.cfg["model"]["max_len"], return_tensors="pt")
        out = self.model(ids["input_ids"], ids["attention_mask"])
        prob = torch.sigmoid(out["presence_logits"])[0].numpy()
        ks = [k for k in np.argsort(-prob) if prob[k] >= self.tau] or [int(np.argmax(prob))]  # paper: |R^S| >= 1
        z = out["Z"][0, ks]
        gen = self.model.generate(z, self.tok.pad_token_id, self.tok.eos_token_id, self.cfg["model"]["max_statement_len"])
        tasks = []
        for n, k in enumerate(ks):
            stmt = self.tok.decode(gen[n], skip_special_tokens=True).strip()
            tasks.append({"type_id": int(k), "type": self.names[k], "prob": float(prob[k]),
                          "statement": stmt or self.names[k],
                          "story_points": float(max(0.0, math.expm1(out["attr"][0, k, 0].item())))})
        return tasks


# ---------------------------------------------------------------------------
# Υ
# ---------------------------------------------------------------------------
class UpsilonPredictor:
    def __init__(self, config: str, seed: int):
        from upsilon.features import fit_text_encoder
        from upsilon.model import UpsilonMLP
        cfg = yaml.safe_load(open(config))
        self.cfg = cfg
        pdir = cfg["data"]["processed_dir"]
        self.meta = json.load(open(Path(pdir) / "meta.json"))
        self.classes = self.meta["classes"]
        self.n_rel = len(self.meta["relation_types"])
        self.encode = fit_text_encoder(pdir, cfg["features"])
        state = torch.load(Path(cfg["train"]["out_dir"]) / f"seed{seed}" / "best.pt", map_location="cpu")
        d_in = state["body.0.weight"].shape[1]
        m = cfg["model"]
        self.model = UpsilonMLP(d_in, len(self.classes), m["hidden"], m["batchnorm_layers"], m["dropout"])
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, keys: list[str], texts: list[str]) -> list[dict]:
        """Relation for every unordered pair, symmetrised as in training."""
        from upsilon.features import pair_matrix
        from upsilon.metrics import symmetrize
        if len(keys) < 2:
            return []
        emb = dict(zip(keys, self.encode(texts)))
        rows = [{"pair_id": f"{a}|{b}", "i": a, "j": b} for a in keys for b in keys if a != b]
        X = pair_matrix(rows, emb, self.cfg["features"]["pair_mode"])
        p = torch.softmax(self.model(torch.tensor(X)), -1).numpy()
        p = symmetrize(rows, p, self.n_rel)
        out = []
        for r, pr in zip(rows, p):
            if r["i"] < r["j"]:                       # one entry per unordered pair
                c = int(pr.argmax())
                out.append({"i": r["i"], "j": r["j"], "label": self.classes[c], "confidence": float(pr[c]),
                            "p_none": float(pr[0])})
        return out


# ---------------------------------------------------------------------------
# Φ
# ---------------------------------------------------------------------------
class PhiPredictor:
    def __init__(self, config: str, seed: int):
        from common.schema import read_jsonl
        from perf.experience import ExperienceRule
        from perf.features import FeatureBuilder
        from perf.model import PerfGAT
        cfg = yaml.safe_load(open(config))
        self.cfg = cfg
        pdir = Path(cfg["data"]["processed_dir"])
        self.tasks = {t["key"]: t for t in read_jsonl(pdir / "tasks.jsonl")}
        windows = list(read_jsonl(pdir / "windows.jsonl"))
        self.fb = FeatureBuilder(cfg, self.tasks, windows)
        ck = torch.load(Path(cfg["train"]["out_dir"]) / f"seed{seed}" / "best.pt", map_location="cpu", weights_only=False)
        self.model = PerfGAT(ck["d_in"], ck["d_pair"], ck["n_targets"], ck["model_cfg"])
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.rule = ExperienceRule(cfg["experience"])

    def history(self, project: str, at):
        import pandas as pd
        from collections import defaultdict
        H = pd.Timedelta(days=self.cfg["windows"]["history_days"])
        cap = self.cfg["windows"].get("max_history_per_employee", 100) or 10**9
        at = pd.Timestamp(at)
        past = sorted(((pd.Timestamp(t["resolved"]), k, t["assignee"]) for k, t in self.tasks.items()
                       if t["project"] == project and t.get("resolved")
                       and at - H <= pd.Timestamp(t["resolved"]) < at), reverse=True)
        per = defaultdict(int)
        out = []
        for _, k, e in past:                       # most recent first, capped per employee
            if per[e] < cap:
                per[e] += 1
                out.append(k)
        return out

    @torch.no_grad()
    def __call__(self, project, at, new_tasks: list[dict], candidates: list[str] | None = None) -> list[dict]:
        for t in new_tasks:
            self.tasks[t["key"]] = t
            self.fb.text[t["key"]] = self.fb.enc.transform([t["text"]])[0]
        hist = self.history(project, at)
        if candidates is None:
            candidates = sorted({self.tasks[k]["assignee"] for k in hist})
        if not candidates:
            raise SystemExit(f"[Φ] no employee of project {project!r} resolved a task in the "
                             f"{self.cfg['windows']['history_days']} days before {at}; choose a project and date "
                             "present in the Jira data (see examples/requirement.yaml)")
        w = {"start": str(at), "history": hist, "targets": [t["key"] for t in new_tasks]}
        d, flat, keys, cold = self.fb.window(w, all_pairs=True, candidates=candidates)
        P = self.fb.unscale(self.model(d).numpy())
        pair0 = self.fb.d_emp + self.fb.d_task
        rows = []
        for (tk, emp), p, fl, c in zip(keys, P, flat, cold):
            tenure, n_res = math.expm1(fl[4]), int(round(math.expm1(fl[5])))
            t = self.tasks[tk]
            rows.append({"task": tk, "employee": emp, "is_assignee": False, "cold": bool(c),
                         "pred_log_duration": float(p[0]), "pred_defects": float(max(0.0, p[1])) if len(p) > 1 else 0.0,
                         "hist_log_duration": float(fl[pair0]), "hist_defects": float(fl[pair0 + 1]),
                         "actual_log_duration": None, "actual_defects": None,
                         "experience": self.rule.classify(tenure, n_res), "tenure_days": tenure, "n_resolved": n_res,
                         "priority": t["priority"], "story_points": t["story_points"], "type": t["type"]})
        return rows, len(hist)
