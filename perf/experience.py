"""Rule-based experience class used by the assignment module M for hourly
rates (Intern ... Lead). Jira/TAWOS record no experience levels, so the
class is a transparent rule on tenure and resolved-task count at time t,
not a learned prediction. State the thresholds in the paper.

    from perf.experience import ExperienceRule
    rule = ExperienceRule(cfg["experience"])
    rule.classify(tenure_days=400, n_resolved=60)   # -> "Mid-Level"
"""
from __future__ import annotations


class ExperienceRule:
    def __init__(self, cfg: dict):
        self.classes = cfg["classes"]
        self.tenure = cfg["tenure_days"]
        self.resolved = cfg["min_resolved"]

    def classify(self, tenure_days: float, n_resolved: int) -> str:
        level = 0
        for k in range(len(self.classes)):
            if tenure_days >= self.tenure[k] and n_resolved >= self.resolved[k]:
                level = k
        return self.classes[level]

    def index(self, tenure_days: float, n_resolved: int) -> int:
        return self.classes.index(self.classify(tenure_days, n_resolved))
