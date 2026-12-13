"""Risk engine: deterministic YAML rules turn detected clauses into risk tiers.

The language/detection model never decides the tier; the rule file does,
so the same clause always gets the same tier and a reviewer can read and
edit the rules (config/risk_rules.yaml).
"""

import re

import yaml

from .detector import norm_category

TIERS = ["High", "Medium", "Low", "Info"]


class RiskEngine:
    def __init__(self, rules_path: str):
        with open(rules_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        self.weights: dict[str, float] = cfg.get("tier_weights", {"High": 10, "Medium": 5, "Low": 1, "Info": 0})
        self.default = cfg.get("default", {"tier": "Low", "why": "Clause found; review if relevant."})
        self.rules = {norm_category(k): v for k, v in (cfg.get("categories") or {}).items()}
        self.contract_types: dict = cfg.get("contract_types") or {}
        self.missing_rules = {norm_category(k): v for k, v in (cfg.get("missing") or {}).items()}

    # -------------------------------------------------------------- tiers
    def tier_for(self, finding: dict) -> tuple[str, str]:
        rule = self.rules.get(norm_category(finding["category"]), self.default)
        tier, why = rule.get("tier", "Low"), rule.get("why", "")
        for esc in rule.get("escalate", []) or []:
            if re.search(esc["pattern"], finding["text"], flags=re.IGNORECASE):
                if TIERS.index(esc["tier"]) < TIERS.index(tier):  # only ever raise the tier
                    tier, why = esc["tier"], esc.get("why", why)
        return tier, why

    def apply(self, findings: list[dict]) -> list[dict]:
        out = []
        for f in findings:
            tier, why = self.tier_for(f)
            out.append({**f, "tier": tier, "why": why})
        return out

    # ------------------------------------------------------ missing clauses
    def type_names(self) -> list[str]:
        return list(self.contract_types)

    def missing(self, findings: list[dict], contract_type: str, checked_categories: list[str]) -> list[dict]:
        """Expected clauses for this contract type that were not found.

        Only categories that were actually checked can be reported missing.
        """
        expected = (self.contract_types.get(contract_type) or {}).get("expected", [])
        found = {norm_category(f["category"]) for f in findings}
        checked = {norm_category(c) for c in checked_categories}
        out = []
        for cat in expected:
            n = norm_category(cat)
            if n in checked and n not in found:
                rule = self.missing_rules.get(n, {"tier": "Medium", "why": f"No {cat} clause was found."})
                out.append({"category": cat, "tier": rule.get("tier", "Medium"), "why": rule.get("why", "")})
        return out

    # --------------------------------------------------------------- score
    def score(self, findings: list[dict], missing: list[dict]) -> int:
        """Contract risk score (0-100) used only to rank contracts for review."""
        s = sum(self.weights.get(f["tier"], 0) * f["confidence"] for f in findings)
        s += sum(self.weights.get(m["tier"], 0) for m in missing)
        return int(round(min(100.0, s)))
