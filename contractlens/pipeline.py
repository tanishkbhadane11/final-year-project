"""End-to-end analysis: text -> clause findings -> risk tiers -> missing clauses -> score."""

import time

from .detector import ClauseDetector
from .risk import TIERS, RiskEngine


def analyze(
    text: str,
    detector: ClauseDetector,
    engine: RiskEngine,
    contract_type: str = "general",
    mode: str = "quick",
    progress=None,
) -> dict:
    """Analyse one contract.

    mode: "quick" checks the key risk categories; "full" checks all 41 CUAD categories.
    """
    t0 = time.time()
    categories = detector.key_categories() if mode == "quick" else detector.categories
    raw = detector.detect(text, categories=categories, progress=progress)
    findings = engine.apply(raw)
    missing = engine.missing(findings, contract_type, categories)
    counts = {t: sum(1 for f in findings if f["tier"] == t) for t in TIERS}
    return {
        "contract_type": contract_type,
        "mode": mode,
        "categories_checked": categories,
        "findings": findings,
        "missing": missing,
        "counts": counts,
        "score": engine.score(findings, missing),
        "seconds": round(time.time() - t0, 1),
        "threshold": detector.threshold,
    }
