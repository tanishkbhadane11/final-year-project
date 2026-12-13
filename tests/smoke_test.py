"""Smoke test: runs the whole pipeline on the sample contract and checks the risk rules.

    python tests/make_dummy_model.py
    python tests/smoke_test.py               (or: python tests/smoke_test.py models/contractlens-detector)
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from contractlens.detector import ClauseDetector  # noqa: E402
from contractlens.ingest import extract_text_from_path  # noqa: E402
from contractlens.pipeline import analyze  # noqa: E402
from contractlens.risk import RiskEngine  # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/dummy-detector"
engine = RiskEngine("config/risk_rules.yaml")

# 1. risk rules behave as written
F = lambda c, t: {"category": c, "text": t, "confidence": 1.0, "start": 0, "end": 1}  # noqa: E731
cases = [
    ("Renewal Term", "shall automatically renew for successive periods", "Medium"),
    ("Renewal Term", "may be renewed by mutual written agreement", "Low"),
    ("Termination For Convenience", "for any reason by giving seven (7) days' written notice", "High"),
    ("Termination For Convenience", "for convenience on ninety (90) days written notice", "Medium"),
    ("Cap On Liability", "total liability shall not exceed the fees paid", "Low"),
    ("Uncapped Liability", "nothing shall limit the liability of the Client", "High"),
]
for cat, text, want in cases:
    got, _ = engine.tier_for(F(cat, text))
    assert got == want, f"{cat}: expected {want}, got {got}"
print(f"risk rules: {len(cases)} checks passed")

# 2. the full pipeline runs
text = extract_text_from_path("samples/sample_service_agreement.txt")
det = ClauseDetector(model_dir)
res = analyze(text, det, engine, contract_type="service", mode="quick")
for f in res["findings"]:
    assert text[f["start"]:f["end"]] == f["text"], "finding text must match its position in the contract"
print(f"pipeline: {len(res['findings'])} findings, {len(res['missing'])} missing, "
      f"score {res['score']}, {res['seconds']} s")
print("SMOKE TEST PASSED")
