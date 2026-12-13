"""Command line: python -m contractlens.cli samples/sample_service_agreement.txt"""

import argparse
import json

from .detector import ClauseDetector
from .ingest import extract_text_from_path
from .pipeline import analyze
from .risk import RiskEngine


def main():
    ap = argparse.ArgumentParser(description="ContractLens: clause-level risk detection")
    ap.add_argument("contract", help="path to a .pdf or .txt contract")
    ap.add_argument("--model", default="models/contractlens-detector")
    ap.add_argument("--rules", default="config/risk_rules.yaml")
    ap.add_argument("--type", default="general", help="contract type from the rules file")
    ap.add_argument("--full", action="store_true", help="check all 41 categories (slower)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    args = ap.parse_args()

    text = extract_text_from_path(args.contract)
    det = ClauseDetector(args.model, threshold=args.threshold)
    eng = RiskEngine(args.rules)

    def progress(done, total, cat):
        print(f"  [{done:>2}/{total}] {cat}", flush=True)

    res = analyze(text, det, eng, contract_type=args.type, mode="full" if args.full else "quick", progress=progress)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    print(f"\nRisk score: {res['score']}/100   ({res['seconds']} s, {len(res['categories_checked'])} categories)")
    print("Counts:", res["counts"])
    for f in res["findings"]:
        snippet = " ".join(f["text"].split())[:110]
        print(f"- [{f['tier']:<6}] {f['category']} ({f['confidence']:.2f}): {snippet}")
    for m in res["missing"]:
        print(f"- [MISSING {m['tier']}] {m['category']}: {m['why']}")


if __name__ == "__main__":
    main()
