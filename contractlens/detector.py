"""Clause detector: DeBERTa-v3 extractive question answering over CUAD categories.

For every clause category the detector asks the CUAD question for that
category ("Highlight the parts (if any) of this contract related to ...")
over overlapping 512-token windows of the contract (128-token overlap),
and returns the text spans the model is confident about.

Confidence = sigmoid(best span score - "no answer" score) for that window.
A span is kept when its confidence reaches the threshold (0.5 by default,
which means "the model prefers this span over answering nothing").
"""

import json
import math
import os

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Clause categories used in "quick" mode: the ones that matter most for risk.
KEY_CATEGORIES = [
    "Parties",
    "Agreement Date",
    "Governing Law",
    "Expiration Date",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Termination For Convenience",
    "Non-Compete",
    "Exclusivity",
    "Anti-Assignment",
    "Change Of Control",
    "Ip Ownership Assignment",
    "Uncapped Liability",
    "Cap On Liability",
    "Liquidated Damages",
    "Audit Rights",
    "Insurance",
]


def norm_category(name: str) -> str:
    """Normalise a category name so 'Cap on Liability' == 'Cap On Liability'."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


class ClauseDetector:
    def __init__(
        self,
        model_dir: str,
        device: str | None = None,
        threshold: float = 0.5,
        max_length: int = 512,
        stride: int = 128,
        batch_size: int = 8,
        max_answer_tokens: int = 256,
        n_best: int = 20,
        max_findings_per_category: int = 5,
    ):
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(f"Model folder not found: {model_dir}")
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        # The model is saved in half precision; run it in full precision (needed on CPU).
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_dir).float().to(self.device)
        self.model.eval()
        self.threshold = threshold
        self.max_length = max_length
        self.stride = stride
        self.batch_size = batch_size
        self.max_answer_tokens = max_answer_tokens
        self.n_best = n_best
        self.max_findings_per_category = max_findings_per_category

        with open(os.path.join(model_dir, "categories.json"), encoding="utf-8") as fh:
            self.questions: dict[str, str] = json.load(fh)  # category -> CUAD question
        self._by_norm = {norm_category(c): c for c in self.questions}

        # Optional per-category thresholds (phase 2 calibration writes this file).
        self.category_thresholds: dict[str, float] = {}
        tpath = os.path.join(model_dir, "thresholds.json")
        if os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as fh:
                self.category_thresholds = json.load(fh)

    # ------------------------------------------------------------------ helpers
    @property
    def categories(self) -> list[str]:
        return list(self.questions)

    def resolve(self, names) -> list[str]:
        """Map requested category names onto the model's own category names."""
        out = []
        for n in names:
            c = self._by_norm.get(norm_category(n))
            if c and c not in out:
                out.append(c)
        return out

    def key_categories(self) -> list[str]:
        return self.resolve(KEY_CATEGORIES)

    def threshold_for(self, category: str) -> float:
        return float(self.category_thresholds.get(category, self.threshold))

    # ---------------------------------------------------------------- detection
    @torch.no_grad()
    def detect_category(self, text: str, category: str) -> list[dict]:
        question = self.questions[category]
        enc = self.tokenizer(
            question,
            text,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
        )
        n_windows = len(enc["input_ids"])
        model_keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        thr = self.threshold_for(category)
        found = []

        for b0 in range(0, n_windows, self.batch_size):
            idx = list(range(b0, min(b0 + self.batch_size, n_windows)))
            batch = {k: torch.tensor([enc[k][i] for i in idx], device=self.device) for k in model_keys}
            out = self.model(**batch)
            starts = out.start_logits.float().cpu().numpy()
            ends = out.end_logits.float().cpu().numpy()

            for row, i in enumerate(idx):
                seq_ids = enc.sequence_ids(i)
                offsets = enc["offset_mapping"][i]
                ctx = [t for t, s in enumerate(seq_ids) if s == 1]
                if not ctx:
                    continue
                s_log, e_log = starts[row], ends[row]
                null_score = s_log[0] + e_log[0]
                ctx_set = set(ctx)
                top_s = [t for t in np.argsort(s_log)[::-1][: self.n_best * 3] if t in ctx_set][: self.n_best]
                top_e = [t for t in np.argsort(e_log)[::-1][: self.n_best * 3] if t in ctx_set][: self.n_best]
                best, best_pair = -1e9, None
                for s in top_s:
                    for e in top_e:
                        if e < s or e - s + 1 > self.max_answer_tokens:
                            continue
                        sc = s_log[s] + e_log[e]
                        if sc > best:
                            best, best_pair = sc, (s, e)
                if best_pair is None:
                    continue
                conf = 1.0 / (1.0 + math.exp(-(best - null_score)))
                if conf < thr:
                    continue
                c0, c1 = offsets[best_pair[0]][0], offsets[best_pair[1]][1]
                # trim whitespace the tokenizer may include in offsets
                while c0 < c1 and text[c0].isspace():
                    c0 += 1
                while c1 > c0 and text[c1 - 1].isspace():
                    c1 -= 1
                if c1 <= c0:
                    continue
                found.append({"category": category, "start": c0, "end": c1,
                              "text": text[c0:c1], "confidence": round(conf, 4)})

        return self._merge(found)[: self.max_findings_per_category]

    @staticmethod
    def _merge(spans: list[dict]) -> list[dict]:
        """Overlapping windows can find the same clause twice: keep the most confident."""
        kept: list[dict] = []
        for sp in sorted(spans, key=lambda x: -x["confidence"]):
            if all(sp["end"] <= k["start"] or sp["start"] >= k["end"] for k in kept):
                kept.append(sp)
        return kept

    def detect(self, text: str, categories=None, progress=None) -> list[dict]:
        """Run detection for the given categories (default: all).

        progress: optional callback(done, total, category) for UI progress bars.
        """
        cats = self.resolve(categories) if categories else self.categories
        findings = []
        for n, cat in enumerate(cats, 1):
            findings.extend(self.detect_category(text, cat))
            if progress:
                progress(n, len(cats), cat)
        findings.sort(key=lambda f: f["start"])
        return findings
