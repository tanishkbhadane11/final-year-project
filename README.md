# ContractLens: phase-1 implementation (≈40%)

**ContractLens** finds risky clauses in commercial contracts, shows the exact clause text,
assigns Low / Medium / High risk with readable rules, and warns when an expected clause is missing.
Everything runs on your own computer.

Final-year B.E. project · Dept. of Computer Engineering, I²IT Pune · Guide: Vrushali Dhamale

---

## What this build contains

| Part | Status in this build |
|---|---|
| Contract ingestion: PDF / TXT to clean text with character positions | ✅ Done |
| 512-token windows with 128-token overlap | ✅ Done |
| CUAD preparation using the official split (test contracts ≠ training contracts) | ✅ Done (in the notebook) |
| **DeBERTa-v3 clause detector**, extractive QA over the 41 CUAD categories | ✅ Done (train on Kaggle) |
| Confidence for each finding and an adjustable detection threshold | ✅ Done (one global threshold) |
| **YAML risk rules** for all 41 categories (tiers, reasons, escalation checks) | ✅ Done |
| Missing-clause check for 4 contract types | ✅ Basic version |
| Contract risk score (0–100, for ranking only) | ✅ Done |
| Demo UI: upload, findings by tier, highlighted contract, CSV/JSON export | ✅ Done (Streamlit, interim UI) |
| Command-line tool | ✅ Done |

**Planned for phase 2 (remaining ≈60%)**: BM25 + embedding retrieval; per-category recall-calibrated
thresholds and full evaluation (AUPR, P@80/90% recall, F2, FNRP, SwF1); local LLM verifier with a
verbatim-quote check; OCR for scanned PDFs; full-scan fallback before missing-clause warnings;
FastAPI + React app with review queue, roles and audit log; Indian commercial agreement test set.

This matches weeks 1–12 of the 32-week plan in the synopsis.

---

## Project structure

```
contractlens/
├── app.py                         Streamlit demo UI
├── requirements.txt
├── config/risk_rules.yaml         risk tiers, reasons, expected clauses per contract type
├── contractlens/
│   ├── ingest.py                  PDF / TXT reading and cleaning
│   ├── detector.py                DeBERTa-v3 clause detector (windows, spans, confidence)
│   ├── risk.py                    rule engine: tiers, missing clauses, score
│   ├── pipeline.py                ties everything together
│   └── cli.py                     command-line tool
├── notebooks/train_detector_kaggle.ipynb   training notebook (run on Kaggle)
├── models/                        put the trained model here
├── samples/sample_service_agreement.txt    demo contract (fictional companies)
└── tests/                         dummy model + smoke test
```

---

## Step 1: Train the detector on Kaggle (one person, once)

1. Go to kaggle.com → **Create → New Notebook** → **File → Import Notebook** → upload
   `notebooks/train_detector_kaggle.ipynb`.
2. Right panel → **Session options**:
   - **Accelerator: GPU T4 x2**
   - **Internet: On** (Kaggle asks you to verify your phone number the first time).
3. Click **Save Version** → **Save & Run All (Commit)** → **Save**. It runs in the background, so you can close the tab.
   - Default settings: about **2–3 hours** (about 20 minutes of data preparation, then training).
   - Need it faster? Set `FAST_MODE = True` in the settings cell first (about 45–60 minutes, slightly weaker model).
4. When the version shows **Complete**, open it → **Output** → download **`contractlens-detector.zip`** (about 370 MB).
5. Unzip it into `models/` so you have `models/contractlens-detector/config.json`, etc.

The last notebook cell prints the model's answers next to the lawyer labels for one unseen test contract.
Take a screenshot of it for the review.

**If something goes wrong on Kaggle:**
- *Loss shows `nan`*: set `fp16=False` in the training cell (slower but stable).
- *CUDA out of memory*: set `BATCH = 4` and `GRAD_ACC = 4`.
- *Download of CUAD fails*: check that Internet is On; the notebook also falls back to the Hugging Face copy.
- *Run stopped at 12 hours*: use `FAST_MODE = True` or lower `MAX_FEATURES`.

---

## Step 2: Set up on a laptop (everyone)

Needs Python 3.10–3.12. A GPU is not required.

```bash
cd contractlens
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**Before the model is ready**, you can check that everything works with a tiny untrained stand-in model:

```bash
python tests/make_dummy_model.py
python tests/smoke_test.py          # should end with: SMOKE TEST PASSED
```

The stand-in's findings are random; it only proves the code runs.

---

## Step 3: Run it

**Web demo**

```bash
streamlit run app.py
```

Open the link it prints (usually http://localhost:8501), click **Use sample contract** or upload a
PDF/TXT, then **Analyse contract**.

- *Key risk categories (fast)* checks 17 important categories. On a laptop CPU this takes roughly
  20–60 seconds for a short contract and a few minutes for a long one.
- *All 41 CUAD categories* is complete but slower.
- *Detection threshold*: lower finds more clauses (fewer misses, more false alarms); higher finds fewer, more certain ones.

**Command line**

```bash
python -m contractlens.cli samples/sample_service_agreement.txt --type service
python -m contractlens.cli my_contract.pdf --full --json > result.json
```

**Test the real model**

```bash
python tests/smoke_test.py models/contractlens-detector
```

---

## How it works

1. **Ingestion**: PyMuPDF extracts the text and cleans whitespace. Scanned PDFs are rejected with a clear
   message until OCR is added.
2. **Windows**: the contract is split into 512-token windows that overlap by 128 tokens, so a clause cut
   by one boundary appears whole in the next window.
3. **Detection**: for each clause category, the CUAD question ("Highlight the parts (if any) of this contract
   related to *Cap On Liability*…") is asked over every window. DeBERTa-v3 returns the best text span and a
   "no answer" score. Confidence = sigmoid(span score − no-answer score). Spans at or above the threshold
   are kept; duplicates from overlapping windows are merged.
4. **Risk tiers**: `config/risk_rules.yaml` maps each category to a tier and a plain-language reason.
   Escalation patterns can raise a tier. For example, automatic renewal raises *Renewal Term* to Medium,
   and termination on under 15 days' notice raises *Termination For Convenience* to High.
   The model never decides the tier.
5. **Missing clauses**: each contract type lists the clauses it should contain. A warning is raised when
   one of them was checked and not found.
6. **Score**: tier weight × confidence summed over findings, plus a weight for each missing clause, capped
   at 100. It only ranks contracts for review.

---

## Training details (for the report)

| Setting | Value |
|---|---|
| Base model | `microsoft/deberta-v3-base` |
| Dataset | CUAD v1, official train/test split by contract |
| Task | Extractive question answering, one question per clause category (41) |
| Window | 512 tokens, 128-token overlap |
| Negative sampling | All answer windows + 1 no-answer window per answer window; 1 window per unanswered question |
| Training windows | up to 40,000 |
| Optimiser | AdamW, learning rate 3e-5, 10% warm-up, weight decay 0.01 |
| Batch | 8 per GPU × 2 gradient accumulation (× 2 GPUs on Kaggle T4 x2) |
| Epochs | 2 |
| Precision | fp16 training; saved in fp16, run in fp32 on CPU |

Exact values used are saved in `models/contractlens-detector/contractlens_meta.json`.

**Honest status:** this build does not yet include the evaluation and threshold-calibration step,
so it reports no accuracy figures. Those come in phase 2.

---

ContractLens supports human review and does not give legal advice. The sample contract uses fictional companies.
