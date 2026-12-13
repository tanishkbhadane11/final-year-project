"""ContractLens demo UI (phase 1, Streamlit).

Run:  streamlit run app.py
"""

import html
import json
import os

import pandas as pd
import streamlit as st

from contractlens.detector import ClauseDetector
from contractlens.ingest import ScannedDocumentError, extract_text
from contractlens.pipeline import analyze
from contractlens.risk import RiskEngine

DEFAULT_MODEL = os.environ.get("CONTRACTLENS_MODEL", "models/contractlens-detector")
RULES = "config/risk_rules.yaml"
TIER_COLOURS = {"High": "#fca5a5", "Medium": "#fcd34d", "Low": "#93c5fd", "Info": "#d1d5db"}
TIER_ICON = {"High": "🔴", "Medium": "🟠", "Low": "🔵", "Info": "⚪"}

st.set_page_config(page_title="ContractLens", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the clause detector…")
def load_detector(model_dir: str) -> ClauseDetector:
    return ClauseDetector(model_dir)


@st.cache_resource
def load_engine() -> RiskEngine:
    return RiskEngine(RULES)


def show_html(markup: str):
    """Render raw HTML without Markdown processing (which would mangle contract text)."""
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


def quote(text: str) -> str:
    return ('<div style="white-space:pre-wrap;border-left:3px solid #9ca3af;padding:.4rem .8rem;'
            'font-family:Georgia,serif;line-height:1.6;color:#1f2937">' + html.escape(text) + "</div>")


def highlight(text: str, findings: list[dict]) -> str:
    """Contract text as HTML with each finding marked in its tier colour."""
    spans = sorted(findings, key=lambda f: (f["start"], -f["end"]))
    out, pos = [], 0
    for f in spans:
        if f["start"] < pos:  # skip spans overlapping one already drawn
            continue
        out.append(html.escape(text[pos:f["start"]]))
        tip = html.escape(f"{f['category']} · {f['tier']} · {f['confidence']:.0%}")
        out.append(
            f'<mark title="{tip}" style="background:{TIER_COLOURS[f["tier"]]};padding:0 2px;border-radius:3px">'
            f'{html.escape(text[f["start"]:f["end"]])}<sup style="font-size:.65em;font-weight:600"> '
            f'{html.escape(f["category"])}</sup></mark>'
        )
        pos = f["end"]
    out.append(html.escape(text[pos:]))
    return ('<div style="white-space:pre-wrap;font-family:Georgia,serif;font-size:.95rem;line-height:1.7;'
            'border:1px solid #e5e7eb;border-radius:8px;padding:1rem 1.2rem;max-height:70vh;overflow:auto">'
            + "".join(out) + "</div>")


# ------------------------------------------------------------------ sidebar
engine = load_engine()
with st.sidebar:
    st.header("Settings")
    model_dir = st.text_input("Model folder", DEFAULT_MODEL)
    ctype = st.selectbox(
        "Contract type", engine.type_names(),
        format_func=lambda k: engine.contract_types[k].get("label", k),
    )
    mode = st.radio("Categories to check", ["quick", "full"],
                    format_func=lambda m: "Key risk categories (fast)" if m == "quick" else "All 41 CUAD categories (slower)")
    threshold = st.slider("Detection threshold", 0.30, 0.90, 0.50, 0.05,
                          help="Higher = fewer, more certain findings. Lower = fewer missed clauses.")
    st.caption("Phase-1 build: detector + rule-based risk tiers. LLM verification, OCR and the review queue come in phase 2.")

st.title("📄 ContractLens")
st.caption("Clause-level risk detection for commercial contracts. Runs locally on this computer.")

if not os.path.isdir(model_dir):
    st.error(f"Model folder **{model_dir}** was not found.")
    st.markdown("Train the detector with `notebooks/train_detector_kaggle.ipynb`, download "
                "`contractlens-detector.zip` from Kaggle, and unzip it into the `models/` folder.")
    st.stop()

detector = load_detector(model_dir)
detector.threshold = threshold

col_up, col_demo = st.columns([3, 1])
with col_up:
    upload = st.file_uploader("Upload a contract (PDF or TXT)", type=["pdf", "txt"])
with col_demo:
    st.write("")
    use_sample = st.button("Use sample contract", use_container_width=True)

if use_sample:
    with open("samples/sample_service_agreement.txt", "rb") as fh:
        st.session_state["doc"] = ("sample_service_agreement.txt", fh.read())
elif upload is not None:
    st.session_state["doc"] = (upload.name, upload.getvalue())

if "doc" not in st.session_state:
    st.info("Upload a contract or click **Use sample contract** to start.")
    st.stop()

name, data = st.session_state["doc"]
try:
    text = extract_text(data, name)
except (ScannedDocumentError, ValueError) as err:
    st.error(str(err))
    st.stop()

st.success(f"Loaded **{name}** · {len(text):,} characters")

if st.button("🔍 Analyse contract", type="primary", use_container_width=True):
    bar = st.progress(0.0, text="Starting…")

    def progress(done, total, cat):
        bar.progress(done / total, text=f"Checking {cat} ({done}/{total})")

    st.session_state["result"] = analyze(text, detector, engine, contract_type=ctype, mode=mode, progress=progress)
    st.session_state["result_for"] = name
    bar.empty()

res = st.session_state.get("result")
if not res or st.session_state.get("result_for") != name:
    st.stop()

# ------------------------------------------------------------------ results
c = res["counts"]
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Risk score", f"{res['score']}/100")
m2.metric("🔴 High", c["High"])
m3.metric("🟠 Medium", c["Medium"])
m4.metric("🔵 Low", c["Low"])
m5.metric("Missing clauses", len(res["missing"]))
st.caption(f"Checked {len(res['categories_checked'])} categories in {res['seconds']} s · threshold {res['threshold']:.2f}. "
           "The score only ranks contracts for review; read the highlighted text for the evidence.")

tab_find, tab_doc, tab_missing, tab_export = st.tabs(["Findings", "Highlighted contract", "Missing clauses", "Export"])

with tab_find:
    if not res["findings"]:
        st.info("No clauses were found above the threshold. Try a lower threshold or 'All 41 categories'.")
    for tier in ["High", "Medium", "Low", "Info"]:
        items = [f for f in res["findings"] if f["tier"] == tier]
        if not items:
            continue
        st.subheader(f"{TIER_ICON[tier]} {tier}" + (" (contract details)" if tier == "Info" else ""))
        for f in items:
            with st.expander(f"{f['category']}  ·  confidence {f['confidence']:.0%}", expanded=(tier == "High")):
                show_html(quote(f["text"]))
                if f["why"]:
                    st.caption(f["why"])

with tab_doc:
    show_html(" ".join(f'<span style="background:{TIER_COLOURS[t]};padding:2px 8px;border-radius:4px;'
                         f'margin-right:6px;font-size:.8rem;font-family:sans-serif">{t}</span>' for t in TIER_COLOURS))
    show_html(highlight(text, res["findings"]))

with tab_missing:
    if not res["missing"]:
        st.success("All expected clauses for this contract type were found (among the categories checked).")
    for m in res["missing"]:
        st.warning(f"{TIER_ICON[m['tier']]} **{m['category']}** ({m['tier']}): {m['why']}")
    st.caption("Phase 1 checks only the categories selected. A full-scan fallback before warning is planned for phase 2.")

with tab_export:
    df = pd.DataFrame(res["findings"], columns=["category", "tier", "confidence", "text", "why", "start", "end"])
    st.dataframe(df, use_container_width=True, hide_index=True)
    stem = os.path.splitext(name)[0]
    st.download_button("Download findings (CSV)", df.to_csv(index=False).encode("utf-8"),
                       f"{stem}_contractlens.csv", "text/csv")
    st.download_button("Download full result (JSON)", json.dumps(res, indent=2, ensure_ascii=False).encode("utf-8"),
                       f"{stem}_contractlens.json", "application/json")

st.divider()
st.caption("ContractLens supports human review and does not give legal advice. Final-year B.E. project, "
           "Dept. of Computer Engineering, I²IT Pune.")
