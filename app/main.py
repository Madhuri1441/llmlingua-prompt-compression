from __future__ import annotations
import os
import sys
from pathlib import Path
import io

# Ensure the project root is importable when Streamlit launches this file
# directly (for example: streamlit run app/main.py on Windows).
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from app.config import (
    ADAPTIVE_POLICY, TARGET_RETENTION, DEFAULT_LONG_LLM_LINGUA_MODEL,
    DEFAULT_OPENAI_MODEL, DEFAULT_GEMINI_MODEL,
    DEFAULT_INPUT_PRICE_PER_MILLION, DEFAULT_OUTPUT_PRICE_PER_MILLION,
)
from app.classifier import classify_question
from app.evaluation import evaluate_rows, csv_bytes, validate_benchmark_frame
from app.pipeline import run_comparison
from app.compression import clean_extracted_text

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="QAPC | Question-aware compression", page_icon="◈", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f7fb; }
.block-container { max-width: 1420px; padding-top: 1.4rem; }
.hero { background: linear-gradient(120deg,#111c3a,#263b70 65%,#4267a8); color:white; border-radius:22px; padding:30px 34px; margin-bottom:20px; }
.hero h1 { font-family:Manrope,sans-serif; font-size:2.1rem; margin:0 0 8px 0; letter-spacing:-1px; }
.hero p { color:#dce6ff; margin:0; font-size:1.02rem; }
.eyebrow { font-size:.75rem; letter-spacing:2px; text-transform:uppercase; color:#a9c2ff; font-weight:700; margin-bottom:8px; }
.note { color:#68738a; font-size:.86rem; }
.pill { display:inline-block; border-radius:999px; padding:4px 10px; background:#edf2ff; color:#2e4d9c; font-size:.78rem; font-weight:700; }
div[data-testid="stMetric"] { background:white; border:1px solid #e7eaf2; padding:12px 14px; border-radius:14px; }
.stButton button { border-radius:10px; font-weight:700; }
</style>
<div class="hero"><div class="eyebrow">Prompt engineering · Mini project</div>
<h1>Question-aware adaptive prompt compression</h1>
<p>Classify the question, select a predefined context budget, and compare answer quality with token and latency savings.</p></div>
""", unsafe_allow_html=True)


def _secret(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets[name]) if name in st.secrets else None
    except Exception:
        return None


def read_uploaded_files(files) -> tuple[str, list[str], list[str]]:
    pieces, loaded, warnings = [], [], []
    for uploaded in files or []:
        name = uploaded.name
        raw = uploaded.getvalue()
        try:
            if name.lower().endswith(".pdf"):
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(raw))
                text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
                text = clean_extracted_text(text)
                if not text.strip():
                    warnings.append(f"{name}: no selectable text found; scanned PDFs need OCR before upload.")
            else:
                text = raw.decode("utf-8", errors="replace")
                text = clean_extracted_text(text)
            if text.strip():
                pieces.append(f"===== SOURCE: {name} =====\n{text.strip()}")
                loaded.append(name)
        except Exception as exc:
            warnings.append(f"{name}: could not read file ({exc}).")
    return "\n\n".join(pieces), loaded, warnings


with st.sidebar:
    st.markdown("## ◈ QAPC")
    st.caption("Question-aware document QA research prototype")
    st.markdown("---")
    st.markdown("**Compression backend**")
    compression_backend = st.selectbox("Compressor", ["offline", "longllmlingua"], format_func=lambda x: "Question-aware offline fallback" if x == "offline" else "LongLLMLingua (paper method)")
    compression_model = DEFAULT_LONG_LLM_LINGUA_MODEL
    compression_device = "cpu"
    if compression_backend == "longllmlingua":
        compression_model = st.text_input("LongLLMLingua scoring model", value=DEFAULT_LONG_LLM_LINGUA_MODEL)
        compression_device = st.selectbox("Scoring model device", ["cpu", "cuda"], index=0, help="Choose cuda only when a compatible GPU and PyTorch CUDA build are installed.")
        st.warning("Downloads model weights on first use. The default 7B model can be slow or memory-intensive on CPU. This backend is optional.")
    st.markdown("---")
    st.markdown("**Answer backend**")
    gemini_api_key = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")
    api_key = _secret("OPENAI_API_KEY")
    base_url = _secret("OPENAI_BASE_URL")
    answer_backend = st.selectbox(
        "Answerer", ["gemini", "offline", "openai"], index=0,
        format_func=lambda x: {
            "gemini": "Google Gemini API",
            "offline": "Offline extractive baseline",
            "openai": "OpenAI-compatible LLM API",
        }[x],
    )
    answer_model = DEFAULT_GEMINI_MODEL
    if answer_backend == "gemini":
        answer_model = st.text_input("Gemini model name", value=DEFAULT_GEMINI_MODEL)
        st.caption("Set GEMINI_API_KEY in the project .env file or Streamlit secrets. Get a key from Google AI Studio.")
        if not gemini_api_key:
            st.error("GEMINI_API_KEY is not configured. Add it to .env and restart Streamlit.")
        st.caption("For Gemini 3.8 Flash paid-tier estimates, the current listed rates are $0.75 input and $3.75 output per 1M tokens through Dec 31, 2026. Set both rates to 0 for eligible free-tier usage or enter your actual tier rates.")
        default_input_price, default_output_price = 0.75, 3.75
    elif answer_backend == "openai":
        answer_model = st.text_input("Model name", value=DEFAULT_OPENAI_MODEL)
        st.caption("Set OPENAI_API_KEY in .env or .streamlit/secrets.toml. OPENAI_BASE_URL is optional for compatible providers.")
        if not api_key:
            st.error("OPENAI_API_KEY is not configured. Select Gemini or offline, or configure your OpenAI key.")
        default_input_price = float(DEFAULT_INPUT_PRICE_PER_MILLION)
        default_output_price = float(DEFAULT_OUTPUT_PRICE_PER_MILLION)
    else:
        answer_model = "offline-extractive"
        default_input_price = float(DEFAULT_INPUT_PRICE_PER_MILLION)
        default_output_price = float(DEFAULT_OUTPUT_PRICE_PER_MILLION)
    input_price = st.number_input("Input price (USD / 1M tokens)", min_value=0.0, value=float(default_input_price), step=0.05, key=f"input_price_{answer_backend}")
    output_price = st.number_input("Output price (USD / 1M tokens)", min_value=0.0, value=float(default_output_price), step=0.05, key=f"output_price_{answer_backend}")
    st.caption("Update prices to match your selected provider, model and billing tier. Values are estimates based on reported token usage.")
    st.markdown("---")
    st.markdown("**Fixed adaptive policy**")
    for qtype, level in ADAPTIVE_POLICY.items():
        st.write(f"`{qtype.replace('_', ' ')}` → **{level} ({1/TARGET_RETENTION[level]:.0f}× target)**")
    st.caption("Keep this mapping unchanged for final test evaluation.")


tab_qa, tab_bench, tab_method = st.tabs(["✦ Try the pipeline", "▦ Benchmark", "ⓘ Method & limitations"])

with tab_qa:
    left, right = st.columns([1.03, .97], gap="large")
    with left:
        st.markdown("### 01 / Supply a document")
        uploaded_files = st.file_uploader("Upload document(s): .txt, .log, or text-based .pdf", type=["txt", "log", "pdf"], accept_multiple_files=True)
        sample_document = ("The Orion launch occurred on 12 March 2024. The project used a budget of 1.2 million dollars. "
                           "Its primary objective was to reduce document question-answering latency. The sensor program "
                           "collected soil moisture every 15 minutes and sent readings to a gateway. When the gateway "
                           "detected low moisture, it recommended checking irrigation. Exact dates and quantities should "
                           "be retained for exact-detail questions, while summaries need the main findings and multi-hop "
                           "questions may require evidence from multiple parts of the document.")
        document = sample_document
        loaded_files, upload_warnings = [], []
        if uploaded_files:
            document, loaded_files, upload_warnings = read_uploaded_files(uploaded_files)
            if not document.strip():
                document = sample_document
                st.warning("No text could be extracted from the selected files. You can paste text below.")
        for warning in upload_warnings:
            st.warning(warning)
        if loaded_files:
            st.caption("Loaded: " + ", ".join(loaded_files))
        document = st.text_area("Document text (editable)", value=document, height=260)
        question = st.text_area("Question", value="What was the exact launch date?", height=85)
        detected_type = classify_question(question)
        st.markdown(f'<span class="pill">Detected question type: {detected_type.replace("_", " ")}</span>', unsafe_allow_html=True)
        fixed_level = st.selectbox("Fixed compression baseline", ["light", "medium", "aggressive"], index=2,
                                   format_func=lambda x: f"{x.title()} · {1/TARGET_RETENTION[x]:.0f}× target")
        do_run = st.button("Run matched comparison", type="primary", use_container_width=True)
    with right:
        st.markdown("### 02 / Compare matched conditions")
        st.markdown("""
- **Uncompressed:** pass the full document to the answerer.
- **Fixed:** use one selected compression budget regardless of question type.
- **Adaptive:** select a budget using the predefined question-type mapping.

The same question, answerer, prompt instructions and decoding settings are used for all three conditions.
""")
        if do_run:
            if not document.strip() or not question.strip():
                st.warning("Enter both document text and a question.")
            elif answer_backend == "openai" and not api_key:
                st.error("Configure OPENAI_API_KEY before selecting the API answerer.")
            elif answer_backend == "gemini" and not gemini_api_key:
                st.error("Configure GEMINI_API_KEY in .env before selecting Gemini.")
            else:
                try:
                    with st.spinner("Running comparison..."):
                        results = run_comparison(document, question, fixed_level,
                            compression_backend=compression_backend, compression_model=compression_model, compression_device=compression_device,
                            answer_backend=answer_backend, answer_model=answer_model, api_key=api_key, base_url=base_url,
                            gemini_api_key=gemini_api_key,
                            input_price_per_million=input_price, output_price_per_million=output_price)
                    st.session_state["qapc_last_results"] = results
                except Exception as exc:
                    st.error(f"Pipeline failed: {exc}")
        if st.session_state.get("qapc_last_results"):
            results = st.session_state["qapc_last_results"]
            st.markdown("#### Results comparison")
            st.caption("The rows are kept in this order: uncompressed → fixed_<selected level> → adaptive.")
            cols = st.columns(3)
            for col, row in zip(cols, results):
                col.metric(row["condition"], f"{row['compressed_context_tokens']:,} context tokens",
                           f"{row['token_reduction_percent']:.1f}% token reduction")

            # Keep the raw condition key visible so Fixed Aggressive is explicit
            # in exports and screenshots (for example, fixed_aggressive).
            display_cols = [
                "condition", "compression_level", "compressed_context_words",
                "word_reduction_percent", "compressed_context_tokens",
                "token_reduction_percent", "achieved_compression_ratio",
                "answer_word_count", "end_to_end_latency_seconds", "estimated_cost_usd"
            ]
            comparison_df = pd.DataFrame(results)[display_cols]
            st.dataframe(comparison_df, hide_index=True, use_container_width=True)

            st.markdown("#### Context length by method")
            chart_df = pd.DataFrame({
                "condition": [row["condition"] for row in results],
                "context_tokens": [row["compressed_context_tokens"] for row in results],
            }).set_index("condition")
            st.bar_chart(chart_df, y="context_tokens", use_container_width=True)

            st.markdown("#### Compressed context previews")
            st.caption(
                "These previews show the actual text sent to the answerer. Compare their word and token counts: "
                "uncompressed is the full source, fixed_aggressive uses the selected fixed 5× target, and adaptive "
                "uses the predefined level for the detected question type."
            )
            for row in results:
                label = row["condition"]  # keep fixed_aggressive literal and easy to verify
                word_count = row.get("compressed_context_words", len(str(row.get("compressed_context", "")).split()))
                with st.expander(f"{label} · {row['compression_level']} · {word_count} words · {row['compressed_context_tokens']} tokens"):
                    st.text(row.get("compressed_context", ""))
                    st.caption(row["compression_notes"])

            st.markdown("#### Generated answers")
            st.caption(
                "Answer lengths are reported separately from context lengths. Two methods may produce the same answer "
                "when both preserve the evidence needed to answer correctly; compression is measured from the context "
                "word/token counts above, not by forcing answers to have different lengths."
            )
            for row in results:
                with st.expander(f"{row['condition']} · {row['compression_level']} · {row['answer_word_count']} answer words"):
                    st.write(row["answer"])
                    st.caption(row["answer_notes"])
            st.download_button("Download comparison results CSV", pd.DataFrame(results).to_csv(index=False).encode("utf-8-sig"),
                               "qapc_single_question_comparison.csv", "text/csv")

with tab_bench:
    st.markdown("### Benchmark across question types and compression targets")
    st.write("Required columns: `document`, `question`, `reference_answer`. Recommended: `question_type` (gold label: summary, factual_lookup, exact_detail, multi_hop), `id`. Each row runs uncompressed, fixed light/medium/aggressive, and adaptive unless a `fixed_level` override is provided.")
    sample_path = ROOT / "data" / "sample_benchmark.csv"
    st.download_button("Download sample benchmark CSV", sample_path.read_bytes(), "sample_benchmark.csv", "text/csv")
    benchmark_file = st.file_uploader("Upload benchmark CSV", type=["csv"], key="qapc_benchmark_file")
    if benchmark_file:
        try:
            raw_df = pd.read_csv(benchmark_file).fillna("")
            preview = validate_benchmark_frame(raw_df)
            st.caption(f"{len(preview)} benchmark rows loaded.")
            with st.expander("Preview benchmark data"):
                st.dataframe(preview.head(10), use_container_width=True)
            start_benchmark = st.button("Run full benchmark", type="primary")
            if start_benchmark:
                if answer_backend == "openai" and not api_key:
                    st.error("Configure OPENAI_API_KEY before running the API answerer.")
                elif answer_backend == "gemini" and not gemini_api_key:
                    st.error("Configure GEMINI_API_KEY in .env before running Gemini.")
                else:
                    try:
                        progress = st.progress(0.0)
                        status = st.empty()
                        # execute sample-by-sample to report progress and avoid one long opaque wait
                        all_results = []
                        from app.evaluation import evaluate_rows
                        for idx, row in enumerate(preview.to_dict(orient="records"), start=1):
                            row_results = evaluate_rows([row], compression_backend=compression_backend,
                                compression_model=compression_model, compression_device=compression_device, answer_backend=answer_backend,
                                answer_model=answer_model, api_key=api_key, base_url=base_url, gemini_api_key=gemini_api_key,
                                input_price_per_million=input_price, output_price_per_million=output_price)
                            all_results.extend(row_results)
                            progress.progress(idx / len(preview))
                            status.write(f"Completed {idx}/{len(preview)} samples")
                        st.session_state["qapc_benchmark_results"] = all_results
                        status.success("Benchmark complete")
                    except Exception as exc:
                        st.error(f"Benchmark failed: {exc}")
        except Exception as exc:
            st.error(f"Invalid benchmark file: {exc}")
    if st.session_state.get("qapc_benchmark_results"):
        bdf = pd.DataFrame(st.session_state["qapc_benchmark_results"])
        st.markdown("#### Aggregate comparison")
        numeric = ["exact_match", "token_f1", "rouge_l_f1", "token_reduction_percent", "achieved_compression_ratio", "end_to_end_latency_seconds", "estimated_cost_usd"]
        aggregate = bdf.groupby("condition", dropna=False)[numeric].mean(numeric_only=True).reset_index()
        st.dataframe(aggregate.round(4), hide_index=True, use_container_width=True)
        st.markdown("#### Results by question type")
        per_type = bdf.groupby(["gold_question_type", "condition"], dropna=False)[numeric].mean(numeric_only=True).reset_index()
        st.dataframe(per_type.round(4), hide_index=True, use_container_width=True)
        if bdf["gold_question_type"].astype(str).str.len().gt(0).any():
            first_per_sample = bdf.drop_duplicates("sample_id")
            valid = first_per_sample[first_per_sample["gold_question_type"].astype(str).str.len().gt(0)]
            if len(valid):
                accuracy = (valid["classifier_correct"] == True).mean() * 100
                st.metric("Question classifier accuracy", f"{accuracy:.1f}%", help="Calculated against the gold question_type labels in the uploaded CSV.")
                st.caption("Classifier confusion matrix (rows = gold labels, columns = predicted labels)")
                st.dataframe(pd.crosstab(valid["gold_question_type"], valid["predicted_question_type"], dropna=False), use_container_width=True)
        st.markdown("#### Individual answers and manual review")
        st.dataframe(bdf[["sample_id", "condition", "gold_question_type", "predicted_question_type", "answer", "exact_match", "token_f1", "rouge_l_f1"]], use_container_width=True)
        st.info("For summary and multi-hop tasks, review the exported answers and fill the manual_correctness_1_to_5, manual_faithfulness_1_to_5, and manual_notes columns. Automatic lexical metrics alone are not sufficient.")
        st.download_button("Download complete benchmark + manual-review columns", csv_bytes(st.session_state["qapc_benchmark_results"]), "qapc_benchmark_results.csv", "text/csv")

with tab_method:
    st.markdown("### Research design from the approved abstract")
    st.markdown("""
**Problem:** Uniform fixed compression does not account for different information needs across question types. Excessive compression may remove exact details or evidence needed for multi-hop reasoning.

**Question types:** summary, factual lookup, exact-detail, and multi-hop.

**Compression budget mapping (fixed before evaluation):** summary → medium; factual lookup → medium; exact-detail → light; multi-hop → light.

**Comparison conditions:** full context, a fixed compression budget, and the adaptive question-type policy. The benchmark tab additionally sweeps fixed light, medium and aggressive targets so the 2×/3×/5× thresholds can be observed.

**Target retention:** light 50% (about 2×), medium 33.3% (about 3×), aggressive 20% (about 5×). Actual compression ratios vary with compressor behavior and sentence boundaries.
""")
    st.markdown("### Compressor choices")
    st.write("The default offline compressor ranks complete sentences by lexical relevance to the question. This keeps the app usable without model downloads, but it is a heuristic baseline and must not be reported as LLMLingua.")
    st.write("The optional LongLLMLingua adapter passes the question to Microsoft's compressor with `rank_method='longllmlingua'`, `condition_in_question='after_condition'`, context reordering, and dynamic context budgeting. It requires the optional model dependencies and model weights. This project uses the method as a selectable backend; it is not a full reproduction of every LongLLMLingua paper experiment.")
    st.markdown("### Metrics and reporting")
    st.write("Factual answers: exact match and token F1. Summaries and multi-hop answers: ROUGE-L as a lightweight automatic indicator plus manual correctness and faithfulness ratings. Efficiency: token reduction, achieved compression ratio, compression latency, answer latency, end-to-end latency, and estimated input/output cost.")
    st.warning("Offline token-cost numbers are a proxy, not provider billing. API mode records provider-reported prompt/completion token usage and applies the prices you enter. Report the backend, model, tokenizer, benchmark size, policy, and hardware with every result. Do not claim improvements before measuring them.")
    st.markdown("### Setup")
    st.code("python -m venv .venv\n# Windows: .venv\\Scripts\\activate\n# macOS/Linux: source .venv/bin/activate\npip install -r requirements.txt\nstreamlit run app/main.py")
    st.markdown("Optional LongLLMLingua dependencies: `pip install -r requirements-llmlingua.txt`. See `docs/` for methodology and limitations.")
