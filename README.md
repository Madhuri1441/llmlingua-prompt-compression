# Question-Aware Adaptive Prompt Compression (QAPC)

A research prototype for **question-aware prompt compression in long-document question answering**. It classifies questions into four types and selects a predefined compression budget. The benchmark compares uncompressed context, fixed compression, and the adaptive policy on the same document-question pairs.

## What changed in this updated version

- Consolidated the runnable implementation under one `app/` package. Removed the previous empty duplicate `src/`, `dashboard/`, `evaluation/`, `experiements/`, notebook and placeholder files from the deliverable.
- Fixed the important backend issue: the optional LongLLMLingua adapter passes the actual question to `compress_prompt` with `rank_method="longllmlingua"`. It is a separate optional backend, not mislabeled LLMLingua-2.
- Kept a question-aware lexical extractive fallback as the default so the app starts without GPU, credentials, or model downloads. It is not LLMLingua and must not be reported as LLMLingua results.
- Added optional Google Gemini and OpenAI-compatible answer backends. Every comparison condition uses the same selected model, prompt instructions, temperature and output limit.
- Added PDF, TXT and LOG text ingestion; a benchmark with all four question categories; 2x/3x/5x fixed-compression sweeps; classifier evaluation; exact match, token F1 and ROUGE-L; end-to-end latency; API usage-based cost estimates; and manual-review columns.
- Added unit and integration tests plus a command-line benchmark runner.
- Improved PDF/slide text handling: rejoins hyphenated line wraps, segments concatenated title/label fragments, and formats fragment-only offline answers as readable labelled lists. Complete prose sentences are now preserved as whole units during offline compression, avoiding mid-sentence cuts to dates, quantities, and clauses.

## Quick start (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app/main.py
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app/main.py
```

The app opens with **Google Gemini API** selected as the answer backend. To use it, create a key in [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env`, and set `GEMINI_API_KEY=...`. The default model is `gemini-3.8-flash`. The **offline** answerer remains available for a no-key smoke test.

## Research design

### Question taxonomy

1. `summary` - asks for an overview, main points, key findings, or a summary.
2. `factual_lookup` - asks for a fact from the document.
3. `exact_detail` - requires a precise date, number, name, identifier, page, or quotation.
4. `multi_hop` - requires combining evidence or reasoning across multiple statements/passages.

The initial classifier is a transparent rule-based heuristic. Its performance is evaluated against `question_type` labels in the benchmark CSV. It can misclassify; inspect the confusion patterns before drawing conclusions.

### Fixed compression budget map

The target retention rates align with the course guideline's example compression ratios:

| Level | Target retained context | Approximate target compression ratio |
|---|---:|---:|
| Light | 50% | 2x |
| Medium | 33.3% | 3x |
| Aggressive | 20% | 5x |

| Question type | Adaptive level |
|---|---|
| Summary | Medium |
| Factual lookup | Medium |
| Exact-detail | Light |
| Multi-hop | Light |

These are target settings, not guaranteed achieved ratios. The adaptive mapping is deliberately fixed in source code before evaluation; do not tune it on the final test set.

### Comparison conditions

For one-question interactive runs, the app compares in this exact order:
- `uncompressed` context;
- `fixed_<selected level>` (the interactive default is `fixed_aggressive`);
- `adaptive` question-type policy.

The results table shows the literal condition key, compression level, context word/token counts, reduction, achieved ratio, answer word count, latency and estimated cost. The context-length chart and previews are separate from generated answers. Answer text may remain similar if each method preserves the same evidence; answer length is not used as the compression metric.

For benchmark runs, it evaluates:
- uncompressed context;
- fixed light (about 2x), medium (about 3x), and aggressive (about 5x);
- adaptive question-aware budget selection.

The same question, document, answer backend, prompt instructions, model and decoding settings are used for each condition.

## Compression backends

### 1. Offline question-aware fallback (default)

A deterministic extractive method selects question-relevant source spans toward a target word budget. It keeps complete sentences intact for prose and uses detected phrase units for heading-heavy, table-like, or fragmented PDF text. Ellipses mark omitted spans; a complete sentence or phrase may exceed the nominal budget when it is the best answer-bearing unit. The app displays compressed-context previews separately from generated answers, so users can see the actual prompt length even when the answer remains the same because the necessary evidence was retained. It is designed for portability and debugging. It is **not LLMLingua** and cannot be used to claim that LLMLingua was evaluated.

### 2. LongLLMLingua (optional)

Install:

```bash
pip install -r requirements-llmlingua.txt
```

Select **LongLLMLingua (paper method)** in the sidebar. The adapter uses Microsoft's `PromptCompressor` and passes the question as `question=...`, along with `rank_method="longllmlingua"`, `condition_in_question="after_condition"`, context reordering and dynamic context budgeting. Model weights are downloaded on first run. The default scoring model is a 7B model and may require substantial RAM/VRAM; a suitable model can be supplied in the sidebar. CPU execution can be slow.

This project uses LongLLMLingua as a selectable compression backend. It does **not** reproduce every dataset, model, or experiment in the LongLLMLingua paper.

## Answer backends

### Google Gemini API (recommended generative answer backend)

Install the default dependencies (the Google Gen AI SDK is included in `requirements.txt`). Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env`, and set:

```env
GEMINI_API_KEY=your_google_ai_studio_key
```

Start the app and choose **Google Gemini API** in the sidebar. The default model is `gemini-3.8-flash`; you can change the model name in the sidebar if your API project has access to another Gemini model. The same model, system instruction, temperature, and output-token cap are used across uncompressed, fixed, and adaptive conditions. Prompt and completion token usage are read from Gemini response metadata when available.

The price inputs in the sidebar are estimates. For Gemini 3.8 Flash, the listed paid-tier text rates are currently $0.75 per 1M input tokens and $3.75 per 1M output tokens through December 31, 2026; the Gemini pricing page also lists free-tier availability for eligible usage. Update the two fields to match the billing tier and model actually used, or set them to zero for eligible free-tier runs. See [official Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing).

### OpenAI-compatible API (optional)

Set `OPENAI_API_KEY`, optionally set `OPENAI_BASE_URL`, and select the OpenAI-compatible answerer in the sidebar. The same configured model and decoding settings are used for each comparison condition.

### Offline extractive baseline

The offline answerer is available for a no-credential smoke test. It returns source-grounded selected sentences or labelled fragments and is not a generative LLM. Use Gemini or another configured generative backend when evaluating answer quality.

Do not commit `.env` or API keys. Keep API keys private.

## Benchmark CSV schema

Required:
- `document`
- `question`
- `reference_answer`

Recommended:
- `id`
- `question_type` (`summary`, `factual_lookup`, `exact_detail`, `multi_hop`)

Optional:
- `fixed_level` (`light`, `medium`, `aggressive`) to restrict a row to one fixed comparison level.

A 12-row balanced sample benchmark is included in `data/sample_benchmark.csv`. Replace or extend it with your selected long documents and manually verified reference answers. For the project report, use a larger evaluation set than the small included smoke-test dataset.

Run the sample benchmark without launching Streamlit:

```bash
python scripts/run_benchmark.py
```

The CLI runner uses the offline answer/compression backends by default and loads variables from `.env`. To use `--answer-backend gemini`, set `GEMINI_API_KEY` in `.env`; for OpenAI-compatible mode, set `OPENAI_API_KEY`.

Output is saved to `results/qapc_sample_results.csv` (ignored by Git).

## Metrics and interpretation

- **Factual QA:** exact match and token-level F1.
- **Summary / multi-hop:** ROUGE-L as a lightweight automatic indicator, plus manual correctness and faithfulness scores (1-5) and notes in the exported CSV.
- **Classifier:** accuracy against supplied `question_type` labels.
- **Compression:** tokenizer-based context token counts (tiktoken when available), reduction percentage, and achieved compression ratio.
- **Efficiency:** compression latency, answer latency, end-to-end latency, and estimated cost.

API mode records provider-reported prompt and completion tokens. Offline mode reports a local tokenizer price proxy; it is **not** provider billing and omits chat framing and service overhead. The end-to-end timer includes compression and answer operations; the first LongLLMLingua benchmark item may include cold model initialization. Report that cold-start behavior separately or warm up consistently before formal timing.

No single automatic metric is sufficient for summaries and multi-hop reasoning. Manually review examples and report where compression harms answer quality. The sample set is only for checking the software, not for making research claims.

## Project structure

```text
QAPC_Updated/
├── app/
│   ├── classifier.py
│   ├── compression.py
│   ├── answering.py
│   ├── pipeline.py
│   ├── evaluation.py
│   ├── tokenization.py
│   ├── config.py
│   └── main.py
├── data/sample_benchmark.csv
├── docs/
├── scripts/run_benchmark.py
├── tests/
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── requirements-llmlingua.txt
```

## Limitations to state in the report

- The classifier uses heuristics; performance depends on wording and class balance.
- The offline compressor is a lexical extractive baseline, not a neural LLMLingua model.
- The offline answerer is extractive, not generative. Use the same LLM answer backend for final model-based experiments.
- The sample benchmark is small and synthetic; collect and label real multi-page documents and enterprise-log examples for the final study.
- Text-based PDFs are supported. Scanned PDFs require an OCR preprocessing step.
- LongLLMLingua inference requires model weights and may be expensive on CPU.
- Compression target ratio and actual achieved ratio can differ.
- Cost depends on the selected model/provider and the prices entered by the researcher.

## Base paper for literature review

Jiang et al., “LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression,” Proceedings of ACL 2024, pp. 1658-1677, DOI: 10.18653/v1/2024.acl-long.91.

Use it as the question-conditioned compression baseline/reference method. The project's empirical contribution is the test of a simpler, predefined question-type-to-budget mapping; question-aware compression itself is not claimed as novel.

## Classifier regression fix (12 November 2026)

Causal-chain questions phrased as “How does X lead to Y?” are classified as
`multi_hop`. This is covered by a regression test because such questions need
evidence linking multiple stages of a process. The predefined adaptive policy
therefore selects `light` compression for this question type.

## Readability and compression-budget improvement for PDF/slide extraction

The offline path normalizes common PDF line-wrap artifacts, separates concatenated title/label phrases when formatting punctuation is absent, and renders fragmentary extracts as quoted source phrases rather than presenting a run-on keyword string. For compression, the fallback targets different retention budgets while preserving complete sentences and detected heading phrases as indivisible units. Fragmented heading/table text can be reduced by phrase selection; light, medium, and aggressive settings produce progressively shorter contexts when the document has enough selectable units. The QA result page shows the compressed context previews separately from generated answers. An answer can correctly remain the same across two methods when both preserve the necessary evidence; context lengths and answer quality are separate measurements.

