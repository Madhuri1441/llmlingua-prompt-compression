# System architecture

## Pipeline

1. **Document ingestion** - accept pasted text or extracted text from TXT, LOG and text-based PDF files.
2. **Question classification** - assign one of summary, factual lookup, exact-detail or multi-hop using transparent rules.
3. **Budget selection** - apply the fixed map in `app/config.py`; the fixed baseline ignores the detected type.
4. **Compression** - either use the portable question-aware sentence selector or the optional LongLLMLingua adapter, which receives the question explicitly.
5. **Answer generation** - offline extractive baseline or optional OpenAI-compatible model. The same answerer is used across matched conditions.
6. **Evaluation** - record answer metrics, tokenizer counts, compression ratio, latency and cost estimate.

## Main modules

- `classifier.py`: taxonomy, rule patterns and label validation.
- `config.py`: frozen experimental policy and target retention rates.
- `compression.py`: offline fallback and optional LongLLMLingua integration.
- `answering.py`: offline and API answer backends.
- `pipeline.py`: matched comparison conditions and measurements.
- `evaluation.py`: CSV validation, benchmark execution and quality metrics.
- `main.py`: Streamlit interface.

## Fair-comparison controls

For every document-question pair, use the same answer backend, model, system instruction, temperature and output cap. Only context compression condition/budget changes. The adaptive mapping must be fixed before looking at final test outcomes. Keep a copy of the source benchmark and exported results for reproducibility.
