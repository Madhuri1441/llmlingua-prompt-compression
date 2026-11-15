# Experiment plan

## Research question

Can a lightweight question-type-aware policy select a compression level that reduces prompt tokens while preserving document question-answering quality better than a fixed compression level?

## Conditions

1. Uncompressed context.
2. Fixed light budget (target 2x compression).
3. Fixed medium budget (target 3x compression).
4. Fixed aggressive budget (target 5x compression).
5. Adaptive policy using the frozen class-to-budget mapping.

Use a single compression backend and a single answer model for one experiment series. Do not compare results across different model/backend configurations as if only the budget changed.

## Dataset

Build a balanced, manually verified question set with four question types. The included 12 records are smoke-test examples only. For final evaluation, use a larger set of long documents, including multiple-page PDFs and enterprise log-like records, consistent with the course assignment. Record document IDs, source, question type, reference answer, and supporting evidence.

## Metrics

- Factual lookup and exact-detail: exact match and token F1.
- Summary and multi-hop: ROUGE-L plus manual correctness and faithfulness scores (1-5).
- Efficiency: input token reduction, achieved compression ratio, compression time, answer time, end-to-end time and estimated inference cost.
- Policy behavior: question-classifier accuracy and results grouped by question type.

## Protocol

1. Freeze the question-type policy before evaluation.
2. Use the same document/question pair in all conditions.
3. Use the same answer model, prompt instructions, and decoding settings in all conditions.
4. Run a consistent warm-up protocol before measuring steady-state latency; separately record model-load/cold-start time.
5. Save raw per-example outputs, not just averages.
6. Manually inspect a subset of summary and multi-hop answers for correctness and faithfulness.
7. Report both gains and regressions. Explain where the adaptive policy loses information or fails to save tokens.

## Reproducibility fields to record

Git commit, Python version, package versions, OS/hardware, compressor backend/model, answer model/provider, tokenizer, input/output token price, decoding settings, dataset version, adaptive mapping and run timestamp.
