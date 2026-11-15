# Repository code audit and changes

## Original repository snapshot reviewed

Repository: `nehaha21/llmlingua-prompt-compression`
Reviewed branch commit: `36740650530289b9dc29c30aa8ffdaa9ad6fcda9` (`main` as read during this review).

## Issues found in the original code

1. **Duplicate/incomplete source trees.** The runnable code lived under `app/`, but the repository also contained empty `src/` modules, `dashboard/app.py`, `evaluation/metrics.py`, experiment scripts under the misspelled `experiements/` folder, and empty documentation placeholders. These were not connected into a single authoritative pipeline.
2. **The optional compressor was not question-conditioned.** The original app initialized `PromptCompressor` in LLMLingua-2 mode but did not pass the user question to `compress_prompt`. LLMLingua-2 is task-agnostic; this did not implement the question-conditioned LongLLMLingua behavior discussed as the base paper.
3. **Compressor initialization repeated.** A new compressor was initialized for each compressed comparison condition, which could reload models unnecessarily.
4. **No generative QA evaluation by default.** The default answer function returned matching context sentences. It was useful as a local smoke-test baseline but did not represent an LLM QA answerer.
5. **Measurements were incomplete.** The original timing measured only the local answer function; token counts were word/punctuation approximations; the cost proxy omitted output tokens and provider usage.
6. **Benchmark limitations.** The benchmark compared uncompressed, one selected fixed setting, and adaptive output, but did not sweep fixed 2x/3x/5x settings, evaluate classifier accuracy against gold question-type labels, or provide summary/multi-hop manual-review fields.
7. **Dataset was too small for meaningful research claims.** The original CSV contained two examples and did not include gold question-type labels.
8. **Test evidence was limited.** The prior test suite had four basic checks and did not verify that a question is passed through to the LongLLMLingua adapter.

## Changes in this package

- One authoritative implementation now lives under `app/`; empty duplicate implementations and misspelled experiment folders are not carried forward.
- The default offline compressor uses document-sentence relevance to the supplied question. It is explicitly labelled as a heuristic fallback, not LLMLingua.
- The optional LongLLMLingua adapter passes the actual question to `PromptCompressor.compress_prompt`, selects `rank_method="longllmlingua"`, and caches the loaded compressor. CPU is the default device to avoid assuming CUDA is installed.
- Optional OpenAI-compatible answer generation uses one common answer model, system instruction, temperature and output cap for each comparison condition. Credentials are read from environment variables / `.env` and are not included.
- Budget levels align with the course's target ratios: light 2x (50% retention), medium 3x (33.3% retention), and aggressive 5x (20% retention).
- A benchmark sweep now compares uncompressed, fixed light/medium/aggressive and adaptive conditions. The adaptive map is frozen in `app/config.py`.
- Added classifier scoring, exact match, token F1, ROUGE-L, tokenizer counts when tiktoken is installed, compression/answer/end-to-end latency, and estimated costs using API-reported token usage in API mode.
- Added manual correctness/faithfulness review fields for summary and multi-hop outputs.
- Added TXT, LOG and text-based PDF ingestion, a 12-row balanced smoke dataset, a CLI benchmark runner, architecture/methodology docs and expanded tests.

## Remaining work before final academic claims

- Replace or supplement synthetic examples with a larger, manually verified dataset of long multi-page documents and enterprise-log scenarios as directed by the course assignment.
- Run final experiments with one selected compressor and the same generative answer model across all conditions; report the actual model, tokenizer, hardware, pricing and decoding parameters.
- Run the optional LongLLMLingua model with downloaded weights on the intended hardware and verify its memory/latency requirements.
- Manually score summary and multi-hop answers for correctness and faithfulness.
- Compare the adaptive policy with the LongLLMLingua base-paper method as an implementation baseline, without claiming to reproduce the whole paper.
- Scanned PDFs need OCR preprocessing; the app only extracts selectable PDF text.

The included tests validate software behavior and the offline benchmark workflow. They do not establish research effectiveness or prove that adaptive compression outperforms fixed compression.
