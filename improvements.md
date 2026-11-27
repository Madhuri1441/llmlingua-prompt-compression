# Improvements in this build

## PDF and extracted-text answer readability

- Normalizes non-breaking spaces and PDF line-wrap hyphenation.
- Separates common concatenated title/label phrases when PDF extraction drops punctuation and line breaks.
- Uses question-term relevance to select the most pertinent extracted phrases.
- Displays fragmentary source material as quoted phrases in a readable sentence, without inventing relationships or facts.
- Preserves the existing complete-sentence answer path for normal prose.
- Applies the same phrase segmentation to the offline compressor so label-like inputs can be compressed as separate units rather than one unbroken text block.

## Verification

- Automated tests: 28 passed.
- Python compile check: passed.
- Sample benchmark: 12 examples processed across 5 conditions (60 rows).


## 13 November 2026 — explicit compression previews and strict word budgets

- The offline compressor now enforces a strict source-word retention budget. It prefers complete sentences where possible and uses short contiguous chunks for heading-heavy, table-like, and fragmented PDF extracts.
- Omitted spans are marked with ellipses. Source-word counts exclude those markers.
- Pipeline results now include the exact `compressed_context`, original/compressed word counts, and word reduction percentage.
- The Streamlit results page now displays compressed-context previews separately from generated answers. This is important because two conditions can produce the same answer if both preserve the answer-bearing evidence, even though their input contexts are different lengths.
- Fixed and adaptive previews are expected to match whenever the selected fixed level is the same as the adaptive level for that question category.

## 13 November 2026 — readable answer rendering and sentence preservation

- Complete source sentences are now treated as indivisible compression units in the offline fallback. The compressor no longer cuts ordinary prose in the middle of dates, quantities, clauses, or sentences just to hit a word budget.
- Heading/table-like PDF extraction is still segmented into phrase units. The offline answerer renders these as a labelled list, joins standalone numeric labels with their descriptors, and normalizes incomplete parenthetical lists without adding new facts.
- Ellipses are parsed as boundaries between retained spans rather than passed through as part of one malformed answer string.
- Adjacent selected source units are joined with spaces. Ellipses are only used when source units were omitted between the selected spans.
- The results page continues to show compressed context separately from the answer, making the distinction between compression length and answer readability visible.
- Verification: 36 automated tests passed; Python compilation passed; the 12-row sample benchmark completed and produced 60 condition rows.


## Interactive comparison refinement

- The one-question screen now defaults to `fixed_aggressive` so the comparison is visibly `uncompressed` → `fixed_aggressive` → `adaptive`.
- The condition key is displayed literally in the result table and exports.
- The table now separates context word/token counts and reductions from answer word count.
- Added a context-token bar chart and retained separate compressed-context previews and generated-answer panels.
- Added the input question and answer length fields to each comparison CSV row.
- Generated answers are not artificially shortened to force different lengths; identical/similar answers can indicate that each compressed context retained the answer-bearing evidence.


## 15 November 2026 — Google Gemini answer backend

- Added Google Gemini Developer API support using Google's official `google-genai` Python SDK.
- Gemini is the default answer backend; default model is `gemini-3.8-flash`.
- Added `GEMINI_API_KEY` environment-variable lookup and `.env.example` instructions.
- The answer prompt is grounded in the supplied compressed document context and explicitly handles exact-detail, summary, and multi-hop questions.
- Prompt, candidate, and thinking token counts are read from Gemini response usage metadata when available.
- Gemini is passed consistently through all three matched comparison conditions and the CSV benchmark path.
- LongLLMLingua remains independently selectable as the compression backend.
- Tests cover Gemini SDK request construction and pipeline routing using a mocked SDK; live API connectivity requires the user's own key.
