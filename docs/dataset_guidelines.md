# Dataset construction checklist

The included CSV is a synthetic smoke-test dataset. Build the final academic dataset separately and verify every label and reference answer.

## Recommended composition

- Include long documents and multi-page PDFs with selectable text, plus enterprise-log-like records to match the course prompt.
- Balance the four question types. For a small initial study, aim for at least 25 questions per type; use more if your timeline permits.
- Include questions whose answers occur near the beginning, middle and end of documents.
- For multi-hop examples, record each supporting passage and make sure the reference answer combines all required pieces of evidence.
- Exact-detail examples should include dates, identifiers, quantities, units, version strings or short quotations.
- Ensure summary references include the key points rather than copying only the opening sentence.
- Have a second team member check a sample of question labels and reference answers.

## CSV fields

- `id`: unique stable sample identifier.
- `document`: complete document text or extracted text.
- `question`: natural question asked against that document.
- `question_type`: one of `summary`, `factual_lookup`, `exact_detail`, `multi_hop`.
- `reference_answer`: human-verified reference answer.
- Optional `fixed_level`: use only when deliberately restricting one row to one fixed baseline level.

Avoid putting the answer text into the question or the dataset metadata supplied to the compressor. Keep train/dev/test documents separated if you tune any classifier rules. Freeze the adaptive mapping before final test evaluation.
