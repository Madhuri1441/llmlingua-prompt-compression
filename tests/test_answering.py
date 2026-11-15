from app.answering import offline_answer
from app.compression import clean_extracted_text, split_sentences, question_aware_extractive_compress


def test_fragmented_pdf_text_is_split_into_phrases():
    text = "Relational Database Modeling SQLite database modeling 7 relational Normalized Database Scale"
    units = split_sentences(text)
    assert "Relational Database Modeling" in units
    assert "SQLite database modeling" in units
    assert "Normalized Database Scale" in units


def test_fragmented_pdf_answer_is_readable_and_grounded():
    text = "Relational Database Modeling SQLite database modeling 7 relational Normalized Database Scale"
    result = offline_answer(text, "Explain relational database modeling and SQLite database modeling")
    assert result.answer.startswith("Relevant information retained in the compressed context:")
    assert "Relational Database Modeling" in result.answer
    assert "SQLite database modeling" in result.answer
    assert "Normalized Database Scale" in result.answer
    assert "…" not in result.answer


def test_compressed_ellipsis_spans_are_rendered_as_readable_items():
    text = "Relational Database Modeling … SQLite database modeling … 7 relational entities (students, subjects, grades,"
    result = offline_answer(text, "What entities are listed in the relational database?")
    assert result.answer.startswith("Relevant information retained in the compressed context:")
    assert "SQLite database modeling" in result.answer
    assert "7 relational entities: students, subjects, grades" in result.answer
    assert "…" not in result.answer
    assert not result.answer.endswith(",")


def test_single_compressed_fragment_gets_a_readable_sentence():
    result = offline_answer("SQLite database modeling", "What database technology is mentioned?")
    assert result.answer == "The compressed context retains this relevant detail: SQLite database modeling."


def test_sentence_answers_stay_as_sentences():
    text = "The sensor measures soil moisture every 15 minutes. The gateway raises an alert when moisture is low."
    result = offline_answer(text, "How often does the sensor measure soil moisture?")
    assert "every 15 minutes" in result.answer
    assert result.answer.endswith(".")
    assert "Relevant information retained" not in result.answer


def test_compressed_partial_sentence_is_presented_readably():
    text = "The sensor measures soil moisture … every 15 minutes"
    result = offline_answer(text, "How often does the sensor measure soil moisture?")
    assert result.answer.startswith("Relevant information retained in the compressed context:")
    assert "- The sensor measures soil moisture" in result.answer
    assert "- every 15 minutes" in result.answer


def test_pdf_hyphenated_line_wrap_is_rejoined():
    text = "The docu-\nment describes relational data-\nbase modeling."
    clean = clean_extracted_text(text)
    assert "document" in clean
    assert "database" in clean


def test_fragment_units_can_be_compressed_by_question():
    text = "Relational Database Modeling SQLite database modeling 7 relational Normalized Database Scale"
    compressed, _ = question_aware_extractive_compress(
        text, "SQLite database modeling", 0.5, "factual_lookup"
    )
    assert "SQLite database modeling" in compressed


def test_gemini_answer_uses_context_and_returns_usage(monkeypatch):
    import sys
    import types as pytypes
    from types import SimpleNamespace
    from app.answering import gemini_answer

    captured = {}

    class FakeGenerateConfig:
        def __init__(self, **kwargs):
            captured["config"] = kwargs

    class FakeModels:
        def generate_content(self, **kwargs):
            captured["request"] = kwargs
            return SimpleNamespace(
                text="Boosting combines weak learners into a stronger model.",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=120, candidates_token_count=18, thoughts_token_count=2
                ),
            )

    class FakeClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.models = FakeModels()
            self.closed = False

        def close(self):
            self.closed = True
            captured["closed"] = True

    fake_google = pytypes.ModuleType("google")
    fake_genai = pytypes.ModuleType("google.genai")
    fake_types = pytypes.ModuleType("google.genai.types")
    fake_genai.Client = FakeClient
    fake_types.GenerateContentConfig = FakeGenerateConfig
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    result = gemini_answer("Boosting combines weak learners.", "What is boosting?", "gemini-test", "test-key")

    assert "Boosting combines weak learners" in result.answer
    assert result.backend == "Google Gemini API (gemini-test)"
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 20
    assert captured["api_key"] == "test-key"
    assert "What is boosting?" in captured["request"]["contents"]
    assert "Boosting combines weak learners." in captured["request"]["contents"]
    assert captured["config"]["temperature"] == 0.0
    assert captured["closed"] is True


def test_gemini_answer_requires_api_key(monkeypatch):
    import pytest
    from app.answering import gemini_answer

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not configured"):
        gemini_answer("A context", "A question", "gemini-test", None)
