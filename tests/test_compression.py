import pytest
from app.compression import question_aware_extractive_compress, split_sentences
from app.config import TARGET_RETENTION


def test_split_sentences_handles_newlines_and_punctuation():
    assert split_sentences("First.\nSecond! Third?") == ["First.", "Second!", "Third?"]


def test_question_aware_compressor_keeps_relevant_sentence():
    text = "Cats sleep often. The Orion launch date was 12 March 2024. Ocean water is salty."
    compressed, _ = question_aware_extractive_compress(text, "What was the Orion launch date?", 0.5, "exact_detail")
    assert "Orion launch date" in compressed


def test_invalid_compression_rate_rejected():
    with pytest.raises(ValueError):
        question_aware_extractive_compress("A sentence.", "What?", 0, "factual_lookup")


def test_levels_map_to_expected_target_ratios():
    assert TARGET_RETENTION["light"] == pytest.approx(0.5)
    assert TARGET_RETENTION["medium"] == pytest.approx(1/3)
    assert TARGET_RETENTION["aggressive"] == pytest.approx(0.2)


def test_longllmlingua_adapter_passes_question_to_compressor(monkeypatch):
    from app import compression

    captured = {}
    loaded = {}
    class FakeCompressor:
        def compress_prompt(self, prompts, **kwargs):
            captured["prompts"] = prompts
            captured.update(kwargs)
            return {"compressed_prompt": "kept evidence", "ratio": "2.0x"}

    def fake_loader(model_name, device_map):
        loaded["model_name"] = model_name
        loaded["device_map"] = device_map
        return FakeCompressor()
    monkeypatch.setattr(compression, "_load_longllmlingua", fake_loader)
    result = compression.compress_context(
        "A long document with evidence.", "What was the exact date?", "light", "exact_detail",
        backend="longllmlingua", model_name="test-model"
    )
    assert result.text == "kept evidence"
    assert captured["question"] == "What was the exact date?"
    assert captured["rank_method"] == "longllmlingua"
    assert captured["prompts"] == ["A long document with evidence."]
    assert loaded["device_map"] == "cpu"


def test_fragmentary_pdf_text_uses_distinct_budgets_for_each_level():
    text = "Relational Database Modeling SQLite database modeling 7 relational entities (students, subjects, grades, teachers, rooms, courses, sections) Normalized Database Scale"
    light, _ = question_aware_extractive_compress(text, "Explain relational database modeling", 0.50, "factual_lookup")
    medium, _ = question_aware_extractive_compress(text, "Explain relational database modeling", 1 / 3, "factual_lookup")
    aggressive, _ = question_aware_extractive_compress(text, "Explain relational database modeling", 0.20, "factual_lookup")

    lengths = [len(light.split()), len(medium.split()), len(aggressive.split())]
    assert lengths[0] > lengths[1] > lengths[2]
    assert len(light.split()) < len(text.split())
    assert len(medium.split()) < len(light.split())
    assert len(aggressive.split()) < len(medium.split())


def test_compression_note_reports_actual_retained_words():
    text = "One two three four five six seven eight nine ten eleven twelve"
    compressed, note = question_aware_extractive_compress(text, "What are the numbers?", 1 / 3)
    assert len(compressed.split()) == 4
    assert "4/12 source words" in note


def test_sentence_compression_keeps_answer_bearing_units_intact():
    from app.answering import offline_answer

    text = (
        "The sensor program collected soil moisture every 15 minutes and sent readings to a gateway. "
        "When the gateway detected low moisture, it recommended checking irrigation."
    )
    compressed, _ = question_aware_extractive_compress(
        text, "How often does the sensor collect soil moisture?", 1 / 3, "factual_lookup"
    )
    # The retained answer-bearing sentence stays grammatical and keeps its unit.
    assert "every 15 minutes" in compressed
    assert compressed.endswith(".")
    answer = offline_answer(compressed, "How often does the sensor collect soil moisture?")
    assert "every 15 minutes" in answer.answer
    assert answer.answer.endswith(".")
