from app.pipeline import run_comparison
from app.evaluation import evaluate_rows
import pandas as pd


def test_comparison_has_matched_three_conditions():
    rows = run_comparison("The date was 12 March 2024. The budget was 10 dollars.", "What was the exact date?")
    assert [row["condition"] for row in rows] == ["uncompressed", "fixed_medium", "adaptive"]
    assert all(row["answer"] for row in rows)
    assert rows[2]["compression_level"] == "light"


def test_benchmark_sweeps_2x_3x_5x_and_adaptive():
    rows = evaluate_rows([{
        "id": "case-1", "document": "The event opened on 10 May 2024. The venue was Hall A. The budget was 100 dollars.",
        "question": "What was the exact opening date?", "question_type": "exact_detail", "reference_answer": "10 May 2024"
    }])
    assert [row["condition"] for row in rows] == ["uncompressed", "fixed_light", "fixed_medium", "fixed_aggressive", "adaptive"]
    assert rows[-1]["compression_level"] == "light"
    assert rows[0]["classifier_correct"] is True


def test_comparison_exposes_actual_context_separately_from_answers():
    document = "Relational Database Modeling SQLite database modeling 7 relational entities students subjects grades teachers rooms courses sections Normalized Database Scale"
    rows = run_comparison(document, "Explain relational database modeling", fixed_level="medium")
    assert rows[0]["compressed_context"] == document
    assert rows[1]["compressed_context"] != document
    assert rows[0]["compressed_context_words"] > rows[1]["compressed_context_words"]
    # Factual lookup maps to medium, so fixed and adaptive contexts can match.
    assert rows[1]["compression_level"] == rows[2]["compression_level"]


def test_fixed_medium_and_adaptive_light_have_different_context_lengths():
    document = (
        "The launch date was 12 March 2024. The project budget was 1.2 million dollars. "
        "The system stores student records, subject details, grade values, and normalized "
        "database relationships. The objective was to improve query performance and "
        "reduce the time needed to retrieve records across related tables."
    )
    rows = run_comparison(document, "What was the exact launch date?", fixed_level="medium")
    fixed, adaptive = rows[1], rows[2]
    assert fixed["compression_level"] == "medium"
    assert adaptive["compression_level"] == "light"
    assert fixed["compressed_context_words"] < adaptive["compressed_context_words"]
    assert adaptive["compressed_context_words"] < rows[0]["original_context_words"]


def test_fixed_aggressive_comparison_is_ordered_before_adaptive():
    rows = run_comparison(
        "The graph contains users and items. Overlapping hyperedges share information. "
        "The model removes suspicious interactions to protect recommendations. "
        "Evaluation measures recommendation quality and unlearning time.",
        "How do overlapping hyperedges affect removal of suspicious interactions?",
        fixed_level="aggressive",
    )
    assert [row["condition"] for row in rows] == ["uncompressed", "fixed_aggressive", "adaptive"]
    assert rows[1]["compression_level"] == "aggressive"
    assert rows[2]["compression_level"] == "light"
    assert rows[0]["compressed_context_tokens"] > rows[1]["compressed_context_tokens"]
    assert rows[1]["compressed_context_tokens"] < rows[2]["compressed_context_tokens"]


def test_comparison_exports_question_and_separate_answer_lengths():
    question = "What was the launch date exactly?"
    rows = run_comparison(
        "The launch date was 12 March 2024. The budget was 20 dollars. "
        "The project stores student records and course information.",
        question,
        fixed_level="aggressive",
    )
    assert all(row["question"] == question for row in rows)
    assert all(row["answer_word_count"] == len(row["answer"].split()) for row in rows)
    assert all(row["answer_character_count"] == len(row["answer"]) for row in rows)


def test_pipeline_routes_gemini_backend_and_passes_key(monkeypatch):
    from app import pipeline
    from app.answering import AnswerResult

    captured = {}

    def fake_gemini(context, question, model, api_key):
        captured.update(context=context, question=question, model=model, api_key=api_key)
        return AnswerResult(
            answer="Boosting combines weak learners into a stronger learner.",
            backend=f"Google Gemini API ({model})", elapsed_seconds=0.01,
            prompt_tokens=40, completion_tokens=12,
        )

    monkeypatch.setattr(pipeline, "gemini_answer", fake_gemini)
    row = pipeline.run_condition(
        "Boosting combines weak learners into a stronger learner.",
        "What is boosting?", "uncompressed", answer_backend="gemini",
        answer_model="gemini-test-model", gemini_api_key="fake-gemini-key",
    )

    assert row["answer_backend"] == "Google Gemini API (gemini-test-model)"
    assert "Boosting" in row["answer"]
    assert captured["api_key"] == "fake-gemini-key"
    assert captured["model"] == "gemini-test-model"
