import pandas as pd
import pytest
from app.evaluation import exact_match, token_f1, rouge_l_f1, validate_benchmark_frame


def test_metrics():
    assert exact_match("Hello, World!", "hello world") == 1.0
    assert token_f1("a b c", "b c d") == pytest.approx(2/3)
    assert rouge_l_f1("the cat sat", "the cat") > 0


def test_benchmark_validation_requires_columns():
    with pytest.raises(ValueError, match="Missing required"):
        validate_benchmark_frame(pd.DataFrame([{"question": "q"}]))


def test_benchmark_validation_checks_type_labels():
    frame = pd.DataFrame([{"document": "doc", "question": "q", "reference_answer": "a", "question_type": "bad"}])
    with pytest.raises(ValueError, match="Unknown question_type"):
        validate_benchmark_frame(frame)
