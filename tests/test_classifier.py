import pytest
from app.classifier import classify_question, validate_question_type

@pytest.mark.parametrize(("question", "expected"), [
    ("Summarize the key findings", "summary"),
    ("Give an overview of this report", "summary"),
    ("Where are customer profiles stored?", "factual_lookup"),
    ("Who approved the migration?", "factual_lookup"),
    ("What was the exact launch date?", "exact_detail"),
    ("What exact error code is listed?", "exact_detail"),
    ("Compare the two approaches and explain their relationship", "multi_hop"),
    ("How does Team A's feedback affect Team C's roadmap?", "multi_hop"),
    ("How does the sensor's moisture measurement lead to an irrigation recommendation?", "multi_hop"),
    ("How does low soil moisture cause the irrigation alert?", "multi_hop"),
    ("How are the northern plant and southern hub connected?", "multi_hop"),
])
def test_classifier(question, expected):
    assert classify_question(question) == expected


def test_question_type_aliases():
    assert validate_question_type("factual lookup") == "factual_lookup"
    assert validate_question_type("multi-hop") == "multi_hop"
    with pytest.raises(ValueError):
        validate_question_type("unknown")
