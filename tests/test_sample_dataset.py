from pathlib import Path
import pandas as pd
from app.evaluation import validate_benchmark_frame
from app.classifier import classify_question


def test_sample_dataset_covers_all_four_types():
    path = Path(__file__).resolve().parents[1] / "data" / "sample_benchmark.csv"
    frame = validate_benchmark_frame(pd.read_csv(path))
    assert set(frame["question_type"]) == {"summary", "factual_lookup", "exact_detail", "multi_hop"}
    assert len(frame) == 12
    assert all(classify_question(q) == t for q, t in zip(frame.question, frame.question_type))
