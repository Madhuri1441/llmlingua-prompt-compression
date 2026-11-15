"""Benchmark validation and reference-answer evaluation."""
from __future__ import annotations
import re
from collections import Counter
from typing import Any

import pandas as pd

from app.config import COMPRESSION_LEVELS, DEFAULT_LONG_LLM_LINGUA_MODEL
from app.classifier import classify_question, validate_question_type
from app.pipeline import run_condition

REQUIRED_COLUMNS = {"document", "question", "reference_answer"}
OPTIONAL_COLUMNS = {"id", "question_type", "fixed_level"}


def normalize(text: str) -> str:
    text = (text or "").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)).strip()


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    pred = normalize(prediction).split()
    ref = normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b, start=1):
            current.append(previous[j - 1] + 1 if x == y else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    lcs = _lcs_length(pred, ref)
    precision, recall = lcs / len(pred), lcs / len(ref)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def validate_benchmark_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError("Missing required CSV column(s): " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("The benchmark CSV has no data rows.")
    if len(frame) > 250:
        raise ValueError("For this prototype, use at most 250 rows per benchmark run.")
    cleaned = frame.copy().fillna("")
    for column in ("document", "question"):
        cleaned[column] = cleaned[column].astype(str).str.strip()
        if (cleaned[column] == "").any():
            raise ValueError(f"Every row must have a non-empty {column!r} value.")
    if "reference_answer" not in cleaned:
        cleaned["reference_answer"] = ""
    cleaned["reference_answer"] = cleaned["reference_answer"].astype(str)
    if "question_type" in cleaned:
        values = []
        for value in cleaned["question_type"]:
            values.append(validate_question_type(value) if str(value).strip() else "")
        cleaned["question_type"] = values
    else:
        cleaned["question_type"] = ""
    if "fixed_level" in cleaned:
        allowed = set(COMPRESSION_LEVELS)
        bad = sorted({str(v).strip().lower() for v in cleaned["fixed_level"] if str(v).strip() and str(v).strip().lower() not in allowed})
        if bad:
            raise ValueError("Invalid fixed_level value(s): " + ", ".join(bad))
    return cleaned


def evaluate_rows(rows: list[dict[str, Any]], compression_backend: str = "offline",
                  compression_model: str = DEFAULT_LONG_LLM_LINGUA_MODEL,
                  compression_device: str = "cpu", answer_backend: str = "offline", answer_model: str = "gpt-4o-mini",
                  api_key: str | None = None, base_url: str | None = None, gemini_api_key: str | None = None,
                  input_price_per_million: float = 0.15, output_price_per_million: float = 0.60,
                  fixed_levels: tuple[str, ...] = COMPRESSION_LEVELS) -> list[dict[str, Any]]:
    frame = validate_benchmark_frame(pd.DataFrame(rows))
    output: list[dict[str, Any]] = []
    for idx, row in frame.iterrows():
        qtype_pred = classify_question(row["question"])
        gold_type = row["question_type"]
        sample_id = row.get("id") or f"sample-{idx + 1}"
        common = dict(compression_backend=compression_backend, compression_model=compression_model,
                      compression_device=compression_device, answer_backend=answer_backend, answer_model=answer_model, api_key=api_key, base_url=base_url, gemini_api_key=gemini_api_key,
                      input_price_per_million=input_price_per_million, output_price_per_million=output_price_per_million)
        conditions = [run_condition(row["document"], row["question"], "uncompressed", **common)]
        level_from_row = str(row.get("fixed_level", "")).strip().lower()
        levels = (level_from_row,) if level_from_row else fixed_levels
        for level in levels:
            conditions.append(run_condition(row["document"], row["question"], f"fixed_{level}", **common))
        conditions.append(run_condition(row["document"], row["question"], "adaptive", **common))
        for result in conditions:
            reference = str(row["reference_answer"])
            result.update({
                "sample_id": sample_id,
                "gold_question_type": gold_type,
                "predicted_question_type": qtype_pred,
                "classifier_correct": (qtype_pred == gold_type) if gold_type else None,
                "reference_answer": reference,
                "exact_match": exact_match(result["answer"], reference) if reference else None,
                "token_f1": round(token_f1(result["answer"], reference), 4) if reference else None,
                "rouge_l_f1": round(rouge_l_f1(result["answer"], reference), 4) if reference else None,
                "manual_correctness_1_to_5": "",
                "manual_faithfulness_1_to_5": "",
                "manual_notes": "",
            })
            output.append(result)
    return output


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
