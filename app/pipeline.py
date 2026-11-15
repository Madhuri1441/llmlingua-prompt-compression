"""Matched-condition document QA pipeline."""
from __future__ import annotations
import time
from typing import Any

from app.config import ADAPTIVE_POLICY, DEFAULT_LONG_LLM_LINGUA_MODEL, TARGET_RETENTION
from app.classifier import classify_question
from app.compression import compress_context
from app.answering import offline_answer, openai_compatible_answer, gemini_answer
from app.tokenization import count_tokens


def run_condition(document: str, question: str, condition: str, fixed_level: str = "medium",
                  compression_backend: str = "offline", compression_model: str = DEFAULT_LONG_LLM_LINGUA_MODEL,
                  compression_device: str = "cpu", answer_backend: str = "offline", answer_model: str = "gpt-4o-mini",
                  api_key: str | None = None, base_url: str | None = None, gemini_api_key: str | None = None,
                  input_price_per_million: float = 0.15, output_price_per_million: float = 0.60) -> dict[str, Any]:
    if not document.strip():
        raise ValueError("Document text cannot be empty.")
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    if input_price_per_million < 0 or output_price_per_million < 0:
        raise ValueError("Token prices must be zero or positive.")

    question_type = classify_question(question)
    pipeline_start = time.perf_counter()
    compression_seconds = 0.0
    compression_label = "None"
    compression_notes = "No compression applied."

    if condition == "uncompressed":
        level = "none"
        context = document
        compression_tokens_before, token_method = count_tokens(document, answer_model if answer_backend == "openai" else None)
        compression_tokens_after = compression_tokens_before
    else:
        if condition == "adaptive":
            level = ADAPTIVE_POLICY[question_type]
        elif condition in {"fixed_light", "fixed_medium", "fixed_aggressive"}:
            level = condition.removeprefix("fixed_")
        elif condition == "fixed":
            level = fixed_level
        else:
            raise ValueError(f"Unknown condition: {condition}")
        compressed = compress_context(document, question, level, question_type,
                                      backend=compression_backend, model_name=compression_model, device_map=compression_device)
        context = compressed.text
        compression_seconds = compressed.elapsed_seconds
        compression_label = compressed.backend
        compression_notes = compressed.notes
        compression_tokens_before, token_method = count_tokens(document, answer_model if answer_backend == "openai" else None)
        compression_tokens_after, _ = count_tokens(context, answer_model if answer_backend == "openai" else None)

    if answer_backend == "offline":
        answer_result = offline_answer(context, question)
    elif answer_backend == "openai":
        answer_result = openai_compatible_answer(context, question, answer_model, api_key, base_url)
    elif answer_backend == "gemini":
        answer_result = gemini_answer(context, question, answer_model, gemini_api_key)
    else:
        raise ValueError("answer_backend must be 'offline', 'openai', or 'gemini'")

    total_seconds = time.perf_counter() - pipeline_start
    prompt_tokens = answer_result.prompt_tokens
    completion_tokens = answer_result.completion_tokens
    if prompt_tokens is not None:
        estimated_cost = (prompt_tokens * input_price_per_million + (completion_tokens or 0) * output_price_per_million) / 1_000_000
        cost_basis = "API-reported prompt/completion tokens × user-entered prices"
    else:
        # Offline proxy only; prompt framing is omitted and must not be represented as provider billing.
        question_tokens, _ = count_tokens(question)
        prompt_tokens = compression_tokens_after + question_tokens
        completion_tokens, _ = count_tokens(answer_result.answer)
        estimated_cost = (prompt_tokens * input_price_per_million + completion_tokens * output_price_per_million) / 1_000_000
        cost_basis = "Local tokenizer proxy; excludes chat framing and provider-specific overhead"

    def source_word_count(value: str) -> int:
        # Ellipsis markers communicate omitted spans; they are not source words.
        return len((value or "").replace("…", " ").split())

    return {
        "condition": condition,
        "question": question,
        "question_type": question_type,
        "compression_level": level,
        "target_retained_fraction": 1.0 if level == "none" else TARGET_RETENTION[level],
        "target_compression_ratio": 1.0 if level == "none" else round(1.0 / TARGET_RETENTION[level], 3),
        "compression_backend": compression_label,
        "answer_backend": answer_result.backend,
        "answer": answer_result.answer,
        "answer_word_count": len(answer_result.answer.split()),
        "answer_character_count": len(answer_result.answer),
        # Store the exact prompt context so the UI can show the compression
        # itself separately from the answer generated from that context.
        "compressed_context": context,
        "original_context_words": source_word_count(document),
        "compressed_context_words": source_word_count(context),
        "word_reduction_percent": round(100 * (1 - source_word_count(context) / max(1, source_word_count(document))), 2),
        "original_context_tokens": compression_tokens_before,
        "compressed_context_tokens": compression_tokens_after,
        "token_count_method": token_method,
        "token_reduction_percent": round(100 * (1 - compression_tokens_after / max(1, compression_tokens_before)), 2),
        "achieved_compression_ratio": round(compression_tokens_before / max(1, compression_tokens_after), 3),
        "compression_latency_seconds": round(compression_seconds, 6),
        "answer_latency_seconds": round(answer_result.elapsed_seconds, 6),
        "end_to_end_latency_seconds": round(total_seconds, 6),
        "prompt_tokens_for_cost": prompt_tokens,
        "completion_tokens_for_cost": completion_tokens,
        "estimated_cost_usd": round(estimated_cost, 10),
        "cost_basis": cost_basis,
        "compression_notes": compression_notes,
        "answer_notes": answer_result.notes,
    }


def run_comparison(document: str, question: str, fixed_level: str = "medium",
                   compression_backend: str = "offline", compression_model: str = DEFAULT_LONG_LLM_LINGUA_MODEL,
                   compression_device: str = "cpu", answer_backend: str = "offline", answer_model: str = "gpt-4o-mini",
                   api_key: str | None = None, base_url: str | None = None, gemini_api_key: str | None = None,
                   input_price_per_million: float = 0.15, output_price_per_million: float = 0.60) -> list[dict[str, Any]]:
    common = dict(compression_backend=compression_backend, compression_model=compression_model,
                  compression_device=compression_device, answer_backend=answer_backend, answer_model=answer_model, api_key=api_key, base_url=base_url, gemini_api_key=gemini_api_key,
                  input_price_per_million=input_price_per_million, output_price_per_million=output_price_per_million)
    return [
        run_condition(document, question, "uncompressed", fixed_level=fixed_level, **common),
        run_condition(document, question, f"fixed_{fixed_level}", fixed_level=fixed_level, **common),
        run_condition(document, question, "adaptive", fixed_level=fixed_level, **common),
    ]
