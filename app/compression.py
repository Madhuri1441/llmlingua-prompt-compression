"""Question-aware compression backends.

The offline method is an interpretable extractive fallback, not LLMLingua.
The LongLLMLingua adapter follows Microsoft's question-conditioned API.
"""
from __future__ import annotations
from functools import lru_cache
import math
import re
import time
from dataclasses import dataclass
from typing import Any

from app.config import TARGET_RETENTION, DEFAULT_LONG_LLM_LINGUA_MODEL

STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "from", "that", "this", "what", "when", "where",
    "which", "who", "why", "how", "does", "did", "has", "have", "had", "into", "about", "their", "there",
    "they", "them", "then", "than", "its", "our", "your", "you", "can", "could", "would", "should", "will", "shall",
    "not", "but", "also", "these", "those", "such", "based", "using", "used", "use", "between", "both", "across",
}

@dataclass
class CompressionResult:
    text: str
    backend: str
    target_retention: float
    elapsed_seconds: float
    notes: str = ""


def clean_extracted_text(text: str) -> str:
    """Normalize common PDF/text extraction artifacts without inventing content."""
    value = (text or "").replace("\ufeff", "").replace("\u00a0", " ")
    # Rejoin words split by PDF line wrapping: "docu-\nment" -> "document".
    value = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", value)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _split_fragmentary_run(text: str) -> list[str]:
    """Split title/label-like PDF text when punctuation and line breaks vanished.

    This fallback is conservative: it only activates on a long, unpunctuated
    run containing internal title-case boundaries or isolated numeric labels.
    """
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    words = re.findall(r"\S+", clean)
    if len(words) < 6 or re.search(r"[.!?;:]", clean):
        return [clean] if clean else []

    # A title-case heading may be followed immediately by a mixed-case product
    # name and lowercase descriptor (e.g. "... Modeling SQLite database ...").
    # Split before that mixed-case term, but do not split ordinary Title Case
    # phrases such as "Relational Database Modeling" into individual words.
    marked = re.sub(
        r"(?<=[A-Za-z])\s+(?=[A-Z][A-Za-z0-9_-]*\s+[a-z])",
        "\n", clean
    )
    # Isolate standalone numeric labels so they do not corrupt adjacent phrases.
    marked = re.sub(r"(?<=\w)\s+(?=\d{1,4}(?:\s|$))", "\n", marked)
    marked = re.sub(r"(?<=\d)\s+(?=[A-Za-z])", "\n", marked)
    # A lowercase word followed by a new Title Case phrase is another common
    # extraction boundary (e.g. "... relational Normalized Database Scale").
    marked = re.sub(r"\b([a-z][A-Za-z0-9_-]*)\s+([A-Z][a-z]{2,}\b)", r"\1\n\2", marked)
    units = [re.sub(r"\s+", " ", part).strip(" \t-•|") for part in marked.splitlines()]
    units = [part for part in units if part]
    # Keep the original run intact if the heuristic did not discover boundaries.
    return units if len(units) > 1 else ([clean] if clean else [])


def split_sentences(text: str) -> list[str]:
    """Split readable prose, new lines, and common unpunctuated PDF headings."""
    normalized = clean_extracted_text(text)
    if not normalized:
        return []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", normalized)
    output: list[str] = []
    for piece in pieces:
        piece = piece.strip(" \t•|-")
        if not piece:
            continue
        # If a whole PDF region is a title/label run with no sentence marks,
        # split it into smaller units rather than treating the entire region
        # as one uncompressible sentence.
        if not re.search(r"[.!?;:]", piece):
            output.extend(_split_fragmentary_run(piece))
        else:
            output.append(piece)
    return output


def _terms(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_'-]*", text or "")
            if len(w) > 1 and w.lower() not in STOPWORDS]


def _sentence_score(sentence: str, query_terms: list[str], idf: dict[str, float], index: int, n: int,
                     question_type: str) -> float:
    words = _terms(sentence)
    word_set = set(words)
    if not word_set:
        return 0.0
    unique_query = set(query_terms)
    overlap = sum(idf.get(term, 1.0) for term in unique_query & word_set)
    coverage = len(unique_query & word_set) / max(1, len(unique_query))
    detail_bonus = 0.0
    if question_type == "exact_detail" and re.search(r"\d|\b[A-Z][a-z]+\b", sentence):
        detail_bonus = 0.12
    summary_bonus = 0.0
    if question_type == "summary":
        summary_cues = {"objective", "goal", "finding", "findings", "result", "results", "conclude", "concludes", "overall", "recommend", "strategy", "aimed"}
        summary_bonus = 0.22 * len(word_set & summary_cues)
    density = min(1.0, len(word_set) / 18.0)
    position_bonus = (0.08 if question_type == "summary" else 0.015) * (1.0 - index / max(1, n))
    return overlap + 1.7 * coverage + 0.1 * density + detail_bonus + summary_bonus + position_bonus


def _word_chunks(text: str, max_words: int = 8) -> list[str]:
    """Create small contiguous source chunks so short/fragmented PDFs remain compressible."""
    words = (text or "").split()
    if not words:
        return []
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _best_slice(words: list[str], length: int, query_terms: set[str]) -> list[str]:
    """Choose the most query-relevant contiguous slice when a chunk exceeds budget."""
    if len(words) <= length:
        return words
    if length <= 0:
        return []
    best_start, best_score = 0, -1
    for start in range(0, len(words) - length + 1):
        window = words[start:start + length]
        window_terms = set(_terms(" ".join(window)))
        score = len(window_terms & query_terms)
        if score > best_score:
            best_start, best_score = start, score
    return words[best_start:best_start + length]


def question_aware_extractive_compress(text: str, question: str, rate: float,
                                       question_type: str = "factual_lookup") -> tuple[str, str]:
    """Select question-relevant source spans toward a target word budget.

    Sentence-level extraction is preferred when there are enough short complete
    sentences. For short, fragmented, heading-like, or table-derived text, the
    fallback switches to small contiguous word chunks. This prevents a single
    long PDF fragment from exceeding every budget and making all levels look
    identical. Omitted spans are marked with an ellipsis.
    """
    if not 0 < rate <= 1:
        raise ValueError("Compression retention rate must be in (0, 1].")
    clean = clean_extracted_text(text)
    if not clean:
        return "", "No readable text segments found."
    if rate >= 0.999:
        return clean, "Retention rate is 1.0; no compression applied."

    source_words = clean.split()
    total_words = len(source_words)
    if total_words <= 1:
        return clean, "The source is too short to shorten without removing all content."

    # A word-based budget makes visible prompt lengths deterministic even when
    # a PDF parser has erased sentence boundaries. Tokenizer counts are still
    # measured separately by the evaluation pipeline.
    budget = max(1, min(total_words - 1, math.floor(total_words * rate)))
    query_terms = set(_terms(question))
    sentences = split_sentences(clean)
    average_sentence_words = (sum(len(s.split()) for s in sentences) / max(1, len(sentences)))
    is_fragmentary = not re.search(r"[.!?]", clean)

    # Preserve complete grammatical sentences whenever the source contains
    # sentence punctuation. Earlier word-chunking cut answers mid-sentence
    # (for example, "every 15" with the unit "minutes" omitted). For heading-
    # and table-like extraction, use detected phrase units instead.
    if re.search(r"[.!?]", clean) and sentences:
        units = sentences
    else:
        clause_units: list[str] = []
        for sentence in sentences or [clean]:
            pieces = re.split(r"(?<=[,;:])\s+", sentence.strip())
            for piece in pieces:
                piece = piece.strip()
                if piece:
                    clause_units.extend(_split_fragmentary_run(piece))
        units = clause_units or _split_fragmentary_run(clean) or [clean]

        # Merge numeric labels with their following descriptor so a count is
        # never selected separately from the thing it counts.
        merged_units: list[str] = []
        i = 0
        while i < len(units):
            current = units[i].strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", current) and i + 1 < len(units):
                following = units[i + 1].strip()
                current = f"{current} {following}"
                i += 1
                if len(_terms(following)) <= 2 and i + 1 < len(units):
                    current += " " + units[i + 1].strip()
                    i += 1
            merged_units.append(current)
            i += 1
        units = merged_units

        # Completely unstructured runs have no natural phrase boundaries.
        # Use budget-sized contiguous spans only for this last-resort case.
        if len(units) == 1 and len(units[0].split()) > budget:
            units = _word_chunks(clean, max_words=max(1, budget))

    n = len(units)
    df: dict[str, int] = {}
    for unit in units:
        for term in set(_terms(unit)):
            df[term] = df.get(term, 0) + 1
    idf = {term: math.log(1.0 + (n + 0.5) / (freq + 0.5)) for term, freq in df.items()}
    scored = [(_sentence_score(unit, list(query_terms), idf, i, n, question_type), i, unit)
              for i, unit in enumerate(units)]
    ranked = sorted(scored, key=lambda item: (-item[0], item[1]))

    selected: list[tuple[int, str]] = []
    used_words = 0
    for _, index, unit in ranked:
        unit_words = unit.split()
        unit_size = len(unit_words)
        # Always preserve the top-ranked complete sentence/phrase, even when
        # it alone exceeds the nominal budget. This avoids discarding the
        # actual answer-bearing sentence in favor of shorter irrelevant text.
        if not selected or used_words + unit_size <= budget:
            selected.append((index, unit.strip()))
            used_words += unit_size

    selected.sort(key=lambda item: item[0])
    # Preserve adjacency between selected chunks. Earlier versions inserted
    # an ellipsis between every chunk, even when two chunks were consecutive
    # in the source. That made otherwise readable source phrases look broken.
    compressed_parts: list[str] = []
    previous_index: int | None = None
    for index, value in selected:
        if not compressed_parts:
            compressed_parts.append(value)
        elif previous_index is not None and index == previous_index + 1:
            compressed_parts.append(" " + value)
        else:
            compressed_parts.append(" … " + value)
        previous_index = index
    compressed = "".join(compressed_parts)
    retained_percent = 100.0 * used_words / max(1, total_words)
    note = (
        f"Question-aware extractive selection retained {used_words}/{total_words} source words "
        f"({retained_percent:.1f}%); target retention was {rate:.1%}. "
        "Ellipses indicate omitted source spans. Complete sentences and detected heading phrases are kept intact; "
        "actual retention may exceed the target when an indivisible unit is longer than the remaining budget."
    )
    if not query_terms:
        note += " No informative question terms were found, so source order was used as a tie-break."
    return compressed, note


@lru_cache(maxsize=2)
def _load_longllmlingua(model_name: str, device_map: str):
    try:
        from llmlingua import PromptCompressor
    except ImportError as exc:
        raise RuntimeError("LongLLMLingua is optional. Install it with: pip install -r requirements-llmlingua.txt") from exc
    return PromptCompressor(model_name=model_name, device_map=device_map)


def compress_context(text: str, question: str, level: str, question_type: str,
                     backend: str = "offline", model_name: str = DEFAULT_LONG_LLM_LINGUA_MODEL,
                     device_map: str = "cpu") -> CompressionResult:
    if level not in TARGET_RETENTION:
        raise ValueError(f"Unknown compression level: {level}")
    rate = TARGET_RETENTION[level]
    started = time.perf_counter()
    if backend == "offline":
        compressed, notes = question_aware_extractive_compress(text, question, rate, question_type)
        label = "Question-aware extractive fallback (not LLMLingua)"
    elif backend == "longllmlingua":
        compressor = _load_longllmlingua(model_name, device_map)
        result: dict[str, Any] = compressor.compress_prompt(
            [text], question=question, rate=rate, condition_in_question="after_condition",
            reorder_context="sort", dynamic_context_compression_ratio=0.3,
            condition_compare=True, context_budget="+100", rank_method="longllmlingua",
        )
        compressed = result.get("compressed_prompt", "")
        if not compressed:
            raise RuntimeError("LongLLMLingua returned an empty compressed prompt.")
        actual_ratio = result.get("ratio", "not reported")
        notes = f"Question passed to LongLLMLingua; reported compressor ratio: {actual_ratio}."
        label = f"LongLLMLingua ({model_name})"
    else:
        raise ValueError("backend must be 'offline' or 'longllmlingua'")
    return CompressionResult(text=compressed, backend=label, target_retention=rate,
                             elapsed_seconds=time.perf_counter() - started, notes=notes)
