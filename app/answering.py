"""Answer backends.

The offline baseline is extractive: it only returns evidence present in the
compressed context. It formats fragmentary PDF/CSV text as readable labelled
items instead of presenting disconnected spans as if they were sentences.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import time

from app.compression import split_sentences, _terms


@dataclass
class AnswerResult:
    answer: str
    backend: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    notes: str = ""


def _split_retained_spans(context: str) -> list[str]:
    """Split compressed spans at the compressor's omission markers first."""
    raw_spans = re.split(r"\s*(?:…|\.\.\.)\s*|\n+", context or "")
    units: list[str] = []
    for span in raw_spans:
        span = span.strip()
        if not span:
            continue
        units.extend(split_sentences(span))
    return [unit.strip() for unit in units if unit.strip()]


def _is_fragmentary(units: list[str], source: str) -> bool:
    """Detect title/label/table fragments and compressed partial spans."""
    if not units:
        return False
    if "…" in (source or "") or "..." in (source or ""):
        return True
    if not re.search(r"[.!?]", source or ""):
        # A single unpunctuated title is still a phrase, not a sentence.
        return True
    short_units = sum(len(_terms(unit)) <= 5 for unit in units)
    return len(units) >= 2 and short_units >= 2


def _normalise_fragment_units(units: list[str]) -> list[str]:
    """Turn extracted heading/table pieces into clean, source-faithful phrases."""
    cleaned: list[str] = []
    pending_number: str | None = None

    for raw in units:
        value = re.sub(r"\s+", " ", raw or "").strip()
        value = value.strip(" \t\r\n•|—–-…")
        if not value:
            continue

        # A standalone count normally qualifies the phrase immediately after it.
        if re.fullmatch(r"\d+(?:\.\d+)?", value):
            pending_number = value
            continue

        if pending_number:
            value = f"{pending_number} {value}"
            pending_number = None

        # PDF extraction sometimes separates a parenthetical list from its label.
        if value.startswith("(") and cleaned:
            list_text = value.lstrip("(").rstrip(" ,;:")
            if list_text:
                cleaned[-1] = f"{cleaned[-1].rstrip(' .,:;')}: {list_text}"
            continue

        # Repair a truncated opening parenthesis without adding any facts.
        if value.count("(") > value.count(")"):
            value = value.replace("(", ": ", 1)
        elif value.count(")") > value.count("("):
            value = value.replace(")", "")

        value = re.sub(r"\s+", " ", value).strip(" \t,;:.")
        value = re.sub(r"\s+:", ":", value)
        if value:
            # Keep phrases unique while preserving the source order.
            key = value.casefold()
            if all(existing.casefold() != key for existing in cleaned):
                cleaned.append(value)

    if pending_number:
        cleaned.append(pending_number)
    return cleaned


def _fragment_list_answer(units: list[str], question: str) -> str:
    """Format relevant PDF/table fragments as a readable evidence list."""
    query_terms = set(_terms(question))
    fragments = _normalise_fragment_units(units)
    if not fragments:
        return "The supplied context does not contain a readable text segment for this question."

    ranked: list[tuple[float, int, str]] = []
    for index, phrase in enumerate(fragments):
        phrase_terms = set(_terms(phrase))
        overlap = len(query_terms & phrase_terms)
        # Prefer phrases with query overlap, with a mild preference for useful
        # multiword labels over isolated extraction debris.
        score = overlap / max(1, len(query_terms)) + min(len(phrase_terms), 8) * 0.012
        ranked.append((score, index, phrase))

    relevant = [item for item in ranked if item[0] > 0]
    if relevant:
        selected = sorted(relevant, key=lambda item: (-item[0], item[1]))[:5]
        selected.sort(key=lambda item: item[1])
        phrases = [item[2] for item in selected]
    else:
        phrases = fragments[:4]

    if len(phrases) == 1:
        return f"The compressed context retains this relevant detail: {phrases[0]}."

    bullets = "\n".join(f"- {phrase.rstrip(' .,:;')}." for phrase in phrases)
    return "Relevant information retained in the compressed context:\n" + bullets


def offline_answer(context: str, question: str) -> AnswerResult:
    """Return readable, grounded evidence from the supplied compressed context."""
    start = time.perf_counter()
    units = _split_retained_spans(context)

    if not units:
        answer = "No readable context was available to answer this question."
        notes = "No readable text segments were available to answer from."
    elif _is_fragmentary(units, context):
        answer = _fragment_list_answer(units, question)
        notes = (
            "The compressed context contains headings, table cells, or partial source spans. "
            "Relevant retained phrases are presented as a readable list without inventing missing facts."
        )
    else:
        query = set(_terms(question))
        scored: list[tuple[int, int, str]] = []
        for index, sentence in enumerate(units):
            words = set(_terms(sentence))
            overlap = len(query & words)
            if overlap:
                scored.append((overlap, index, sentence.strip()))
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = [item[2].rstrip(" ,;:") for item in scored[:3]]
        answer = " ".join(
            sentence if re.search(r"[.!?]$", sentence) else sentence + "."
            for sentence in chosen
        ) if chosen else "The retained context does not contain a clear answer to this question."
        notes = "Returns the most question-relevant complete source sentences from the supplied context."

    return AnswerResult(
        answer=answer,
        backend="Offline extractive answer baseline",
        elapsed_seconds=time.perf_counter() - start,
        notes=notes,
    )


def openai_compatible_answer(context: str, question: str, model: str, api_key: str | None = None,
                             base_url: str | None = None, temperature: float = 0.0,
                             max_tokens: int = 256) -> AnswerResult:
    started = time.perf_counter()
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not configured. Add it to .env or Streamlit secrets, or select the offline answerer.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the API client with: pip install -r requirements.txt") from exc
    client = OpenAI(api_key=key, base_url=base_url or os.getenv("OPENAI_BASE_URL") or None)
    system = (
        "You are a careful document question-answering system. Answer only using the provided context. "
        "Do not use outside knowledge. If the answer is not supported by the context, say so. "
        "For exact-detail questions preserve exact names, dates, numbers, units, and quotations. "
        "For multi-hop questions combine the relevant evidence and explain the connection briefly. "
        "Write in clear, grammatical sentences. If context consists of headings, labels, fragments, or table cells, "
        "describe the relevant extracted items clearly without inventing relationships that are not explicit."
    )
    user = f"QUESTION:\n{question}\n\nDOCUMENT CONTEXT:\n{context}\n\nAnswer the question using only this context."
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    return AnswerResult(content.strip(), f"OpenAI-compatible API ({model})", time.perf_counter() - started,
                        prompt_tokens, completion_tokens,
                        notes="Uses the same model, system instruction, temperature, and output cap for each comparison condition.")


def gemini_answer(context: str, question: str, model: str, api_key: str | None = None,
                  temperature: float = 0.0, max_tokens: int = 512) -> AnswerResult:
    """Generate a grounded answer with Google's Gemini Developer API.

    The Gemini SDK is imported lazily so offline users do not need it installed
    just to launch the app or run the extractive baseline.
    """
    started = time.perf_counter()
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to the project .env file "
            "or Streamlit secrets, then restart the app."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Gemini SDK is not installed. Run: pip install google-genai"
        ) from exc

    system = (
        "You are a careful document question-answering assistant. Answer only from the "
        "provided document context; do not use outside knowledge. If the context does not "
        "contain the answer, say that it is not stated. For exact-detail questions, preserve "
        "dates, names, numbers, units, and quoted wording exactly. For multi-hop questions, "
        "connect the relevant facts in a short, logical explanation. For summary questions, "
        "summarize the main points without adding unsupported claims. Write in clear, natural, "
        "grammatical language. Treat extracted headings and table fragments cautiously; do "
        "not invent relationships between disconnected fragments."
    )
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        "Answer the question using only the document context above."
    )

    client = None
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            feedback = getattr(getattr(response, "prompt_feedback", None), "block_reason_message", None)
            detail = f" Gemini feedback: {feedback}" if feedback else ""
            raise RuntimeError(
                "Gemini returned an empty answer. Check the prompt, model availability, "
                f"and safety response.{detail}"
            )

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        candidate_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        thinking_tokens = getattr(usage, "thoughts_token_count", None) if usage else None
        completion_tokens = None
        if candidate_tokens is not None or thinking_tokens is not None:
            completion_tokens = int(candidate_tokens or 0) + int(thinking_tokens or 0)

        return AnswerResult(
            answer=answer_text,
            backend=f"Google Gemini API ({model})",
            elapsed_seconds=time.perf_counter() - started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            notes=(
                "Uses the same Gemini model, system instruction, temperature, and output "
                "limit for each comparison condition. Token usage is taken from Gemini "
                "response metadata when supplied."
            ),
        )
    finally:
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()
