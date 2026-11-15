"""Token counting with a model tokenizer when available and an explicit fallback."""
from __future__ import annotations
import re


def count_tokens(text: str, model: str | None = None) -> tuple[int, str]:
    """Return (count, method). Uses tiktoken when available; otherwise approximate.

    The tiktoken count is a text-encoding count. It does not include chat-message
    framing tokens, which are reflected separately in API usage when available.
    """
    text = text or ""
    try:
        import tiktoken
        try:
            encoding = tiktoken.encoding_for_model(model) if model else tiktoken.get_encoding("cl100k_base")
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text)), f"tiktoken:{encoding.name}"
    except Exception:
        return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)), "approx-word-punctuation"
