"""Central research configuration. Keep the adaptive policy fixed during evaluation."""
from __future__ import annotations

QUESTION_TYPES = ("summary", "factual_lookup", "exact_detail", "multi_hop")
COMPRESSION_LEVELS = ("light", "medium", "aggressive")

# Target retention rates: 50%, 33.3%, and 20% correspond to target compression
# ratios of approximately 2x, 3x, and 5x respectively. Achieved ratios vary by text.
TARGET_RETENTION = {
    "light": 0.50,
    "medium": 1.0 / 3.0,
    "aggressive": 0.20,
}

# Predefined before evaluation. Do not tune this mapping against test questions.
ADAPTIVE_POLICY = {
    "summary": "medium",
    "factual_lookup": "medium",
    "exact_detail": "light",
    "multi_hop": "light",
}

DEFAULT_LONG_LLM_LINGUA_MODEL = "NousResearch/Llama-2-7b-hf"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_INPUT_PRICE_PER_MILLION = 0.15
DEFAULT_OUTPUT_PRICE_PER_MILLION = 0.60
