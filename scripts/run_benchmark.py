"""Run the sample CSV benchmark from the command line using the offline backends."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")
from app.evaluation import evaluate_rows, csv_bytes
from app.config import DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(ROOT / "data" / "sample_benchmark.csv"))
    parser.add_argument("--output", default=str(ROOT / "results" / "qapc_sample_results.csv"))
    parser.add_argument("--compression-backend", choices=["offline", "longllmlingua"], default="offline")
    parser.add_argument("--compression-model", default="NousResearch/Llama-2-7b-hf")
    parser.add_argument("--compression-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--answer-backend", choices=["offline", "gemini", "openai"], default="offline")
    parser.add_argument("--answer-model", default=None)
    args = parser.parse_args()
    if args.answer_model is None:
        args.answer_model = DEFAULT_GEMINI_MODEL if args.answer_backend == "gemini" else DEFAULT_OPENAI_MODEL
    frame = pd.read_csv(args.input).fillna("")
    rows = evaluate_rows(frame.to_dict(orient="records"), compression_backend=args.compression_backend,
                         compression_model=args.compression_model, compression_device=args.compression_device, answer_backend=args.answer_backend,
                         answer_model=args.answer_model, api_key=os.getenv("OPENAI_API_KEY"), gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(csv_bytes(rows))
    print(f"Wrote {len(rows)} condition rows to {output}")

if __name__ == "__main__":
    main()
