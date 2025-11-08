#!/usr/bin/env python3
"""
Convert a single vLLM JSONL output file into the JSONL format expected by
mathllm/MATH-V's evaluation script:

Each vLLM output line looks like:
    {"id": "...", "response": ["Answer:B"], ...}

MATH-V's evaluation expects one JSON object per line containing at least:
    {"id": "...", "response": "..."}

Usage:
    python tools/convert_mathv_result.py \
        --input outputs/mathverse_qwen2_2b_part1.jsonl \
        --output outputs/mathv_part1.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, List


LETTER_RE = re.compile(r"Answer\s*[:：]\s*([A-E])", re.IGNORECASE)
LETTER_FALLBACK_RE = re.compile(r"\b([A-E])\b")


def extract_prediction(response: Iterable[str]) -> str:
    texts = [t.strip() for t in response if isinstance(t, str) and t.strip()]
    if not texts:
        return ""
    for text in texts:
        match = LETTER_RE.search(text)
        if match:
            return match.group(1).upper()
    for text in texts:
        match = LETTER_FALLBACK_RE.search(text.upper())
        if match:
            return match.group(1)
    return texts[0]


def convert(input_path: Path, output_path: Path) -> int:
    count = 0
    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            data = json.loads(line)
            sample_id = str(data.get("id", ""))
            prediction = extract_prediction(data.get("response", []))
            out_line = {
                "id": sample_id,
                "response": prediction,
            }
            fout.write(json.dumps(out_line, ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert vLLM JSONL output into MATH-V evaluation JSONL."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to vLLM JSONL file."
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to save MATH-V JSONL."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = convert(input_path, output_path)
    print(f"Wrote {count} records to {output_path}")


if __name__ == "__main__":
    main()
