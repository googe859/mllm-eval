#!/usr/bin/env python3
import json, re, argparse
from pathlib import Path

LETTER_RE = re.compile(r"Answer\s*[:：]\s*([A-E])", re.IGNORECASE)
LETTER_FALLBACK_RE = re.compile(r"\b([A-E])\b")


def extract_prediction(response_list):
    texts = [t.strip() for t in response_list if isinstance(t, str) and t.strip()]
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


def convert(inputs, output):
    all_records = []
    for path in inputs:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                pred = extract_prediction(data.get("response", []))
                sample_id = str(data.get("id", ""))
                all_records.append({"sample_index": sample_id, "prediction": pred})
    try:
        all_records.sort(key=lambda x: int(x["sample_index"]))
    except ValueError:
        all_records.sort(key=lambda x: x["sample_index"])
    Path(output).write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(all_records)} records to {output}")


def main():
    parser = argparse.ArgumentParser(description="Convert vLLM outputs to MathVerse eval format")
    parser.add_argument("--inputs", nargs="+", required=True, help="JSONL files produced by vllm_infer_new.py")
    parser.add_argument("--output", required=True, help="Path to save MathVerse-style result.json")
    args = parser.parse_args()
    convert(args.inputs, args.output)


if __name__ == "__main__":
    main()
