import io
import json
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm


def main():
    repo_root = Path(__file__).resolve().parents[2]
    raw_dir = repo_root / "data" / "raw" / "MathVerse"
    parquet_path = raw_dir / "testmini.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    table = pq.read_table(parquet_path)
    records = table.to_pylist()

    image_output_dir = repo_root / "data" / "MathVerse_images"
    image_output_dir.mkdir(parents=True, exist_ok=True)

    mathverse = []
    prompt = "<image>"

    for data in tqdm(records, desc="Converting MathVerse"):
        data_id = data["sample_index"]
        question = data["question"]
        answer = data["answer"]
        instruction = f"{prompt} {question}"

        image_info = data.get("image") or {}
        image_bytes = image_info.get("bytes")
        image_path = image_info.get("path")

        if image_bytes is None and image_path:
            source_path = raw_dir / "images" / image_path
            if source_path.exists():
                image_bytes = source_path.read_bytes()

        if image_bytes is None:
            raise ValueError(f"Missing image bytes for sample {data_id}")

        suffix = Path(image_path).suffix if image_path else ".jpg"
        output_image_path = image_output_dir / f"{data_id}_image{suffix}"

        # Convert to RGB to avoid saving issues with mode 'P' or others.
        Image.open(io.BytesIO(image_bytes)).convert("RGB").save(output_image_path)

        messages = [
            {"content": instruction, "role": "user"},
            {"content": answer, "role": "assistant"},
        ]

        new_dict = {
            "id": data_id,
            "question": data["question_for_eval"],
            "messages": messages,
            "images": [str(output_image_path.relative_to(repo_root))],
            "problem_version": data["problem_version"],
            "question_type": data["question_type"],
            "metadata": data["metadata"],
        }
        mathverse.append(new_dict)

    output_path = repo_root / "data" / "MathVerse.json"
    output_path.write_text(json.dumps(mathverse, ensure_ascii=False, indent=4), encoding="utf-8")
    print(f"Saved {len(mathverse)} samples to {output_path}")


if __name__ == "__main__":
    main()
