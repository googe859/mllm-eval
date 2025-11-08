# MLLM Evaluation Toolkit

This repository contains a lightweight workflow for running multi-modal LLM inference with [vLLM](https://github.com/vllm-project/vllm) and preparing results for downstream evaluation suites (e.g., mathllm/MATH-V). It includes:

- `vllm_infer_new.py`: A configurable script that loads JSON datasets (images + dialog prompts), feeds them into any vLLM-supported model, and saves predictions as JSONL files.
- Dataset converters under `data_process/convert_hf2eval/` (e.g., `mathverse.py`) to restructure raw Hugging Face datasets into the format expected by the inference script.
- Utilities under `tools/` (e.g., `convert_mathv_result.py`) to turn vLLM outputs into the JSON/JSONL formats required by official evaluation scripts.

## Typical Workflow

1. **Prepare data**  
   Use the converters in `data_process/convert_hf2eval/` to transform raw datasets into the unified format. For example:
   ```bash
   python data_process/convert_hf2eval/mathverse.py
   ```
   This produces `data/MathVerse.json` plus any extracted images.

2. **Run inference**  
   ```
   conda activate llava  # environment with vllm + transformer deps
   export VLLM_FORCE_TCP=1              # needed on some WSL setups
   

   python vllm_infer_new.py \
       --model-name-or-path models/Qwen2-VL-2B-Instruct \
       --input-file data/MathVerse.json \
       --save-name outputs/mathverse_qwen2_part1.jsonl \
       --tp 1 \
       --max-num-seqs 1 \
       --max-new-tokens 64 \
       --start 0.0 --end 0.33
   ```
   Repeat with different `--start/--end` intervals if you need to split inference into multiple chunks.

3. **Convert for evaluation**  
   After inference, combine JSONL chunks (if any) and convert them into the evaluation-ready JSONL:
   ```bash
   cat outputs/mathverse_qwen2_part*.jsonl > outputs/mathverse_qwen2_full.jsonl
   python tools/convert_mathv_result.py \
       --input outputs/mathverse_qwen2_full.jsonl \
       --output outputs/mathv_result_full.jsonl
   ```
   This produces a file compatible with the official MATH-V `evaluation/evaluate.py`.

4. **Run official evaluation**  
   Follow the instructions in the target benchmark (e.g., mathllm/MATH-V) using the converted `*.jsonl` file.

## Repository Structure

- `vllm_infer_new.py` – Main inference driver for vLLM.
- `data_process/convert_hf2eval/` – Dataset conversion scripts (MathVerse, MathVision, etc.).
- `tools/convert_mathv_result.py` – Post-processing utility for MATH-V evaluation format.
- `.gitignore` – Excludes large directories such as `models/`, `outputs/`, and raw `data/`.

## Notes

- The repo assumes you have already downloaded/converted datasets and models locally (place them under `data/` and `models/`).
- Large directories (`models/`, `outputs/`, `data/*`) are ignored by Git to avoid accidental uploads of heavy files.
- When running on WSL or other restricted environments, set `VLLM_FORCE_TCP=1` so that vLLM uses TCP sockets instead of IPC sockets.
