#!/bin/bash
conda activate llava
export VLLM_FORCE_TCP=1
export VLLM_GPU_MEMORY_UTILIZATION=0.35
python vllm_infer_new.py \
  --model-name-or-path models/Qwen2-VL-2B-Instruct \
  --input-file data/MathVerse.json \
  --save-name outputs/mathverse_qwen2_2b_part3.jsonl \
  --tp 1 \
  --max-num-seqs 1 \
  --max-new-tokens 32 \
  --temperature 0.0 \
  --top-p 1.0 \
  --top-k -1 \
  --start 0.66
