#!/usr/bin/env bash
# Portable version of the working vLLM command.
set -euo pipefail
MODEL_PATH="${MODEL_PATH:-models/Qwen4-35B-A3B-W4A16}"
GPU_ID="${GPU_ID:-5}"
PORT="${PORT:-8005}"
exec env CUDA_VISIBLE_DEVICES="$GPU_ID" vllm serve "$MODEL_PATH" \
    --served-model-name qwen4 \
    --host 127.0.0.1 \
    --port "$PORT" \
    --trust-remote-code \
    --tokenizer-mode qwen4 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 2048 \
    --max-num-seqs 384 \
    --max-num-batched-tokens 32768 \
    --language-model-only \
    --attention-config.indexer_kv_dtype bf16 \
    --reasoning-parser qwen4 \
    --enable-prefix-caching
