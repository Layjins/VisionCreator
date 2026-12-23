#!/usr/bin/env bash
# Serve Qwen3-VL-32B-Thinking (or VisionCreator-R1 merged HF model) via vLLM
# Used either as the Reflection VLM Judge during RL or as the Agent model during evaluation.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH (e.g., /path/to/Qwen3-VL-32B-Thinking or VisionCreator-R1)}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-VL-32B-Thinking}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-8}"
API_KEY="${API_KEY:-EMPTY}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"

vllm serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --api-key "${API_KEY}" \
    --tensor-parallel-size "${TP_SIZE}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --trust-remote-code
