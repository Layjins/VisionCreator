#!/usr/bin/env bash
# Launch multi-GPU Qwen-Image-Lightning workers + round-robin router
# Usage:
#   MODE=text2image GPU_IDS="0 1 2 3" MODEL_DIR=/path/to/Qwen-Image LORA_PATH=/path/to/lora.safetensors bash start_multi_gpu_tools.sh
#   MODE=image2image GPU_IDS="4 5 6 7" MODEL_DIR=/path/to/Qwen-Image-Edit-2509 LORA_PATH=/path/to/lora.safetensors bash start_multi_gpu_tools.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="${MODE:-text2image}"
GPU_IDS="${GPU_IDS:-0 1 2 3}"
HOST_IP="${HOST_IP:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${LOG_DIR}"

if [[ "${MODE}" == "text2image" ]]; then
    BASE_PORT="${BASE_PORT:-8100}"
    ROUTER_PORT="${ROUTER_PORT:-9022}"
    WORKER_SCRIPT="${SCRIPT_DIR}/diffusers_text2image_api.py"
    MODEL_DIR="${MODEL_DIR:-Qwen/Qwen-Image}"
else
    BASE_PORT="${BASE_PORT:-8200}"
    ROUTER_PORT="${ROUTER_PORT:-9033}"
    WORKER_SCRIPT="${SCRIPT_DIR}/diffusers_image2image_api.py"
    MODEL_DIR="${MODEL_DIR:-Qwen/Qwen-Image-Edit-2509}"
fi

LORA_PATH="${LORA_PATH:-}"
WORKERS=()
IDX=0

for GPU_ID in ${GPU_IDS}; do
    PORT=$((BASE_PORT + IDX))
    PUBLIC_URL="http://${HOST_IP}:${PORT}"
    echo "Starting ${MODE} worker on GPU ${GPU_ID}, port ${PORT}..."
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python3 "${WORKER_SCRIPT}" \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --gpu-id 0 \
        --model-dir "${MODEL_DIR}" \
        --lora-path "${LORA_PATH}" \
        --public-base-url "${PUBLIC_URL}" \
        > "${LOG_DIR}/${MODE}_gpu${GPU_ID}_port${PORT}.log" 2>&1 &
    WORKERS+=("${PUBLIC_URL}")
    IDX=$((IDX + 1))
done

echo "Starting ${MODE} router on port ${ROUTER_PORT} -> ${WORKERS[*]}"
python3 "${SCRIPT_DIR}/router_server.py" \
    --mode "${MODE}" \
    --host 0.0.0.0 \
    --port "${ROUTER_PORT}" \
    --workers "${WORKERS[@]}" \
    > "${LOG_DIR}/${MODE}_router_${ROUTER_PORT}.log" 2>&1 &

echo "Launched ${IDX} workers and router (port ${ROUTER_PORT}). Logs: ${LOG_DIR}"
