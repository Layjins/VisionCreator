#!/usr/bin/env bash
# Convert checkpoints between HuggingFace format and Megatron-Core (mcore) format
# Usage:
#   HF -> MCore: MODE=to_mcore INPUT_DIR=/path/to/Qwen3-VL-32B-Thinking OUTPUT_DIR=/path/to/Qwen3-VL-32B-Thinking_mcore bash convert_mcore_hf.sh
#   MCore -> HF: MODE=to_hf INPUT_DIR=/path/to/mcore_ckpt OUTPUT_DIR=/path/to/hf_ckpt bash convert_mcore_hf.sh
set -euo pipefail

MODE="${MODE:-to_hf}"
INPUT_DIR="${INPUT_DIR:?Please set INPUT_DIR}"
OUTPUT_DIR="${OUTPUT_DIR:?Please set OUTPUT_DIR}"
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/path/to/Megatron-LM}"
MS_SWIFT_PATH="${MS_SWIFT_PATH:-/path/to/ms-swift}"

export MEGATRON_LM_PATH
export PYTHONPATH="${MS_SWIFT_PATH}:${PYTHONPATH:-}"
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-29501}"

if [[ "${MODE}" == "to_hf" ]]; then
    swift export \
        --mcore_model "${INPUT_DIR}" \
        --to_hf true \
        --torch_dtype bfloat16 \
        --output_dir "${OUTPUT_DIR}"
elif [[ "${MODE}" == "to_mcore" ]]; then
    swift export \
        --model "${INPUT_DIR}" \
        --to_mcore true \
        --torch_dtype bfloat16 \
        --output_dir "${OUTPUT_DIR}"
else
    echo "Unsupported MODE='${MODE}'. Expected 'to_hf' or 'to_mcore'." >&2
    exit 1
fi
