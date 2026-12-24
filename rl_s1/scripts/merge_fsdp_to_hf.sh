#!/usr/bin/env bash
# Merge verl FSDP actor checkpoint into HuggingFace format (for VisionCreator-S1)
set -euo pipefail

LOCAL_DIR="${1:-${LOCAL_DIR:?Usage: bash merge_fsdp_to_hf.sh <ckpt/actor> <target_hf_dir>}}"
TARGET_DIR="${2:-${TARGET_DIR:?Usage: bash merge_fsdp_to_hf.sh <ckpt/actor> <target_hf_dir>}}"

python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${LOCAL_DIR}" \
    --target_dir "${TARGET_DIR}"
