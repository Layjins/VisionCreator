#!/usr/bin/env bash
# RPCO Stage 2 (Advantage-Complementary SFT):
# Fuses reflection-strong single-image trajectories (from Stage 1 Strong-Reflection)
# with planning-strong multi-image trajectories (from Gemini2.5Pro).
set -euo pipefail

# Required environment variables (override via env or CLI)
MEGATRON_LM_PATH="${MEGATRON_LM_PATH:-/path/to/Megatron-LM}"
MS_SWIFT_PATH="${MS_SWIFT_PATH:-/path/to/ms-swift}"
BASE_MCORE_MODEL="${BASE_MCORE_MODEL:-/path/to/Qwen3-VL-32B-Thinking_mcore}"
ROOT_IMAGE_DIR="${ROOT_IMAGE_DIR:-/path/to/vcr_sft_images}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints/stage2_rpco_sft}"

# VCR-SFT datasets (space-separated jsonl paths)
# Subsets:
#   1) Single-image reflection-strong trajectories from Strong-Reflection model
#   2) Multi-image planning-strong trajectories from Gemini2.5Pro
TRAIN_DATASETS="${TRAIN_DATASETS:-/path/to/vcr_sft_single_reflection.jsonl /path/to/vcr_sft_multi_planning.jsonl}"

# Distributed configuration (default: 3 nodes x 8 GPUs)
NNODES="${NNODES:-3}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29502}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

export MEGATRON_LM_PATH
export PYTHONPATH="${MS_SWIFT_PATH}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"

read -r -a DATASET_ARRAY <<< "${TRAIN_DATASETS}"

NNODES="${NNODES}" \
NODE_RANK="${NODE_RANK}" \
MASTER_ADDR="${MASTER_ADDR}" \
MASTER_PORT="${MASTER_PORT}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-32}" \
ROOT_IMAGE_DIR="${ROOT_IMAGE_DIR}" \
megatron sft \
    --load "${BASE_MCORE_MODEL}" \
    --dataset "${DATASET_ARRAY[@]}" \
    --use_distributed_optimizer true \
    --tensor_model_parallel_size 4 \
    --pipeline_model_parallel_size 2 \
    --sequence_parallel true \
    --split_dataset_ratio 0.01 \
    --agent_template hermes \
    --micro_batch_size 2 \
    --global_batch_size 120 \
    --packing true \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --eval_interval 6 \
    --eval_iters 1 \
    --max_length 52000 \
    --max_epochs 20 \
    --truncation_strategy delete \
    --finetune true \
    --cross_entropy_loss_fusion false \
    --lr 1e-5 \
    --lr_warmup_fraction 0.05 \
    --min_lr 1e-6 \
    --save "${OUTPUT_DIR}" \
    --save_interval 6 \
    --num_workers 32 \
    --dataset_num_proc 64 \
    --freeze_vit true \
    --use_flash_attn true \
    --no_save_optim true \
    --no_save_rng true \
    --optimizer_cpu_offload true \
    --use-precision-aware-optimizer true \
    --no_gradient_accumulation_fusion true \
    --load_from_cache_file false
