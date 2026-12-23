#!/usr/bin/env bash
# RPCO Stage 1 RL (Decouple): Single-Image Reflection GRPO Training
# Produces the Strong-Reflection model (e.g., s180 in Table 1 of VisionCreator-R1).
# Active reward set W1 = {reflect, format, tool, result} (ENABLE_PLAN_REWARD=0).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Configurable paths & endpoints
RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:8265}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH (Stage 1 bootstrap SFT HF checkpoint)}"
TRAIN_FILE="${TRAIN_FILE:?Please set TRAIN_FILE (VCR-RL single-image train.parquet)}"
VAL_FILE="${VAL_FILE:?Please set VAL_FILE (VCR-RL single-image test.parquet)}"
OUTPUT_DIR="${OUTPUT_DIR:-${RL_DIR}/checkpoints/stage1_single_rl/$(date +%Y_%m_%d_%H_%M_%S)}"

# External service endpoints (tool servers & VLM judge)
T2I_SERVER_URL="${T2I_SERVER_URL:-http://127.0.0.1:9022/text2image}"
I2I_SERVER_URL="${I2I_SERVER_URL:-http://127.0.0.1:9033/image2image}"
REFLECT_JUDGE_API_BASE="${REFLECT_JUDGE_API_BASE:-http://127.0.0.1:8000/v1}"
REFLECT_JUDGE_API_KEY="${REFLECT_JUDGE_API_KEY:-EMPTY}"
REFLECT_JUDGE_MODEL="${REFLECT_JUDGE_MODEL:-Qwen3-VL-32B-Thinking}"
ENABLE_PLAN_REWARD="${ENABLE_PLAN_REWARD:-0}"
REWARD_LOG_DIR="${REWARD_LOG_DIR:-}"
IMAGE_PROXY="${IMAGE_PROXY:-}"

NNODES="${NNODES:-3}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
ROLLOUT_N="${ROLLOUT_N:-8}"
TP_SIZE="${TP_SIZE:-8}"
ULYSSES_SP_SIZE="${ULYSSES_SP_SIZE:-8}"
TOTAL_STEPS="${TOTAL_STEPS:-200}"

mkdir -p "${OUTPUT_DIR}"

# Build Ray runtime-env JSON dynamically so all Ray worker nodes inherit endpoint env vars
RUNTIME_ENV_JSON="$(python3 -c '
import json, os, sys
env_vars = {
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "T2I_SERVER_URL": sys.argv[1],
    "I2I_SERVER_URL": sys.argv[2],
    "REFLECT_JUDGE_API_BASE": sys.argv[3],
    "REFLECT_JUDGE_API_KEY": sys.argv[4],
    "REFLECT_JUDGE_MODEL": sys.argv[5],
    "ENABLE_PLAN_REWARD": sys.argv[6],
    "REWARD_LOG_DIR": sys.argv[7],
    "IMAGE_PROXY": sys.argv[8],
}
for k in ("NCCL_SOCKET_IFNAME", "NCCL_IB_DISABLE", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_P2P_DISABLE"):
    if os.environ.get(k):
        env_vars[k] = os.environ[k]
print(json.dumps({
    "working_dir": sys.argv[9],
    "excludes": ["/.git/", "/checkpoints/", "/outputs/", "/logs/", "/mlruns/", "/wandb/"],
    "env_vars": env_vars,
}))
' "${T2I_SERVER_URL}" "${I2I_SERVER_URL}" "${REFLECT_JUDGE_API_BASE}" "${REFLECT_JUDGE_API_KEY}" \
  "${REFLECT_JUDGE_MODEL}" "${ENABLE_PLAN_REWARD}" "${REWARD_LOG_DIR}" "${IMAGE_PROXY}" "${RL_DIR}")"

ray job submit --address="${RAY_ADDRESS}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --no-wait \
    -- \
python3 -m verl.trainer.main_ppo \
    --config-path="${RL_DIR}/configs" \
    --config-name="vision_multiturn_grpo_qwen3.yaml" \
    algorithm.adv_estimator=grpo \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length=20480 \
    data.max_response_length=20480 \
    data.filter_overlong_prompts=True \
    data.truncation="error" \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE}" \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size="${ULYSSES_SP_SIZE}" \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.agent.num_workers=32 \
    actor_rollout_ref.rollout.prompt_length=20480 \
    actor_rollout_ref.rollout.response_length=20480 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.max_model_len=40960 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.checkpoint.save_contents='["model"]' \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name="visioncreator-r1-stage1" \
    trainer.experiment_name="single-image-reflection-grpo" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${RL_DIR}/configs/vision_tool_config_reflect.yaml" \
    trainer.total_epochs=10000
