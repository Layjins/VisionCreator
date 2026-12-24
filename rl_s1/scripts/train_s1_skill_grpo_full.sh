#!/usr/bin/env bash
# VisionCreator-S1 (NeurIPS 2026) — Full Skill-GRPO Training with Dual-Skills
# Co-evolves policy weights theta (GRPO) and Dual-Skills S = (S_agent, S_tool)
# via the 4-phase S-step (Phase A textual gradient + Phase B semantic dedup +
# Phase C eval gate with shrink/rollback + Phase D validation-failure supplement).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_S1_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Configurable paths & cluster settings
RAY_ADDRESS="${RAY_ADDRESS:-http://127.0.0.1:8265}"
MODEL_PATH="${MODEL_PATH:?Please set MODEL_PATH (VisionCreator-R1-Stage2-SFT HF checkpoint)}"
TRAIN_FILE="${TRAIN_FILE:?Please set TRAIN_FILE (VCR-RL stage3_multitask/train.parquet)}"
VAL_FILE="${VAL_FILE:?Please set VAL_FILE (VCR-RL stage3_multitask/test.parquet)}"
OUTPUT_DIR="${OUTPUT_DIR:-${RL_S1_DIR}/checkpoints/s1_skill_grpo_full/$(date +%Y_%m_%d_%H_%M_%S)}"

# Dual-Skills seed bank (agent-skills + tool-skills)
SKILLS_JSON_PATH="${SKILLS_JSON_PATH:-${RL_S1_DIR}/verl/skills/data/vision_agent_skills_tool1128.json}"
RETRIEVAL_MODE="${RETRIEVAL_MODE:-model_judge}"
TOP_K_GENERAL="${TOP_K_GENERAL:-6}"

# Skill-GRPO 4-phase S-step hyperparameters (default paper setting: K=5, K_max=5, delta_sim=0.85, eps=0.01)
TEST_FREQ="${TEST_FREQ:-10}"
ENABLE_DYNAMIC_UPDATE="${ENABLE_DYNAMIC_UPDATE:-True}"
ENABLE_SA_GRPO="${ENABLE_SA_GRPO:-True}"
SA_GRPO_TOP_K="${SA_GRPO_TOP_K:-5}"
SA_GRPO_EVAL_TOLERANCE="${SA_GRPO_EVAL_TOLERANCE:-0.01}"
SA_GRPO_DEDUP_THRESHOLD="${SA_GRPO_DEDUP_THRESHOLD:-0.85}"
SA_GRPO_PHASE_D="${SA_GRPO_PHASE_D:-True}"
MAX_NEW_SKILLS="${MAX_NEW_SKILLS:-5}"

# External service endpoints (tool servers, VLM reflection judge, LLM plan judge)
T2I_SERVER_URL="${T2I_SERVER_URL:-http://127.0.0.1:9022/text2image}"
I2I_SERVER_URL="${I2I_SERVER_URL:-http://127.0.0.1:9033/image2image}"
REFLECT_JUDGE_API_BASE="${REFLECT_JUDGE_API_BASE:-http://127.0.0.1:8000/v1}"
REFLECT_JUDGE_API_KEY="${REFLECT_JUDGE_API_KEY:-EMPTY}"
REFLECT_JUDGE_MODEL="${REFLECT_JUDGE_MODEL:-Qwen3-VL-32B-Thinking}"
PLAN_JUDGE_API_BASE="${PLAN_JUDGE_API_BASE:-http://127.0.0.1:8001/v1}"
PLAN_JUDGE_API_KEY="${PLAN_JUDGE_API_KEY:-EMPTY}"
PLAN_JUDGE_MODEL="${PLAN_JUDGE_MODEL:-Qwen3-30B-A3B}"
REWARD_LOG_DIR="${REWARD_LOG_DIR:-}"
IMAGE_PROXY="${IMAGE_PROXY:-}"

NNODES="${NNODES:-3}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
ROLLOUT_N="${ROLLOUT_N:-4}"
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
    "PLAN_JUDGE_API_BASE": sys.argv[6],
    "PLAN_JUDGE_API_KEY": sys.argv[7],
    "PLAN_JUDGE_MODEL": sys.argv[8],
    "REWARD_LOG_DIR": sys.argv[9],
    "IMAGE_PROXY": sys.argv[10],
}
for k in ("NCCL_SOCKET_IFNAME", "NCCL_IB_DISABLE", "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_P2P_DISABLE"):
    if os.environ.get(k):
        env_vars[k] = os.environ[k]
print(json.dumps({
    "working_dir": sys.argv[11],
    "excludes": ["/.git/", "/checkpoints/", "/outputs/", "/logs/", "/mlruns/", "/wandb/"],
    "env_vars": env_vars,
}))
' "${T2I_SERVER_URL}" "${I2I_SERVER_URL}" "${REFLECT_JUDGE_API_BASE}" "${REFLECT_JUDGE_API_KEY}" \
  "${REFLECT_JUDGE_MODEL}" "${PLAN_JUDGE_API_BASE}" "${PLAN_JUDGE_API_KEY}" "${PLAN_JUDGE_MODEL}" \
  "${REWARD_LOG_DIR}" "${IMAGE_PROXY}" "${RL_S1_DIR}")"

ray job submit --address="${RAY_ADDRESS}" \
    --runtime-env-json="${RUNTIME_ENV_JSON}" \
    --no-wait \
    -- \
python3 -m verl.trainer.main_ppo \
    --config-path="${RL_S1_DIR}/configs" \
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
    actor_rollout_ref.rollout.agent.num_workers=24 \
    actor_rollout_ref.rollout.prompt_length=20480 \
    actor_rollout_ref.rollout.response_length=20480 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
    actor_rollout_ref.rollout.max_model_len=40960 \
    +actor_rollout_ref.rollout.enable_rollout_timeout=True \
    +actor_rollout_ref.rollout.rollout_timeout=1200 \
    +actor_rollout_ref.rollout.skill_augmentation.enable=True \
    +actor_rollout_ref.rollout.skill_augmentation.retrieval_mode="${RETRIEVAL_MODE}" \
    +actor_rollout_ref.rollout.skill_augmentation.skills_json_path="${SKILLS_JSON_PATH}" \
    +actor_rollout_ref.rollout.skill_augmentation.working_skills_dir="${OUTPUT_DIR}" \
    +actor_rollout_ref.rollout.skill_augmentation.top_k_general="${TOP_K_GENERAL}" \
    +actor_rollout_ref.rollout.skill_augmentation.top_k_task_specific=None \
    +actor_rollout_ref.rollout.skill_augmentation.enable_dynamic_update="${ENABLE_DYNAMIC_UPDATE}" \
    +actor_rollout_ref.rollout.skill_augmentation.enable_sa_grpo="${ENABLE_SA_GRPO}" \
    +actor_rollout_ref.rollout.skill_augmentation.sa_grpo_top_k_trajectories="${SA_GRPO_TOP_K}" \
    +actor_rollout_ref.rollout.skill_augmentation.sa_grpo_eval_tolerance="${SA_GRPO_EVAL_TOLERANCE}" \
    +actor_rollout_ref.rollout.skill_augmentation.sa_grpo_semantic_dedup_threshold="${SA_GRPO_DEDUP_THRESHOLD}" \
    +actor_rollout_ref.rollout.skill_augmentation.sa_grpo_shrink_on_fail=True \
    +actor_rollout_ref.rollout.skill_augmentation.sa_grpo_enable_failure_only_supplement="${SA_GRPO_PHASE_D}" \
    +actor_rollout_ref.rollout.skill_augmentation.max_new_skills_per_update="${MAX_NEW_SKILLS}" \
    +actor_rollout_ref.rollout.skill_augmentation.enable_trajectory_summarization=True \
    +actor_rollout_ref.rollout.skill_augmentation.summary_max_tokens=4096 \
    +actor_rollout_ref.rollout.skill_augmentation.vlm_api_base="${REFLECT_JUDGE_API_BASE}" \
    +actor_rollout_ref.rollout.skill_augmentation.vlm_api_key="${REFLECT_JUDGE_API_KEY}" \
    +actor_rollout_ref.rollout.skill_augmentation.vlm_model="${REFLECT_JUDGE_MODEL}" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.checkpoint.save_contents='["model"]' \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name="visioncreator-s1" \
    trainer.experiment_name="skill-grpo-dual-skills" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=10 \
    trainer.test_freq="${TEST_FREQ}" \
    trainer.total_training_steps="${TOTAL_STEPS}" \
    trainer.default_local_dir="${OUTPUT_DIR}" \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILE}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${RL_S1_DIR}/configs/vision_tool_config_reflect.yaml" \
    trainer.total_epochs=10000
