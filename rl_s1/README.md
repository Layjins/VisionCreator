# VisionCreator-S1: Skill-GRPO & Dual-Skills RL (`rl_s1/`)

This directory provides the isolated reinforcement learning implementation for **VisionCreator-S1** (*NeurIPS 2026*, [arXiv:2612.01112](https://arxiv.org/pdf/2612.01112)), cleanly separated from **VisionCreator-R1** (`rl/`).

> **Shared Modules**: VisionCreator-S1 shares the same [`sft/`](../sft/README.md) cold-start/Stage-2 SFT pipeline (`VisionCreator-R1-Stage2-SFT`), [`tools/`](../tools/README.md) visual generation routers (`Qwen-Image-Fast`), and [`evaluation/`](../evaluation/README.md) VCR-Bench suite.
>
> **Workspace Path Convention**: All commands below assume you run from the repository root (`git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator`).

---

## 1. Key Components in `rl_s1/`

| Path | Description |
| :--- | :--- |
| `verl/skills/skill_memory.py` | `SkillsOnlyMemory`: loads all 3 skill formats (whole-trajectory naive, per-UTPCR-sub-block agent-skills, and Dual-Skills with tool-skills), supports `model_judge` / `embedding` / `all_in_prompt` retrieval, prompt injection, and hot-reload during training. |
| `verl/skills/skill_updater.py` | `SkillUpdater`: implements the **Four-Phase S-Step** (`functional_gradient_skill_update`) — **Phase A** advantage-contrasted textual gradient via 8-dim VLM trajectory summaries, **Phase B** structural cap (`K_max`) + cosine semantic deduplication (`delta_sim=0.85`), **Phase C** validation eval gate with shrink/rollback (`eps=0.01`), and **Phase D** validation-failure supplement. |
| `verl/skills/data/vision_agent_skills_tool1128.json` | Seed **Dual-Skills** bank (`general_skills`, `task_specific_skills`, `common_mistakes`, and `tool_skills`). |
| `verl/skills/data/vision_agent_skills.json` | Seed per-UTPCR-sub-block **agent-skills** bank (for ablation without `tool_skills`). |
| `verl/skills/data/vision_agent_skills_naive.json` | Seed whole-trajectory **naive skills** bank (for `SkillRL-VG` baseline). |
| `verl/trainer/ppo/ray_trainer.py` | Outer **SkillUpdate -> Train -> Eval** nested BCA loop, working-copy skill hot-reload, and Phase C acceptance/rollback logic. |
| `verl/workers/rollout/sglang_rollout/sglang_rollout.py` | Multi-turn SGLang rollout with dynamic per-query Dual-Skills injection and timeout guard. |
| `scripts/train_s1_skill_grpo_full.sh` | Main training launcher for full VisionCreator-S1 (Dual-Skills + 4-Phase Skill-GRPO). |
| `scripts/train_s1_ablation.sh` | Preset launcher reproducing all paper ablations (`skillrl_vg`, `agent_failure_only`, `dual_failure_only`, `skill_grpo_no_d`, `skill_grpo_full`). |

---

## 2. Isolated Environment Setup (`vcr1_s1_rl`)

To keep `rl/` (VisionCreator-R1) and `rl_s1/` (VisionCreator-S1) completely isolated, install `rl_s1` in its own Conda environment:

```bash
conda create -n vcr1_s1_rl python=3.10 -y
conda activate vcr1_s1_rl

# 1. Install PyTorch matching your CUDA driver (12.4 or 12.8)
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install S1 RL & Skill-GRPO dependencies
pip install -r rl_s1/requirements.txt

# 3. Install the VisionCreator-S1 verl package in editable mode
pip uninstall -y verl || true
pip install --no-deps -e rl_s1

# 4. Quick offline verification (no GPU required)
python3 -c "
from verl.skills.skill_memory import SkillsOnlyMemory
mem = SkillsOnlyMemory('rl_s1/verl/skills/data/vision_agent_skills_tool1128.json', retrieval_mode='all_in_prompt')
print('Dual-Skills loaded OK! counts:', mem.get_skill_count())
"
```

---

## 3. Launch Skill-GRPO Training

Ensure your visual tool routers (`tools/start_multi_gpu_tools.sh`) and vLLM judge servers (`tools/start_vllm_server.sh`) are running and verified via `bash tools/check_services.sh`. Start the Ray cluster with proxies unset:

```bash
unset http_proxy https_proxy all_proxy
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265
# On worker nodes: ray start --address="<HEAD_IP>:6379"
```

### Full VisionCreator-S1 (Dual-Skills + 4-Phase Skill-GRPO)

```bash
RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./models/VisionCreator-R1-Stage2-SFT \
TRAIN_FILE=./datasets/VCR-RL/stage3_multitask/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage3_multitask/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST_IP>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST_IP>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
REFLECT_JUDGE_MODEL="Qwen3-VL-32B-Thinking" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
PLAN_JUDGE_MODEL="Qwen3-30B-A3B" \
NNODES=3 NGPUS_PER_NODE=8 \
bash rl_s1/scripts/train_s1_skill_grpo_full.sh
```

> During training, `rl_s1` copies the seed skill bank into `OUTPUT_DIR` (`working_skills_dir`) and updates the working copy in-place after each accepted S-step—the original seed JSON inside `rl_s1/verl/skills/data/` is never overwritten. Pass the evolved JSON from `OUTPUT_DIR` to `evaluation/vcr_bench/infer.py --skills-json` during evaluation.

### Paper Ablations (Table 1 & Table 4)

```bash
# Switch ABLATION_MODE among: skillrl_vg | agent_failure_only | dual_failure_only | skill_grpo_no_d | skill_grpo_full
ABLATION_MODE=skill_grpo_no_d \
RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./models/VisionCreator-R1-Stage2-SFT \
TRAIN_FILE=./datasets/VCR-RL/stage3_multitask/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage3_multitask/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST_IP>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST_IP>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
bash rl_s1/scripts/train_s1_ablation.sh
```

## 4. Merge Checkpoint to HuggingFace Format

```bash
bash rl_s1/scripts/merge_fsdp_to_hf.sh \
    ./rl_s1/checkpoints/s1_skill_grpo_full/<run_id>/global_step_70/actor \
    ./models/VisionCreator-S1
```
