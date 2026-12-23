# RPCO Reinforcement Learning (GRPO on `verl`)

This directory contains the clean `verl`-based multi-turn visual agent GRPO training framework used in **VisionCreator-R1**:
- **Stage 1 RL (Decouple)**: Single-image reflection optimization under reward set `W1 = {R_reflect, R_format, R_tool, R_result}` (`ENABLE_PLAN_REWARD=0`).
- **Stage 3 RL (Co-Optimize)**: Joint multi-task optimization starting from **`VisionCreator-R1-Stage2-SFT`** on single-image and multi-image queries under the full 5-dimensional reward `W3 = W1 ∪ {R_plan}` (`ENABLE_PLAN_REWARD=1`), with multi-turn rollout timeout protection (`enable_rollout_timeout=True`).

> **Workspace Path Convention**: All commands below assume you first clone and enter the repository root (`git clone https://github.com/Layjins/visioncreator.git && cd visioncreator`), placing downloaded models under `./models/` and datasets under `./datasets/`.
>
> **Compatibility with VisionCreator (UTPC, CVPR Findings 2026)**: The previous feed-forward **VisionCreator** model (four-tag UTPC without `<reflection>`) can also directly reuse this `sft/` + `rl/` training stack together with the [`tools/`](../tools/README.md) virtual generation environment (see [`prompts/README.md`](../prompts/README.md)).

---

## 1. Hardware & Software Requirements

### Recommended Hardware
- **Training Cluster**: 3 nodes x 8 GPUs (24 x 80 GB+ GPUs, e.g., H100/A100/H20) with `tensor_model_parallel_size=8` and `ulysses_sequence_parallel_size=8` for 32B multi-turn rollout (context up to 40,960 tokens).
  - For 1-node (8 GPUs) debugging/smaller-scale runs, override `NNODES=1 TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=4 ROLLOUT_N=4`.
- **External Service GPUs** (separate from training nodes):
  - Tool Servers (`Qwen-Image-Fast`): 4-8 GPUs (e.g., 4 GPUs for `text2image`, 4 GPUs for `image2image`).
  - VLM Reflection Judge (`Qwen3-VL-32B-Thinking`, vLLM): 4-8 GPUs.
  - LLM Plan Judge (Stage 3 only, e.g., `Qwen3-30B-A3B`, vLLM): 2-4 GPUs.

### Verified Software Stack (Isolated RL Environment)

> **Important**: Keep this **RL environment** (`verl` + `SGLang` + `Ray`) separate from the **SFT environment** (`ms-swift` + `Megatron-LM`).

| Component | Verified Version |
| :--- | :--- |
| Python | `3.10` |
| CUDA | `12.4` or `12.8` |
| PyTorch | `2.6.0+cu124` (with `sglang==0.5.3`) or `2.8.0+cu128` (with `sglang==0.5.5.post3`) |
| `transformers` | `4.57.0` - `4.57.1` |
| `ray[default]` | `2.50.0` |
| `sglang[all]` | `0.5.3` (or `0.5.5.post3`) |
| `flashinfer-python` | `0.4.0rc3` (for SGLang 0.5.3) or `0.5.2` (for SGLang 0.5.5.post3) |
| `flash-attn` | `2.7.4` - `2.8.2` |
| `pydantic` | `2.11.9` (`>=2.9`) |

---

## 2. Step-by-Step Installation

```bash
# 1. Create an isolated RL environment
conda create -n vcr1_rl python=3.10 -y
conda activate vcr1_rl

# 2. Install PyTorch (match your CUDA version)
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install RL & reward dependencies
cd rl
pip install -r requirements.txt

# 4. Install our customized verl package in editable mode (uninstall any upstream verl first)
pip uninstall -y verl || true
pip install --no-deps -e .
cd ..

# 5. Quick import verification (no GPU required)
python3 -c "
import verl, sglang, ray, openai, json_repair, regex
from verl.utils.reward_score import vision_agent_reward_reflect as r
print('RL env OK! Rule test:', r.tool_call_reward('user\n<tool_response>ok</tool_response>'))
"
```

---

## 3. Start External Services & Verify Connectivity

Before submitting any Ray RL job, start and verify the external services (see [`tools/README.md`](../tools/README.md)):

1. **Text-to-Image Router**: `http://<TOOL_HOST>:9022/text2image`
2. **Image-to-Image Router**: `http://<TOOL_HOST>:9033/image2image`
3. **VLM Reflection Judge** (`Qwen3-VL-32B-Thinking`, vLLM): `http://<VLM_HOST>:8000/v1`
4. **LLM Plan Judge** (Stage 3 only, e.g., `Qwen3-30B-A3B`, vLLM): `http://<PLAN_HOST>:8001/v1`

Verify all endpoints from the training head node:

```bash
T2I_HEALTH_URL="http://<TOOL_HOST>:9022/health" \
I2I_HEALTH_URL="http://<TOOL_HOST>:9033/health" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST>:8001/v1" \
bash tools/check_services.sh
```

> **Networking Tip**: Disable outbound HTTP proxies (`unset http_proxy https_proxy all_proxy`) on training nodes before starting Ray so workers can reach local/LAN tool and judge servers directly.

---

## 4. Launch Ray Cluster & Training

### 4.1 Start Ray Cluster
```bash
# On head node (Node 0)
unset http_proxy https_proxy all_proxy
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265

# On each worker node (Node 1, Node 2, ...)
unset http_proxy https_proxy all_proxy
ray start --address="<HEAD_IP>:6379"

# Confirm all GPUs are visible
ray status
```

### 4.2 RPCO Stage 1 RL (Single-Image Reflection Decoupling)
Uses `W1 = {R_reflect, R_format, R_tool, R_result}` (`ENABLE_PLAN_REWARD=0`):

```bash
RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./checkpoints/stage1_single_sft/iter_00000036_hf \
TRAIN_FILE=./datasets/VCR-RL/stage1_single/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage1_single/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST>:8000/v1" \
REFLECT_JUDGE_MODEL="Qwen3-VL-32B-Thinking" \
NNODES=3 NGPUS_PER_NODE=8 \
bash rl/scripts/train_stage1_single_rl.sh
```

### 4.3 RPCO Stage 3 RL (Multi-Task Co-Optimization from `VisionCreator-R1-Stage2-SFT`)
Uses full 5-dimensional reward `W3 = W1 ∪ {R_plan}` (`ENABLE_PLAN_REWARD=1`):

```bash
RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./models/VisionCreator-R1-Stage2-SFT \
TRAIN_FILE=./datasets/VCR-RL/stage3_multitask/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage3_multitask/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST>:8000/v1" \
REFLECT_JUDGE_MODEL="Qwen3-VL-32B-Thinking" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST>:8001/v1" \
PLAN_JUDGE_MODEL="Qwen3-30B-A3B" \
NNODES=3 NGPUS_PER_NODE=8 \
bash rl/scripts/train_stage3_rpco_rl.sh
```

> **Note on Ray Environment Propagation**: Both scripts automatically bundle all endpoint variables (`T2I_SERVER_URL`, `I2I_SERVER_URL`, `REFLECT_JUDGE_*`, `PLAN_JUDGE_*`, `ENABLE_PLAN_REWARD`) and optional NCCL variables (`NCCL_SOCKET_IFNAME`, `NCCL_IB_DISABLE`, `NCCL_IB_HCA`, etc.) into `--runtime-env-json` so every Ray worker receives the exact configuration.

### 4.4 Monitor Ray Job
```bash
ray job list --address="http://<HEAD_IP>:8265"
ray job logs <JOB_ID> --address="http://<HEAD_IP>:8265" --follow
```

---

## 5. Merge FSDP Checkpoint to HuggingFace Format

```bash
bash rl/scripts/merge_fsdp_to_hf.sh \
    ./rl/checkpoints/stage3_rpco_rl/<run_id>/global_step_130/actor \
    ./rl/checkpoints/stage3_rpco_rl/<run_id>/global_step_130/merged_hf_model
```
