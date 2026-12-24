# VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model

<p align="center">
  <strong>NeurIPS 2026</strong>
</p>

<p align="center">
  Jinxiang Lai<sup>1*</sup>, Wenzhe Zhao<sup>2*</sup>, Zexin Lu<sup>2*</sup>, Hualei Zhang<sup>1</sup>, Qinyu Yang<sup>2</sup>,<br/>
  Rongwei Quan<sup>2</sup>, Zhimin Li<sup>2</sup>, Shuai Shao<sup>2</sup>, Song Guo<sup>1&sect;</sup>, Qinglin Lu<sup>2</sup><br/>
  <sup>1</sup>Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>Tencent Hunyuan
</p>

---

## News

- *Official repository for the **VisionCreator** series of native visual-generation agentic models (upcoming updates such as **VisionCreator-S1** will also be released here).*
- **[2026]** **VisionCreator-R1** is accepted to **NeurIPS 2026**! Project page: https://layjins.github.io/VisionCreator/r1/ | Paper: [PDF](https://layjins.github.io/VisionCreator/static/pdfs/VisionCreator-R1.pdf)
- **[2026]** **VisionCreator** is accepted to **CVPR Findings 2026**! Project page: https://layjins.github.io/VisionCreator/ | Paper: https://arxiv.org/pdf/2603.02681

---

## Overview

**VisionCreator-R1** is a native visual generation agent with explicit, trainable visual reflection, trained with our **Reflection-Plan Co-Optimization (RPCO)** methodology under the **Decouple-then-Fuse** paradigm.

- **UTPCR Agentic Loop**: Extends feed-forward visual generation agents into a closed loop of **U**nderstanding -- **T**hinking -- **P**lanning -- **C**reation -- **R**eflection, allowing the agent to inspect intermediate generated images and trigger targeted editing or regeneration.
- **Reflection-Plan Variance Asymmetry**: In multi-image GRPO, deterministic plan rewards have near-zero environmental variance while stochastic reflection rewards depend on downstream diffusion outputs, collapsing the signal-to-noise ratio (SNR) under naive direct transfer.
- **RPCO (Decouple-then-Fuse)**:
  1. **Stage 1 (Decouple)**: Learn reflection in a low-noise single-image environment via Bootstrap SFT + GRPO (`W1 = {R_reflect, R_format, R_tool, R_result}`), producing the **Strong-Reflection** model.
  2. **Stage 2 (Fuse)**: Perform **Advantage-Complementary SFT** on **VCR-SFT**, combining reflection-strong single-image trajectories (from Strong-Reflection) and planning-strong multi-image trajectories (from Gemini2.5Pro), strictly filtered by `R_plan = R_format = R_tool = 1`.
  3. **Stage 3 (Co-Optimize)**: Jointly fine-tune planning and reflection on **VCR-RL** (single-image + multi-image queries) via multi-task GRPO under the full 5-dimensional reward `W3 = W1 ∪ {R_plan}`.

<p align="center">
  <img src="assets/framework.png" width="95%" alt="VisionCreator-R1 Framework and RPCO Paradigm"/>
</p>

---

## Model & Dataset Release

> We publicly release the **RPCO Stage 2 Advantage-Complementary SFT checkpoint** together with all three datasets (**VCR-SFT**, **VCR-RL**, **VCR-Bench**). Users can either directly start **RPCO Stage 3 multi-task GRPO** from `VisionCreator-R1-Stage2-SFT` or reproduce the full 3-stage RPCO pipeline from scratch. Links below will be populated upon HuggingFace Hub upload.

| Artifact | Description | Link |
| :--- | :--- | :--- |
| **VisionCreator-R1-Stage2-SFT** | RPCO Stage 2 Advantage-Complementary SFT checkpoint (`Qwen3-VL-32B-Thinking`, `bfloat16`) | Coming Soon (HuggingFace) |
| **VCR-SFT** | 2,212 filtered UTPCR SFT trajectories + 8,367 companion images (`ms-swift` JSONL) | Coming Soon (HuggingFace) |
| **VCR-RL** | 2,570 single-image & multi-image queries with visual checkpoints (`verl` Parquet) | Coming Soon (HuggingFace) |
| **VCR-Bench** | 1,230 evaluation tasks (Single-Img 630 / Multi-Img 300 / Img2Img 300 + 260 reference images) | Coming Soon (HuggingFace) |

---

## Repository Structure

```text
VisionCreator/
├── assets/                     # VisionCreator-R1 paper figures (framework, motivation, dataset statistics)
├── prompts/                    # UTPCR five-tag system prompts (single-image / multi-image / eval)
├── sft/                        # RPCO Stage 1 & Stage 2 SFT (ms-swift + Megatron-LM patch & scripts)
│   ├── README.md               # Detailed SFT environment setup & training guide
│   ├── patches/
│   │   └── ms_swift_20251017.patch
│   └── scripts/
│       ├── train_stage1_single_sft.sh
│       ├── train_stage2_rpco_sft.sh
│       └── convert_mcore_hf.sh
├── rl/                         # RPCO Stage 1 & Stage 3 GRPO RL (clean verl + 5-dim reward)
│   ├── README.md               # Detailed RL environment setup, Ray & GRPO guide
│   ├── requirements.txt
│   ├── verl/
│   │   ├── utils/reward_score/vision_agent_reward_reflect.py
│   │   ├── utils/reward_score/plan_estimate_reward_e64.py
│   │   ├── tools/sandbox_{text2image,image2image}_tools.py
│   │   └── workers/rollout/sglang_rollout/sglang_rollout.py
│   ├── configs/
│   └── scripts/
│       ├── train_stage1_single_rl.sh
│       ├── train_stage3_rpco_rl.sh
│       └── merge_fsdp_to_hf.sh
├── tools/                      # Qwen-Image-Fast (Qwen-Image-Edit-2509-Lightning) & vLLM servers
│   ├── README.md
│   ├── requirements.txt
│   ├── diffusers_text2image_api.py
│   ├── diffusers_image2image_api.py
│   ├── router_server.py
│   ├── start_multi_gpu_tools.sh
│   ├── start_vllm_server.sh
│   └── check_services.sh
├── data_pipeline/              # VCR-SFT trajectory filtering/conversion & VCR-RL Parquet builder
│   ├── README.md
│   ├── trajectory_filter/
│   ├── convert_to_swift/       # filter_to_swift.sh, validate_sft_jsonl.py, convert_json_to_jsonl.py
│   ├── query_gen/
│   └── convert_to_verl_parquet.py
├── evaluation/                 # VCR-Bench inference, Gemini2.5Pro scoring & U/G/O trajectory analysis
│   ├── README.md
│   ├── requirements.txt
│   └── vcr_bench/
│       ├── infer.py
│       ├── eval_score.py
│       └── analyse_trajectory.py
├── r1/                         # VisionCreator-R1 Project Page (https://layjins.github.io/VisionCreator/r1/)
├── index.html                  # VisionCreator (v1) Project Page (https://layjins.github.io/VisionCreator/)
├── static/                     # Project Pages styles, scripts, PDFs, and visual figures
└── LICENSE                     # Apache-2.0 License
```

---

## Environments Overview (Recommended Isolation)

Because SFT (`ms-swift` + `Megatron-LM`), RL (`verl` + `SGLang` + `Ray`), and Tool/Eval services have distinct dependency pins, we strongly recommend creating **separate Conda environments** as summarized below:

| Environment | Purpose | Core Stack | Detailed Guide |
| :--- | :--- | :--- | :--- |
| `vcr1_sft` | RPCO Stage 1 & 2 SFT + MCore/HF export | Python 3.10, PyTorch 2.6+, `flash-attn==2.8.2`, `Megatron-LM core_r0.13.0` (`73a28a107`), `ms-swift` (`0b936607` + patch) | [`sft/README.md`](sft/README.md) |
| `vcr1_rl` | RPCO Stage 1 & 3 Multi-Turn GRPO | Python 3.10, PyTorch 2.6/2.8, `transformers==4.57.0`, `ray==2.50.0`, `sglang==0.5.3` (or `0.5.5.post3`), `rl/requirements.txt` + `pip install --no-deps -e rl/` | [`rl/README.md`](rl/README.md) |
| `vcr1_tools` | `Qwen-Image-Fast` T2I / I2I services | Python 3.10, PyTorch 2.6+, latest `diffusers`, `tools/requirements.txt` | [`tools/README.md`](tools/README.md) |
| `vcr1_vllm` | Judge VLM / Plan LLM / Agent serving | Python 3.10, `vllm>=0.11.0`, `qwen-vl-utils` | [`tools/README.md`](tools/README.md) |
| `vcr1_eval` | VCR-Bench inference, scoring & data pipeline | Python 3.10, `evaluation/requirements.txt` | [`evaluation/README.md`](evaluation/README.md) |

---

## End-to-End Reproduction Guide

First, clone this repository and enter the workspace root (all commands below assume your working directory is `VisionCreator/`):

```bash
git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator
```

### Step 1: Launch Visual Tool Servers & vLLM Judges

Download `Qwen-Image`, `Qwen-Image-Edit-2509`, `Qwen-Image-Lightning`, `Qwen3-VL-32B-Thinking`, and `Qwen3-30B-A3B` into `./models/` (see [`tools/README.md`](tools/README.md)), then launch:

```bash
# 1) Tool servers (in vcr1_tools env; set HOST_IP to an IP reachable by training/eval nodes)
MODE=text2image GPU_IDS="0 1 2 3" HOST_IP=<TOOL_HOST_IP> \
MODEL_DIR=./models/Qwen-Image \
LORA_PATH=./models/Qwen-Image-Lightning/Qwen-Image-Lightning-4steps-V1.0.safetensors \
bash tools/start_multi_gpu_tools.sh

MODE=image2image GPU_IDS="4 5 6 7" HOST_IP=<TOOL_HOST_IP> \
MODEL_DIR=./models/Qwen-Image-Edit-2509 \
LORA_PATH=./models/Qwen-Image-Lightning/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors \
bash tools/start_multi_gpu_tools.sh

# 2) RL Judges (in vcr1_vllm env)
MODEL_PATH=./models/Qwen3-VL-32B-Thinking SERVED_MODEL_NAME=Qwen3-VL-32B-Thinking PORT=8000 TP_SIZE=8 \
bash tools/start_vllm_server.sh

MODEL_PATH=./models/Qwen3-30B-A3B SERVED_MODEL_NAME=Qwen3-30B-A3B PORT=8001 TP_SIZE=4 \
bash tools/start_vllm_server.sh

# 3) Verify all services are healthy before training
T2I_HEALTH_URL="http://<TOOL_HOST_IP>:9022/health" \
I2I_HEALTH_URL="http://<TOOL_HOST_IP>:9033/health" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
bash tools/check_services.sh
```

### Step 2 (Fast Path): Reproduce RPCO Stage 3 RL Directly from `VisionCreator-R1-Stage2-SFT`

If you download our released `VisionCreator-R1-Stage2-SFT` checkpoint (e.g., to `./models/VisionCreator-R1-Stage2-SFT`) and `VCR-RL` dataset (e.g., to `./datasets/VCR-RL`):

```bash
# On Ray head node (in vcr1_rl env, with proxies unset)
unset http_proxy https_proxy all_proxy
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265
# On worker nodes: ray start --address="<HEAD_IP>:6379"

RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./models/VisionCreator-R1-Stage2-SFT \
TRAIN_FILE=./datasets/VCR-RL/stage3_multitask/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage3_multitask/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST_IP>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST_IP>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
NNODES=3 NGPUS_PER_NODE=8 \
bash rl/scripts/train_stage3_rpco_rl.sh

# Merge the trained FSDP checkpoint into HuggingFace format
bash rl/scripts/merge_fsdp_to_hf.sh \
    ./rl/checkpoints/stage3_rpco_rl/<run_id>/global_step_130/actor \
    ./models/VisionCreator-R1
```

### Step 2 (Full Path from Scratch): RPCO Stage 1 -> Stage 2 -> Stage 3

1. **Stage 1 Bootstrap SFT**: Run `sft/scripts/train_stage1_single_sft.sh` on `./datasets/VCR-SFT/stage1_single_coldstart.jsonl` and convert MCore -> HF via `sft/scripts/convert_mcore_hf.sh`.
2. **Stage 1 Single-Image RL**: Run `rl/scripts/train_stage1_single_rl.sh` (`ENABLE_PLAN_REWARD=0`) on `./datasets/VCR-RL/stage1_single/` to obtain **Strong-Reflection**, then merge via `rl/scripts/merge_fsdp_to_hf.sh`.
3. **Stage 2 Advantage-Complementary SFT**: Run `sft/scripts/train_stage2_rpco_sft.sh` on `./datasets/VCR-SFT` (`stage2_*.jsonl`, after running `data_pipeline/convert_to_swift/validate_sft_jsonl.py` on `stage2_single_mm.jsonl`), then convert MCore -> HF.
4. **Stage 3 Multi-Task Co-Optimization RL**: Run `rl/scripts/train_stage3_rpco_rl.sh` (`ENABLE_PLAN_REWARD=1`) on `./datasets/VCR-RL/stage3_multitask/` and merge into HuggingFace format.

### Step 3: Evaluate on VCR-Bench (Gemini2.5Pro Judge)

Assuming `VCR-Bench` is downloaded to `./datasets/VCR-Bench`:

```bash
# 1. Serve your trained VisionCreator-R1 (or VisionCreator-R1-Stage2-SFT) via vLLM
MODEL_PATH=./models/VisionCreator-R1 SERVED_MODEL_NAME=VisionCreator-R1 PORT=8000 TP_SIZE=8 \
bash tools/start_vllm_server.sh

# 2. Run multi-turn UTPCR agent inference (in vcr1_eval env)
python3 evaluation/vcr_bench/infer.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --system-prompt prompts/utpcr_eval_v7.md \
    --model-name VisionCreator-R1 \
    --api-base http://127.0.0.1:8000/v1 \
    --t2i-url http://<TOOL_HOST_IP>:9022/text2image \
    --i2i-url http://<TOOL_HOST_IP>:9033/image2image \
    --output-dir ./eval_outputs/vcr_r1_multi

# 3. Evaluate final images with Gemini2.5Pro judge
export GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
python3 evaluation/vcr_bench/eval_score.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --traj-dir ./eval_outputs/vcr_r1_multi \
    --output-json ./eval_outputs/vcr_r1_multi_scores.json

# 4. Compute U/G/O reflection percentages and Plan Score
python3 evaluation/vcr_bench/analyse_trajectory.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --traj-dir ./eval_outputs/vcr_r1_multi \
    --output-json ./eval_outputs/vcr_r1_multi_traj_analysis.json
```

---

## Main Results on VCR-Bench (Gemini2.5Pro Judge)

| Model | Single-Img | Multi-Img | Img2Img |
| :--- | :---: | :---: | :---: |
| Qwen-Image-Fast | 0.505 | 0.480 | 0.672 |
| Qwen3-VL-32B | 0.500 | 0.601 | 0.806 |
| Gemini2.5Pro | 0.515 | 0.649 | 0.816 |
| **VisionCreator-R1 (Ours)** | **0.532** | **0.700** | **0.836** |

---

## Previous Version: VisionCreator (CVPR Findings 2026)

> **VisionCreator: A Native Visual-Generation Agentic Model with Understanding, Thinking, Planning and Creation**
>
> Jinxiang Lai, Zexin Lu, Jiajun He, Rongwei Quan, Wenzhe Zhao, Qinyu Yang, Qi Chen, Qin Lin,
> Chuyue Li, Tao Gao, Yuhao Shan, Shuai Shao, Song Guo, Qinglin Lu.
>
> *Tencent Hunyuan × The Hong Kong University of Science and Technology.*
>
> **CVPR Findings 2026.**

- **Project page**: https://layjins.github.io/visioncreator/
- **Paper (arXiv)**: https://arxiv.org/pdf/2603.02681

VisionCreator is a *native* visual-generation agentic model that unifies **Understanding, Thinking, Planning, and Creation (UTPC)** capabilities within an end-to-end learnable framework, trained via **Progressive Specialization Training (PST)** and **Virtual Reinforcement Learning (VRL)** inside a high-fidelity virtual environment **VisGenEnv**.

**Unified Codebase Compatibility**: The training, tool serving, and evaluation pipelines of the previous **VisionCreator** (four-stage UTPC without explicit `<reflection>`) can directly reference and reuse the unified [`sft/`](sft/README.md), [`rl/`](rl/README.md), [`tools/`](tools/README.md), and [`evaluation/`](evaluation/README.md) stack in this repository (see [`prompts/README.md`](prompts/README.md) and [`rl/README.md`](rl/README.md) for configuring UTPC trajectories and rewards).

---

## Citation

If you find **VisionCreator-R1** or **VisionCreator** useful in your research, please consider citing:

```bibtex
@inproceedings{lai2026visioncreatorr1,
  title     = {VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model},
  author    = {Lai, Jinxiang and Zhao, Wenzhe and Lu, Zexin and Zhang, Hualei and Yang, Qinyu and Quan, Rongwei and Li, Zhimin and Shao, Shuai and Guo, Song and Lu, Qinglin},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}

@inproceedings{lai2026visioncreator,
  title     = {VisionCreator: A Native Visual-Generation Agentic Model with Understanding, Thinking, Planning and Creation},
  author    = {Lai, Jinxiang and Lu, Zexin and He, Jiajun and Quan, Rongwei and Zhao, Wenzhe and Yang, Qinyu and Chen, Qi and Lin, Qin and Li, Chuyue and Gao, Tao and Shan, Yuhao and Shao, Shuai and Guo, Song and Lu, Qinglin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings},
  year      = {2026}
}
```

## Acknowledgements

This codebase builds upon [verl](https://github.com/volcengine/verl), [ms-swift](https://github.com/modelscope/ms-swift), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning).
