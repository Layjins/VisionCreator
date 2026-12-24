# VisionCreator Series: Native Visual-Generation Agentic Models

<p align="center">
  <strong>VisionCreator-S1 (NeurIPS 2026) &nbsp;·&nbsp; VisionCreator-R1 (NeurIPS 2026) &nbsp;·&nbsp; VisionCreator (CVPR Findings 2026)</strong>
</p>

<p align="center">
  <a href="https://layjins.github.io/VisionCreator/s1/">VisionCreator-S1 Page</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2612.01112">S1 Paper</a> &nbsp;|&nbsp;
  <a href="https://layjins.github.io/VisionCreator/r1/">VisionCreator-R1 Page</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2603.08812">R1 Paper</a> &nbsp;|&nbsp;
  <a href="https://layjins.github.io/VisionCreator/">VisionCreator Page</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2603.02681">v1 Paper</a>
</p>

---

## News

- **[2026]** **VisionCreator-S1** (*Evolving Visual-Generation Agents via Skill-GRPO Optimization*) is accepted to **NeurIPS 2026**! Project page: https://layjins.github.io/VisionCreator/s1/ | Paper: https://arxiv.org/pdf/2612.01112
- **[2026]** **VisionCreator-R1** (*A Reflection-Enhanced Native Visual-Generation Agentic Model*) is accepted to **NeurIPS 2026**! Project page: https://layjins.github.io/VisionCreator/r1/ | Paper: https://arxiv.org/pdf/2603.08812
- **[2026]** **VisionCreator** (*A Native Visual-Generation Agentic Model with Understanding, Thinking, Planning and Creation*) is accepted to **CVPR Findings 2026**! Project page: https://layjins.github.io/VisionCreator/ | Paper: https://arxiv.org/pdf/2603.02681

---

## VisionCreator-S1 (NeurIPS 2026) — Dual-Skills & Skill-GRPO

> **VisionCreator-S1: Evolving Visual-Generation Agents via Skill-GRPO Optimization**
>
> Jinxiang Lai<sup>1*</sup>, Wenzhe Zhao<sup>2*</sup>, Hualei Zhang<sup>1*</sup>, Zexin Lu<sup>2</sup>, Jian Liu<sup>1</sup>, Jie Zhang<sup>1</sup>, Qinglin Lu<sup>2</sup>, Song Guo<sup>1&sect;</sup>
>
> <sup>1</sup>Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>Tencent

**VisionCreator-S1** extends VisionCreator-R1 to solve two practical RL bottlenecks—lack of cross-rollout experience accumulation and tool-induced reward noise from black-box visual generators—through two coupled innovations (implemented in an isolated `rl_s1/` module while sharing `sft/`, `tools/`, `prompts/`, and `evaluation/`):

- **Dual-Skills**: Co-evolves **agent-skills** (*self-reflection* on per-UTPCR-sub-block patterns: general skills, task-specific skills, common mistakes) alongside **tool-skills** (*world reflection* mapping each black-box tool's capability boundary to avoid tool mismatches at the source).
- **Skill-GRPO**: Casts joint optimization of continuous policy weights $\theta$ and discrete text skills $S=(S_{\text{agent}}, S_{\text{tool}})$ as nested block coordinate ascent, alternating GRPO updates on $\theta$ with a **four-phase textual-gradient S-step** on $S$:
  - **Phase A**: Direction-consistent textual gradient by contrasting top-$K$ high- and low-advantage trajectories in an 8-dim behavioral feature space.
  - **Phase B**: Structural cap ($K_{\max}$) and cosine semantic deduplication ($\delta_{\text{sim}}=0.85$).
  - **Phase C**: Lightweight validation **Eval Gate** with shrink/rollback ($\varepsilon=0.01$).
  - **Phase D**: Validation-failure supplement closing train-validation distribution shift.

<p align="center">
  <img src="assets/s1_framework.png" width="95%" alt="VisionCreator-S1 Dual-Skills and Skill-GRPO"/>
</p>

---

## VisionCreator-R1 (NeurIPS 2026) — UTPCR & RPCO

> **VisionCreator-R1: A Reflection-Enhanced Native Visual-Generation Agentic Model**
>
> Jinxiang Lai<sup>1*</sup>, Wenzhe Zhao<sup>2*</sup>, Zexin Lu<sup>2*</sup>, Hualei Zhang<sup>1</sup>, Qinyu Yang<sup>2</sup>, Rongwei Quan<sup>2</sup>, Zhimin Li<sup>2</sup>, Shuai Shao<sup>2</sup>, Song Guo<sup>1&sect;</sup>, Qinglin Lu<sup>2</sup>
>
> <sup>1</sup>Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>Tencent Hunyuan

**VisionCreator-R1** introduces explicit, trainable visual reflection in a native **UTPCR** (**U**nderstanding -- **T**hinking -- **P**lanning -- **C**reation -- **R**eflection) closed loop, uncovers a structural **reflection-plan gradient-variance asymmetry** in multi-image GRPO, and trains the agent via **Reflection-Plan Co-Optimization (RPCO)** under the **Decouple-then-Fuse** paradigm:

1. **Stage 1 (Decouple)**: Isolate reflection learning in low-noise single-image tasks (`Bootstrap SFT` + `GRPO` with $W_1 = \{R_{\text{reflect}}, R_{\text{format}}, R_{\text{tool}}, R_{\text{result}}\}$) to obtain **Strong-Reflection**.
2. **Stage 2 (Fuse)**: Run **Advantage-Complementary SFT** on **VCR-SFT** (combining reflection-strong single-image trajectories and planning-strong multi-image trajectories filtered by $R_{\text{plan}}=R_{\text{format}}=R_{\text{tool}}=1$).
3. **Stage 3 (Co-Optimize)**: Jointly fine-tune planning and reflection on **VCR-RL** via multi-task GRPO under $W_3 = W_1 \cup \{R_{\text{plan}}\}$.

<p align="center">
  <img src="assets/framework.png" width="95%" alt="VisionCreator-R1 Framework and RPCO Paradigm"/>
</p>

---

## VisionCreator (CVPR Findings 2026) — UTPC, PST & VRL

> **VisionCreator: A Native Visual-Generation Agentic Model with Understanding, Thinking, Planning and Creation**
>
> Jinxiang Lai<sup>1*</sup>, Zexin Lu<sup>2*</sup>, Jiajun He<sup>2</sup>, Rongwei Quan<sup>2</sup>, Wenzhe Zhao<sup>2</sup>, Qinyu Yang<sup>2</sup>, Qi Chen<sup>2</sup>, Qin Lin<sup>2&dagger;</sup>, Chuyue Li<sup>2</sup>, Tao Gao<sup>2</sup>, Yuhao Shan<sup>2</sup>, Shuai Shao<sup>2</sup>, Song Guo<sup>1&sect;</sup>, Qinglin Lu<sup>2&dagger;</sup>
>
> <sup>1</sup>Hong Kong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>Tencent Hunyuan

**VisionCreator** establishes the native visual-generation agentic paradigm that unifies **Understanding, Thinking, Planning, and Creation (UTPC)** within a single end-to-end learnable framework:

- **VisGenData-4k via Metacognition-Based VisionAgent**: Constructs high-quality multi-step creation trajectories with explicit UTPC structures across diverse image and video workflows.
- **Progressive Specialization Training (PST)**: Two-stage SFT that first builds general understanding and thinking, then specializes in long-horizon planning and tool creation to mitigate catastrophic forgetting.
- **Virtual Reinforcement Learning (VRL) in VisGenEnv**: Performs scalable RL inside a 36-tool high-fidelity virtual environment using **LtrReward** with formal sim-to-real guarantees, and evaluates standardized multi-step creation on **VisGenBench**.
- **Unified Codebase Compatibility**: The training, tool serving, and evaluation pipelines of VisionCreator (four-stage UTPC without explicit `<reflection>`) can directly reuse the shared [`sft/`](sft/README.md), [`rl/`](rl/README.md), [`tools/`](tools/README.md), and [`evaluation/`](evaluation/README.md) stack in this repository (see [`prompts/README.md`](prompts/README.md)).

<p align="center">
  <img src="static/images/framework.jpg" width="95%" alt="VisionCreator UTPC Framework, PST and VRL"/>
</p>

---

## Model & Dataset Release

> We publicly release the shared **RPCO Stage 2 Advantage-Complementary SFT checkpoint** (`VisionCreator-R1-Stage2-SFT`, which serves as the RL initialization for both VisionCreator-R1 Stage 3 and VisionCreator-S1 Skill-GRPO) together with all three datasets (**VCR-SFT**, **VCR-RL**, **VCR-Bench**). Links below will be populated upon HuggingFace Hub upload.

| Artifact | Description | Link |
| :--- | :--- | :--- |
| **VisionCreator-R1-Stage2-SFT** | Shared RPCO Stage 2 SFT checkpoint (`Qwen3-VL-32B-Thinking`, `bfloat16`) — RL starting point for both R1 Stage 3 & S1 | Coming Soon (HuggingFace) |
| **VCR-SFT** | 2,212 filtered UTPCR SFT trajectories + 8,367 companion images (`ms-swift` JSONL) | Coming Soon (HuggingFace) |
| **VCR-RL** | 2,570 single-image & multi-image queries with visual checkpoints (`verl` Parquet) | Coming Soon (HuggingFace) |
| **VCR-Bench** | 1,230 evaluation tasks (Single-Img 630 / Multi-Img 300 / Img2Img 300 + 260 reference images) | Coming Soon (HuggingFace) |

---

## Repository Structure

`rl/` (VisionCreator-R1) and `rl_s1/` (VisionCreator-S1) are kept **strictly isolated** while sharing `sft/`, `tools/`, `prompts/`, `data_pipeline/`, and `evaluation/`:

```text
VisionCreator/
├── assets/                     # Paper figures (s1_framework.png, framework.png, motivation.png, dataset*.png)
├── prompts/                    # Shared UTPCR system prompts (R1: utpcr_*_v2/v3/v5/v7.md; S1: utpcr_s1_v9.md)
├── sft/                        # Shared SFT (ms-swift + Megatron-LM patch & Stage 1/2 scripts)
│   ├── README.md               # Detailed SFT environment setup & training guide
│   ├── patches/ms_swift_20251017.patch
│   └── scripts/{train_stage1_single_sft.sh, train_stage2_rpco_sft.sh, convert_mcore_hf.sh}
├── rl/                         # [Isolated] VisionCreator-R1 RL (clean verl + 5-dim RPCO GRPO)
│   ├── README.md
│   ├── requirements.txt
│   ├── verl/                   # Core R1 verl + vision_agent_reward_reflect.py + rollout timeout guard
│   ├── configs/
│   └── scripts/{train_stage1_single_rl.sh, train_stage3_rpco_rl.sh, merge_fsdp_to_hf.sh}
├── rl_s1/                      # [Isolated] VisionCreator-S1 RL (verl + Dual-Skills + 4-Phase Skill-GRPO)
│   ├── README.md               # Detailed S1 environment setup, Dual-Skills & ablation guide
│   ├── requirements.txt
│   ├── verl/
│   │   ├── skills/             # skill_memory.py, skill_updater.py, seed banks (naive / agent / dual)
│   │   ├── trainer/ppo/ray_trainer.py           # Outer SkillUpdate-Train-Eval loop + Phase C gate
│   │   └── workers/rollout/sglang_rollout/      # Dynamic skill retrieval & hot-reload
│   ├── configs/
│   └── scripts/{train_s1_skill_grpo_full.sh, train_s1_ablation.sh, merge_fsdp_to_hf.sh}
├── tools/                      # Shared Qwen-Image-Fast (Qwen-Image-Edit-2509-Lightning) & vLLM servers
│   ├── README.md / requirements.txt
│   └── {diffusers_text2image_api.py, diffusers_image2image_api.py, router_server.py, start_multi_gpu_tools.sh, start_vllm_server.sh, check_services.sh}
├── data_pipeline/              # Shared VCR-SFT filtering/conversion & VCR-RL Parquet builder
├── evaluation/                 # Shared VCR-Bench inference (supports R1 & S1 --skills-json), Gemini2.5Pro scoring & U/G/O analysis
├── s1/                         # VisionCreator-S1 Project Page (https://layjins.github.io/VisionCreator/s1/)
├── r1/                         # VisionCreator-R1 Project Page (https://layjins.github.io/VisionCreator/r1/)
├── index.html                  # VisionCreator (v1) Project Page (https://layjins.github.io/VisionCreator/)
├── static/                     # Project Pages styles, scripts, PDFs, and web-optimized figures
└── LICENSE                     # Apache-2.0 License
```

---

## Environments Overview (Recommended Isolation)

| Environment | Purpose | Core Stack | Detailed Guide |
| :--- | :--- | :--- | :--- |
| `vcr1_sft` | Shared SFT (Stage 1 & 2) + MCore/HF export | Python 3.10, PyTorch 2.6+, `flash-attn==2.8.2`, `Megatron-LM core_r0.13.0` (`73a28a107`), `ms-swift` (`0b936607` + patch) | [`sft/README.md`](sft/README.md) |
| `vcr1_rl` | VisionCreator-R1 GRPO (`rl/`) | Python 3.10, PyTorch 2.6/2.8, `transformers==4.57.0`, `ray==2.50.0`, `sglang==0.5.3`, `pip install --no-deps -e rl` | [`rl/README.md`](rl/README.md) |
| `vcr1_s1_rl` | VisionCreator-S1 Skill-GRPO (`rl_s1/`) | Same core stack as `vcr1_rl` + `sentence-transformers>=2.2.0`, `pip install --no-deps -e rl_s1` | [`rl_s1/README.md`](rl_s1/README.md) |
| `vcr1_tools` | `Qwen-Image-Fast` T2I / I2I services | Python 3.10, PyTorch 2.6+, latest `diffusers`, `tools/requirements.txt` | [`tools/README.md`](tools/README.md) |
| `vcr1_vllm` | Judge VLM / Plan LLM / Agent serving | Python 3.10, `vllm>=0.11.0`, `qwen-vl-utils` | [`tools/README.md`](tools/README.md) |
| `vcr1_eval` | VCR-Bench inference (R1 & S1), scoring & data pipeline | Python 3.10, `evaluation/requirements.txt` | [`evaluation/README.md`](evaluation/README.md) |

---

## End-to-End Reproduction Guide

First, clone this repository and enter the workspace root:

```bash
git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator
```

### Step 1: Launch Visual Tool Servers & vLLM Judges (Shared by R1 & S1)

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

# 3) Health check
T2I_HEALTH_URL="http://<TOOL_HOST_IP>:9022/health" \
I2I_HEALTH_URL="http://<TOOL_HOST_IP>:9033/health" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
bash tools/check_services.sh
```

### Step 2A: Train VisionCreator-S1 (Dual-Skills + Skill-GRPO in `rl_s1/`)

```bash
# On Ray head node (in vcr1_s1_rl env, with proxies unset)
unset http_proxy https_proxy all_proxy
ray start --head --dashboard-host=0.0.0.0 --dashboard-port=8265

RAY_ADDRESS="http://<HEAD_IP>:8265" \
MODEL_PATH=./models/VisionCreator-R1-Stage2-SFT \
TRAIN_FILE=./datasets/VCR-RL/stage3_multitask/train.parquet \
VAL_FILE=./datasets/VCR-RL/stage3_multitask/test.parquet \
T2I_SERVER_URL="http://<TOOL_HOST_IP>:9022/text2image" \
I2I_SERVER_URL="http://<TOOL_HOST_IP>:9033/image2image" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
NNODES=3 NGPUS_PER_NODE=8 \
bash rl_s1/scripts/train_s1_skill_grpo_full.sh

# Merge FSDP checkpoint -> HuggingFace format
bash rl_s1/scripts/merge_fsdp_to_hf.sh \
    ./rl_s1/checkpoints/s1_skill_grpo_full/<run_id>/global_step_70/actor \
    ./models/VisionCreator-S1
```

See [`rl_s1/README.md`](rl_s1/README.md) for all ablation presets (`skillrl_vg`, `agent_failure_only`, `dual_failure_only`, `skill_grpo_no_d`, `skill_grpo_full`).

### Step 2B: Train VisionCreator-R1 (RPCO GRPO in `rl/`)

```bash
# On Ray head node (in vcr1_rl env, with proxies unset)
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

bash rl/scripts/merge_fsdp_to_hf.sh \
    ./rl/checkpoints/stage3_rpco_rl/<run_id>/global_step_130/actor \
    ./models/VisionCreator-R1
```

For full 3-stage SFT -> RL reproduction from scratch, refer to [`sft/README.md`](sft/README.md) and [`rl/README.md`](rl/README.md).

### Step 3: Evaluate on VCR-Bench (Gemini2.5Pro Judge)

```bash
# 1. Serve VisionCreator-S1 (or VisionCreator-R1) via vLLM
MODEL_PATH=./models/VisionCreator-S1 SERVED_MODEL_NAME=VisionCreator-S1 PORT=8000 TP_SIZE=8 \
bash tools/start_vllm_server.sh

# 2. Run multi-turn inference (add --skills-json for VisionCreator-S1; omit it for VisionCreator-R1)
python3 evaluation/vcr_bench/infer.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --system-prompt prompts/utpcr_s1_v9.md \
    --skills-json rl_s1/verl/skills/data/vision_agent_skills_tool1128.json \
    --skill-retrieval-mode model_judge \
    --model-name VisionCreator-S1 \
    --api-base http://127.0.0.1:8000/v1 \
    --t2i-url http://<TOOL_HOST_IP>:9022/text2image \
    --i2i-url http://<TOOL_HOST_IP>:9033/image2image \
    --output-dir ./eval_outputs/vcr_s1_multi

# 3. Evaluate final images with Gemini2.5Pro judge
export GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
python3 evaluation/vcr_bench/eval_score.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --traj-dir ./eval_outputs/vcr_s1_multi \
    --output-json ./eval_outputs/vcr_s1_multi_scores.json

# 4. Compute U/G/O reflection percentages and Plan Score
python3 evaluation/vcr_bench/analyse_trajectory.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --traj-dir ./eval_outputs/vcr_s1_multi \
    --output-json ./eval_outputs/vcr_s1_multi_traj_analysis.json
```

---

## Main Results on VCR-Bench (Gemini2.5Pro Judge)

| Model | Single-Img | Multi-Img | Img2Img |
| :--- | :---: | :---: | :---: |
| Qwen-Image-Fast | 0.505 | 0.480 | 0.672 |
| Qwen3-VL-32B | 0.500 | 0.601 | 0.806 |
| Gemini2.5Pro | 0.515 | 0.649 | 0.816 |
| VisionCreator-R1 (NeurIPS 2026) | 0.532 | 0.700 | 0.836 |
| **VisionCreator-S1 (NeurIPS 2026, Full Skill-GRPO)** | **0.560** | **0.725** | **0.860** |

---

## Citation

If you find **VisionCreator-S1**, **VisionCreator-R1**, or **VisionCreator** useful in your research, please consider citing:

```bibtex
@inproceedings{lai2026visioncreators1,
  title     = {VisionCreator-S1: Evolving Visual-Generation Agents via Skill-GRPO Optimization},
  author    = {Lai, Jinxiang and Zhao, Wenzhe and Zhang, Hualei and Lu, Zexin and Liu, Jian and Zhang, Jie and Lu, Qinglin and Guo, Song},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}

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
