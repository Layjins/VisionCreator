# VCR-Bench Evaluation Suite (Gemini2.5Pro Judge)

This directory provides the end-to-end inference, automatic checkpoint scoring (using **Gemini2.5Pro** as the VLM judge), and trajectory-level Reflection (`Under / Good / Over-Reflection`) & Plan Score analysis pipeline for **VCR-Bench** (`single_img` 630 / `multi_img` 300 / `img2img` 300).

> **Workspace Path Convention**: All commands below assume you run from the repository root (`git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator`) with `VCR-Bench` placed under `./datasets/VCR-Bench/`.

---

## 1. Environment Installation

```bash
conda create -n vcr1_eval python=3.10 -y
conda activate vcr1_eval
pip install -r evaluation/requirements.txt
```

---

## 2. Prerequisites

1. Download **VCR-Bench** from HuggingFace (`single_img/test.parquet`, `multi_img/test.parquet`, `img2img/test.parquet`, and `img2img/images/`).
2. Ensure the tool routers (`tools/start_multi_gpu_tools.sh`) and target agent vLLM server (`tools/start_vllm_server.sh`) are running and pass `bash tools/check_services.sh`.
3. Prepare a valid `GEMINI_API_KEY` (via Google AI Studio OpenAI-compatible endpoint or any OpenAI-compatible Gemini2.5Pro gateway).

---

## 3. Step 1: Multi-Turn UTPCR Agent Inference

`infer.py` supports resuming interrupted runs (existing `<md5>.json` trajectories are skipped) and automatically encodes local `images/<filename>` reference images in `VCR-Bench/img2img/` as data URIs when invoking remote `image2image_tool` servers.

```bash
# Quick 5-sample smoke test first (--limit 5)
python3 evaluation/vcr_bench/infer.py \
    --benchmark ./datasets/VCR-Bench/single_img/test.parquet \
    --system-prompt prompts/utpcr_eval_v7.md \
    --model-name VisionCreator-R1-Stage2-SFT \
    --api-base http://127.0.0.1:8000/v1 \
    --api-key EMPTY \
    --t2i-url http://127.0.0.1:9022/text2image \
    --i2i-url http://127.0.0.1:9033/image2image \
    --output-dir ./eval_outputs/smoke_single \
    --limit 5

# Full evaluation across all three VCR-Bench subsets (VisionCreator-R1)
for SPLIT in single_img multi_img img2img; do
    python3 evaluation/vcr_bench/infer.py \
        --benchmark ./datasets/VCR-Bench/${SPLIT}/test.parquet \
        --system-prompt prompts/utpcr_eval_v7.md \
        --model-name VisionCreator-R1 \
        --api-base http://127.0.0.1:8000/v1 \
        --api-key EMPTY \
        --t2i-url http://127.0.0.1:9022/text2image \
        --i2i-url http://127.0.0.1:9033/image2image \
        --output-dir ./eval_outputs/vcr_r1_${SPLIT} \
        --max-workers 4
done

# VisionCreator-S1 evaluation with Dual-Skills injection (supports both evolved S1 skills and training-free ablation)
for SPLIT in single_img multi_img img2img; do
    python3 evaluation/vcr_bench/infer.py \
        --benchmark ./datasets/VCR-Bench/${SPLIT}/test.parquet \
        --system-prompt prompts/utpcr_s1_v9.md \
        --skills-json rl_s1/verl/skills/data/vision_agent_skills_tool1128.json \
        --skill-retrieval-mode model_judge \
        --model-name VisionCreator-S1 \
        --api-base http://127.0.0.1:8000/v1 \
        --api-key EMPTY \
        --t2i-url http://127.0.0.1:9022/text2image \
        --i2i-url http://127.0.0.1:9033/image2image \
        --output-dir ./eval_outputs/vcr_s1_${SPLIT} \
        --max-workers 4
done
```

---

## 4. Step 2: Automatic Checkpoint Scoring (Gemini2.5Pro Judge)

```bash
export GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
export GEMINI_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
export GEMINI_JUDGE_MODEL="gemini-2.5-pro"

for SPLIT in single_img multi_img img2img; do
    python3 evaluation/vcr_bench/eval_score.py \
        --benchmark ./datasets/VCR-Bench/${SPLIT}/test.parquet \
        --traj-dir ./eval_outputs/vcr_r1_${SPLIT} \
        --output-json ./eval_outputs/vcr_r1_${SPLIT}_gemini_scores.json \
        --max-workers 8
done
```

---

## 5. Step 3: Trajectory-Level Reflection (U/G/O) & Plan Score Analysis

Reproduces the Under-/Good-/Over-Reflection percentages and Plan Score statistics reported in Table 1, Table 2, and Table 6:

```bash
python3 evaluation/vcr_bench/analyse_trajectory.py \
    --benchmark ./datasets/VCR-Bench/multi_img/test.parquet \
    --traj-dir ./eval_outputs/vcr_r1_multi_img \
    --output-json ./eval_outputs/vcr_r1_multi_img_traj_analysis.json \
    --max-workers 6
```
