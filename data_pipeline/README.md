# VCR-SFT & VCR-RL Data Pipeline

This directory provides the trajectory filtering, SFT JSONL conversion, image validation, and RL Parquet preprocessing scripts for **VisionCreator-R1**.

> **Workspace Path Convention**: All commands below assume you run from the repository root (`git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator`).

## 0. Installation

```bash
pip install -r evaluation/requirements.txt
```

> Note: `moviepy` is only needed if you explicitly enable video duration checking in `trajectory_filter/result_reward.py`; standard image trajectory filtering does **not** require `moviepy`.

## 1. VCR-SFT Construction (RPCO Stage 1 & Stage 2)

1. **Roll out UTPCR trajectories**:
   - Single-image reflection-strong trajectories from the Stage 1 `Strong-Reflection` model (`evaluation/vcr_bench/infer.py`).
   - Multi-image planning-strong trajectories from `Gemini2.5Pro`.
2. **Filter trajectories (`R_plan = 1, R_format = 1, R_tool = 1`)**:
   - See `trajectory_filter/reward_scoring_explanation.md` for scoring rules.
   ```bash
   PLAN_JUDGE_API_BASE="http://127.0.0.1:8001/v1" \
   PLAN_JUDGE_MODEL="Qwen3-30B-A3B" \
   python3 data_pipeline/trajectory_filter/main_eval.py \
       --input-dir ./outputs/raw_trajectories \
       --output-dir ./outputs/filtered_trajectories \
       --score-dir ./outputs/filter_scores \
       --max-workers 8
   ```
3. **Convert filtered JSON trajectories to `ms-swift` JSONL**:
   ```bash
   ROOT_IMAGE_DIR=./datasets/VCR-SFT/images \
   bash data_pipeline/convert_to_swift/filter_to_swift.sh \
       ./outputs/filtered_trajectories \
       ./outputs/vcr_sft.jsonl \
       prompts/utpcr_multi_v5.md
   ```
4. **Validate local image completeness before SFT training** (drops any rows with missing files):
   ```bash
   python3 data_pipeline/convert_to_swift/validate_sft_jsonl.py \
       --root-image-dir ./datasets/VCR-SFT \
       --input-jsonl ./datasets/VCR-SFT/stage2_single_mm.jsonl \
       --output-jsonl ./datasets/VCR-SFT/stage2_single_mm_clean.jsonl
   ```
5. **Optional: inspect `<reflection>` turn distribution**:
   ```bash
   python3 data_pipeline/query_gen/count_reflection.py ./outputs/vcr_sft.jsonl
   ```

## 2. VCR-RL Construction (`verl` Parquet)

Convert a custom JSON dataset of `(prompt, points/prompt_list, image_count)` items into `verl` training/validation Parquet files:

```bash
python3 data_pipeline/convert_to_verl_parquet.py \
    --input-json ./outputs/vcr_rl_queries.json \
    --system-prompt prompts/utpcr_multi_v5.md \
    --output-dir ./outputs/vcr_rl_parquet \
    --val-ratio 0.1
```
