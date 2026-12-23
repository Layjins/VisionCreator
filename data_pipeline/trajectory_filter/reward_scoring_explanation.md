# Trajectory Filtering Reward Specification (`data_pipeline/trajectory_filter`)

This document summarizes the reward modules used by `main_eval.py` to filter high-quality UTPCR trajectories (`R_plan = 1`, `R_format = 1`, `R_tool = 1`) for **VCR-SFT** construction.

## 1. Format Reward (`format_reward.py`)

Checks whether every assistant turn in the UTPCR trajectory strictly follows the required structural tags:

- `<think>...</think>` present and properly paired
- `<plan>...</plan>` unique and non-empty at the planning stage
- `<tool_call>...</tool_call>` valid JSON tool invocation format
- `<reflection>...</reflection>` present after intermediate visual observations
- `<answer>...</answer>` present and non-empty in the final assistant turn

Score range: `[0.0, 1.0]` (filtered with threshold `1.0`).

## 2. Tool Call Reward (`toolcall_reward.py`)

Evaluates tool execution reliability and self-correction across all tool responses in a trajectory:

| Condition | Score |
| :--- | :---: |
| All tool calls succeed | `1.0` |
| Earlier error(s) occurred, but the final tool call succeeds (self-corrected) | `0.8` |
| Earlier call(s) succeeded, but the final tool call fails | `0.1` |
| All tool calls fail or no valid tool response exists | `0.0` |

## 3. Plan Reward (`plan_reward.py`)

Calls an OpenAI-compatible LLM judge (`PLAN_JUDGE_API_BASE`, `PLAN_JUDGE_MODEL`) to score the `<plan>...</plan>` block against the user query on a `0..6` integer scale (`N = 6`) covering:

1. Requirement completeness (`0/1`)
2. Logical coherence (`0/1`)
3. Execution feasibility (`0/1`)
4. Decomposition rationality (`0/1`)
5. Plan quality and reference/consistency awareness (`0/1/2`)

Normalized score: `R_plan = raw_score / 6.0` in `[0.0, 1.0]`.

## 4. Result Reward (`result_reward.py`, optional via `--check-result`)

Checks final visual deliverables inside `<answer>...</answer>`:

- URL extraction (`url_extraction_score`: `0` or `1`)
- File format matching (`format_score`: `0` or `1`, e.g., `png`/`jpg`/`webp`)
- Accessibility check (`download_score`: `0` or `1`)
- Output count matching (`count_score`: `0` or `1`)

## Filtering Usage

```bash
PLAN_JUDGE_API_BASE="http://127.0.0.1:8001/v1" \
PLAN_JUDGE_MODEL="Qwen3-30B-A3B" \
python3 data_pipeline/trajectory_filter/main_eval.py \
    --input-dir /path/to/raw_trajectories \
    --output-dir /path/to/filtered_trajectories \
    --score-dir /path/to/filter_scores \
    --max-workers 8
```
