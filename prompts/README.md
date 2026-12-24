# System Prompts (UTPCR & UTPC Compatibility)

All commands in this repository assume you start from the repository root (`git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator`).

## VisionCreator-R1 (UTPCR Five-Tag Closed Loop)

VisionCreator-R1 structures multi-turn visual generation and reflection around five explicit XML tags (`<understanding>`, `<thinking>`, `<planning>`, `<creation>` / `<tool_call>`, and `<reflection>`):

| Prompt File | Stage / Usage | Description |
| :--- | :--- | :--- |
| `prompts/utpcr_single_v2.md` | RPCO Stage 1 SFT & RL | Single-image UTPCR closed-loop system prompt |
| `prompts/utpcr_single_data_v3.md` | Data Pipeline | Single-image trajectory rollout & synthesis prompt |
| `prompts/utpcr_multi_v5.md` | RPCO Stage 2 SFT & Stage 3 RL | Unified single-image & multi-image UTPCR system prompt |
| `prompts/utpcr_eval_v7.md` | VCR-Bench Evaluation (R1) | Standard evaluation system prompt used by `evaluation/vcr_bench/infer.py` |
| `prompts/utpcr_s1_v9.md` | VisionCreator-S1 RL & Eval | Extended UTPCR system prompt paired with Dual-Skills injection (`rl_s1/verl/skills/data/*.json`) |

## Reusing This Stack for VisionCreator (UTPC, CVPR Findings 2026)

The previous generation **VisionCreator** (*CVPR Findings 2026*, feed-forward **U**nderstanding -- **T**hinking -- **P**lanning -- **C**reation without explicit `<reflection>`) can directly reuse the [`sft/`](../sft/README.md), [`rl/`](../rl/README.md), [`tools/`](../tools/README.md), and [`evaluation/`](../evaluation/README.md) frameworks in this repository:
1. Replace the system prompt with a four-tag UTPC prompt (removing the `<reflection>` tag requirement while keeping the same OpenAI-compatible `text2image_tool` / `image2image_tool` schemas).
2. Train PST SFT stages via [`sft/`](../sft/README.md) (`ms-swift` + `Megatron-LM`) on four-tag UTPC trajectories, and run multi-turn GRPO via [`rl/`](../rl/README.md) against the local [`tools/`](../tools/README.md) visual environment.
