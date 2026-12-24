# -*- coding: utf-8 -*-
"""Plan Quality Evaluator (R_plan) for VisionCreator-R1.

Uses an OpenAI-compatible LLM judge (configured via environment variables)
to score candidate plans on a 0..6 scale (normalized by N=6 in the caller).
"""

import os
import re
import time
from pathlib import Path
from typing import Tuple

from openai import OpenAI

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def _load_prompt(filename: str) -> str:
    path = _PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


SYSTEM_PROMPT = _load_prompt("plan_estimate_new.md")
TOOLS = _load_prompt("tool.md")
PLAN = _load_prompt("ref_plan_new.md")

PLAN_JUDGE_API_BASE = os.environ.get("PLAN_JUDGE_API_BASE", "http://127.0.0.1:8001/v1")
PLAN_JUDGE_API_KEY = os.environ.get("PLAN_JUDGE_API_KEY", "EMPTY")
PLAN_JUDGE_MODEL = os.environ.get("PLAN_JUDGE_MODEL", "Qwen3-30B-A3B")


def _get_client() -> OpenAI:
    return OpenAI(api_key=PLAN_JUDGE_API_KEY, base_url=PLAN_JUDGE_API_BASE)


def plan_estimate_qwen3_30b_a3b(
    gt_str: str,
    solution_str: str,
    reference_plan: str = "",
    max_retries: int = 3,
) -> Tuple[float, str]:
    """Evaluate a `<plan>...</plan>` block against the user query on a 0-6 scale.

    Returns:
        Tuple of (raw_score_in_0_to_6, explanation_text).
    """
    score = 0.0
    plan_match = re.search(r"<plan>(.*?)</plan>", solution_str, re.DOTALL)
    if not plan_match:
        return score, "[ERROR] Missing <plan> tag"

    candidate_plan = plan_match.group(1).strip()
    if not candidate_plan:
        return score, "[ERROR] Empty <plan> content"

    system_prompt = SYSTEM_PROMPT.format(TOOLS, PLAN)
    if not reference_plan.strip():
        text = (
            "**************************************\n"
            f"【用户的需求】: {gt_str}\n"
            "**************************************\n"
            f"【任务规划】: {candidate_plan}\n\n"
        )
    else:
        text = (
            "**************************************\n"
            f"【用户的需求】: {gt_str}\n"
            "**************************************\n"
            f"【任务规划】: {candidate_plan}\n\n"
            "**************************************\n"
            f"【参考规划】: {reference_plan}\n"
        )

    client = _get_client()
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=PLAN_JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                stream=False,
            )
            result = response.choices[0].message.content
            if result:
                score_match = re.search(r"<score>(.*?)</score>", result, re.DOTALL)
                explain_match = re.search(r"<explain>(.*?)</explain>", result, re.DOTALL)
                if score_match:
                    raw_score = float(score_match.group(1).strip())
                    explain = explain_match.group(1).strip() if explain_match else ""
                    return raw_score, explain
            if attempt < max_retries - 1:
                time.sleep(1)
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
            else:
                return score, f"[ERROR] Plan judge failed after {max_retries} retries: {e}"

    return score, "[ERROR] Plan judge returned invalid response"
