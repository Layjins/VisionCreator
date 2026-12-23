#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filter UTPCR trajectories for VCR-SFT using the paper criterion:
    R_plan == 1.0  and  R_format == 1.0  and  R_tool == 1.0
(Optional: also evaluate R_result via --check-result.)

Usage:
    PLAN_JUDGE_API_BASE=http://127.0.0.1:8001/v1 \
    python3 main_eval.py \
        --input-dir /path/to/raw_trajectories \
        --output-dir /path/to/filtered_trajectories \
        --score-dir /path/to/scores \
        --max-workers 8
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

from format_reward import compute_format_reward
from plan_reward import compute_plan_reward
from result_reward import compute_result_reward
from toolcall_reward import compute_toolcall_reward


def extract_user_question(traj_json_path: str) -> str:
    """Extract the user query from trajectory JSON."""
    with open(traj_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    messages = data.get("messages", [])
    user_texts = []
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "".join(
                    item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"
                )
            else:
                text = str(content)
            user_texts.append(text)
    if len(user_texts) >= 2:
        return user_texts[1]
    return user_texts[0] if user_texts else ""


def evaluate_single_trajectory(
    traj_path: str,
    skip_plan: bool = False,
    check_result: bool = False,
    expected_format: str = "png",
) -> Dict[str, Any]:
    fmt_res = compute_format_reward(traj_path)
    tool_res = compute_toolcall_reward(traj_path)

    format_score = float(fmt_res.get("format_score", 0.0))
    tool_score = float(tool_res.get("toolcall_score", 0.0))

    if skip_plan:
        plan_score = 1.0
        plan_res = {"plan_score": 1.0, "explanation": "skipped"}
    else:
        question = extract_user_question(traj_path)
        plan_res = compute_plan_reward(traj_path, question)
        plan_score = float(plan_res.get("plan_score", 0.0))

    result_res = None
    if check_result:
        result_res = compute_result_reward(traj_path, expected_format=expected_format)

    passed = (format_score >= 1.0 - 1e-6) and (tool_score >= 1.0 - 1e-6) and (plan_score >= 1.0 - 1e-6)
    return {
        "file": os.path.basename(traj_path),
        "format_score": format_score,
        "toolcall_score": tool_score,
        "plan_score": plan_score,
        "passed": passed,
        "details": {
            "format": fmt_res,
            "toolcall": tool_res,
            "plan": plan_res,
            "result": result_res,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Filter VCR-SFT trajectories (R_plan=R_format=R_tool=1)")
    parser.add_argument("--input-dir", required=True, help="Directory containing raw trajectory JSON files")
    parser.add_argument("--output-dir", required=True, help="Directory to copy passed trajectories")
    parser.add_argument("--score-dir", default="", help="Optional directory to save per-file score JSONs")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--skip-plan", action="store_true", help="Skip LLM plan scoring (rule-only filtering)")
    parser.add_argument("--check-result", action="store_true", help="Also run result_reward check")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_dir = Path(args.score_dir) if args.score_dir else None
    if score_dir:
        score_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(in_dir.glob("*.json"))
    if not json_files:
        print(f"No JSON files found in {in_dir}")
        return

    passed_count = 0
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        future_map = {
            pool.submit(evaluate_single_trajectory, str(p), args.skip_plan, args.check_result): p
            for p in json_files
        }
        for fut in as_completed(future_map):
            src_path = future_map[fut]
            try:
                res = fut.result()
            except Exception as e:
                res = {"file": src_path.name, "passed": False, "error": str(e)}
            results.append(res)
            if score_dir:
                (score_dir / src_path.name).write_text(
                    json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if res.get("passed"):
                passed_count += 1
                shutil.copy2(src_path, out_dir / src_path.name)

    summary = {
        "total": len(json_files),
        "passed": passed_count,
        "pass_rate": round(passed_count / len(json_files), 4),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if score_dir:
        (score_dir / "_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
