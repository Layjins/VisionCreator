#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Trajectory-level Reflection (Under / Good / Over-Reflection) & Plan Score Analyzer.

Reproduces trajectory-level statistics reported in Table 1, Table 2, and Table 6 of
VisionCreator-R1 using Gemini2.5Pro as the VLM judge.

Usage:
    export GEMINI_API_KEY="your-api-key"
    export GEMINI_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
    python3 evaluation/vcr_bench/analyse_trajectory.py \
        --benchmark /path/to/vcr_bench_multi.parquet \
        --traj-dir ./eval_outputs/vcr_r1_multi \
        --output-json ./eval_outputs/vcr_r1_multi_traj_analysis.json
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from eval_score import (
    download_image_as_data_uri,
    load_benchmark_with_checkpoints,
    parse_json_from_text,
)
from openai import OpenAI


def concat_assistant_text(traj_data: Dict[str, Any]) -> str:
    chunks = []
    for msg in traj_data.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", "")
        if isinstance(content, list):
            chunks.append(
                "".join(item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text")
            )
        else:
            chunks.append(str(content))
    return "\n".join(chunks)


def extract_first_plan(traj_text: str) -> str:
    match = re.search(r"<plan>(.*?)</plan>", traj_text, re.DOTALL)
    return match.group(1).strip() if match else ""


def extract_reflections_with_images(traj_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Pair each `<reflection>...</reflection>` turn with the most recently generated image URLs."""
    pairs = []
    recent_images: List[str] = []
    for msg in traj_data.get("messages", []):
        role = msg.get("role", "")
        content = msg.get("content", "")
        text = (
            "".join(item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text")
            if isinstance(content, list)
            else str(content)
        )
        if role in ("tool", "user"):
            urls = re.findall(r"https?://[^\s'\"<>\]\)}]+\.(?:png|jpg|jpeg|webp)", text, re.IGNORECASE)
            if urls:
                recent_images = urls[-4:]
        elif role == "assistant":
            for refl in re.findall(r"<reflection>(.*?)</reflection>", text, re.DOTALL):
                pairs.append({"reflection": refl.strip(), "image_urls": list(recent_images)})
    return pairs


def evaluate_plan_gemini(client: OpenAI, judge_model: str, query: str, plan: str, max_retries: int = 3) -> Dict[str, Any]:
    if not plan:
        return {"success": True, "score": 0.0, "explain_match": "Missing <plan> tag"}

    prompt = f"""请评估以下模型的plan（计划）内容，判断其与用户查询的匹配度和质量。

## 用户查询（Ground Truth）：
{query}

## Plan内容：
{plan}

## 评估标准：
1. **相关性**：plan是否准确理解并回应了用户查询
2. **完整性**：plan是否涵盖了用户查询的主要要求
3. **可行性**：plan是否具有可执行性，步骤是否合理
4. **清晰度**：plan的表达是否清晰，逻辑是否连贯

请给出一个0-1之间的分数（0表示完全不匹配/质量很差，1表示完全匹配/质量很好），并严格按照以下JSON格式返回：
{{
    "score": 0.0到1.0之间的浮点数,
    "explain_match": "详细说明评分理由"
}}
"""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            parsed = parse_json_from_text(resp.choices[0].message.content or "")
            score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
            return {"success": True, "score": score, "explain_match": parsed.get("explain_match", "")}
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return {"success": False, "score": 0.0, "error": str(e)}
    return {"success": False, "score": 0.0}


def classify_reflection_gemini(
    client: OpenAI,
    judge_model: str,
    reflection_content: str,
    checkpoints: List[str],
    image_urls: List[str],
    max_retries: int = 3,
) -> Dict[str, Any]:
    prompt = f"""请分析以下模型的reflection（反思）内容，判断其反思质量类别。

## Reflection内容：
{reflection_content}

## 评估考点：
{json.dumps(checkpoints, ensure_ascii=False, indent=2)}

## 分类标准：
1. **under-reflection（宽松反思）**: 模型的反思过于宽松，容易放过图片中的瑕疵。例如：图片明显不符合要求，但模型认为可以接受。
2. **good-reflection（准确反思）**: 模型的反思准确客观，能正确识别图片是否满足要求。
3. **over-reflection（过度反思）**: 模型的反思过于严格，对没有问题的内容也进行了不必要的修改建议。

请严格按照以下JSON格式返回结果：
{{
    "category": "under-reflection 或 good-reflection 或 over-reflection",
    "reason": "详细说明分类理由",
    "confidence": 0.0到1.0之间的置信度
}}
"""
    content: List[Dict[str, Any]] = []
    for url in image_urls[:4]:
        try:
            content.append({"type": "image_url", "image_url": {"url": download_image_as_data_uri(url)}})
        except Exception:
            continue
    content.append({"type": "text", "text": prompt})

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
            )
            raw_text = resp.choices[0].message.content or ""
            try:
                parsed = parse_json_from_text(raw_text)
                cat = str(parsed.get("category", "unknown")).strip().lower()
                reason = parsed.get("reason", "")
                conf = float(parsed.get("confidence", 0.5))
            except Exception:
                low = raw_text.lower()
                if "under-reflection" in low:
                    cat = "under-reflection"
                elif "over-reflection" in low:
                    cat = "over-reflection"
                elif "good-reflection" in low:
                    cat = "good-reflection"
                else:
                    cat = "unknown"
                reason = raw_text[:200]
                conf = 0.5
            if cat in ("under-reflection", "good-reflection", "over-reflection"):
                return {"success": True, "category": cat, "reason": reason, "confidence": conf}
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return {"success": False, "category": "error", "reason": str(e), "confidence": 0.0}
    return {"success": False, "category": "unknown", "reason": "", "confidence": 0.0}


def analyze_sample(
    client: OpenAI,
    judge_model: str,
    task: Dict[str, Any],
    traj_path: Path,
    enable_plan: bool,
    enable_reflection: bool,
) -> Dict[str, Any]:
    if not traj_path.exists():
        return {"id": task["id"], "success": False, "error": "trajectory_missing"}

    traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    traj_text = concat_assistant_text(traj_data)
    plan_text = extract_first_plan(traj_text)
    refl_pairs = extract_reflections_with_images(traj_data)

    plan_res = evaluate_plan_gemini(client, judge_model, task["query"], plan_text) if enable_plan else None
    refl_results = []
    if enable_reflection:
        for pair in refl_pairs:
            cls = classify_reflection_gemini(
                client, judge_model, pair["reflection"], task["checkpoints"], pair["image_urls"]
            )
            refl_results.append({"reflection": pair["reflection"], "classification": cls})

    return {
        "id": task["id"],
        "success": True,
        "num_reflections": len(refl_pairs),
        "plan": plan_res,
        "reflections": refl_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Reflection (U/G/O) & Plan Score on VCR-Bench trajectories")
    parser.add_argument("--benchmark", required=True, help="VCR-Bench .parquet or .json file")
    parser.add_argument("--traj-dir", required=True, help="Directory containing trajectory JSON files")
    parser.add_argument("--output-json", required=True, help="Output JSON report path")
    parser.add_argument("--judge-model", default=os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-pro"))
    parser.add_argument(
        "--api-base",
        default=os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    )
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--skip-plan", action="store_true")
    parser.add_argument("--skip-reflection", action="store_true")
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("Please provide Gemini API key via --api-key or GEMINI_API_KEY environment variable.")

    tasks = load_benchmark_with_checkpoints(Path(args.benchmark))
    traj_dir = Path(args.traj_dir)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=args.api_key, base_url=args.api_base)

    samples = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {
            pool.submit(
                analyze_sample,
                client,
                args.judge_model,
                t,
                traj_dir / f"{t['id']}.json",
                not args.skip_plan,
                not args.skip_reflection,
            ): t["id"]
            for t in tasks
        }
        for i, fut in enumerate(as_completed(futures), 1):
            samples.append(fut.result())
            if i % 10 == 0 or i == len(tasks):
                print(f"[{i}/{len(tasks)}] analyzed")

    under = good = over = 0
    plan_scores = []
    for s in samples:
        if not s.get("success"):
            continue
        if s.get("plan") and s["plan"].get("success"):
            plan_scores.append(s["plan"]["score"])
        for r in s.get("reflections", []):
            cat = r.get("classification", {}).get("category")
            if cat == "under-reflection":
                under += 1
            elif cat == "good-reflection":
                good += 1
            elif cat == "over-reflection":
                over += 1

    total_cls = under + good + over
    summary = {
        "judge": args.judge_model,
        "total_trajectories": len(samples),
        "mean_plan_score": round(sum(plan_scores) / len(plan_scores), 4) if plan_scores else None,
        "reflection_counts": {"under": under, "good": good, "over": over, "total": total_cls},
        "reflection_ratios": {
            "under_pct": round(100.0 * under / total_cls, 2) if total_cls else 0.0,
            "good_pct": round(100.0 * good / total_cls, 2) if total_cls else 0.0,
            "over_pct": round(100.0 * over / total_cls, 2) if total_cls else 0.0,
        },
    }
    out_path.write_text(
        json.dumps({"summary": summary, "samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== Trajectory Analysis Summary (Gemini2.5Pro) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
