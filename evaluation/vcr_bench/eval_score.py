#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VCR-Bench Automatic Evaluator using Gemini2.5Pro as the VLM Judge.

Evaluates final accepted images in `<answer>...</answer>` against each sample's
evaluation checkpoints (accept / refuse) and reports overall pass rate.

Authentication (standard OpenAI-compatible Gemini endpoint):
    export GEMINI_API_KEY="your-api-key"
    export GEMINI_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
    export GEMINI_JUDGE_MODEL="gemini-2.5-pro"

Usage:
    python3 evaluation/vcr_bench/eval_score.py \
        --benchmark /path/to/vcr_bench_multi.parquet \
        --traj-dir ./eval_outputs/vcr_r1_multi \
        --output-json ./eval_outputs/vcr_r1_multi_gemini_scores.json \
        --max-workers 8
"""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from openai import OpenAI
from PIL import Image


def query_md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def extract_answer_image_urls(traj_data: Dict[str, Any]) -> List[str]:
    messages = traj_data.get("messages", [])
    answer_texts = []
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content", "")
        if isinstance(content, list):
            text = "".join(
                item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"
            )
        else:
            text = str(content)
        matches = re.findall(r"<answer>(.*?)</answer>", text, re.DOTALL)
        answer_texts.extend(matches)

    if not answer_texts:
        return []
    last_answer = answer_texts[-1]
    urls = re.findall(r"https?://[^\s'\"<>\]\)}]+\.(?:png|jpg|jpeg|webp)", last_answer, re.IGNORECASE)
    # Preserve order while deduplicating
    seen = set()
    unique_urls = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            unique_urls.append(u)
    return unique_urls


def download_image_as_data_uri(url: str, max_size: int = 1024, timeout: int = 30) -> str:
    if url.startswith("data:image"):
        return url
    if url.startswith("http://") or url.startswith("https://"):
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    else:
        img = Image.open(url).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def parse_json_from_text(text: str) -> Dict[str, Any]:
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    elif "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    return json.loads(text)


def load_benchmark_with_checkpoints(path: Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for idx, row in df.iterrows():
            rm = row.get("reward_model", {})
            gt = json.loads(rm["ground_truth"]) if isinstance(rm.get("ground_truth"), str) else rm.get("ground_truth", {})
            query = gt.get("question", "")
            raw_points = gt.get("prompt_list")
            if not raw_points:
                raw_points = gt.get("points")
            if not raw_points:
                row_pl = row.get("prompt_list", None)
                if row_pl is not None:
                    raw_points = row_pl.tolist() if hasattr(row_pl, "tolist") else list(row_pl)
            raw_points = raw_points or []
            checkpoints = [
                p["question"] if isinstance(p, dict) and "question" in p else str(p)
                for p in raw_points
            ]
            tasks.append({"id": query_md5(query) if query else f"sample_{idx}", "query": query, "checkpoints": checkpoints})
    elif path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else list(raw.values())
        for idx, item in enumerate(items):
            query = item.get("prompt") or item.get("question") or item.get("query") or ""
            raw_points = item.get("prompt_list") or item.get("points") or item.get("checkpoints") or []
            checkpoints = [
                p["question"] if isinstance(p, dict) and "question" in p else str(p)
                for p in raw_points
            ]
            tasks.append({"id": str(item.get("id") or query_md5(query)), "query": query, "checkpoints": checkpoints})
    else:
        raise ValueError(f"Unsupported benchmark file: {path}")
    return tasks


def evaluate_sample_gemini(
    client: OpenAI,
    judge_model: str,
    task: Dict[str, Any],
    traj_path: Path,
    max_retries: int = 3,
) -> Dict[str, Any]:
    checkpoints = task["checkpoints"]
    if not traj_path.exists():
        return {"id": task["id"], "success": False, "error": "trajectory_missing", "pass_rate": 0.0}
    if not checkpoints:
        return {"id": task["id"], "success": False, "error": "empty_checkpoints", "pass_rate": 0.0}

    traj_data = json.loads(traj_path.read_text(encoding="utf-8"))
    image_urls = extract_answer_image_urls(traj_data)
    if not image_urls:
        return {
            "id": task["id"],
            "success": True,
            "pass_rate": 0.0,
            "accept_count": 0,
            "total_count": len(checkpoints),
            "error": "no_answer_images",
        }

    try:
        image_uris = [download_image_as_data_uri(u) for u in image_urls]
    except Exception as e:
        return {"id": task["id"], "success": False, "error": f"image_download_failed: {e}", "pass_rate": 0.0}

    questions_text = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(checkpoints))
    prompt = f"""请对以下所有考点进行评估：

{questions_text}

请严格按照以下JSON格式返回结果，不要添加任何其他文字说明：

{{
    "results": [
        {{
            "question": "考点1的内容",
            "conclusion": "accept或refuse",
            "reason": "详细说明判断理由"
        }}
    ]
}}

注意：
1. 必须严格输出JSON格式，不要使用markdown代码块
2. results数组中的每个对象对应一个考点，顺序与上述考点列表一致
3. conclusion字段只能是"accept"或"refuse"
4. reason字段请详细说明你的判断依据
5. 必须评估所有考点，不能遗漏
"""

    content = [{"type": "image_url", "image_url": {"url": uri}} for uri in image_uris]
    content.append({"type": "text", "text": prompt})

    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=judge_model,
                messages=[{"role": "user", "content": content}],
                temperature=0.0,
            )
            raw_text = resp.choices[0].message.content or ""
            parsed = parse_json_from_text(raw_text)
            results_list = parsed.get("results", [])

            normalized = []
            for i, q in enumerate(checkpoints):
                item = results_list[i] if i < len(results_list) else {}
                concl = str(item.get("conclusion", "refuse")).strip().lower()
                if concl not in ("accept", "refuse"):
                    concl = "accept" if "accept" in concl else "refuse"
                normalized.append({"question": q, "conclusion": concl, "reason": item.get("reason", "")})

            accept_count = sum(1 for r in normalized if r["conclusion"] == "accept")
            pass_rate = accept_count / len(checkpoints)
            return {
                "id": task["id"],
                "success": True,
                "judge": judge_model,
                "pass_rate": round(pass_rate, 6),
                "accept_count": accept_count,
                "total_count": len(checkpoints),
                "image_urls": image_urls,
                "results": normalized,
            }
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return {"id": task["id"], "success": False, "error": last_err, "pass_rate": 0.0}


def main():
    parser = argparse.ArgumentParser(description="Evaluate VCR-Bench trajectories with Gemini2.5Pro")
    parser.add_argument("--benchmark", required=True, help="VCR-Bench .parquet or .json file")
    parser.add_argument("--traj-dir", required=True, help="Directory of trajectory JSON files")
    parser.add_argument("--output-json", required=True, help="Output JSON file path for detailed & summary scores")
    parser.add_argument("--judge-model", default=os.environ.get("GEMINI_JUDGE_MODEL", "gemini-2.5-pro"))
    parser.add_argument(
        "--api-base",
        default=os.environ.get("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    )
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", ""))
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("Please provide Gemini API key via --api-key or GEMINI_API_KEY environment variable.")

    tasks = load_benchmark_with_checkpoints(Path(args.benchmark))
    traj_dir = Path(args.traj_dir)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Support resume from existing output file
    existing: Dict[str, Dict[str, Any]] = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for r in prev.get("samples", []):
            if r.get("success"):
                existing[r["id"]] = r

    client = OpenAI(api_key=args.api_key, base_url=args.api_base)
    pending = [t for t in tasks if t["id"] not in existing]
    print(f"Judge: {args.judge_model} | Total: {len(tasks)} | Cached: {len(existing)} | Pending: {len(pending)}")

    results_by_id = dict(existing)
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        future_map = {
            pool.submit(evaluate_sample_gemini, client, args.judge_model, t, traj_dir / f"{t['id']}.json"): t["id"]
            for t in pending
        }
        done = 0
        for fut in as_completed(future_map):
            tid = future_map[fut]
            res = fut.result()
            results_by_id[tid] = res
            done += 1
            if done % 10 == 0 or done == len(pending):
                print(f"[{done}/{len(pending)}] Last={tid} pass_rate={res.get('pass_rate', 0.0):.3f}")

    samples = [results_by_id[t["id"]] for t in tasks if t["id"] in results_by_id]
    valid = [s for s in samples if s.get("success")]
    mean_score = sum(s["pass_rate"] for s in valid) / len(valid) if valid else 0.0

    summary = {
        "judge": args.judge_model,
        "total_tasks": len(tasks),
        "evaluated_success": len(valid),
        "mean_pass_rate": round(mean_score, 4),
    }
    out_path.write_text(
        json.dumps({"summary": summary, "samples": samples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== VCR-Bench Evaluation Summary (Gemini2.5Pro) ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
