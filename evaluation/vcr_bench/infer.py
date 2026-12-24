#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified multi-turn UTPCR agent inference script for VCR-Bench (Single-Img / Multi-Img / Img2Img).

Supports any OpenAI-compatible multimodal endpoint (e.g., vLLM serving VisionCreator-R1 or Qwen3-VL-32B,
or Gemini2.5Pro via Gemini OpenAI-compatible endpoint). Calls external `text2image_tool` and
`image2image_tool` routers and feeds generated intermediate images back into the conversation so
the agent can perform visual reflection and iterative self-correction.

Usage:
    python3 evaluation/vcr_bench/infer.py \
        --benchmark /path/to/vcr_bench_multi.parquet \
        --system-prompt prompts/utpcr_eval_v7.md \
        --model-name VisionCreator-R1 \
        --api-base http://127.0.0.1:8000/v1 \
        --api-key EMPTY \
        --t2i-url http://127.0.0.1:9022/text2image \
        --i2i-url http://127.0.0.1:9033/image2image \
        --output-dir ./eval_outputs/vcr_r1_multi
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

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "text2image_tool",
            "description": (
                "Generate an image from a text prompt. Returns the URL of the generated image."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Detailed visual prompt."},
                    "size": {
                        "type": "string",
                        "description": "Image resolution: '1024x1024', '1024x768', or '768x1024'.",
                        "default": "1024x1024",
                    },
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "image2image_tool",
            "description": (
                "Edit a single image (mode='edit') or generate a consistent image referencing 1-3 images "
                "(mode='consistency')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Editing or consistency generation instruction."},
                    "img_url": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Input image URL(s).",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["edit", "consistency"],
                        "default": "consistency",
                    },
                },
                "required": ["prompt", "img_url"],
            },
        },
    },
]


def query_md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def image_url_to_data_uri(url: str, max_size: int = 512, timeout: int = 30) -> Optional[str]:
    try:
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
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def resolve_img_for_tool(src: str, image_root: Optional[Path] = None) -> str:
    """Resolve local relative image paths to data URIs so remote i2i workers can consume them."""
    if src.startswith("http://") or src.startswith("https://") or src.startswith("data:image"):
        return src
    p = Path(src)
    if not p.is_absolute() and image_root is not None:
        candidate = image_root / src
        if candidate.exists():
            p = candidate
    if p.exists():
        data_uri = image_url_to_data_uri(str(p), max_size=1024)
        if data_uri:
            return data_uri
    return src


def call_tool(
    tool_name: str,
    args: Dict[str, Any],
    t2i_url: str,
    i2i_url: str,
    image_root: Optional[Path] = None,
    timeout: int = 180,
) -> Dict[str, Any]:
    try:
        if tool_name == "text2image_tool":
            payload = {"prompt": args.get("prompt", ""), "size": args.get("size", "1024x1024")}
            resp = requests.post(t2i_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if data.get("success") and data.get("image_url"):
                url = data["image_url"]
                return {"code": 0, "msg": "success", "image_url": url, "content": [{"type": "image", "value": url}]}
            return {"code": -1, "msg": data.get("error_message", "text2image failed")}

        if tool_name == "image2image_tool":
            img_url = args.get("img_url", [])
            if isinstance(img_url, str):
                img_url = [img_url]
            resolved_urls = [resolve_img_for_tool(str(u), image_root=image_root) for u in img_url]
            payload = {
                "prompt": args.get("prompt", ""),
                "img_url": resolved_urls,
                "mode": args.get("mode", "consistency"),
            }
            resp = requests.post(i2i_url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") == 0:
                url = ""
                if data.get("result", {}).get("image_url"):
                    url = data["result"]["image_url"]
                elif data.get("content"):
                    url = data["content"][0].get("value", "")
                return {"code": 0, "msg": "success", "image_url": url, "content": data.get("content", [])}
            return {"code": -1, "msg": data.get("msg", "image2image failed")}

        return {"code": -1, "msg": f"Unsupported tool: {tool_name}"}
    except Exception as e:
        return {"code": -1, "msg": str(e)}


def parse_hermes_tool_calls(text: str) -> List[Dict[str, Any]]:
    calls = []
    for match in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL):
        try:
            obj = json.loads(match.strip())
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        except Exception:
            continue
    return calls


def load_benchmark_tasks(path: Path) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for idx, row in df.iterrows():
            gt = {}
            rm = row.get("reward_model", None)
            if isinstance(rm, dict) and rm.get("ground_truth"):
                gt = json.loads(rm["ground_truth"]) if isinstance(rm["ground_truth"], str) else rm["ground_truth"]
            query = gt.get("question", "")
            if not query and isinstance(row.get("prompt"), (list, tuple)):
                for m in row["prompt"]:
                    if isinstance(m, dict) and m.get("role") == "user":
                        query = m.get("content", "")
                        break
            input_images = list(gt.get("image_urls") or [])
            if not input_images and query:
                for rel_img in re.findall(r"images/[^\s;'\"<>]+\.(?:png|jpg|jpeg|webp)", query, re.IGNORECASE):
                    candidate = path.parent / rel_img
                    input_images.append(str(candidate) if candidate.exists() else rel_img)
            raw_points = gt.get("prompt_list") or gt.get("points") or []
            tasks.append(
                {
                    "id": query_md5(query) if query else f"sample_{idx}",
                    "query": query,
                    "input_images": input_images,
                    "points": raw_points,
                    "image_count": gt.get("image_count", 1),
                }
            )
    elif path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else list(raw.values())
        for idx, item in enumerate(items):
            query = item.get("prompt") or item.get("question") or item.get("query") or ""
            tasks.append(
                {
                    "id": str(item.get("id") or query_md5(query)),
                    "query": query,
                    "input_images": item.get("input_images") or item.get("image_urls") or [],
                    "points": item.get("points") or item.get("checkpoints") or [],
                    "image_count": item.get("image_count", 1),
                }
            )
    else:
        raise ValueError(f"Unsupported benchmark format: {path.suffix} (expected .parquet or .json)")
    return tasks


def load_skill_memory(skills_json_path: str, retrieval_mode: str = "all_in_prompt"):
    """Load SkillsOnlyMemory from rl_s1/verl/skills/skill_memory.py without requiring full verl install."""
    import importlib.util

    skill_mem_py = Path(__file__).resolve().parents[2] / "rl_s1" / "verl" / "skills" / "skill_memory.py"
    if not skill_mem_py.is_file():
        raise FileNotFoundError(f"S1 skill_memory.py not found at {skill_mem_py}")
    spec = importlib.util.spec_from_file_location("vcr_s1_skill_memory", str(skill_mem_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SkillsOnlyMemory(
        skills_json_path=skills_json_path,
        retrieval_mode=retrieval_mode,
        enable_hot_reload=False,
    )


def inject_skills_into_system_prompt(
    base_system_prompt: str,
    query: str,
    skill_memory: Any = None,
    retrieval_mode: str = "all_in_prompt",
    top_k_general: int = 6,
    client: Optional[OpenAI] = None,
    model_name: str = "",
) -> str:
    """Retrieve relevant Dual-Skills for `query` and append them to the UTPCR system prompt."""
    if skill_memory is None:
        return base_system_prompt

    classify_fn = None
    if retrieval_mode == "model_judge" and client is not None and model_name:
        def _classify(cls_msgs: List[Dict[str, str]]) -> str:
            cls_resp = client.chat.completions.create(
                model=model_name,
                messages=cls_msgs,
                temperature=0.0,
                max_tokens=128,
            )
            return cls_resp.choices[0].message.content or ""
        classify_fn = _classify

    retrieved = skill_memory.retrieve(
        task_description=query,
        top_k=top_k_general,
        classify_fn=classify_fn,
    )
    skill_block = skill_memory.format_for_prompt(retrieved)
    if not skill_block:
        return base_system_prompt
    return f"{base_system_prompt.rstrip()}\n\n{skill_block}"


def run_single_task(
    task: Dict[str, Any],
    system_prompt: str,
    client: OpenAI,
    model_name: str,
    t2i_url: str,
    i2i_url: str,
    max_turns: int,
    temperature: float,
    max_tokens: int,
    image_root: Optional[Path] = None,
    skill_memory: Any = None,
    skill_retrieval_mode: str = "all_in_prompt",
    skill_top_k_general: int = 6,
) -> Dict[str, Any]:
    effective_system_prompt = inject_skills_into_system_prompt(
        base_system_prompt=system_prompt,
        query=task["query"],
        skill_memory=skill_memory,
        retrieval_mode=skill_retrieval_mode,
        top_k_general=skill_top_k_general,
        client=client,
        model_name=model_name,
    )
    user_content: List[Dict[str, Any]] = []
    for img_src in task.get("input_images", []):
        data_uri = image_url_to_data_uri(img_src)
        if data_uri:
            user_content.append({"type": "image_url", "image_url": {"url": data_uri}})
    user_content.append({"type": "text", "text": task["query"]})

    api_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": effective_system_prompt},
        {"role": "user", "content": user_content},
    ]
    saved_messages: List[Dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": effective_system_prompt}]},
        {"role": "user", "content": [{"type": "text", "text": task["query"]}]},
    ]

    for _ in range(max_turns):
        resp = client.chat.completions.create(
            model=model_name,
            messages=api_messages,
            tools=OPENAI_TOOLS,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        msg = resp.choices[0].message
        text = msg.content or ""

        # Collect tool calls either from native OpenAI tool_calls or Hermes <tool_call> tags
        tool_calls_to_run: List[Dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                try:
                    tc_args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
                except Exception:
                    tc_args = {}
                tool_calls_to_run.append({"id": tc.id, "name": tc.function.name, "arguments": tc_args})
        else:
            for i, parsed in enumerate(parse_hermes_tool_calls(text)):
                tool_calls_to_run.append({"id": f"call_{i}", "name": parsed["name"], "arguments": parsed["arguments"]})

        assistant_record: Dict[str, Any] = {"role": "assistant", "content": [{"type": "text", "text": text}]}
        if tool_calls_to_run:
            assistant_record["tool_calls"] = tool_calls_to_run
        saved_messages.append(assistant_record)

        api_assistant: Dict[str, Any] = {"role": "assistant", "content": text}
        if msg.tool_calls:
            api_assistant["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        api_messages.append(api_assistant)

        if not tool_calls_to_run or "<answer>" in text:
            break

        for tc in tool_calls_to_run:
            tool_res = call_tool(
                tc["name"], tc["arguments"], t2i_url=t2i_url, i2i_url=i2i_url, image_root=image_root
            )
            tool_json_str = json.dumps(tool_res, ensure_ascii=False)
            saved_messages.append(
                {
                    "role": "tool",
                    "name": tc["name"],
                    "tool_call_id": tc["id"],
                    "content": [{"type": "text", "text": tool_json_str}],
                }
            )
            if msg.tool_calls:
                api_messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "name": tc["name"], "content": tool_json_str}
                )
            else:
                api_messages.append({"role": "user", "content": f"<tool_response>\n{tool_json_str}\n</tool_response>"})

            # Feed intermediate image back to the agent for visual reflection
            gen_url = tool_res.get("image_url")
            if gen_url:
                data_uri = image_url_to_data_uri(gen_url)
                if data_uri:
                    api_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_uri}},
                                {"type": "text", "text": f"Generated image URL: {gen_url}"},
                            ],
                        }
                    )

    return {
        "id": task["id"],
        "query": task["query"],
        "model": model_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "messages": saved_messages,
    }


def main():
    parser = argparse.ArgumentParser(description="Run VisionCreator-R1 multi-turn inference on VCR-Bench")
    parser.add_argument("--benchmark", required=True, help="VCR-Bench .parquet or .json file")
    parser.add_argument("--system-prompt", required=True, help="UTPCR system prompt markdown file")
    parser.add_argument("--model-name", required=True, help="Served model name")
    parser.add_argument("--api-base", default=os.environ.get("AGENT_API_BASE", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("AGENT_API_KEY", "EMPTY"))
    parser.add_argument("--t2i-url", default=os.environ.get("T2I_SERVER_URL", "http://127.0.0.1:9022/text2image"))
    parser.add_argument("--i2i-url", default=os.environ.get("I2I_SERVER_URL", "http://127.0.0.1:9033/image2image"))
    parser.add_argument("--output-dir", required=True, help="Directory to save trajectory JSON files")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0, help="Optional max samples to run (0=all)")
    parser.add_argument(
        "--skills-json",
        default="",
        help="Optional VisionCreator-S1 Dual-Skills JSON path (e.g., rl_s1/verl/skills/data/vision_agent_skills_tool1128.json)",
    )
    parser.add_argument(
        "--skill-retrieval-mode",
        choices=["all_in_prompt", "model_judge", "template"],
        default="all_in_prompt",
        help="Skill retrieval mode when --skills-json is provided (default: all_in_prompt)",
    )
    parser.add_argument("--skill-top-k-general", type=int, default=6, help="Max general skills to inject")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = Path(args.system_prompt).read_text(encoding="utf-8")
    skill_memory = None
    if args.skills_json:
        skill_memory = load_skill_memory(
            args.skills_json,
            retrieval_mode=args.skill_retrieval_mode,
        )
        print(f"Loaded S1 Dual-Skills from {args.skills_json} (mode={args.skill_retrieval_mode}, counts={skill_memory.get_skill_count()})")
    benchmark_path = Path(args.benchmark)
    tasks = load_benchmark_tasks(benchmark_path)
    if args.limit > 0:
        tasks = tasks[: args.limit]

    pending = [t for t in tasks if not (out_dir / f"{t['id']}.json").exists()]
    print(f"Total tasks: {len(tasks)} | Already done: {len(tasks) - len(pending)} | Pending: {len(pending)}")

    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    def _worker(task: Dict[str, Any]):
        res = run_single_task(
            task=task,
            system_prompt=system_prompt,
            client=client,
            model_name=args.model_name,
            t2i_url=args.t2i_url,
            i2i_url=args.i2i_url,
            max_turns=args.max_turns,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            image_root=benchmark_path.parent,
            skill_memory=skill_memory,
            skill_retrieval_mode=args.skill_retrieval_mode,
            skill_top_k_general=args.skill_top_k_general,
        )
        out_path = out_dir / f"{task['id']}.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return task["id"]

    completed = 0
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {pool.submit(_worker, t): t["id"] for t in pending}
        for fut in as_completed(futures):
            tid = futures[fut]
            try:
                fut.result()
                completed += 1
                print(f"[{completed}/{len(pending)}] Saved {tid}.json")
            except Exception as e:
                print(f"[ERROR] Task {tid} failed: {e}")


if __name__ == "__main__":
    main()
