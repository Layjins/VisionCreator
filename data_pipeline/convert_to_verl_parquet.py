#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert VCR-RL JSON datasets (queries + reflection checkpoints) into verl Parquet format.

Expected input JSON format (list of dicts or dict mapping id -> item):
[
  {
    "prompt": "User instruction ...",
    "points": [
      {"aspect": "subject", "question": "Does the image show ...?"},
      ...
    ],
    "image_count": 1,
    "answer_format": "png",
    "input_images": []
  },
  ...
]

Usage:
    python3 convert_to_verl_parquet.py \
        --input-json /path/to/vcr_rl_queries.json \
        --system-prompt ../prompts/utpcr_multi_v5.md \
        --output-dir ./data/vcr_rl_parquet \
        --val-ratio 0.1
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import datasets


def load_records(input_path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        records = []
        for k, v in raw.items():
            item = dict(v) if isinstance(v, dict) else {"prompt": str(v)}
            item.setdefault("id", str(k))
            records.append(item)
        return records
    raise ValueError(f"Unsupported JSON root type in {input_path}: {type(raw)}")


def build_verl_row(
    idx: int,
    item: Dict[str, Any],
    system_prompt: str,
    split: str,
    data_source: str = "vision_agent_reflect",
) -> Dict[str, Any]:
    question = item.get("prompt") or item.get("question") or item.get("query") or ""
    points = item.get("prompt_list") or item.get("points") or item.get("checkpoints") or item.get("key_points") or []
    prompt_list = [
        p["question"] if isinstance(p, dict) and "question" in p else str(p)
        for p in points
    ]
    image_count = int(item.get("image_count", 1))
    answer_format = item.get("answer_format", "png")
    input_images = item.get("input_images") or item.get("image_urls") or []

    ground_truth = json.dumps(
        {
            "question": question,
            "answer_format": answer_format,
            "image_count": image_count,
            "points": points,
            "prompt_list": prompt_list,
            "image_urls": input_images,
            "video_urls": [],
            "audio_urls": [],
        },
        ensure_ascii=False,
    )

    user_content = question
    if input_images:
        img_lines = "\n".join(f"Input image {i + 1}: {u}" for i, u in enumerate(input_images))
        user_content = f"{question}\n\n{img_lines}"

    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "ability": "vision_generation_reflection",
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth,
        },
        "extra_info": {
            "split": split,
            "index": idx,
            "id": str(item.get("id", idx)),
            "question": question,
            "image_count": image_count,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "text2image_tool": {"create_kwargs": {"prompt": question}},
                "image2image_tool": {"create_kwargs": {"prompt": question}},
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Convert VCR-RL JSON to verl Parquet")
    parser.add_argument("--input-json", required=True, help="Input JSON file with queries and checkpoints")
    parser.add_argument("--system-prompt", required=True, help="Path to UTPCR system prompt markdown file")
    parser.add_argument("--output-dir", required=True, help="Output directory for train.parquet / test.parquet")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (0.0 for train-only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-source", default="vision_agent_reflect")
    args = parser.parse_args()

    records = load_records(Path(args.input_json))
    system_prompt = Path(args.system_prompt).read_text(encoding="utf-8")

    rng = random.Random(args.seed)
    indices = list(range(len(records)))
    rng.shuffle(indices)

    val_size = int(len(records) * args.val_ratio) if args.val_ratio > 0 else 0
    val_idx = set(indices[:val_size])

    train_rows, val_rows = [], []
    for idx, item in enumerate(records):
        if idx in val_idx:
            val_rows.append(build_verl_row(len(val_rows), item, system_prompt, "test", args.data_source))
        else:
            train_rows.append(build_verl_row(len(train_rows), item, system_prompt, "train", args.data_source))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if train_rows:
        train_path = out_dir / "train.parquet"
        datasets.Dataset.from_list(train_rows).to_parquet(str(train_path))
        print(f"Saved {len(train_rows)} training samples -> {train_path}")
    if val_rows:
        val_path = out_dir / "test.parquet"
        datasets.Dataset.from_list(val_rows).to_parquet(str(val_path))
        print(f"Saved {len(val_rows)} validation samples -> {val_path}")


if __name__ == "__main__":
    main()
