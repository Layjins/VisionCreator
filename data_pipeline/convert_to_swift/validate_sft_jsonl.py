#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filter out any VCR-SFT JSONL rows whose referenced local image files are missing on disk.

This prevents `FileNotFoundError` during ms-swift + Megatron SFT if any historical external
input image was unavailable when packaging the dataset.

Usage:
    python3 data_pipeline/convert_to_swift/validate_sft_jsonl.py \
        --root-image-dir /path/to/VCR-SFT \
        --input-jsonl /path/to/VCR-SFT/stage2_single_mm.jsonl \
        --output-jsonl /path/to/VCR-SFT/stage2_single_mm_clean.jsonl
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Validate & filter ms-swift JSONL against local image files")
    parser.add_argument("--root-image-dir", required=True, help="Root directory containing relative image paths")
    parser.add_argument("--input-jsonl", required=True, help="Input ms-swift JSONL path")
    parser.add_argument("--output-jsonl", default="", help="Optional output path for clean JSONL (if omitted, dry-run only)")
    args = parser.parse_args()

    img_root = Path(args.root_image_dir)
    in_path = Path(args.input_jsonl)
    total, kept, dropped = 0, 0, 0

    fout = Path(args.output_jsonl).open("w", encoding="utf-8") if args.output_jsonl else None
    try:
        with in_path.open(encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                total += 1
                obj = json.loads(line)
                imgs = obj.get("images", [])
                ok = all((Path(im) if Path(im).is_absolute() else (img_root / im)).is_file() for im in imgs)
                if ok:
                    kept += 1
                    if fout is not None:
                        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                else:
                    dropped += 1
    finally:
        if fout is not None:
            fout.close()

    print(f"Validated {in_path.name}: total={total}, valid={kept}, missing_image_rows={dropped}")
    if args.output_jsonl:
        print(f"Saved clean JSONL ({kept} rows) -> {args.output_jsonl}")


if __name__ == "__main__":
    main()
