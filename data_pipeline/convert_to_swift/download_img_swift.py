#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download images to local from swift JSONL files.

Each trajectory in the JSONL contains:
  - "images": relative paths like ["images/xxx.png", ...]
  - "messages": message list where image URLs (http://...) can be found

This script:
  1. Reads all JSONL files, extracts image filenames from "images" field
  2. Finds corresponding full URLs in "messages" content by matching filename
  3. Skips images that already exist in download_dir
  4. Downloads missing images concurrently
"""

import json
import os
import re
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

# ==================== Configuration ====================

# Local download directory (override via IMAGE_DOWNLOAD_DIR env var)
download_dir = os.environ.get("IMAGE_DOWNLOAD_DIR", "./sft_images/images")

# Input JSONL files (pass via CLI args or JSONL_FILES env var, comma-separated)
input_jsonl_files = (
    sys.argv[1:]
    if len(sys.argv) > 1
    else [p.strip() for p in os.environ.get("JSONL_FILES", "").split(",") if p.strip()]
)

# Download settings
PROXY_URL = os.environ.get("IMAGE_PROXY", "")
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "16"))
MAX_RETRIES = 3
TIMEOUT = 60

# ==================== Functions ====================


def extract_urls_from_messages(messages):
    """Extract all http/https URLs from messages content and build filename -> URL map."""
    filename_to_url = {}
    # Match ASCII-only URLs (same pattern as convert_json_to_jsonl.py)
    url_pattern = re.compile(r'https?://[^\s;\'",\)\]\}\\<>\x00-\x1f\x7f-\uffff]+')

    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue
        for match in url_pattern.finditer(content):
            url = match.group(0).rstrip("'\"\",)]}\\<>")
            if not url.startswith("http"):
                continue
            parsed = urlparse(url)
            fname = os.path.basename(parsed.path)
            if fname and "." in fname and fname not in filename_to_url:
                filename_to_url[fname] = url

    return filename_to_url


def download_one(url, local_path):
    """
    Download a single file from URL to local_path.
    Tries proxy first (up to MAX_RETRIES), then direct (up to MAX_RETRIES).
    Returns True on success.
    """
    strategies = [
        (True, "proxy"),
        (False, "direct"),
    ]
    last_error = None

    for use_proxy, _desc in strategies:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if use_proxy:
                    handler = urllib.request.ProxyHandler({"http": PROXY_URL, "https": PROXY_URL})
                else:
                    handler = urllib.request.ProxyHandler({})
                opener = urllib.request.build_opener(handler)
                with opener.open(url, timeout=TIMEOUT) as resp:
                    with open(local_path, "wb") as f:
                        f.write(resp.read())
                return True
            except Exception as e:
                last_error = e
                # Clean up partial downloads
                if os.path.exists(local_path):
                    try:
                        os.remove(local_path)
                    except OSError:
                        pass
                if attempt < MAX_RETRIES:
                    continue
                break  # Try next strategy

    print(f"  [FAIL] {os.path.basename(local_path)}: {last_error}", file=sys.stderr)
    return False


def worker(args):
    """Worker function for ThreadPoolExecutor."""
    filename, url, local_path = args
    ok = download_one(url, local_path)
    return filename, ok


def main():
    os.makedirs(download_dir, exist_ok=True)

    # ---- Step 1: Collect all needed images and find their URLs ----
    print("=" * 70)
    print("Step 1: Scanning JSONL files to collect image info ...")
    print("=" * 70)

    # filename -> url (only for images that need downloading)
    needed = {}          # filename -> url
    total_count = 0
    exist_count = 0
    no_url_list = []     # (jsonl_basename, filename) where URL was not found

    for jsonl_path in input_jsonl_files:
        if not os.path.exists(jsonl_path):
            print(f"  [SKIP] File not found: {jsonl_path}")
            continue

        file_total = 0
        file_exist = 0
        file_need = 0

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  [WARN] {os.path.basename(jsonl_path)} line {line_no}: JSON parse error: {e}",
                          file=sys.stderr)
                    continue

                images = data.get("images", [])
                messages = data.get("messages", [])

                # Build filename->URL map from this trajectory's messages
                fn_to_url = extract_urls_from_messages(messages)

                for img_path in images:
                    filename = os.path.basename(img_path)
                    # Skip default placeholders
                    if filename.startswith("default."):
                        continue

                    total_count += 1
                    file_total += 1
                    local_path = os.path.join(download_dir, filename)

                    if os.path.exists(local_path):
                        exist_count += 1
                        file_exist += 1
                        continue

                    # Find URL for this filename
                    if filename in fn_to_url:
                        if filename not in needed:
                            needed[filename] = fn_to_url[filename]
                            file_need += 1
                    else:
                        no_url_list.append((os.path.basename(jsonl_path), filename))

        print(f"  {os.path.basename(jsonl_path)}: "
              f"{file_total} images, {file_exist} exist, {file_need} to download")

    print(f"\nSummary: {total_count} total, {exist_count} already exist, "
          f"{len(needed)} to download")

    if no_url_list:
        print(f"\n  [WARN] {len(no_url_list)} images have no matching URL in messages:")
        for jsonl_name, fname in no_url_list[:20]:
            print(f"    {jsonl_name}: {fname}")
        if len(no_url_list) > 20:
            print(f"    ... and {len(no_url_list) - 20} more")

    if not needed:
        print("\nAll images already exist locally. Nothing to download.")
        return

    # ---- Step 2: Download missing images concurrently ----
    print("\n" + "=" * 70)
    print(f"Step 2: Downloading {len(needed)} images (workers={MAX_WORKERS}) ...")
    print("=" * 70)

    tasks = []
    for filename, url in needed.items():
        local_path = os.path.join(download_dir, filename)
        tasks.append((filename, url, local_path))

    success = 0
    fail = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(worker, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            _filename, ok = future.result()
            if ok:
                success += 1
            else:
                fail += 1
            # Print progress periodically
            if i % 50 == 0 or i == len(tasks):
                elapsed = time.time() - t0
                print(f"  Progress: {i}/{len(tasks)} | "
                      f"OK: {success} | Fail: {fail} | "
                      f"Time: {elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"\nDone! Downloaded: {success}, Failed: {fail}, Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
