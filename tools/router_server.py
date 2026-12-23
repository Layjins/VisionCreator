#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round-robin FastAPI Router for Multi-GPU Text2Image / Image2Image Tool Workers.

Aggregates multiple worker endpoints (configured via WORKER_ENDPOINTS env var or --workers)
behind a single port (default 9022 for text2image, 9033 for image2image).

Example:
    python3 router_server.py --mode text2image --port 9022 \
        --workers http://127.0.0.1:8100 http://127.0.0.1:8101
    python3 router_server.py --mode image2image --port 9033 \
        --workers http://127.0.0.1:8200 http://127.0.0.1:8201
"""

import argparse
import itertools
import os
import threading
from typing import List

import aiohttp
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="VisionCreator-R1 Tool Router", version="1.0.0")

_WORKERS: List[str] = []
_CYCLE = None
_LOCK = threading.Lock()
_MODE = "text2image"
_TIMEOUT = 300


def _next_worker() -> str:
    with _LOCK:
        return next(_CYCLE)


@app.get("/health")
async def health():
    return {"status": "ok", "mode": _MODE, "workers": _WORKERS}


async def _forward(endpoint_path: str, payload: dict):
    last_err = None
    for _ in range(max(1, len(_WORKERS))):
        worker = _next_worker().rstrip("/")
        url = f"{worker}/{endpoint_path.lstrip('/')}"
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_TIMEOUT)) as session:
                async with session.post(url, json=payload) as resp:
                    data = await resp.json()
                    if resp.status == 200:
                        return JSONResponse(content=data, status_code=200)
                    last_err = f"Worker {url} returned HTTP {resp.status}: {data}"
        except Exception as e:
            last_err = f"Worker {url} error: {e}"
    if _MODE == "text2image":
        return JSONResponse(
            content={"success": False, "image_url": None, "processing_time": 0.0, "error_message": last_err},
            status_code=503,
        )
    return JSONResponse(content={"content": [], "result": {}, "code": -1, "msg": last_err}, status_code=503)


@app.post("/text2image")
async def route_text2image(request: Request):
    payload = await request.json()
    return await _forward("text2image", payload)


@app.post("/image2image")
async def route_image2image(request: Request):
    payload = await request.json()
    return await _forward("image2image", payload)


def main():
    global _WORKERS, _CYCLE, _MODE, _TIMEOUT
    parser = argparse.ArgumentParser(description="Multi-GPU Image Tool Router")
    parser.add_argument("--mode", choices=["text2image", "image2image"], required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--workers", nargs="+", default=None, help="Worker base URLs")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()

    _MODE = args.mode
    _TIMEOUT = args.timeout
    port = args.port or (9022 if _MODE == "text2image" else 9033)

    workers = args.workers
    if not workers:
        env_workers = os.environ.get("WORKER_ENDPOINTS", "")
        workers = [w.strip() for w in env_workers.split(",") if w.strip()]
    if not workers:
        default_port = 8100 if _MODE == "text2image" else 8200
        workers = [f"http://127.0.0.1:{default_port}"]

    _WORKERS = workers
    _CYCLE = itertools.cycle(_WORKERS)
    uvicorn.run(app, host=args.host, port=port)


if __name__ == "__main__":
    main()
