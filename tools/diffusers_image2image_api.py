#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI Worker for Qwen-Image-Edit-2509-Lightning-4steps-V1.0 (Image-to-Image / Multi-Image Edit).

Supports both single-image editing (`mode="edit"`) and multi-reference consistency generation
(`mode="consistency"`), returning the exact response format expected by `SandboxImage2ImageTool`.

Usage:
    I2I_MODEL_DIR=/path/to/Qwen-Image-Edit-2509 \
    I2I_LORA_PATH=/path/to/Qwen-Image-Lightning/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors \
    PUBLIC_BASE_URL=http://127.0.0.1:8200 \
    python3 diffusers_image2image_api.py --host 0.0.0.0 --port 8200 --gpu-id 0
"""

import argparse
import base64
import io
import math
import os
import time
import uuid
from pathlib import Path
from typing import List, Optional, Union

import requests
import torch
import uvicorn
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

app = FastAPI(title="Qwen-Image-Edit-2509-Lightning Worker", version="1.0.0")

OUTPUT_DIR = Path(os.environ.get("TOOL_OUTPUT_DIR", "./outputs/i2i")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(OUTPUT_DIR)), name="files")

_PIPE = None
_DEVICE = "cuda:0"
_PUBLIC_BASE_URL = "http://127.0.0.1:8200"
_INFERENCE_STEPS = 4


class Image2ImageRequest(BaseModel):
    prompt: str = Field(..., description="Image editing or consistency generation instruction")
    img_url: Union[str, List[str]] = Field(..., description="Input image URL/path or list of URLs/paths")
    mode: str = Field(default="consistency", description="'edit' or 'consistency'")
    seed: Optional[int] = Field(default=None)
    num_inference_steps: Optional[int] = Field(default=None)


class Image2ImageResponse(BaseModel):
    content: List[dict]
    result: dict = Field(default_factory=dict)
    code: int
    msg: str


def load_image(src: str) -> Image.Image:
    if src.startswith("data:image"):
        _, b64 = src.split(",", 1)
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if src.startswith("http://") or src.startswith("https://"):
        resp = requests.get(src, timeout=30)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    return Image.open(src).convert("RGB")


def load_pipeline(model_dir: str, lora_path: Optional[str], device: str):
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    scheduler_config = {
        "base_image_seq_len": 256,
        "base_shift": math.log(3),
        "invert_sigmas": False,
        "max_image_seq_len": 8192,
        "max_shift": math.log(3),
        "num_train_timesteps": 1000,
        "shift": 1.0,
        "shift_terminal": None,
        "stochastic_sampling": False,
        "time_shift_type": "exponential",
        "use_beta_sigmas": False,
        "use_dynamic_shifting": True,
        "use_exponential_sigmas": False,
        "use_karras_sigmas": False,
    }
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        model_dir, subfolder="transformer", torch_dtype=torch_dtype
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        model_dir, transformer=transformer, scheduler=scheduler, torch_dtype=torch_dtype
    )
    if lora_path:
        pipe.load_lora_weights(lora_path)
    return pipe.to(device)


@app.get("/health")
async def health():
    return {"status": "ok", "device": _DEVICE, "loaded": _PIPE is not None}


@app.post("/image2image", response_model=Image2ImageResponse)
async def image2image(req: Image2ImageRequest):
    start = time.time()
    try:
        if _PIPE is None:
            raise RuntimeError("Pipeline is not loaded.")
        urls = [req.img_url] if isinstance(req.img_url, str) else list(req.img_url)
        if not urls:
            raise ValueError("img_url must be non-empty.")

        input_images = [load_image(u) for u in urls]
        pipe_image = input_images[0] if len(input_images) == 1 else input_images
        steps = req.num_inference_steps or _INFERENCE_STEPS
        generator = None
        if req.seed is not None:
            generator = torch.Generator(device=_DEVICE).manual_seed(req.seed)

        with torch.inference_mode():
            out = _PIPE(
                image=pipe_image,
                prompt=req.prompt,
                num_inference_steps=steps,
                true_cfg_scale=1.0,
                generator=generator,
            )
            result_img = out.images[0]

        filename = f"{uuid.uuid4().hex}.png"
        save_path = OUTPUT_DIR / filename
        result_img.save(save_path, format="PNG")
        image_url = f"{_PUBLIC_BASE_URL.rstrip('/')}/files/{filename}"
        elapsed = round(time.time() - start, 3)

        return Image2ImageResponse(
            content=[{"type": "image", "value": image_url, "suffix": "png", "format": "url"}],
            result={"image_url": image_url, "processing_time": elapsed, "mode": req.mode},
            code=0,
            msg="success",
        )
    except Exception as e:
        return Image2ImageResponse(
            content=[],
            result={"processing_time": round(time.time() - start, 3)},
            code=-1,
            msg=str(e),
        )


def main():
    global _PIPE, _DEVICE, _PUBLIC_BASE_URL, _INFERENCE_STEPS
    parser = argparse.ArgumentParser(description="Qwen-Image-Edit-2509-Lightning Worker")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8200)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--model-dir", default=os.environ.get("I2I_MODEL_DIR", "Qwen/Qwen-Image-Edit-2509"))
    parser.add_argument("--lora-path", default=os.environ.get("I2I_LORA_PATH", ""))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--public-base-url", default=os.environ.get("PUBLIC_BASE_URL", ""))
    args = parser.parse_args()

    _DEVICE = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    _INFERENCE_STEPS = args.steps
    _PUBLIC_BASE_URL = args.public_base_url or f"http://127.0.0.1:{args.port}"

    _PIPE = load_pipeline(args.model_dir, args.lora_path or None, _DEVICE)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
