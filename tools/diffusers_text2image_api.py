#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI Worker for Qwen-Image-Lightning Text-to-Image (Qwen-Image + 4-step Lightning LoRA).

Saves generated images to a local output directory served over HTTP (`/files/<name>.png`)
and returns a URL directly consumable by VisionCreator-R1 RL training and evaluation.

Usage:
    MODEL_DIR=/path/to/Qwen-Image \
    LORA_PATH=/path/to/Qwen-Image-Lightning/Qwen-Image-Lightning-4steps-V1.0.safetensors \
    PUBLIC_BASE_URL=http://127.0.0.1:8100 \
    python3 diffusers_text2image_api.py --host 0.0.0.0 --port 8100 --gpu-id 0
"""

import argparse
import math
import os
import time
import uuid
from pathlib import Path
from typing import Optional

import torch
import uvicorn
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

app = FastAPI(title="Qwen-Image-Lightning Text2Image Worker", version="1.0.0")

OUTPUT_DIR = Path(os.environ.get("TOOL_OUTPUT_DIR", "./outputs/t2i")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(OUTPUT_DIR)), name="files")

_PIPE = None
_DEVICE = "cuda:0"
_PUBLIC_BASE_URL = "http://127.0.0.1:8100"
_INFERENCE_STEPS = 4

SUPPORTED_SIZES = {
    "1024x1024": (1024, 1024),
    "1024x768": (1024, 768),
    "768x1024": (768, 1024),
    "1080x720": (1080, 720),
    "720x1080": (720, 1080),
}


class Text2ImageRequest(BaseModel):
    prompt: str = Field(..., description="Text description of the image to generate")
    size: Optional[str] = Field(default="1024x1024", description="Output resolution, e.g. '1024x1024'")
    seed: Optional[int] = Field(default=None, description="Optional random seed")
    num_inference_steps: Optional[int] = Field(default=None, description="Override denoising steps")


class Text2ImageResponse(BaseModel):
    success: bool
    image_url: Optional[str] = None
    processing_time: float
    error_message: Optional[str] = None


def parse_size(size_str: Optional[str]) -> tuple[int, int]:
    if not size_str:
        return 1024, 1024
    if size_str in SUPPORTED_SIZES:
        return SUPPORTED_SIZES[size_str]
    try:
        w, h = map(int, size_str.lower().split("x"))
        if w > h:
            return 1024, 768
        if w < h:
            return 768, 1024
        return 1024, 1024
    except Exception:
        return 1024, 1024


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
    pipe = DiffusionPipeline.from_pretrained(
        model_dir, transformer=transformer, scheduler=scheduler, torch_dtype=torch_dtype
    )
    if lora_path:
        pipe.load_lora_weights(lora_path)
    return pipe.to(device)


@app.get("/health")
async def health():
    return {"status": "ok", "device": _DEVICE, "loaded": _PIPE is not None}


@app.post("/text2image", response_model=Text2ImageResponse)
async def text2image(req: Text2ImageRequest):
    start = time.time()
    try:
        if _PIPE is None:
            raise RuntimeError("Pipeline is not loaded.")
        width, height = parse_size(req.size)
        steps = req.num_inference_steps or _INFERENCE_STEPS
        generator = None
        if req.seed is not None:
            generator = torch.Generator(device=_DEVICE).manual_seed(req.seed)

        with torch.inference_mode():
            out = _PIPE(
                prompt=req.prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                true_cfg_scale=1.0,
                generator=generator,
            )
            image = out.images[0]

        filename = f"{uuid.uuid4().hex}.png"
        save_path = OUTPUT_DIR / filename
        image.save(save_path, format="PNG")
        image_url = f"{_PUBLIC_BASE_URL.rstrip('/')}/files/{filename}"
        return Text2ImageResponse(
            success=True,
            image_url=image_url,
            processing_time=round(time.time() - start, 3),
        )
    except Exception as e:
        return Text2ImageResponse(
            success=False,
            image_url=None,
            processing_time=round(time.time() - start, 3),
            error_message=str(e),
        )


def main():
    global _PIPE, _DEVICE, _PUBLIC_BASE_URL, _INFERENCE_STEPS
    parser = argparse.ArgumentParser(description="Qwen-Image-Lightning Text2Image Worker")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--model-dir", default=os.environ.get("T2I_MODEL_DIR", "Qwen/Qwen-Image"))
    parser.add_argument("--lora-path", default=os.environ.get("T2I_LORA_PATH", ""))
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
