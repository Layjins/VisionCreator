# Visual Generation Tools & vLLM Judge / Agent Serving

VisionCreator-R1 uses **Qwen-Image-Fast** (`Qwen-Image` + `Qwen-Image-Edit-2509` accelerated with 4-step `Qwen-Image-Lightning` LoRA) as its callable image generation and editing backend, and **vLLM** to serve both the RL reward judges (`Qwen3-VL-32B-Thinking`, `Qwen3-30B-A3B`) and the evaluated agent model.

> **Workspace Path Convention**: All commands below assume you run from the repository root (`git clone https://github.com/Layjins/VisionCreator.git && cd VisionCreator`).

---

## 1. Environment Setup

We recommend separate lightweight environments for Diffusers tool workers and vLLM servers (or a unified CUDA 12.4+ environment if package versions align):

```bash
# Option A: Diffusers Tool Environment
conda create -n vcr1_tools python=3.10 -y
conda activate vcr1_tools
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r tools/requirements.txt
pip install git+https://github.com/huggingface/diffusers.git

# Option B: vLLM Serving Environment (for Judge VLM / Plan LLM / Agent Evaluation)
conda create -n vcr1_vllm python=3.10 -y
conda activate vcr1_vllm
pip install vllm>=0.11.0 qwen-vl-utils
```

---

## 2. Download Models

```bash
# Visual generation tools (Qwen-Image-Fast)
huggingface-cli download Qwen/Qwen-Image --local-dir ./models/Qwen-Image
huggingface-cli download Qwen/Qwen-Image-Edit-2509 --local-dir ./models/Qwen-Image-Edit-2509
huggingface-cli download lightx2v/Qwen-Image-Lightning --local-dir ./models/Qwen-Image-Lightning

# RL Reflection Judge (VLM) & Plan Judge (LLM, Stage 3)
huggingface-cli download Qwen/Qwen3-VL-32B-Thinking --local-dir ./models/Qwen3-VL-32B-Thinking
huggingface-cli download Qwen/Qwen3-30B-A3B --local-dir ./models/Qwen3-30B-A3B
```

---

## 3. Launch Text-to-Image & Image-to-Image Tool Services

> **Important**: Set `HOST_IP` to an IP address reachable by your RL training nodes and evaluation machine (do **not** leave it as `127.0.0.1` if training/evaluation runs on a different host, because generated images are served at `http://<HOST_IP>:<WORKER_PORT>/files/<uuid>.png`).

```bash
conda activate vcr1_tools

# Text-to-Image (GPUs 0-3, worker ports 8100-8103, router on port 9022)
MODE=text2image GPU_IDS="0 1 2 3" HOST_IP=<TOOL_HOST_IP> \
MODEL_DIR=./models/Qwen-Image \
LORA_PATH=./models/Qwen-Image-Lightning/Qwen-Image-Lightning-4steps-V1.0.safetensors \
bash tools/start_multi_gpu_tools.sh

# Image-to-Image / Multi-Image Consistency (GPUs 4-7, worker ports 8200-8203, router on port 9033)
MODE=image2image GPU_IDS="4 5 6 7" HOST_IP=<TOOL_HOST_IP> \
MODEL_DIR=./models/Qwen-Image-Edit-2509 \
LORA_PATH=./models/Qwen-Image-Lightning/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors \
bash tools/start_multi_gpu_tools.sh
```

---

## 4. Launch vLLM Servers

```bash
conda activate vcr1_vllm

# Reflection VLM Judge (port 8000) — or serve VisionCreator-R1-Stage2-SFT / VisionCreator-R1 for evaluation
MODEL_PATH=./models/Qwen3-VL-32B-Thinking \
SERVED_MODEL_NAME=Qwen3-VL-32B-Thinking \
PORT=8000 TP_SIZE=8 \
bash tools/start_vllm_server.sh

# Plan LLM Judge (port 8001, required for RPCO Stage 3 RL & VCR-SFT trajectory filtering)
MODEL_PATH=./models/Qwen3-30B-A3B \
SERVED_MODEL_NAME=Qwen3-30B-A3B \
PORT=8001 TP_SIZE=4 \
bash tools/start_vllm_server.sh
```

---

## 5. Health Check & Smoke Test

```bash
T2I_HEALTH_URL="http://<TOOL_HOST_IP>:9022/health" \
I2I_HEALTH_URL="http://<TOOL_HOST_IP>:9033/health" \
REFLECT_JUDGE_API_BASE="http://<VLM_HOST_IP>:8000/v1" \
PLAN_JUDGE_API_BASE="http://<PLAN_HOST_IP>:8001/v1" \
bash tools/check_services.sh

# Optional: test one text2image request end-to-end
curl -s -X POST "http://<TOOL_HOST_IP>:9022/text2image" \
    -H "Content-Type: application/json" \
    -d '{"prompt": "a red apple on a wooden table, studio lighting", "size": "1024x1024"}'
```
