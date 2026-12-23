# RPCO Supervised Fine-Tuning (Stage 1 Bootstrap & Stage 2 Advantage-Complementary Fusion)

This directory contains the **ms-swift + Megatron-LM** scripts and minimal patch used to reproduce RPCO Stage 1 & Stage 2 SFT on `Qwen3-VL-32B-Thinking`:
- **Stage 1 Bootstrap SFT**: Trains `Qwen3-VL-32B-Thinking` on single-image UTPCR trajectories (`VCR-SFT/stage1_single_coldstart.jsonl`) to initialize the five-tag closed-loop format.
- **Stage 2 Advantage-Complementary SFT**: Fuses reflection-strong single-image trajectories (`stage2_single_*.jsonl`) and planning-strong multi-image trajectories (`stage2_multi_*.jsonl`) on **VCR-SFT**, producing the `VisionCreator-R1-Stage2-SFT` checkpoint.

> **Shortcut**: If you want to directly reproduce RPCO Stage 3 RL without running SFT from scratch, you can download our released `VisionCreator-R1-Stage2-SFT` checkpoint directly and jump to [`rl/README.md`](../rl/README.md).
>
> **Workspace Path Convention**: All commands below assume you run from the repository root after `git clone https://github.com/Layjins/visioncreator.git && cd visioncreator` (with HuggingFace models placed under `./models/` and datasets under `./datasets/`).

---

## 1. Hardware & Software Requirements

### Recommended Hardware
- **3 nodes x 8 GPUs** (24 GPUs total, 80 GB+ VRAM per GPU such as NVIDIA H100/A100/H20) with `TP=4, PP=2, sequence_parallel=true, packing=true, max_length=52000`.
- For smaller clusters (e.g., 1 node x 8 GPUs), keep `TP=4, PP=2`, set `NNODES=1`, and adjust `--global_batch_size` (e.g. `16` or `32`) accordingly.

### Verified Software Stack (Isolated Conda/Venv Environment)

> **Important**: Keep the **SFT environment** (`ms-swift` + `Megatron-LM`) strictly separate from the **RL environment** (`verl` + `SGLang`), as they pin different `transformers` / `torch` / `flash-attn` versions.

| Component | Recommended / Verified Version |
| :--- | :--- |
| Python | `3.10` or `3.11` |
| CUDA | `12.4` or `12.8` |
| PyTorch | `2.6.0` - `2.8.0` (matching CUDA) |
| `flash-attn` | `2.7.4` - `2.8.2` |
| `Megatron-LM` | Branch `core_r0.13.0`, commit `73a28a107` |
| `ms-swift` | Commit `0b936607` + `sft/patches/ms_swift_20251017.patch` |
| `transformer-engine` | Compatible with PyTorch + CUDA (`pip install transformer-engine[pytorch]`) |

---

## 2. Step-by-Step Environment Installation

```bash
# 1. Create an isolated SFT environment
conda create -n vcr1_sft python=3.10 -y
conda activate vcr1_sft

# 2. Install PyTorch (adjust cu124/cu128 to your driver) & core kernels
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install flash-attn==2.8.2 --no-build-isolation
pip install msgspec qwen-vl-utils pillow deepspeed tensorboard

# 3. Clone Megatron-LM (core_r0.13.0, commit 73a28a107)
git clone -b core_r0.13.0 https://github.com/NVIDIA/Megatron-LM.git ./third_party/Megatron-LM
git -C ./third_party/Megatron-LM checkout 73a28a107

# 4. Clone ms-swift (commit 0b936607) and apply our minimal 5-file patch
git clone https://github.com/modelscope/ms-swift.git ./third_party/ms-swift
git -C ./third_party/ms-swift checkout 0b936607
git -C ./third_party/ms-swift apply "$(pwd)/sft/patches/ms_swift_20251017.patch"
pip install -e ./third_party/ms-swift

# 5. Verify installation
MEGATRON_LM_PATH="$(pwd)/third_party/Megatron-LM" \
PYTHONPATH="$(pwd)/third_party/ms-swift:${PYTHONPATH:-}" \
python3 -c "import swift; print('ms-swift OK:', swift.__version__)"
```

### What `sft/patches/ms_swift_20251017.patch` Changes
- `swift/megatron/utils/convert.py`: sets `no_gradient_accumulation_fusion=True` so MCore <-> HF conversion runs without custom APEX CUDA extensions.
- `swift/megatron/argument/megatron_args.py`: guards `res.pop('load')` when `load` is absent.
- `swift/llm/template/base.py`: cleanly aligns media items when `num_media > num_media_tags` in long multi-turn visual trajectories.
- `swift/llm/dataset/utils.py`: silences repetitive lazy-dataset tracebacks.
- `swift/plugin/loss_scale/loss_scale.py`: enables multi-turn agentic loss scaling.

---

## 3. Data Pre-Check & Base Model Preparation

### 3.1 Download Base Model and Convert HF -> MCore
```bash
huggingface-cli download Qwen/Qwen3-VL-32B-Thinking --local-dir ./models/Qwen3-VL-32B-Thinking

MODE=to_mcore \
INPUT_DIR=./models/Qwen3-VL-32B-Thinking \
OUTPUT_DIR=./models/Qwen3-VL-32B-Thinking_mcore \
MEGATRON_LM_PATH="$(pwd)/third_party/Megatron-LM" \
MS_SWIFT_PATH="$(pwd)/third_party/ms-swift" \
bash sft/scripts/convert_mcore_hf.sh
```

### 3.2 Validate Local Images in `VCR-SFT` (Recommended)
`VCR-SFT` packages `8,367 / 8,399` (`99.62%`) companion images under `VCR-SFT/images/`. Because `stage2_single_mm.jsonl` contains 23 historical rows whose third-party web input URLs expired before packaging, run the validator once to filter out rows with missing local files so training never hits `FileNotFoundError`:

```bash
python3 data_pipeline/convert_to_swift/validate_sft_jsonl.py \
    --root-image-dir ./datasets/VCR-SFT \
    --input-jsonl ./datasets/VCR-SFT/stage2_single_mm.jsonl \
    --output-jsonl ./datasets/VCR-SFT/stage2_single_mm_clean.jsonl
```

---

## 4. Run SFT Training

Run the same command on each node (`NODE_RANK=0, 1, ..., NNODES-1`) with `MASTER_ADDR` set to node 0's IP.

### Stage 1 Bootstrap SFT (Single-Image Cold-Start)
```bash
NNODES=3 NODE_RANK=0 MASTER_ADDR=<HEAD_IP> MASTER_PORT=29500 NPROC_PER_NODE=8 \
MEGATRON_LM_PATH="$(pwd)/third_party/Megatron-LM" \
MS_SWIFT_PATH="$(pwd)/third_party/ms-swift" \
BASE_MCORE_MODEL=./models/Qwen3-VL-32B-Thinking_mcore \
TRAIN_DATASETS="./datasets/VCR-SFT/stage1_single_coldstart.jsonl" \
ROOT_IMAGE_DIR=./datasets/VCR-SFT \
OUTPUT_DIR=./checkpoints/stage1_single_sft \
bash sft/scripts/train_stage1_single_sft.sh
```

### Stage 2 Advantage-Complementary SFT (`VCR-SFT`)
```bash
NNODES=3 NODE_RANK=0 MASTER_ADDR=<HEAD_IP> MASTER_PORT=29502 NPROC_PER_NODE=8 \
MEGATRON_LM_PATH="$(pwd)/third_party/Megatron-LM" \
MS_SWIFT_PATH="$(pwd)/third_party/ms-swift" \
BASE_MCORE_MODEL=./models/Qwen3-VL-32B-Thinking_mcore \
TRAIN_DATASETS="./datasets/VCR-SFT/stage2_single_text.jsonl ./datasets/VCR-SFT/stage2_single_mm_clean.jsonl ./datasets/VCR-SFT/stage2_single_multiobj.jsonl ./datasets/VCR-SFT/stage2_multi_general.jsonl ./datasets/VCR-SFT/stage2_multi_story.jsonl" \
ROOT_IMAGE_DIR=./datasets/VCR-SFT \
OUTPUT_DIR=./checkpoints/stage2_rpco_sft \
bash sft/scripts/train_stage2_rpco_sft.sh
```

---

## 5. Export SFT Checkpoint to HuggingFace Format (for RL)

To export a specific iteration (e.g., `iter_0000036`), verify `latest_checkpointed_iteration.txt` inside the checkpoint directory points to that iteration, then run:

```bash
MODE=to_hf \
INPUT_DIR=./checkpoints/stage2_rpco_sft/v0-xxxx \
OUTPUT_DIR=./checkpoints/stage2_rpco_sft/iter_00000036_hf \
MEGATRON_LM_PATH="$(pwd)/third_party/Megatron-LM" \
MS_SWIFT_PATH="$(pwd)/third_party/ms-swift" \
bash sft/scripts/convert_mcore_hf.sh
```
