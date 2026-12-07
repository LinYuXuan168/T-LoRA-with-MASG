#!/usr/bin/env bash
# Official SD-XL T-LoRA schedule from the README:
# 800 steps, resolution 1024, ortho rank 64 / min rank 32, one dog image.
# bf16 instead of fp32 so the run fits on a 24GB RTX 4090. No wandb.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${TLORA_WORK_ROOT:-$(dirname "$REPO")}"
MODEL="$ROOT/models/stabilityai-stable-diffusion-xl-base-1.0"
OUT="$REPO/trained-tlora_cat"


export HF_HOME="$ROOT/hf-cache"
export HUGGINGFACE_HUB_CACHE="$ROOT/hf-cache/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "$REPO"
exec "$ROOT/tlora-env/bin/python" -u train.py \
  --pretrained_model_name_or_path="$MODEL" \
  --train_data_dir="$REPO/concepts/dreambooth/dataset/cat" \
  --output_dir="$OUT" \
  --mixed_precision="bf16" \
  --trainer_type="ortho_lora" \
  --trainer_class="sdxl_tlora" \
  --num_train_epochs=800 \
  --checkpointing_steps=100 \
  --resolution=1024 \
  --train_batch_size=1 \
  --dataloader_num_workers=0 \
  --placeholder_token="sks" \
  --class_name="cat" \
  --seed=0 \
  --lora_rank=64 \
  --min_rank=32 \
  --sig_type="last" \
  --one_image="02.jpg"
