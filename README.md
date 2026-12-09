# T-LoRA with Spatial Attention Gating

This repository extends T-LoRA for single-image subject customization with Stable Diffusion XL (SDXL). You can enable spatial attention gating during training, apply it to an existing T-LoRA checkpoint at inference, or evaluate both together. [Upstream T-LoRA](https://github.com/ControlGenAI/T-LoRA) · [Paper](https://arxiv.org/abs/2507.05964)

T-LoRA varies the active adapter rank across diffusion timesteps. Spatial gating adds a per-position scale to the LoRA output residual in cross-attention. It sums the attention probabilities for the subject phrase, averages across heads, and normalizes across image positions. With a strength of `0.5`, the scale ranges from `0.5` at the lowest response to `1.0` at the highest. A flat response uses a scale of `1.0`.

During training, the gate is computed independently for each subject image and detached from the gradient graph. Class images used for prior preservation bypass the gate. The gate adds no trainable parameters, and the adapter retains the original T-LoRA checkpoint format.

## Set up SDXL

The SDXL commands below use Bash on Linux with a CUDA-capable NVIDIA GPU. This setup uses the dependency versions from the SDXL smoke run. The repository also includes the upstream Conda environment export in [tlora_env.yml](tlora_env.yml).

```bash
git clone https://github.com/LinYuXuan168/T-LoRA-with-MASG.git
cd T-LoRA-with-MASG

conda create -y -n tlora-sdxl python=3.10 pip
conda activate tlora-sdxl

python -m pip install torch==2.2.2 torchvision==0.17.2 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.26.4 huggingface-hub==0.20.3 \
  diffusers==0.25.1 transformers==4.37.1 accelerate==0.27.2 \
  wandb==0.16.6 safetensors==0.4.4 Pillow==10.2.0 \
  PyYAML==6.0.1 ftfy==6.3.1 tqdm==4.65.0
```

The scripts load SDXL Base and the fixed SDXL VAE from Hugging Face. You can also pass a local SDXL model directory to `--pretrained_model_name_or_path`. Make the VAE available in the Hugging Face cache if running offline.

## Train on one image

Set `INSTANCE_DIR` to the directory containing your training image and replace `02.jpg` with its filename. For the example dog, use the [upstream sample directory](https://github.com/ControlGenAI/T-LoRA/tree/main/dog_example). The following run uses one optimizer update at 256 × 256 to check the training path.

```bash
INSTANCE_DIR="/absolute/path/to/dog-images"
mkdir -p ../tlora-runs
RUN_ROOT="$(mktemp -d ../tlora-runs/sdxl-dog-XXXXXX)"

python train.py \
  --pretrained_model_name_or_path stabilityai/stable-diffusion-xl-base-1.0 \
  --train_data_dir "$INSTANCE_DIR" \
  --output_dir "$RUN_ROOT" \
  --one_image 02.jpg \
  --class_name dog \
  --placeholder_token sks \
  --trainer_class sdxl_tlora \
  --trainer_type lora \
  --mixed_precision bf16 \
  --resolution 256 \
  --train_batch_size 1 \
  --dataloader_num_workers 0 \
  --num_train_epochs 1 \
  --lora_rank 4 \
  --min_rank 2 \
  --spatial_gate_strength 0.5 \
  --seed 0

RUN_DIR="$(find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -type d -print -quit)"
CHECKPOINT=1
```

The run directory contains `logs/hparams.yml` and `checkpoint-1/pytorch_lora_weights.safetensors`. The configuration records the training gate strength. For a matched training control, repeat with the same image, seed, and options and set `--spatial_gate_strength 0` in a fresh output directory.

For a longer single-image run, you can use `--trainer_type ortho_lora`, `--resolution 1024`, `--num_train_epochs 800`, `--checkpointing_steps 100`, `--lora_rank 64`, and `--min_rank 32`. Set `CHECKPOINT=800` after that run. The training loop takes one optimizer step per value counted by `--num_train_epochs`. The one-step smoke test verifies checkpoint creation and loading. Image-quality gains and the training memory cost at 1024 × 1024 still need evaluation.

## Generate images and compare inference modes

### Standard T-LoRA inference

Use any SDXL checkpoint produced by the trainer. This entry point generates with standard T-LoRA inference even when the adapter was trained with spatial gating. In each prompt, `{0}` expands to the subject phrase, such as `sks dog`. Separate prompts with `#`.

```bash
python inference.py \
  --config_path "$RUN_DIR/logs/hparams.yml" \
  --checkpoint_idx "$CHECKPOINT" \
  --prompts 'a photo of {0} in the snow#a photo of {0} in a forest' \
  --num_images_per_prompt 1 \
  --num_inference_steps 25 \
  --guidance_scale 5.0 \
  --seed 0
```

Images are written under `checkpoint-<N>/samples/` in the run directory.

### Spatial-gate comparison

Run the comparison with the same checkpoint, prompt, and initial noise across all three modes. Use `{subject}` exactly once in each `--prompt`. The destination directory must be new. The example uses three denoising steps at 256 × 256 for a quick check. Increase `--steps` and `--size` for a full comparison.

```bash
python tlora-spatial-attention-gate/run.py \
  --tlora-repo . \
  --config "$RUN_DIR/logs/hparams.yml" \
  --checkpoint-dir "$RUN_DIR/checkpoint-$CHECKPOINT" \
  --output-dir "$RUN_DIR/gate-comparison" \
  --prompt 'a photo of {subject} in the snow' \
  --seeds 0 \
  --steps 3 \
  --size 256 \
  --guidance-scale 5.0 \
  --strength 0.5
```

| Mode | Inference behavior |
| --- | --- |
| `baseline` | Standard T-LoRA |
| `global` | Uniform spatial scaling using the mean gate recorded for each corresponding layer and denoising step |
| `spatial` | Per-position scaling using subject-token attention |

Each prompt and seed gets three images, a side-by-side `comparison.png`, and `case.json` with gate statistics. The output root also contains `run.json` with the generation settings. The inference gate processes one image at a time and requires that both SDXL tokenizers locate the same subject token positions.

Compare `spatial` with `global` to assess the effect of spatial placement at matched mean gate strength. These two modes both use explicit cross-attention scores. The baseline uses PyTorch SDPA, so comparisons with it also include any numerical differences between the attention paths. To study training-time gating, run the same comparison for the gated-training checkpoint and its training control.

The CPU smoke test uses tiny models to check gate replay, CFG branch handling, and zero-strength agreement.

```bash
python tlora-spatial-attention-gate/smoke_test.py .
```

## Upstream FLUX and PEFT implementations

The `flux/` directory contains the upstream FLUX.1-dev T-LoRA implementation. Run it in a separate Python environment with CUDA PyTorch and torchvision. The install command below uses the existing dependency filename and maps its `yaml` entry to the PyYAML package.

```bash
cd flux
python -m pip install -r <(sed 's/^yaml$/PyYAML/' requirments.txt)

python run.py \
  --pretrained_model_name_or_path black-forest-labs/FLUX.1-dev \
  --instance_data_dir /absolute/path/to/dog-images \
  --output_dir ../../tlora-runs/flux-dog \
  --class_name dog \
  --placeholder_token sks \
  --one_image 02.jpg \
  --tlora --rank 32 --min_rank 1 \
  --max_train_steps 1000 --checkpointing_steps 100

python run_inference.py \
  --exp /absolute/path/to/the/flux-experiment \
  --checkpoint_idx 800 \
  --prompts 'a photo of {0} in the snow'
```

FLUX saves `lora.pt` in each checkpoint directory. For PEFT adapters and LoRAShop multi-concept generation, see the separate [upstream PEFT branch](https://github.com/ControlGenAI/T-LoRA/tree/peft).

## Citation and license

The original T-LoRA work is by Vera Soboleva, Aibek Alanov, Andrey Kuznetsov, and Konstantin Sobolev. The upstream source is distributed under the [MIT License](LICENSE).

```bibtex
@misc{soboleva2025tlorasingleimagediffusion,
  title         = {T-LoRA: Single Image Diffusion Model Customization Without Overfitting},
  author        = {Vera Soboleva and Aibek Alanov and Andrey Kuznetsov and Konstantin Sobolev},
  year          = {2025},
  eprint        = {2507.05964},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2507.05964}
}
```
