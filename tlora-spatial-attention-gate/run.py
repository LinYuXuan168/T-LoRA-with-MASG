"""Generate paired SD-XL T-LoRA baseline, spatial, and global comparisons."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace


DEFAULT_REPO = Path(__file__).resolve().parents[1] / "papers" / "2507.05964v2" / "code"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlora-repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--config", type=Path, required=True, help="Original T-LoRA hparams.yml")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="A new directory for the comparison")
    parser.add_argument("--prompt", action="append", required=True, help="Repeat this flag; use {subject} once per prompt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--strength", type=float, default=0.5, help="Maximum attenuation of the output residual")
    parser.add_argument("--size", type=int, default=1024, help="Square generation size")
    args = parser.parse_args()

    if any(prompt.count("{subject}") != 1 for prompt in args.prompt):
        parser.error("each --prompt must contain exactly one {subject}")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct integers in [0, 2^32)")
    if args.steps < 1 or args.size < 8 or args.size % 8:
        parser.error("--steps must be positive and --size must be a positive multiple of 8")
    if not 0 <= args.strength <= 1 or not 0 <= args.guidance_scale < float("inf"):
        parser.error("--strength must be in [0, 1] and --guidance-scale must be finite and nonnegative")
    if not (args.tlora_repo / "tlora" / "inferencer_sdxl.py").is_file():
        parser.error("--tlora-repo must point to the original T-LoRA repository")
    if not args.config.is_file():
        parser.error("--config must point to an existing hparams.yml")
    if not (args.checkpoint_dir / "pytorch_lora_weights.safetensors").is_file():
        parser.error("--checkpoint-dir must contain pytorch_lora_weights.safetensors")
    if args.output_dir.exists():
        parser.error("--output-dir already exists; choose a new directory")
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compare(pipe, processor_type, args, prompt, token_indices, seed):
    import torch
    from spatial_gate import GateTrace, install_gate

    def generate():
        generator = torch.Generator(device=pipe._execution_device).manual_seed(seed)
        return pipe(
            prompt=prompt,
            generator=generator,
            num_images_per_prompt=1,
            height=args.size,
            width=args.size,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
        ).images[0]

    baseline = generate()
    trace = GateTrace(token_indices, args.strength, pipe.do_classifier_free_guidance)
    with install_gate(pipe.unet, processor_type, trace) as layers:
        spatial = generate()
        trace.replay = True
        global_scale = generate()
        stats = trace.summary(layers, expected_steps=pipe.num_timesteps)
    return {"baseline": baseline, "global": global_scale, "spatial": spatial}, stats


def main():
    args = parse_args()
    sys.path.insert(0, str(args.tlora_repo.resolve()))

    import torch
    import yaml
    from PIL import Image
    from spatial_gate import subject_token_indices
    from tlora.inferencer_sdxl import TLoraInferencerSDXL
    from tlora.model.lora import LoRACrossAttnProcessor
    from tlora.utils.seed import get_seed

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict) or config.get("trainer_class") != "sdxl_tlora" or config.get("trainer_type") not in {"ortho_lora", "lora"}:
        raise SystemExit("Expected an original SD-XL sdxl_tlora config (ortho_lora or lora).")
    if not torch.cuda.is_available():
        raise SystemExit("The official SD-XL T-LoRA inference runner requires a CUDA GPU.")

    config["output_dir"] = str(args.checkpoint_dir.resolve())
    loader_args = SimpleNamespace(
        checkpoint_idx=None, num_images_per_prompt=1, batch_size=1,
        replace_inference_output=False, version=0,
        guidance_scale=args.guidance_scale, num_inference_steps=args.steps,
    )
    inferencer = TLoraInferencerSDXL(config, loader_args, [])
    inferencer.setup()
    torch.backends.cudnn.deterministic = True
    pipe = inferencer.pipe
    subject = f"{config['placeholder_token']} {config['class_name']}"
    cases = []
    for template in args.prompt:
        prompt = template.replace("{subject}", subject)
        indices = subject_token_indices((pipe.tokenizer, pipe.tokenizer_2), prompt, subject)
        cases.append((template, prompt, indices))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    settings = {
        "tlora_repo": str(args.tlora_repo.resolve()),
        "config": str(args.config.resolve()),
        "checkpoint_dir": config["output_dir"],
        "subject_phrase": subject,
        "base_model": config["pretrained_model_name_or_path"],
        "rank": config["lora_rank"],
        "min_rank": config["min_rank"],
        "alpha_rank_scale": config["alpha_rank_scale"],
        "guidance_scale": args.guidance_scale,
        "strength": args.strength,
        "size": args.size,
        "steps": args.steps,
        "seeds": args.seeds,
        "prompts": args.prompt,
    }
    write_json(args.output_dir / "run.json", settings)

    for index, (template, prompt, token_indices) in enumerate(cases, 1):
        for input_seed in args.seeds:
            # Follow upstream inference.py with a batch of one and image index zero.
            seed = get_seed(template.replace("{subject}", "{0}"), 0, input_seed)
            print(f"Prompt {index}/{len(cases)}, seed {seed}: {prompt}", flush=True)
            images, stats = compare(pipe, LoRACrossAttnProcessor, args, prompt, token_indices, seed)
            case_dir = args.output_dir / f"prompt-{index:02d}-seed-{input_seed}"
            case_dir.mkdir()
            panel = Image.new("RGB", (3 * args.size, args.size))
            for column, (mode, image) in enumerate(images.items()):
                image.save(case_dir / f"{mode}.png")
                panel.paste(image, (column * args.size, 0))
            panel.save(case_dir / "comparison.png")
            write_json(case_dir / "case.json", {
                "prompt": prompt, "input_seed": input_seed, "generator_seed": seed,
                "token_indices": token_indices, "comparison_order": list(images), **stats,
            })


if __name__ == "__main__":
    main()
