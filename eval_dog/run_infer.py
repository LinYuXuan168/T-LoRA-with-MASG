"""Generate the dog evaluation set with the official SD-XL T-LoRA inferencer.

Paper protocol for one concept:
- 15 images of the neutral prompt used for image similarity
- 5 images for each of the 25 DreamBooth live-subject prompts
Inference uses bf16 so SD-XL at 1024 fits a 24GB GPU. The sampler, guidance,
step count, and checkpoint loader are the repository's inference.py path.
"""
import argparse
import sys

import torch
import yaml

from tlora.inferencer_sdxl import inferencers


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--checkpoint_idx", default="800")
    parser.add_argument("--num_inference_steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--version", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--shard", type=int, choices=range(4))
    return parser.parse_args()


BASE = ["a photo of {0}"]
CONTEXT = [
    "a {0} in the jungle",
    "a {0} in the snow",
    "a {0} on the beach",
    "a {0} on a cobblestone street",
    "a {0} on top of pink fabric",
    "a {0} on top of a wooden floor",
    "a {0} with a city in the background",
    "a {0} with a mountain in the background",
    "a {0} with a blue house in the background",
    "a {0} on top of a purple rug in a forest",
    "a {0} wearing a red hat",
    "a {0} wearing a santa hat",
    "a {0} wearing a rainbow scarf",
    "a {0} wearing a black top hat and a monocle",
    "a {0} in a chef outfit",
    "a {0} in a firefighter outfit",
    "a {0} in a police outfit",
    "a {0} wearing pink glasses",
    "a {0} wearing a yellow shirt",
    "a {0} in a purple wizard outfit",
    "a red {0}",
    "a purple {0}",
    "a shiny {0}",
    "a wet {0}",
    "a cube shaped {0}",
]


def main():
    args = parse_args()
    args.prompts = "#".join(BASE + CONTEXT)
    args.num_images_per_prompt = 5
    args.replace_inference_output = False
    with open(args.config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    base = BASE
    context = CONTEXT
    if args.shard is not None:
        # The neutral prompt accounts for three context prompts' worth of images.
        shards = [CONTEXT[:4], CONTEXT[4:11], CONTEXT[11:18], CONTEXT[18:25]]
        base = BASE if args.shard == 0 else []
        context = shards[args.shard]
    inferencer = inferencers[config["trainer_class"]](
        config, args, base + context, dtype=torch.bfloat16
    )
    inferencer.setup()
    inferencer.num_images_per_prompt = 15
    inferencer.generate_with_prompt_list(base, 15, args.batch_size)
    inferencer.num_images_per_prompt = 5
    inferencer.generate_with_prompt_list(context, 5, args.batch_size)
    print("SAMPLES", inferencer.samples_path, flush=True)


if __name__ == "__main__":
    sys.exit(main())
