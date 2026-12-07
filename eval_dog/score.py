"""Score one T-LoRA concept the way the paper defines IS, DINO-IS, and TS.

IS and DINO-IS use the 15 neutral-prompt images against the training photo.
TS uses the 25 DreamBooth live-subject prompts. Backgrounds are removed with a
dog mask before the image embeddings. This is one concept, not the paper's
25-concept mean.
"""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer, ViTImageProcessor, ViTModel

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "dog_example" / "02.jpg"
SAMPLES = (
    ROOT
    / "trained-tlora_dog_full"
    / "00001-8616-dog_example_tortho_lora64"
    / "checkpoint-800"
    / "samples"
    / "ns25_gs5.0"
    / "version_0"
)
OUT = ROOT / "eval_dog" / "scores.json"
DOG_CLASS = 12
DEVICE = "cuda"


def load_images(folder):
    files = sorted(folder.glob("*.png"), key=lambda path: int(path.stem))
    return files, [Image.open(path).convert("RGB") for path in files]


def dog_mask(segmenter, weights, image, size):
    preprocess = weights.transforms()
    batch = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = segmenter(batch)["out"]
    pred = logits.argmax(1)[0].cpu()
    pred = F.interpolate(
        pred[None, None].float(),
        size=size[::-1],
        mode="nearest",
    )[0, 0]
    return pred == DOG_CLASS


def apply_mask(image, mask):
    import numpy as np

    array = np.array(image.resize(mask.shape[::-1]))
    array[~mask.numpy()] = 0
    return Image.fromarray(array)


def embed_images(images, forward):
    vectors = []
    for image in images:
        vectors.append(forward(image))
    return torch.cat(vectors, dim=0)


def main():
    assert REAL.is_file(), REAL
    assert SAMPLES.is_dir(), SAMPLES
    real = Image.open(REAL).convert("RGB")
    neutral_dir = SAMPLES / "a photo of sks"
    neutral_files, neutral = load_images(neutral_dir)
    assert len(neutral) == 15, len(neutral)

    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    segmenter = deeplabv3_resnet50(weights=weights).to(DEVICE).eval()

    def masked(image):
        mask = dog_mask(segmenter, weights, image, image.size)
        if int(mask.sum()) < 0.01 * mask.numel():
            return image, False
        return apply_mask(image, mask), True

    real_m, real_ok = masked(real)
    neutral_m = []
    neutral_masked = 0
    for image in neutral:
        image_m, ok = masked(image)
        neutral_m.append(image_m)
        neutral_masked += int(ok)
    del segmenter
    torch.cuda.empty_cache()

    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(DEVICE).eval()
    clip_images = CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    clip_tokens = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    def clip_image(image):
        batch = clip_images(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            feat = clip.get_image_features(**batch)
        return feat / feat.norm(dim=-1, keepdim=True)

    def clip_text(text):
        batch = clip_tokens(text=[text], return_tensors="pt", padding=True).to(DEVICE)
        with torch.no_grad():
            feat = clip.get_text_features(**batch)
        return feat / feat.norm(dim=-1, keepdim=True)

    real_clip = clip_image(real_m)
    gen_clip = embed_images(neutral_m, clip_image)
    image_similarity = float((gen_clip * real_clip).sum(-1).mean())

    dino = ViTModel.from_pretrained("facebook/dino-vits16", local_files_only=True).to(DEVICE).eval()
    dino_proc = ViTImageProcessor.from_pretrained("facebook/dino-vits16", local_files_only=True)

    def dino_image(image):
        batch = dino_proc(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            feat = dino(**batch).last_hidden_state[:, 0]
        return feat / feat.norm(dim=-1, keepdim=True)

    real_dino = dino_image(real_m)
    gen_dino = embed_images(neutral_m, dino_image)
    dino_similarity = float((gen_dino * real_dino).sum(-1).mean())
    del dino
    torch.cuda.empty_cache()

    text_scores = []
    per_prompt = []
    for folder in sorted(path for path in SAMPLES.iterdir() if path.is_dir()):
        if folder.name == "a photo of sks":
            continue
        # Folder names keep only the placeholder. Generation used "sks dog".
        prompt = folder.name.replace("sks", "sks dog")
        _, images = load_images(folder)
        text = clip_text(prompt)
        image_feat = embed_images(images, clip_image)
        score = (image_feat * text).sum(-1)
        text_scores.append(score)
        per_prompt.append(
            {
                "prompt": prompt,
                "n": len(images),
                "ts": float(score.mean()),
            }
        )
    text_similarity = float(torch.cat(text_scores).mean())

    result = {
        "concept": "dog_example/02.jpg",
        "checkpoint": "checkpoint-800",
        "neutral_images": len(neutral),
        "neutral_files": [path.name for path in neutral_files],
        "context_prompts": len(per_prompt),
        "context_images": int(sum(item["n"] for item in per_prompt)),
        "real_mask_found": real_ok,
        "neutral_masks_found": neutral_masked,
        "IS": image_similarity,
        "DINO-IS": dino_similarity,
        "TS": text_similarity,
        "paper_T-LoRA-64": {"IS": 0.900, "DINO-IS": 0.802, "TS": 0.256},
        "note": "Single dog concept. Paper numbers are the mean of 25 concepts. Prompts are the DreamBooth live-subject set, not the unpublished T-LoRA complex prompts.",
        "per_prompt": per_prompt,
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({key: result[key] for key in ("IS", "DINO-IS", "TS", "neutral_images", "context_images", "neutral_masks_found")}, indent=2))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
