"""Exercise the three modes through the original pipeline with tiny CPU models."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from run import DEFAULT_REPO, compare
from spatial_gate import GateTrace, subject_token_indices


def main(repo):
    sys.path.insert(0, str(repo.resolve()))
    from tlora.model.lora import LoRACrossAttnProcessor, OrthogonalLoRALinearLayer
    from tlora.model.pipeline_sdxl import StableDiffusionTLoRAPipeline

    torch.set_num_threads(1)
    torch.manual_seed(9)

    # Deliberately give the two branches opposite attention patterns.
    trace = GateTrace((0,), strength=0.5, use_cfg=True)
    scores = torch.tensor([[[0.8, 0.2], [0.2, 0.8]], [[0.2, 0.8], [0.8, 0.2]]])
    delta = torch.ones(2, 2, 1)
    gated = trace.apply("test", delta, scores, heads=1)
    torch.testing.assert_close(gated, torch.tensor([[[1.0], [1.0]], [[0.5], [1.0]]]))
    trace.replay = True
    replayed = trace.apply("test", delta, scores.flip(1), heads=1)
    torch.testing.assert_close(replayed, torch.tensor([[[1.0], [1.0]], [[0.75], [0.75]]]))

    with TemporaryDirectory() as temp:
        temp = Path(temp)
        symbols = [variant for char in "adgikosw" for variant in (char, f"{char}</w>")]
        vocabulary = ["<|startoftext|>", "<|endoftext|>"] + symbols
        (temp / "vocab.json").write_text(json.dumps({token: i for i, token in enumerate(vocabulary)}))
        (temp / "merges.txt").write_text("#version: 0.2\n")
        tokenizer = CLIPTokenizer(str(temp / "vocab.json"), str(temp / "merges.txt"), model_max_length=16)

        text_config = CLIPTextConfig(
            vocab_size=len(vocabulary), hidden_size=8, intermediate_size=16,
            num_attention_heads=2, num_hidden_layers=2, max_position_embeddings=16,
            projection_dim=8, bos_token_id=0, eos_token_id=1, pad_token_id=1,
        )
        unet = UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(8, 16), norm_num_groups=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            cross_attention_dim=16, attention_head_dim=(2, 2), addition_embed_type="text_time",
            addition_time_embed_dim=2, projection_class_embeddings_input_dim=20,
        )
        processors = {}
        for name in unet.attn_processors:
            processor = LoRACrossAttnProcessor(
                16, lora_linear_layer=OrthogonalLoRALinearLayer, rank=4, sig_type="last",
                cross_attention_dim=16 if name.endswith(".attn2.processor") else None,
            )
            with torch.no_grad():
                for projection in (processor.to_q_lora, processor.to_k_lora, processor.to_v_lora, processor.to_out_lora):
                    weight = projection.p_layer.weight
                    weight.add_(0.3 * torch.randn_like(weight))
            processors[name] = processor
        unet.set_attn_processor(processors.copy())

        vae = AutoencoderKL(
            block_out_channels=(8, 16), norm_num_groups=4,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        )
        pipeline = StableDiffusionTLoRAPipeline(
            vae=vae.eval(), text_encoder=CLIPTextModel(text_config).eval(),
            text_encoder_2=CLIPTextModelWithProjection(text_config).eval(),
            tokenizer=tokenizer, tokenizer_2=tokenizer, unet=unet.eval(),
            scheduler=EulerDiscreteScheduler(num_train_timesteps=20),
            add_watermarker=False, max_rank=4, min_rank=2,
        )
        pipeline.set_progress_bar_config(disable=True)

        prompt = "a sks dog"
        indices = subject_token_indices((tokenizer, tokenizer), prompt, "sks dog")
        args = SimpleNamespace(size=16, steps=3, guidance_scale=5.0, strength=0.0)
        images, stats = compare(pipeline, LoRACrossAttnProcessor, args, prompt, indices, 42)
        assert len({img.tobytes() for img in images.values()}) == 1
        assert stats["mean_gate"] == 1.0

        args.strength = 0.5
        images, stats = compare(pipeline, LoRACrossAttnProcessor, args, prompt, indices, 42)
        assert stats["matched_calls"] == stats["layers"] * args.steps
        assert 0.5 <= stats["min_mean_gate"] <= stats["max_mean_gate"] < 1.0
        assert len({img.tobytes() for img in images.values()}) == 3
        assert pipeline.unet.attn_processors == processors

        args.guidance_scale = 1.0
        _, stats = compare(pipeline, LoRACrossAttnProcessor, args, prompt, indices, 42)
        assert stats["matched_calls"] == stats["layers"] * args.steps
    print("PASS: CFG branch isolation, matched replay, zero-strength parity, and CPU pipeline.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REPO)
