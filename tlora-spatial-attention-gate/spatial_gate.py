"""Inference-only spatial gating for the original SD-XL T-LoRA processors."""

from collections import defaultdict
from contextlib import contextmanager

import torch
from torch import nn


def subject_token_indices(tokenizers, prompt, subject):
    """Find the full subject phrase at matching positions in both SD-XL encoders."""
    positions = []
    for tokenizer in tokenizers:
        phrase = tokenizer(subject, add_special_tokens=False).input_ids
        ids = tokenizer(prompt, truncation=True, max_length=tokenizer.model_max_length).input_ids
        matches = [
            start for start in range(1, len(ids) - len(phrase))
            if ids[start:start + len(phrase)] == phrase
        ]
        if not phrase or len(matches) != 1:
            raise ValueError(f"The subject phrase must appear once within the token limit: {prompt!r}")
        positions.append(tuple(range(matches[0], matches[0] + len(phrase))))
    if positions[0] != positions[1]:
        raise ValueError(f"The two SD-XL tokenizers disagree on subject token positions: {prompt!r}")
    return positions[0]


def spatial_factors(attention_probs, heads, token_indices, strength):
    # One image per call. Diffusers orders the positive CFG branch last.
    positive = attention_probs[-heads:, :, list(token_indices)].float()
    response = positive.sum(dim=-1).mean(dim=0, keepdim=True)
    low = response.amin(dim=-1, keepdim=True)
    spread = response.amax(dim=-1, keepdim=True) - low
    foreground = (response - low) / spread.clamp_min(1e-6)
    foreground = torch.where(spread > 1e-6, foreground, 1.0)
    return (1.0 - strength * (1.0 - foreground)).unsqueeze(-1)


class GateTrace:
    """Record spatial means and replay them in the matched global run."""

    def __init__(self, token_indices, strength, use_cfg):
        self.token_indices = token_indices
        self.strength = strength
        self.use_cfg = use_cfg
        self.means = defaultdict(list)
        self.replayed = defaultdict(int)
        self.replay = False

    def apply(self, layer, delta, attention_probs, heads):
        expected_batch = 2 if self.use_cfg else 1
        if delta.shape[0] != expected_batch or attention_probs.shape[0] != expected_batch * heads:
            raise RuntimeError("Spatial gating expects one image and the original SD-XL CFG batch order.")
        if self.replay:
            position = self.replayed[layer]
            if position >= len(self.means[layer]):
                raise RuntimeError(f"Global run called {layer} more often than the spatial run.")
            factors = self.means[layer][position].to(dtype=delta.dtype)
            self.replayed[layer] += 1
        else:
            factors = spatial_factors(attention_probs, heads, self.token_indices, self.strength)
            factors = factors.to(dtype=delta.dtype)
            self.means[layer].append(factors.float().mean(dim=1, keepdim=True))

        positive = delta[-1:] * factors
        return torch.cat((delta[:-1], positive), dim=0) if self.use_cfg else positive

    def summary(self, layers, expected_steps=None):
        counts = {name: len(self.means[name]) for name in layers}
        if any(count == 0 or (expected_steps is not None and count != expected_steps) for count in counts.values()):
            raise RuntimeError(f"Some target attention layers did not run the expected number of steps: {counts}")
        if any(self.replayed[name] != count for name, count in counts.items()):
            raise RuntimeError("The global run did not replay every spatial gate mean.")
        means = torch.cat([torch.cat(self.means[name]).flatten() for name in layers]).cpu()
        return {
            "layers": len(layers),
            "matched_calls": sum(counts.values()),
            "mean_gate": means.mean().item(),
            "min_mean_gate": means.min().item(),
            "max_mean_gate": means.max().item(),
        }


class GatedAttentionProcessor(nn.Module):
    def __init__(self, original, layer, trace):
        super().__init__()
        self.original = original
        self.layer = layer
        self.trace = trace

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
        scale=1.0, sigma_mask=None,
    ):
        # Match the upstream processor's projection, attention, and rank-mask paths.
        if encoder_hidden_states is None:
            return self.original(attn, hidden_states, encoder_hidden_states, attention_mask, scale, sigma_mask)

        batch, length, _ = hidden_states.shape
        mask = attn.prepare_attention_mask(attention_mask, length, batch)
        query = attn.to_q(hidden_states) + scale * self.original.to_q_lora(hidden_states, sigma_mask)
        key = attn.to_k(encoder_hidden_states) + scale * self.original.to_k_lora(encoder_hidden_states, sigma_mask)
        value = attn.to_v(encoder_hidden_states) + scale * self.original.to_v_lora(encoder_hidden_states, sigma_mask)
        probabilities = attn.get_attention_scores(attn.head_to_batch_dim(query), attn.head_to_batch_dim(key), mask)
        hidden = attn.batch_to_head_dim(torch.bmm(probabilities, attn.head_to_batch_dim(value)))

        delta = scale * self.original.to_out_lora(hidden, sigma_mask)
        delta = self.trace.apply(self.layer, delta, probabilities, attn.heads)
        return attn.to_out[1](attn.to_out[0](hidden) + delta)


@contextmanager
def install_gate(unet, processor_type, trace):
    original = dict(unet.attn_processors)
    layers = tuple(name for name in original if name.endswith(".attn2.processor"))
    if not layers or any(type(original[name]) is not processor_type for name in layers):
        raise ValueError("Expected the original SD-XL T-LoRA attention processors on attn2.")

    wrapped = original.copy()
    for name in layers:
        wrapped[name] = GatedAttentionProcessor(original[name], name, trace)
    try:
        unet.set_attn_processor(wrapped)
        yield layers
    finally:
        # Diffusers consumes the dictionary in set_attn_processor.
        unet.set_attn_processor(original.copy())
