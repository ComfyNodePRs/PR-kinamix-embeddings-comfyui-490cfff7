"""Strength scaling and concept bias for Kinamix concept embeddings.

Strategies:
  - apply_noise_corrupt: Noise corruption for smooth concept strength control
  - apply_concept_bias: Proximity-based directional bias of text tokens toward concepts
"""

import copy

import torch


def _validate_dims(conditioning, embedding):
    """Validate embedding dim matches conditioning dim."""
    if conditioning:
        emb_dim = embedding["tokens"].shape[-1]
        cond_dim = conditioning[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim} — this embedding was "
                f"trained for a different encoder"
            )


def _extend_masks(metadata, num_concept, device, dtype):
    """Extend attention masks for concept token positions."""
    for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
        if mask_key in metadata:
            mask = metadata[mask_key]
            ones = torch.ones(
                mask.shape[0], num_concept, dtype=mask.dtype, device=mask.device
            )
            metadata[mask_key] = torch.cat([mask, ones], dim=1)


# Reference text token count from training previews (~15 text tokens).
_REF_TEXT_LEN = 15


def apply_concept_bias(cond_tensor, concept_tokens, bias_strength):
    """Proximity-based concept bias: bias each text token toward its nearest
    concept token based on cosine similarity.

    Text tokens angularly close to a concept token get biased toward THAT
    specific concept token. Distant text tokens are left untouched.
    Preserves per-concept-token specificity (color grading, film grain, etc.)
    unlike mean-based approaches which average out distinctive features.

    Preserves token magnitude — only rotates direction.

    Args:
        cond_tensor: Conditioning tensor [B, seq_len, D]
        concept_tokens: Concept embedding tokens [num_concept, D]
        bias_strength: How much to bias toward concept direction (0.0-1.0)

    Returns:
        Biased conditioning tensor [B, seq_len, D]
    """
    import torch.nn.functional as F

    num_concept = concept_tokens.shape[0]
    concept_normed = F.normalize(concept_tokens, dim=-1)

    result = cond_tensor.clone()

    for b in range(cond_tensor.shape[0]):
        text_tokens = cond_tensor[b]
        text_normed = F.normalize(text_tokens, dim=-1)

        # Cosine similarity: each text token vs each concept token
        sims = text_normed @ concept_normed.T  # [seq_len, num_concept]

        # For each text token, find nearest concept token
        max_sims, nearest_idx = sims.max(dim=-1)

        # Proximity gate: only bias tokens with positive similarity
        gates = torch.sigmoid((max_sims - 0.1) / 0.1)

        # Gather the nearest concept token for each text token
        nearest_concepts = concept_tokens[nearest_idx]
        nearest_normed = F.normalize(nearest_concepts, dim=-1)

        # Original magnitudes
        orig_norms = text_tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        # Bias: add nearest concept direction, gated by proximity
        gate_scale = (gates * bias_strength).unsqueeze(-1)
        biased = text_tokens + gate_scale * nearest_normed * orig_norms

        # Restore original magnitudes (direction-only change)
        biased_norms = biased.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        biased = biased * (orig_norms / biased_norms)

        result[b] = biased

    return result


def apply_noise_corrupt(
    conditioning: list,
    embedding: dict,
    strength: float,
    seed: int = 42,
    curve: float = 1.25,
) -> list:
    """Apply concept embedding with noise corruption for smooth strength control.

    strength (0-1): How much of the concept's angular direction is preserved.
      Controls directional corruption via norm-matched Gaussian noise.
      strength=1.0 -> original concept direction (full concept).
      strength=0.0 -> no concept tokens (baseline).

    Three mechanisms work together:
    1. Power curve: `effective = strength^curve` maps slider to useful range.
       With curve=1.25 (default):
         slider 25% -> effective 0.18 (just above noise floor)
         slider 50% -> effective 0.42 (moderate sweet spot)
         slider 75% -> effective 0.69 (strong)
         slider 100% -> effective 1.0 (full)
    2. Direction corruption: noise destroys angular signature softmax locks onto
    3. Magnitude suppression: norms scale with effective strength so low-strength
       tokens are invisible to softmax
    """
    _validate_dims(conditioning, embedding)

    if strength < 1e-6:
        return copy.deepcopy(conditioning)

    effective = strength ** curve

    # Noise floor: below this, noise-dominated tokens create interference
    if effective < 0.15:
        return copy.deepcopy(conditioning)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)

        gen = torch.Generator(device=tokens.device)
        gen.manual_seed(seed)
        noise = torch.randn(tokens.shape, generator=gen, dtype=tokens.dtype, device=tokens.device)
        token_norms = tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        noise = noise * (token_norms / noise_norms)

        # Direction corruption: blend concept toward random noise
        corrupted = effective * tokens + (1.0 - effective) * noise
        # Magnitude suppression: scale norms down so low-strength tokens
        # are invisible to softmax
        corrupted = corrupted * effective

        combined = torch.cat([cond_tensor, corrupted], dim=1)

        _extend_masks(metadata, num_concept, cond_tensor.device, cond_tensor.dtype)
        result[i] = (combined, metadata)

    return result
