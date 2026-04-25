"""Strength scaling for Kinamix concept embeddings.

The single mechanism: noise corruption applied to the appended block on
the positive rail, with a zero block of equal shape on the negative rail.
KSampler's standard 2-way CFG then amplifies the concept direction
because `(v_pos − v_neg)` on the appended slot equals the corrupted
concept velocity by construction, regardless of what the user wrote in
the negative prompt.

Hidden constants (do not expose without empirical justification):
    SEED        = 42      — deterministic noise across runs
    CURVE       = 1.25    — power curve mapping slider → effective strength
    NOISE_FLOOR = 0.15    — below this effective, concept is fully off

Why noise corruption and not pure magnitude scaling: softmax inside
cross-attention normalizes magnitude, so `s · E` and `E` produce nearly
identical attention weights — strength would be a phase jump, not a
gradient. Noise blending corrupts the *angular* direction, which softmax
respects, giving a smooth perceptual ramp.
"""

import copy

import torch


SEED = 42
CURVE = 1.25
NOISE_FLOOR = 0.15


def _extend_mask(metadata: dict, num_concept: int) -> None:
    for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
        if mask_key in metadata:
            mask = metadata[mask_key]
            ones = torch.ones(
                mask.shape[0], num_concept,
                dtype=mask.dtype, device=mask.device,
            )
            metadata[mask_key] = torch.cat([mask, ones], dim=1)


def _corrupt_block(tokens: torch.Tensor, effective: float, like: torch.Tensor) -> torch.Tensor:
    """Norm-matched noise blend + magnitude suppression.

    tokens: [N, D] concept tokens (un-batched).
    like:   reference cond tensor [B, *, D] used for dtype/device only.
    Returns [B, N, D] block ready to concatenate.
    """
    block = tokens.unsqueeze(0).expand(like.shape[0], -1, -1)
    block = block.to(dtype=like.dtype, device=like.device)

    gen = torch.Generator(device=block.device)
    gen.manual_seed(SEED)
    noise = torch.randn(
        block.shape, generator=gen,
        dtype=block.dtype, device=block.device,
    )
    token_norms = block.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    noise = noise * (token_norms / noise_norms)

    corrupted = effective * block + (1.0 - effective) * noise
    corrupted = corrupted * effective
    return corrupted


def apply_noise_corrupt_paired(
    positive: list,
    negative: list,
    tokens: torch.Tensor,
    strength: float,
) -> tuple:
    """Append a corrupted concept block to positive, zero block to negative.

    Args:
        positive: ComfyUI conditioning list — user's real prompt.
        negative: ComfyUI conditioning list — user's real negative.
        tokens: Concept tokens tensor [N, D]. May be the raw embedding or
            a pre-summed multi-embedding combination.
        strength: 0.0–1.0 slider value. Mapped to effective via CURVE.

    Returns:
        (positive_out, negative_out) — both with the appended N-token slot
        and extended attention masks. Positive's slot is the corrupted
        concept block; negative's slot is exact zeros.
    """
    num_concept = tokens.shape[0]
    effective = float(strength) ** CURVE
    use_concept = effective >= NOISE_FLOOR

    pos_out = copy.deepcopy(positive)
    neg_out = copy.deepcopy(negative)

    for i, (cond, meta) in enumerate(pos_out):
        if use_concept:
            block = _corrupt_block(tokens, effective, like=cond)
        else:
            block = torch.zeros(
                cond.shape[0], num_concept, cond.shape[-1],
                dtype=cond.dtype, device=cond.device,
            )
        combined = torch.cat([cond, block], dim=1)
        _extend_mask(meta, num_concept)
        pos_out[i] = (combined, meta)

    for i, (cond, meta) in enumerate(neg_out):
        block = torch.zeros(
            cond.shape[0], num_concept, cond.shape[-1],
            dtype=cond.dtype, device=cond.device,
        )
        combined = torch.cat([cond, block], dim=1)
        _extend_mask(meta, num_concept)
        neg_out[i] = (combined, meta)

    return (pos_out, neg_out)
