"""Kinamix concept embeddings — loader, injection, and DFG interpolation.

Supports .safetensors (recommended) and legacy .pt formats.
"""

import copy
from pathlib import Path

import torch


def load_embedding(path: str) -> dict:
    """Load a concept embedding file and return concept tokens for injection.

    Supports:
        .safetensors — recommended, safe format (no arbitrary code execution)
        .pt — legacy torch.save format (backward compat)

    Returns dict with keys:
        tokens: Tensor [num_tokens, hidden_dim]
        method: str ("dsci")
        name: str (filename stem)
        encoder: str | None (e.g. "qwen3-8b", "qwen2.5-vl")
        hidden_dim: int
        num_tokens: int
    """
    path = str(path)
    ext = Path(path).suffix.lower()

    if ext == ".safetensors":
        from safetensors.torch import load_file
        from safetensors import safe_open
        data = load_file(path)
        tokens = data.get("tokens")
        if tokens is None:
            raise ValueError(f"No 'tokens' key found in safetensors file: {path}")
        meta = {}
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        name = Path(path).stem
        return {
            "tokens": tokens,
            "method": meta.get("method", "dsci"),
            "name": name,
            "encoder": meta.get("encoder"),
            "hidden_dim": tokens.shape[-1],
            "num_tokens": tokens.shape[0],
        }

    # Legacy .pt format
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupted or invalid embedding file: {path}") from exc

    method = data.get("method", "dsci")
    if method != "dsci":
        raise ValueError(
            f"Only DSCI embeddings are supported, got '{method}'"
        )
    tokens = data["tokens"]
    name = Path(path).stem
    return {
        "tokens": tokens,
        "method": method,
        "name": name,
        "encoder": data.get("encoder"),
        "hidden_dim": tokens.shape[-1],
        "num_tokens": tokens.shape[0],
    }


def apply_embedding(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Inject concept tokens into conditioning using DFG interpolation.

    Blends between text-only and text+concept conditioning tensors:

        output = text_cond * (1 - strength) + text_plus_concept * strength

    Smooth, continuous control over concept influence — operates on hidden
    state values directly, not on attention weights.

    Args:
        conditioning: ComfyUI conditioning list of (tensor, metadata) tuples
        embedding: Dict from load_embedding() with 'tokens' key
        strength: Blend factor (0.0 = no concept, 1.0 = full concept)

    Returns:
        New conditioning list with concept tokens blended in

    Raises:
        ValueError: If embedding dimension doesn't match conditioning dimension
    """
    if strength == 0.0:
        return copy.deepcopy(conditioning)

    num_concept = embedding["tokens"].shape[0]
    emb_dim = embedding["tokens"].shape[-1]

    if conditioning:
        cond_dim = conditioning[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim} — this embedding was "
                f"trained for a different encoder"
            )

    result = copy.deepcopy(conditioning)

    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
        text_plus_concept = torch.cat([cond_tensor, tokens], dim=1)

        padding = torch.zeros_like(tokens)
        text_only_padded = torch.cat([cond_tensor, padding], dim=1)

        combined = text_only_padded * (1.0 - strength) + text_plus_concept * strength

        for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
            if mask_key in metadata:
                mask = metadata[mask_key]
                ones = torch.ones(
                    mask.shape[0], num_concept,
                    dtype=mask.dtype, device=mask.device,
                )
                metadata[mask_key] = torch.cat([mask, ones], dim=1)

        result[i] = (combined, metadata)

    return result
