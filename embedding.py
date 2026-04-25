"""Kinamix concept embedding loader.

Supports .safetensors (recommended) and legacy .pt formats.
"""

from pathlib import Path

import torch


def load_embedding(path: str) -> dict:
    """Load a concept embedding file and return concept tokens for injection.

    Returns dict with keys:
        tokens:      Tensor [num_tokens, hidden_dim]
        method:      str ("dsci")
        name:        str (filename stem)
        encoder:     str | None (e.g. "qwen3-8b", "qwen2.5-vl")
        hidden_dim:  int
        num_tokens:  int
    """
    path = str(path)
    ext = Path(path).suffix.lower()

    if ext == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        data = load_file(path)
        tokens = data.get("tokens")
        if tokens is None:
            raise ValueError(f"No 'tokens' key found in safetensors file: {path}")
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        return {
            "tokens": tokens,
            "method": meta.get("method", "dsci"),
            "name": Path(path).stem,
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
        raise ValueError(f"Only DSCI embeddings are supported, got '{method}'")
    tokens = data["tokens"]
    return {
        "tokens": tokens,
        "method": method,
        "name": Path(path).stem,
        "encoder": data.get("encoder"),
        "hidden_dim": tokens.shape[-1],
        "num_tokens": tokens.shape[0],
    }
