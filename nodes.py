"""ComfyUI nodes for Kinamix concept embeddings.

Two nodes:
  - KinamixLoadEmbedding         : load .safetensors / .pt embedding files
  - KinamixApplyEmbedding        : inject one concept on the positive rail,
                                   mirror with zero-padding on the negative
                                   rail. User writes both prompts as normal.
  - KinamixApplyMultiEmbedding   : same contract, weighted blend of up to
                                   four embeddings.

Math contract (per rail, per (cond, meta) entry):

    positive_out = (cat[cond_pos, noise_corrupt(s, E)], extend_mask(N))
    negative_out = (cat[cond_neg, zeros(N, dim)],       extend_mask(N))

KSampler runs standard 2-way CFG: v = v_neg + cfg·(v_pos − v_neg). Text
guidance comes from `(v_text_pos − v_text_neg)` — normal CFG, unchanged.
Concept velocity comes entirely from the appended block on the positive
rail. User's negative prompt behaves like normal ComfyUI; no prompt
duplication.
"""

import copy
from typing import Optional

import folder_paths

from .embedding import load_embedding
from .scaling import apply_noise_corrupt_paired


class KinamixLoadEmbedding:
    """Load a trained Kinamix concept embedding from models/embeddings/."""

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KINAMIX_EMBEDDING",)
    RETURN_NAMES = ("embedding",)

    @classmethod
    def INPUT_TYPES(cls):
        file_list = folder_paths.get_filename_list("embeddings")
        return {
            "required": {
                "embedding_file": (file_list if file_list else ["none"],),
            },
            "optional": {
                "embedding_file_override": ("STRING", {
                    "default": "",
                    "forceInput": True,
                }),
            },
        }

    def execute(self, embedding_file, embedding_file_override=""):
        file = embedding_file_override if embedding_file_override else embedding_file
        if file == "none":
            raise ValueError("No embedding files found in models/embeddings/")
        full_path = folder_paths.get_full_path("embeddings", file)
        return (load_embedding(full_path),)


def _validate_dim(embedding: dict, conditioning: list) -> None:
    if not conditioning:
        return
    emb_dim = embedding["tokens"].shape[-1]
    cond_dim = conditioning[0][0].shape[-1]
    if emb_dim != cond_dim:
        encoder = embedding.get("encoder") or "unknown"
        raise ValueError(
            f"Embedding dim {emb_dim} ({encoder}) doesn't match "
            f"conditioning dim {cond_dim} — this embedding was trained "
            f"for a different encoder"
        )


class KinamixApplyEmbedding:
    """Apply a single concept embedding to a positive/negative pair.

    Inputs:
        positive  : CONDITIONING from CLIPTextEncode (your real prompt)
        negative  : CONDITIONING from CLIPTextEncode (your real negative —
                    e.g. "blurry, low quality" — behaves like normal
                    ComfyUI CFG; no prompt duplication needed)
        embedding : KINAMIX_EMBEDDING from Load Embedding
        strength  : 0.0 → 1.0, smooth-perceptual via noise corruption.
                    Below ~0.22 the concept is fully disabled (noise floor).
                    1.0 = full trained magnitude.

    Outputs:
        (positive, negative) — wire BOTH into KSampler.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.75,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            },
        }

    def execute(self, positive, negative, embedding, strength):
        _validate_dim(embedding, positive)
        _validate_dim(embedding, negative)
        return apply_noise_corrupt_paired(
            positive=positive,
            negative=negative,
            tokens=embedding["tokens"],
            strength=float(strength),
        )


class KinamixApplyMultiEmbedding:
    """Apply up to four concept embeddings to a positive/negative pair.

    All embeddings must share token count (a hard requirement of DSCI
    training and softmax blending). Per-slot strengths are linearly
    summed into a single combined token block, which is then noise-
    corrupted once. Negative rail mirrors with a zero block.

    Inputs:
        positive       : CONDITIONING (your real prompt)
        negative       : CONDITIONING (your real negative)
        embedding_1..4 : KINAMIX_EMBEDDING (slots 2-4 optional)
        strength_1..4  : FLOAT 0.0-1.0 (per-slot weight)

    Outputs:
        (positive, negative) — wire BOTH into KSampler.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")

    @classmethod
    def INPUT_TYPES(cls):
        slot_emb = ("KINAMIX_EMBEDDING",)
        slot_str = ("FLOAT", {
            "default": 0.75, "min": 0.0, "max": 1.0,
            "step": 0.05, "round": 0.01,
        })
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "embedding_1": slot_emb,
                "strength_1": slot_str,
            },
            "optional": {
                "embedding_2": slot_emb,
                "strength_2": slot_str,
                "embedding_3": slot_emb,
                "strength_3": slot_str,
                "embedding_4": slot_emb,
                "strength_4": slot_str,
            },
        }

    def execute(
        self,
        positive,
        negative,
        embedding_1: Optional[dict] = None, strength_1: float = 0.0,
        embedding_2: Optional[dict] = None, strength_2: float = 0.0,
        embedding_3: Optional[dict] = None, strength_3: float = 0.0,
        embedding_4: Optional[dict] = None, strength_4: float = 0.0,
    ):
        slots = [
            (embedding_1, float(strength_1)),
            (embedding_2, float(strength_2)),
            (embedding_3, float(strength_3)),
            (embedding_4, float(strength_4)),
        ]
        active = [(e, s) for e, s in slots if e is not None]

        if not active:
            return (copy.deepcopy(positive), copy.deepcopy(negative))

        for emb, _ in active:
            _validate_dim(emb, positive)
            _validate_dim(emb, negative)

        token_counts = {emb["tokens"].shape[0] for emb, _ in active}
        if len(token_counts) != 1:
            raise ValueError(
                f"Multi-embedding blending requires the same token count "
                f"on every embedding, got {sorted(token_counts)}"
            )

        # Weighted sum into a single combined concept block, then corrupt
        # once. Per-slot corruption let weak slots leak through; one pass
        # keyed to max(s) lets the noise floor suppress weak mixes cleanly.
        import torch  # noqa: F401  (kept explicit so the dep is visible)

        combined = None
        for emb, s in active:
            t = emb["tokens"] * s
            combined = t if combined is None else combined + t
        max_strength = max(s for _, s in active)

        return apply_noise_corrupt_paired(
            positive=positive,
            negative=negative,
            tokens=combined,
            strength=max_strength,
        )


NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbedding": KinamixApplyEmbedding,
    "KinamixApplyMultiEmbedding": KinamixApplyMultiEmbedding,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbedding": "Apply Kinamix Embedding",
    "KinamixApplyMultiEmbedding": "Apply Kinamix Multi-Embedding",
}
