"""ComfyUI nodes for Kinamix concept embeddings.

Nodes:
  - KinamixLoadEmbedding: Load a .safetensors/.pt embedding
  - KinamixApplyEmbeddingQwen: Apply concept with noise corruption strength control
  - KinamixDFG: Decomposed Flow Guidance (independent concept_scale from cfg)
  - KinamixConceptBias: Proximity-based directional bias of text tokens toward concepts
  - KinamixMultiEmbeddingQwen: Load and apply multiple embeddings
"""

import copy

import folder_paths

from .embedding import apply_embedding, load_embedding


class KinamixLoadEmbedding:
    """Load a trained Kinamix concept embedding."""

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KINAMIX_EMBEDDING",)
    RETURN_NAMES = ("embedding",)

    @classmethod
    def INPUT_TYPES(s):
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
        result = load_embedding(full_path)
        return (result,)


class KinamixApplyEmbeddingQwen:
    """Apply a concept embedding to conditioning with strength control.

    Uses noise corruption for smooth concept strength on MMDiT architectures.

    strength (0-1): How much concept direction is preserved.
      0.0 -> no concept (baseline)
      0.5 -> moderate (sweet spot)
      1.0 -> full concept
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.75, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "curve": ("FLOAT", {
                    "default": 1.25, "min": 1.0, "max": 5.0,
                    "step": 0.25, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, seed, curve=1.25):
        from .scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength, seed, curve)
        return (result,)


class KinamixDFG:
    """Decomposed Flow Guidance — apply concept with independent concept_scale.

    Computes the concept direction in conditioning space and applies it
    at a controllable scale, independent of KSampler's cfg:

        output = text_cond + concept_scale * (text_plus_concept - text_cond)

    strength controls ONLY concept influence. KSampler cfg controls
    text guidance as normal. Two independent knobs.

    strength=0.0  -> no concept (same as text-only)
    strength=0.01 -> subtle concept influence
    strength=0.05 -> moderate concept
    strength=1.0  -> full concept injection
    strength>1.0  -> amplified concept (extrapolation)

    Outputs: positive conditioning (wire to KSampler positive) and
    negative (wire to KSampler negative for text coherence).
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.03,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.005,
                    "round": 0.001,
                }),
            },
            "optional": {
                "negative_conditioning": ("CONDITIONING",),
            },
        }

    def execute(self, conditioning, embedding, strength, negative_conditioning=None):
        import torch

        num_concept = embedding["tokens"].shape[0]
        emb_dim = embedding["tokens"].shape[-1]
        encoder = embedding.get("encoder", "unknown")

        if conditioning:
            cond_dim = conditioning[0][0].shape[-1]
            if emb_dim != cond_dim:
                raise ValueError(
                    f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                    f"conditioning dim {cond_dim} — this embedding was "
                    f"trained for a different encoder"
                )

        positive = copy.deepcopy(conditioning)

        for i, (cond_tensor, metadata) in enumerate(positive):
            tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
            tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
            text_plus_concept = torch.cat([cond_tensor, tokens], dim=1)

            padding = torch.zeros_like(tokens)
            text_only = torch.cat([cond_tensor, padding], dim=1)

            # DFG: apply strength to the concept direction only
            positive_cond = text_only + strength * (text_plus_concept - text_only)

            for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
                if mask_key in metadata:
                    mask = metadata[mask_key]
                    ones = torch.ones(mask.shape[0], num_concept,
                                     dtype=mask.dtype, device=mask.device)
                    metadata[mask_key] = torch.cat([mask, ones], dim=1)

            positive[i] = (positive_cond, metadata)

        if negative_conditioning is not None:
            negative = copy.deepcopy(negative_conditioning)
        else:
            negative = copy.deepcopy(conditioning)

        return (positive, negative)


class KinamixConceptBias:
    """Bias text token directions toward nearest concept tokens.

    Proximity-based: each text token is rotated toward whichever concept
    token it's most similar to (cosine similarity). Distant tokens are
    left untouched. Preserves token magnitude — direction-only change.

    Accepts one or more embeddings. When multiple embeddings are provided,
    their concept tokens are pooled so each text token is biased toward
    its nearest concept from ANY embedding. No compounding.

    Use before Apply Embedding to improve concept adherence on long prompts.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "bias_strength": ("FLOAT", {
                    "default": 0.3, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            },
            "optional": {
                "embedding_2": ("KINAMIX_EMBEDDING",),
                "embedding_3": ("KINAMIX_EMBEDDING",),
                "embedding_4": ("KINAMIX_EMBEDDING",),
            }
        }

    def execute(self, conditioning, embedding, bias_strength,
                embedding_2=None, embedding_3=None, embedding_4=None):
        import copy
        import torch
        from .scaling import apply_concept_bias

        if bias_strength < 1e-6:
            return (copy.deepcopy(conditioning),)

        # Pool concept tokens from all provided embeddings
        all_tokens = [embedding["tokens"]]
        for emb in [embedding_2, embedding_3, embedding_4]:
            if emb is not None:
                all_tokens.append(emb["tokens"])
        pooled = torch.cat(all_tokens, dim=0)

        result = copy.deepcopy(conditioning)
        for i, (cond_tensor, metadata) in enumerate(result):
            concept_tokens = pooled.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
            biased = apply_concept_bias(cond_tensor, concept_tokens, bias_strength)
            result[i] = (biased, metadata)

        return (result,)


class KinamixMultiEmbeddingQwen:
    """Load and apply multiple embeddings using DFG-style guidance.

    Applies up to 4 embeddings with individual strength weights. Each
    embedding's concept tokens are linearly scaled by its strength
    (standard interpolation toward zero baseline) and concatenated into
    a single combined concept block. Noise corruption is then applied
    ONCE to the combined block — this gives the noise floor a chance to
    suppress weakly-weighted contributions cleanly, instead of letting
    every embedding leak through as it did when noise corruption was
    applied per-embedding sequentially.

    Outputs (positive, negative) are wired into KSampler. Negative is
    the same text conditioning with zero padding for the concept slots,
    so KSampler's cfg directly amplifies the concept direction.

    Unused slots (empty string / "none") are skipped.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")

    @classmethod
    def INPUT_TYPES(s):
        file_list = folder_paths.get_filename_list("embeddings")
        options = file_list if file_list else ["none"]
        strength_spec = ("FLOAT", {
            "default": 1.0, "min": 0.0, "max": 5.0,
            "step": 0.05, "round": 0.01,
        })
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding_1": (options,),
                "strength_1": strength_spec,
            },
            "optional": {
                "embedding_2": (options,),
                "strength_2": strength_spec,
                "embedding_3": (options,),
                "strength_3": strength_spec,
                "embedding_4": (options,),
                "strength_4": strength_spec,
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "curve": ("FLOAT", {
                    "default": 1.25, "min": 1.0, "max": 5.0,
                    "step": 0.25, "round": 0.01,
                }),
                "negative_conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, conditioning, embedding_1, strength_1,
                embedding_2=None, strength_2=1.0,
                embedding_3=None, strength_3=1.0,
                embedding_4=None, strength_4=1.0,
                seed=42, curve=1.25,
                negative_conditioning=None):
        import torch

        slots = [
            (embedding_1, strength_1),
            (embedding_2, strength_2),
            (embedding_3, strength_3),
            (embedding_4, strength_4),
        ]

        loaded = []
        for emb_file, strength in slots:
            if emb_file is None or emb_file == "none" or emb_file == "":
                continue
            full_path = folder_paths.get_full_path("embeddings", emb_file)
            loaded.append((load_embedding(full_path), strength))

        if not loaded:
            return (copy.deepcopy(conditioning), copy.deepcopy(conditioning))

        if conditioning:
            cond_dim = conditioning[0][0].shape[-1]
            for emb, _ in loaded:
                emb_dim = emb["tokens"].shape[-1]
                if emb_dim != cond_dim:
                    encoder = emb.get("encoder", "unknown")
                    raise ValueError(
                        f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                        f"conditioning dim {cond_dim}"
                    )

        # True blending: weighted sum into a single set of concept tokens.
        # Concatenating scaled tokens doesn't blend — softmax attention is
        # direction-dominated, so per-chunk magnitude scaling barely changes
        # which tokens get attended to. Interpolating in token space gives
        # the relative weights actual semantic meaning.
        token_counts = [emb["tokens"].shape[0] for emb, _ in loaded]
        if len(set(token_counts)) != 1:
            raise ValueError(
                f"Multi-embedding blending requires all embeddings to have the "
                f"same concept token count, got {token_counts}"
            )
        total_concept = token_counts[0]
        # Raw weighted sum: each strength is the slot's literal contribution.
        adjusted = [(emb, float(s)) for emb, s in loaded]
        max_strength = max(s for _, s in adjusted)
        effective_mix = min(max_strength, 1.0) ** float(curve)
        mix_below_floor = effective_mix < 0.15

        positive = copy.deepcopy(conditioning)
        for i, (cond_tensor, metadata) in enumerate(positive):
            # Raw weighted sum across embeddings → single set of blended tokens.
            # No normalization: strength=1.0 always means full contribution.
            blended = None
            for emb, strength in adjusted:
                tokens = emb["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
                tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
                contrib = tokens * float(strength)
                blended = contrib if blended is None else (blended + contrib)
            concept_tokens = blended

            if mix_below_floor:
                # Whole mix is below noise floor: drop concept entirely.
                concept_tokens = torch.zeros_like(concept_tokens)
            else:
                # Single noise-corruption pass on the COMBINED concept block.
                # Direction corruption + magnitude suppression keyed to the
                # mix's strongest contributor, so weak contributors get
                # dominated by noise rather than leaking through.
                gen = torch.Generator(device=concept_tokens.device)
                gen.manual_seed(int(seed))
                noise = torch.randn(
                    concept_tokens.shape, generator=gen,
                    dtype=concept_tokens.dtype, device=concept_tokens.device,
                )
                token_norms = concept_tokens.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                noise_norms = noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                noise = noise * (token_norms / noise_norms)
                concept_tokens = (
                    effective_mix * concept_tokens + (1.0 - effective_mix) * noise
                ) * effective_mix

            pos_cond = torch.cat([cond_tensor, concept_tokens], dim=1)

            for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
                if mask_key in metadata:
                    mask = metadata[mask_key]
                    ones = torch.ones(mask.shape[0], total_concept,
                                      dtype=mask.dtype, device=mask.device)
                    metadata[mask_key] = torch.cat([mask, ones], dim=1)

            positive[i] = (pos_cond, metadata)

        neg_source = negative_conditioning if negative_conditioning is not None else conditioning
        negative = copy.deepcopy(neg_source)
        for i, (cond_tensor, metadata) in enumerate(negative):
            padding = torch.zeros(
                cond_tensor.shape[0], total_concept, cond_tensor.shape[-1],
                dtype=cond_tensor.dtype, device=cond_tensor.device,
            )
            neg_cond = torch.cat([cond_tensor, padding], dim=1)

            for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
                if mask_key in metadata:
                    mask = metadata[mask_key]
                    ones = torch.ones(mask.shape[0], total_concept,
                                      dtype=mask.dtype, device=mask.device)
                    metadata[mask_key] = torch.cat([mask, ones], dim=1)

            negative[i] = (neg_cond, metadata)

        return (positive, negative)
