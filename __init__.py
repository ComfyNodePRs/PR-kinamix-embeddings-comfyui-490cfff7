"""ComfyUI custom nodes for Kinamix concept embeddings."""

from .nodes import (
    KinamixLoadEmbedding,
    KinamixApplyEmbeddingQwen,
    KinamixDFG,
    KinamixConceptBias,
    KinamixMultiEmbeddingQwen,
)

NODE_CLASS_MAPPINGS = {
    "KinamixLoadEmbedding": KinamixLoadEmbedding,
    "KinamixApplyEmbeddingQwen": KinamixApplyEmbeddingQwen,
    "KinamixDFG": KinamixDFG,
    "KinamixConceptBias": KinamixConceptBias,
    "KinamixMultiEmbeddingQwen": KinamixMultiEmbeddingQwen,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixLoadEmbedding": "Load Kinamix Embedding",
    "KinamixApplyEmbeddingQwen": "Apply Embedding Qwen",
    "KinamixDFG": "Differential Feature Guidance (DFG)",
    "KinamixConceptBias": "Kinamix Concept Bias",
    "KinamixMultiEmbeddingQwen": "Multi Embedding Qwen",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
