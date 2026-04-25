"""ComfyUI custom nodes for Kinamix concept embeddings."""

from .nodes import (
    KinamixApplyEmbedding,
    KinamixApplyMultiEmbedding,
    KinamixLoadEmbedding,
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

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
