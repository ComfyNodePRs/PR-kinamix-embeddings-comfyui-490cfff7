# Kinamix Embeddings — ComfyUI

ComfyUI custom nodes for applying **Kinamix concept embeddings** — small,
text-encoder-side concept tokens trained with the
[kinamix-embeddings-qwen](https://github.com/latentwill/kinamix-embeddings-qwen)
training repo. Designed for Qwen-Image / MMDiT-style models, where the
text encoder produces a long token stream and the diffusion transformer
attends over it directly.

A concept embedding is a small block of learned tokens (e.g. 8 × 3584)
that, when appended to the text conditioning, steers the model toward a
visual concept without retraining the model itself.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/latentwill/kinamix-embeddings-comfyui.git
```

Place trained `.safetensors` embeddings in `ComfyUI/models/embeddings/`.
Restart ComfyUI.

## Training your own embeddings

Embeddings consumed by these nodes are produced by
[**latentwill/kinamix-embeddings-qwen**](https://github.com/latentwill/kinamix-embeddings-qwen).
That repo handles dataset prep, the training loop, and exports the
`.safetensors` files this plugin loads. The embedding tensor shape must
match the text encoder dim of the model you're sampling with (e.g. 3584
for Qwen-Image's Qwen2.5-VL encoder).

## Nodes

All nodes live under the **Kinamix/Embeddings** category.

### Load Kinamix Embedding (`KinamixLoadEmbedding`)
Loads a `.safetensors` / `.pt` file from `models/embeddings/` into a
`KINAMIX_EMBEDDING` object holding the concept tokens plus encoder
metadata. Has an optional `embedding_file_override` string input for
driving selection from upstream nodes.

**Outputs:** `embedding`

### Apply Kinamix Embedding (`KinamixApplyEmbedding`)
The single Apply node. Takes both your positive and negative
conditioning, appends the concept tokens to the positive rail, and
mirrors with a zero block of equal shape on the negative rail. Wire
**both** outputs into KSampler.

Negative prompts behave like normal ComfyUI — write whatever you want to
avoid (`"blurry, low quality"`, `"plastic, artificial"`, an empty
string), and the concept still comes through. No prompt duplication.

Strength uses noise corruption internally — as `strength` decreases, the
concept tokens are progressively replaced with magnitude-matched random
noise, so softmax sees a clean directional fade rather than a phase jump.

**Inputs:** `positive`, `negative`, `embedding`, `strength` (0.0–1.0,
default 0.75).

**Outputs:** `positive`, `negative` — wire both into KSampler.

**Strength guide:** values below ≈ 0.22 disable the concept (noise
floor) · `0.5` moderate · `0.75` strong · `1.0` full.

### Apply Kinamix Multi-Embedding (`KinamixApplyMultiEmbedding`)
Same contract as Apply Embedding, but accepts up to **4 concept
embeddings** with individual strengths. Internally: per-slot tokens are
weighted-summed into a single combined block, noise-corrupted once
(keyed to the strongest slot), and appended to the positive rail. The
negative rail gets a matching zero block.

All embeddings must share the same concept token count (a hard
requirement of DSCI training).

**Inputs:** `positive`, `negative`, `embedding_1` + `strength_1`
(required), `embedding_2..4` + `strength_2..4` (optional).

**Outputs:** `positive`, `negative` — wire both into KSampler.

**Strength tips for multi:** concepts compete in the combined block.
Start lower than single-embedding usage. Primary 0.6–0.8, secondary
0.3–0.6, tertiary 0.2–0.4.

## Workflows

Examples are in `workflows/`:

| File | What it shows |
| --- | --- |
| `apply_embedding_qwen.json` | Minimal single-embedding path: Load → Apply Embedding → KSampler. The recommended starting point. |
| `multi_embedding.json` | Apply Multi-Embedding blending several concepts at once with independent strengths. |

Drag either onto the ComfyUI canvas to load.

## How it works (short version)

KSampler runs standard 2-way classifier-free guidance:

```
v = v_neg + cfg · (v_pos − v_neg)
```

The Apply node makes positive and negative shape-symmetric: positive
ends with a noise-corrupted concept block, negative ends with zeros.
Text guidance comes from `(v_text_pos − v_text_neg)` as in normal CFG.
Concept velocity comes entirely from the appended block on the positive
rail, so the user's negative prompt is free to be a real negative.

## Compatibility

- Built for **Qwen-Image** and other MMDiT-style models that consume the
  full text encoder token stream.
- The embedding's hidden dim must match the model's text encoder dim
  (the nodes raise a clear error otherwise).

## Related

- Training repo: <https://github.com/latentwill/kinamix-embeddings-qwen>
