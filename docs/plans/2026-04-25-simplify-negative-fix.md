# Simplify: One Apply Node, Standard ComfyUI Negative

**Date:** 2026-04-25
**Repo:** `kinamix-embeddings-comfyui-public`
**Status:** Scoped, awaiting go-ahead

---

## Why

Today the public nodes leak the CFG decomposition contract to the user.
KSampler runs standard 2-way CFG `v = v_uncond + cfg·(v_pos − v_uncond)`.
Concept lives inside `v_pos`. When the user wires a normal negative prompt
("blurry, low quality"), `v_uncond` no longer matches `v_text`, so
`(v_pos − v_uncond)` mixes prompt-difference with concept direction and
stylization collapses. Today's documented workaround — duplicate the
positive prompt into the negative slot — is a contract leak, not a fix.

CFG-Tri was the planned escape. Shelved. We do not bring it into the
public package.

The product fix in 2-way CFG: **the Apply node accepts both rails and
makes them shape-symmetric**. Positive gets concept tokens appended at
strength `s`. Negative gets a zero block of the same length appended.
Both masks are extended by `N` ones. KSampler runs as normal. The user
writes whatever negative prompt they want — quality keywords, style
exclusions, empty — and the negative rail behaves like normal CFG for
text guidance, while concept influence lives entirely on the positive rail.

## The contract

```
Inputs:  positive (CONDITIONING)
         negative (CONDITIONING)
         embedding (KINAMIX_EMBEDDING)
         strength  (FLOAT, 0.0–1.0, linear, default 1.0)

Outputs: positive_out (CONDITIONING)
         negative_out (CONDITIONING)
```

For each `(cond, meta)` pair in each rail, with `N = embedding.tokens.shape[0]`:

```
positive_out = (cat[cond_pos, s · E_tokens], extend_mask(meta_pos, N))
negative_out = (cat[cond_neg, zeros(N, dim)], extend_mask(meta_neg, N))
```

Where `extend_mask` appends `N` ones to `cross_attn_mask` and
`encoder_hidden_states_mask` if present.

**Why this works in standard 2-way CFG.** KSampler computes
`v_neg + cfg·(v_pos − v_neg)`. The text/quality velocity comes from
`(v_text_pos − v_text_neg)` — normal CFG, unchanged. The concept
velocity comes from the appended block: positive carries
`s · E_tokens`, negative carries zeros, so the concept direction adds to
the residual without being canceled by the negative rail. User negative
behaves exactly like normal image generation. No prompt duplication.

## Scope

### Keep
- `KinamixLoadEmbedding` — unchanged.
- `embedding.py` — unchanged.

### Replace with one node
- **`KinamixApplyEmbedding`** — single unified node.
  - Inputs: `positive`, `negative`, `embedding`, `strength` (0.0–1.0,
    linear-perceptual, capped at 1.0 per project preference).
  - Outputs: `(positive, negative)`.
  - Behavior: positive rail gets a noise-corrupted concept block
    appended; negative rail gets a zero block of equal shape appended;
    both masks extended by `N` ones.
  - **Strength mechanism — noise corruption (kept from existing
    `apply_noise_corrupt`).** Pure magnitude scaling produces phase
    jumps because softmax in cross-attention normalizes magnitude. The
    proven smooth-strength mechanism corrupts the angular direction —
    softmax respects direction. Internal math:
    ```
    effective = strength ** 1.25            # hidden power curve
    if effective < 0.15: append zero block  # noise floor — concept off
    else:
        noise = randn(seed=42) norm-matched to E_tokens
        corrupted = effective · E_tokens + (1 - effective) · noise
        corrupted = corrupted · effective    # magnitude suppression
        append corrupted to positive rail
    ```
  - **Hidden constants:** `seed=42`, `curve=1.25`, `noise_floor=0.15`.
    Not exposed. One slider on the node face. If a future product need
    surfaces variation across seeds, expose `seed` then — not now.
  - No mode switches, no DFG/Multi sub-modes, no per-token strength.

### Multi node (second, optional)
- **`KinamixApplyMultiEmbedding`** — same I/O contract, accepts up to 4
  embedding+strength slots. Internally:
  1. Weighted-sum the per-slot tokens: `combined = Σ sᵢ · Eᵢ_tokens`.
     All embeddings must share token count (already a hard requirement
     of the existing Multi node and matches how DSCI is trained).
  2. Noise-corrupt the *combined* block once (single pass), keyed to
     `max(sᵢ)` as the effective strength — same hidden constants as the
     single-embedding node. This preserves the existing fix where
     per-slot noise corruption let weak contributors leak through.
  3. Append to positive rail; zero block of `N` rows to negative rail.

### Delete
- `KinamixApplyEmbeddingQwen` (legacy: positive-only output, noise
  corruption, seed/curve knobs).
- `KinamixDFG` (redundant — its only purpose was synthesizing a matched
  negative, which the new contract does explicitly via the input pair).
- `KinamixMultiEmbeddingQwen` → folded into `KinamixApplyMultiEmbedding`.
- `KinamixConceptBias` — keep only if it has an active workflow; default
  decision: delete. Confirm before pruning.
- `scaling.py` — delete `apply_noise_corrupt`. Keep `apply_concept_bias`
  only if `KinamixConceptBias` survives.

### Update
- `__init__.py` — register only `KinamixLoadEmbedding`,
  `KinamixApplyEmbedding`, `KinamixApplyMultiEmbedding`.
- `workflows/apply_embedding_qwen.json` — keep both CLIPTextEncode nodes.
  The negative one is now the user's *real* negative ("blurry, low
  quality, text, watermark" by default). Wire both into
  `KinamixApplyEmbedding`. Wire its `(positive, negative)` outputs to
  KSampler. Update the description: remove the "must have the SAME
  prompt" instruction, replace with "negative behaves like normal
  ComfyUI."
- `workflows/multi_embedding.json` — same shape, point at
  `KinamixApplyMultiEmbedding`.
- `workflows/concept_tinting.json` — delete unless `KinamixConceptBias`
  survives.
- `README.md` — single Apply Embedding section. Document the rail-symmetry
  rule. One paragraph noting CFG-Tri lives in `kef-comfyui` for research.

## Tests (TDD, before code)

`tests/test_apply_embedding.py` (new):

1. Both outputs' sequence length = input + N.
2. Mask length matches sequence length on both outputs; ones in the N tail.
3. Positive concept slot at `strength=1.0`: corrupted block has the
   same per-token norm as `E_tokens` (norm-matched noise blend); cosine
   similarity to `E_tokens` is high (>0.95) — direction preserved.
4. Negative concept slot is exactly zero (any strength).
5. Text slot is bit-identical to its respective input on both rails
   (positive_out[..., :seq_pos, :] == positive_in; same for negative).
6. `strength` below noise floor (effective `< 0.15`, i.e. slider
   `< 0.25` at `curve=1.25`) → positive concept slot is zero
   (concept disabled).
7. Above noise floor: cosine similarity to `E_tokens` is monotonic
   non-decreasing as strength rises 0.25 → 1.0 (smooth ramp, no
   discontinuity). Per-token norm scales with `effective²` (corruption
   times magnitude suppression).
8. Determinism: same `(strength, embedding)` on two calls produces
   bit-identical output (fixed `seed=42`).
9. Different positive vs negative text content survives unchanged.
10. Multi node: weighted sum across N embeddings is exact; mismatched
    token counts → `ValueError`; encoder dim mismatch → `ValueError`
    with encoder name.
11. Input conditioning is not mutated (deepcopy contract preserved).

Gated GPU smoke (env-flag opt-in):

12. `airbrush1_8000.safetensors`, four canonical negatives (`""`,
    `"blurry, low quality"`, the canonical-long, `"plastic, artificial"`),
    cfg=4, strength=1.0, fixed seed. Render 4 images. Concept must be
    visible in at least the three non-empty cases. Empty case is
    expected weak until Exp 33 retraining lands; document that.

## Out of scope

- CFG-Tri / 3-way decomposition. Stays in `kef-comfyui`.
- Empty-negative robustness via training (Exp 33 / airbrush_test8).
  Tracked separately. The new node is correct *math*; empty-negative
  fragility is a *training* property of α=1 embeddings.
- Per-block AdaLN / LoRA distillation (Exp 32, 34). Violates tiny-file
  constraint.
- `KinamixConceptBias` proximity tinting unless explicitly kept.
- Backward-compat shims for the deleted nodes. Pre-1.0 package — clean
  break is fine. Old workflows error with "node renamed to
  `KinamixApplyEmbedding`."

## Files touched

```
kinamix-embeddings-comfyui-public/
  nodes.py                       — rewritten, ~100 lines net
  __init__.py                    — registration list shrinks
  scaling.py                     — deleted (or reduced if Bias survives)
  README.md                      — single Apply Embedding section
  workflows/
    apply_embedding_qwen.json    — neg CLIPTextEncode keeps real text
    multi_embedding.json         — same
    concept_tinting.json         — deleted (or kept if Bias survives)
  tests/
    test_apply_embedding.py      — NEW (11 unit tests + 1 gated smoke)
  docs/plans/2026-04-25-simplify-negative-fix.md  — this file
```

## Verification before merge

- All tests pass on CPU (`pytest tests/`).
- One sanity render on a GPU host using `apply_embedding_qwen.json`
  with `airbrush1_8000.safetensors`, cfg=4, strength=1.0, three
  non-empty negatives. Concept visible without prompt duplication.
- Code review against this plan before merging to main (per project rule).

## Decision point

Two equivalent execution styles:

**Option 1 — single PR, full sweep.** Worktree, TDD on the two new
nodes, delete the old four, update workflows + README, one PR.

**Option 2 — staged, two PRs.** PR1: add `KinamixApplyEmbedding` +
tests + new workflow alongside legacy nodes. PR2: delete legacy after a
day of self-testing. Lower risk if any legacy workflow is in use elsewhere.

Default recommendation: **Option 1** — pre-1.0 package, the legacy nodes
are the bug, no point shipping them another day. Aligns with prune-once-
golden-path-established.
