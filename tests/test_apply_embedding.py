"""Math contract tests for KinamixApplyEmbedding and KinamixApplyMultiEmbedding.

These nodes must satisfy:
  positive_out = (cat[cond_pos, noise_corrupt(s, E)], extend_mask)
  negative_out = (cat[cond_neg, zeros(N, dim)],       extend_mask)

so that KSampler's standard 2-way CFG amplifies the concept direction
on the appended block while user-written negative prompts behave like
normal ComfyUI text guidance.
"""

import pytest
import torch

# conftest.py registers the dashed package dir under this underscored alias.
from kinamix_embeddings_comfyui.nodes import (  # type: ignore
    KinamixApplyEmbedding,
    KinamixApplyMultiEmbedding,
)


HIDDEN_DIM = 64
SEQ_LEN = 7
NUM_CONCEPT = 5
BATCH = 1


def _make_conditioning(text_seed: int = 1):
    g = torch.Generator().manual_seed(text_seed)
    cond = torch.randn(BATCH, SEQ_LEN, HIDDEN_DIM, generator=g)
    metadata = {
        "encoder_hidden_states_mask": torch.ones(BATCH, SEQ_LEN, dtype=torch.long),
    }
    return [(cond, metadata)]


def _make_embedding(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(NUM_CONCEPT, HIDDEN_DIM, generator=g)
    return {
        "tokens": tokens,
        "method": "dsci",
        "name": "test_concept",
        "encoder": "qwen2.5-vl",
        "hidden_dim": HIDDEN_DIM,
        "num_tokens": NUM_CONCEPT,
    }


def _apply(positive, negative, embedding, strength):
    node = KinamixApplyEmbedding()
    return node.execute(positive, negative, embedding, strength)


# ---------- shape & mask contract ----------

def test_output_shapes_are_extended_by_num_concept():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_out, neg_out = _apply(pos, neg, emb, strength=1.0)

    assert pos_out[0][0].shape == (BATCH, SEQ_LEN + NUM_CONCEPT, HIDDEN_DIM)
    assert neg_out[0][0].shape == (BATCH, SEQ_LEN + NUM_CONCEPT, HIDDEN_DIM)


def test_masks_are_extended_with_ones():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_out, neg_out = _apply(pos, neg, emb, strength=1.0)

    pos_mask = pos_out[0][1]["encoder_hidden_states_mask"]
    neg_mask = neg_out[0][1]["encoder_hidden_states_mask"]
    assert pos_mask.shape == (BATCH, SEQ_LEN + NUM_CONCEPT)
    assert neg_mask.shape == (BATCH, SEQ_LEN + NUM_CONCEPT)
    assert torch.all(pos_mask[:, -NUM_CONCEPT:] == 1)
    assert torch.all(neg_mask[:, -NUM_CONCEPT:] == 1)


# ---------- text slot preservation ----------

def test_text_slots_preserved_bitwise_on_both_rails():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_out, neg_out = _apply(pos, neg, emb, strength=0.75)

    assert torch.equal(pos_out[0][0][:, :SEQ_LEN, :], pos[0][0])
    assert torch.equal(neg_out[0][0][:, :SEQ_LEN, :], neg[0][0])


def test_negative_text_can_differ_from_positive():
    """User writes a different negative ('blurry, low quality') and the
    text slot of the negative output reflects that, not the positive."""
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=999)  # very different text
    emb = _make_embedding()

    pos_out, neg_out = _apply(pos, neg, emb, strength=1.0)

    pos_text = pos_out[0][0][:, :SEQ_LEN, :]
    neg_text = neg_out[0][0][:, :SEQ_LEN, :]
    assert not torch.equal(pos_text, neg_text)


# ---------- concept slot contract ----------

def test_negative_concept_slot_is_exactly_zero():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, neg_out = _apply(pos, neg, emb, strength=s)
        neg_slot = neg_out[0][0][:, -NUM_CONCEPT:, :]
        assert torch.all(neg_slot == 0), f"strength={s}: negative slot must be zero"


def test_strength_zero_disables_concept_on_positive():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_out, neg_out = _apply(pos, neg, emb, strength=0.0)

    pos_slot = pos_out[0][0][:, -NUM_CONCEPT:, :]
    assert torch.all(pos_slot == 0)


def test_below_noise_floor_disables_concept():
    """effective = strength**1.25; below 0.15 effective the block is zeroed.
    0.15**(1/1.25) ≈ 0.219, so strength=0.20 must be off, 0.25 must be on."""
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_off, _ = _apply(pos, neg, emb, strength=0.20)
    pos_on, _ = _apply(pos, neg, emb, strength=0.30)

    off_slot = pos_off[0][0][:, -NUM_CONCEPT:, :]
    on_slot = pos_on[0][0][:, -NUM_CONCEPT:, :]
    assert torch.all(off_slot == 0)
    assert not torch.all(on_slot == 0)


def test_strength_one_preserves_concept_direction():
    """At strength=1.0, effective=1.0 → corrupted = 1·E + 0·noise = E.
    Direction (cosine) must equal E_tokens, magnitude is E.norm."""
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_out, _ = _apply(pos, neg, emb, strength=1.0)

    pos_slot = pos_out[0][0][0, -NUM_CONCEPT:, :]  # [N, D]
    expected = emb["tokens"]

    cos = torch.nn.functional.cosine_similarity(pos_slot, expected, dim=-1)
    assert torch.all(cos > 0.999), f"direction not preserved: cos={cos}"
    assert torch.allclose(pos_slot.norm(dim=-1), expected.norm(dim=-1), rtol=1e-4)


def test_smooth_strength_ramp_is_monotonic_above_floor():
    """Cosine similarity to E_tokens should be non-decreasing from 0.30 → 1.0
    (above noise floor). Lower strength = more noise corruption = lower cos."""
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    strengths = [0.30, 0.50, 0.70, 0.90, 1.0]
    avg_cos = []
    for s in strengths:
        pos_out, _ = _apply(pos, neg, emb, strength=s)
        slot = pos_out[0][0][0, -NUM_CONCEPT:, :]
        cos = torch.nn.functional.cosine_similarity(slot, emb["tokens"], dim=-1)
        avg_cos.append(cos.mean().item())

    for prev, nxt in zip(avg_cos, avg_cos[1:]):
        assert nxt >= prev - 1e-3, f"non-monotonic: {avg_cos}"


def test_determinism_same_inputs_same_output():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    a, _ = _apply(pos, neg, emb, strength=0.5)
    b, _ = _apply(pos, neg, emb, strength=0.5)

    assert torch.equal(a[0][0], b[0][0])


# ---------- isolation ----------

def test_input_conditioning_not_mutated():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    pos_text_before = pos[0][0].clone()
    neg_text_before = neg[0][0].clone()
    pos_mask_before = pos[0][1]["encoder_hidden_states_mask"].clone()
    neg_mask_before = neg[0][1]["encoder_hidden_states_mask"].clone()

    _apply(pos, neg, emb, strength=0.75)

    assert torch.equal(pos[0][0], pos_text_before)
    assert torch.equal(neg[0][0], neg_text_before)
    assert torch.equal(pos[0][1]["encoder_hidden_states_mask"], pos_mask_before)
    assert torch.equal(neg[0][1]["encoder_hidden_states_mask"], neg_mask_before)


# ---------- error contract ----------

def test_encoder_dim_mismatch_raises_with_encoder_name():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()
    emb["tokens"] = torch.randn(NUM_CONCEPT, HIDDEN_DIM + 8)
    emb["encoder"] = "qwen3-8b"
    emb["hidden_dim"] = HIDDEN_DIM + 8

    with pytest.raises(ValueError, match=r"qwen3-8b"):
        _apply(pos, neg, emb, strength=1.0)


# ---------- multi-embedding node ----------

def _apply_multi(positive, negative, slots, strength_overall=1.0):
    """slots: list of (embedding, strength) up to 4."""
    node = KinamixApplyMultiEmbedding()
    embs = list(slots) + [(None, 1.0)] * (4 - len(slots))
    return node.execute(
        positive, negative,
        embs[0][0], embs[0][1],
        embs[1][0], embs[1][1],
        embs[2][0], embs[2][1],
        embs[3][0], embs[3][1],
    )


def test_multi_single_slot_matches_single_node():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    emb = _make_embedding()

    single_pos, single_neg = _apply(pos, neg, emb, strength=1.0)
    multi_pos, multi_neg = _apply_multi(pos, neg, [(emb, 1.0)])

    assert torch.equal(single_pos[0][0], multi_pos[0][0])
    assert torch.equal(single_neg[0][0], multi_neg[0][0])


def test_multi_negative_slot_is_zero():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    e1 = _make_embedding(seed=1)
    e2 = _make_embedding(seed=2)

    _, multi_neg = _apply_multi(pos, neg, [(e1, 0.7), (e2, 0.5)])
    neg_slot = multi_neg[0][0][:, -NUM_CONCEPT:, :]
    assert torch.all(neg_slot == 0)


def test_multi_mismatched_token_counts_raises():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    e1 = _make_embedding(seed=1)
    e2 = _make_embedding(seed=2)
    e2["tokens"] = torch.randn(NUM_CONCEPT + 2, HIDDEN_DIM)
    e2["num_tokens"] = NUM_CONCEPT + 2

    with pytest.raises(ValueError, match=r"token count"):
        _apply_multi(pos, neg, [(e1, 0.7), (e2, 0.5)])


def test_multi_skips_none_slots():
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)
    e1 = _make_embedding(seed=1)

    pos_out, neg_out = _apply_multi(pos, neg, [(e1, 1.0)])

    assert pos_out[0][0].shape == (BATCH, SEQ_LEN + NUM_CONCEPT, HIDDEN_DIM)
    assert neg_out[0][0].shape == (BATCH, SEQ_LEN + NUM_CONCEPT, HIDDEN_DIM)


def test_multi_all_none_slots_passthrough():
    """All slots empty/None → outputs equal inputs (no concept appended)."""
    pos = _make_conditioning(text_seed=1)
    neg = _make_conditioning(text_seed=2)

    node = KinamixApplyMultiEmbedding()
    pos_out, neg_out = node.execute(
        pos, neg,
        None, 1.0, None, 1.0, None, 1.0, None, 1.0,
    )
    assert torch.equal(pos_out[0][0], pos[0][0])
    assert torch.equal(neg_out[0][0], neg[0][0])
