"""Unit tests for Stage 3 compositional negative-query rejection."""

from __future__ import annotations

import numpy as np

from src.verifier import CompositionalVerifier, extract_color_targets, extract_key_phrases


class MappingEncoder:
    """Deterministic unit-vector encoder for testing verifier logic."""

    def __init__(self, vectors: dict[str, np.ndarray], default: np.ndarray) -> None:
        self.vectors = vectors
        self.default = default / np.linalg.norm(default)

    def encode_texts(self, texts, batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            v = self.vectors.get(t, self.default).astype(np.float32)
            v = v / np.linalg.norm(v)
            rows.append(v)
        return np.stack(rows, axis=0)


def test_extract_key_phrases_skips_generic_head_noun() -> None:
    phrases = extract_key_phrases(
        "Find a person in the locker-lined hallway wearing a bright yellow motorcycle helmet."
    )
    assert "a person" not in [p.lower() for p in phrases]
    assert any("yellow motorcycle helmet" in p.lower() for p in phrases)


def test_extract_color_targets_skips_scene_background() -> None:
    targets = extract_color_targets("Find a bright yellow school bus near the pale wall.")
    assert ("yellow", "school bus") in targets
    assert all(noun != "wall" for _, noun in targets)


def test_verifier_rejects_missing_attribute_despite_high_raw_score() -> None:
    """Models Q18: raw full-query score is high (0.3066) due to hallway scene,
    but the distinctive worn attribute ('bright yellow motorcycle helmet') is absent.
    """
    view_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # Prompt for missing helmet is orthogonal to the hallway view (sim = 0.0 < 0.205).
    enc = MappingEncoder(
        vectors={
            "a photo of a bright yellow motorcycle helmet": np.array([0.0, 1.0, 0.0]),
            "a photo of bright yellow motorcycle helmet": np.array([0.0, 1.0, 0.0]),
        },
        default=np.array([1.0, 0.0, 0.0]),
    )
    verifier = CompositionalVerifier(enc, min_entity_sim=0.205, min_raw_score=0.215)
    vr = verifier.verify(
        "Find a person in the locker-lined hallway wearing a bright yellow motorcycle helmet.",
        view_emb,
        raw_score=0.3066,
    )
    assert not vr.accepted
    assert vr.min_entity_sim is not None and vr.min_entity_sim < 0.205


def test_verifier_accepts_when_all_distinctive_clauses_supported() -> None:
    view_emb = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    enc = MappingEncoder(
        vectors={},
        default=np.array([0.8, 0.6, 0.0]),  # cosine = 0.8 >= 0.205
    )
    verifier = CompositionalVerifier(enc, min_entity_sim=0.205, min_raw_score=0.215)
    vr = verifier.verify(
        "Find the orange snack packets on a folding table near lockers.",
        view_emb,
        raw_score=0.3045,
    )
    assert vr.accepted
    assert vr.reason == "passed"
