"""Unit tests for Stage 4 temporal event-order reasoning and LRU text cache."""

from __future__ import annotations

import numpy as np

from src.retrieval import QueryItem
from src.temporal import parse_temporal_query, search_query_with_temporal
from src.video_index import FrameRecord, VideoIndex


class MappingTextEncoder:
    def __init__(self, mapping: dict[str, np.ndarray]) -> None:
        self.mapping = mapping

    def encode_texts(self, texts, batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            vec = self.mapping[t].astype(np.float32)
            rows.append(vec / np.linalg.norm(vec))
        return np.stack(rows, axis=0)


def test_parse_temporal_patterns() -> None:
    p1 = parse_temporal_query(
        "Show a pedestrian walking left across the foreground after the bus and bicycle are gone."
    )
    assert p1.relation == "after"
    assert p1.anchor_must_be_gone is True
    assert p1.anchors == ["the bus", "bicycle"]

    p2 = parse_temporal_query(
        "Show the bus crossing in front of the orange lift, before the cyclist appears."
    )
    assert p2.relation == "before"
    assert p2.anchor_must_be_gone is False
    assert p2.anchors == ["the cyclist appears"]

    p3 = parse_temporal_query(
        "After bending down over a black bag, show the customer upright again with the bag on their shoulder."
    )
    assert p3.relation == "after"
    assert p3.anchors == ["bending down over a black bag"]

    p4 = parse_temporal_query("Find the indoor waiting area with benches.")
    assert p4.relation == "none"


def test_after_gone_selects_post_anchor_frame() -> None:
    """Models Q05: even if target matches slightly better during anchor presence,
    'after <anchor> are gone' must pick the post-anchor frame.
    """
    # Basis: [target, bus, bicycle]
    embs = np.array(
        [
            [0.80, 0.90, 0.00],  # t=19s (bus peak!)
            [0.20, 0.10, 0.95],  # t=34s (bicycle peak!)
            [0.75, 0.05, 0.05],  # t=52s (after both bus and bicycle are gone!)
        ],
        dtype=np.float32,
    )
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    records = [
        FrameRecord("V2", 570, 19.0),
        FrameRecord("V2", 1020, 34.0),
        FrameRecord("V2", 1560, 52.0),
    ]
    index = VideoIndex(embs, records, {"model_name": "m", "pretrained": "p"})
    enc = MappingTextEncoder(
        {
            "a pedestrian walking left": np.array([1.0, 0.0, 0.0]),
            "the bus": np.array([0.0, 1.0, 0.0]),
            "bicycle": np.array([0.0, 0.0, 1.0]),
        }
    )
    q = QueryItem("Q05", "Show a pedestrian walking left after the bus and bicycle are gone.")
    res = search_query_with_temporal(index, enc, q, top_k=3)
    assert res.best.video_id == "V2"
    assert res.best.time_s == 52.0


def test_before_constraint_selects_pre_anchor_frame() -> None:
    """Models Q22: returns the bus frame BEFORE the cyclist appears."""
    embs = np.array(
        [
            [0.95, 0.05],  # t=10s (bus before cyclist)
            [0.10, 0.95],  # t=30s (cyclist appears)
            [0.99, 0.05],  # t=50s (bus AFTER cyclist — must NOT beat t=10s!)
        ],
        dtype=np.float32,
    )
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    records = [
        FrameRecord("V2", 300, 10.0),
        FrameRecord("V2", 900, 30.0),
        FrameRecord("V2", 1500, 50.0),
    ]
    index = VideoIndex(embs, records, {"model_name": "m", "pretrained": "p"})
    enc = MappingTextEncoder(
        {
            "the bus": np.array([1.0, 0.0]),
            "the cyclist": np.array([0.0, 1.0]),
        }
    )
    q = QueryItem("Q22", "Show the bus, before the cyclist.")
    res = search_query_with_temporal(index, enc, q, top_k=3)
    assert res.best.time_s == 10.0
