"""Automated regression tests for Stage 2 multi-scale tile retrieval."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.retrieval import QueryItem, search_index
from src.video_index import FrameRecord, VideoIndex
from src.video_processor import generate_multiscale_views


class FixedTextEncoder:
    def __init__(self, vec: np.ndarray) -> None:
        v = vec.astype(np.float32)
        self.vec = v / np.linalg.norm(v)

    def encode_texts(self, texts, batch_size: int = 32) -> np.ndarray:
        return np.stack([self.vec for _ in texts], axis=0)


def test_multiscale_views_cover_frame_with_overlap() -> None:
    img = Image.new("RGB", (1920, 1080), color=(128, 128, 128))
    views = generate_multiscale_views(img, tile_grid=2, tile_overlap=0.2)
    assert len(views) == 5  # 1 global + 4 overlapping tiles
    assert views[0].region == "global"
    assert views[0].bbox == (0.0, 0.0, 1.0, 1.0)

    tiles = views[1:]
    # Every tile should preserve > 2x pixel area gain over full frame (span > 0.5).
    for v in tiles:
        x1, y1, x2, y2 = v.bbox
        assert x2 - x1 > 0.55
        assert y2 - y1 > 0.55
        assert v.image.size[0] > 1000
        assert v.image.size[1] > 550

    # Adjacent horizontal tiles must overlap across the vertical midline x=0.5.
    left_tile = next(t for t in tiles if t.region == "tile_r0_c0")
    right_tile = next(t for t in tiles if t.region == "tile_r0_c1")
    assert left_tile.bbox[2] > 0.5 > right_tile.bbox[0]


def test_small_object_tile_recovers_target_over_global_distractor() -> None:
    """Models the Q08 failure: global distractor beats target's global frame,
    but target's localized tile (e.g. silver drink dispensers near bleachers)
    carries a strong match and wins under multi-scale aggregation.
    """
    # Query aligns with axis 0.
    query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # V4 (distractor): global moderately matches query (0.60), tiles also moderate (0.60).
    # V3 (target): global frame is drowned out by gym floor (0.35),
    #              but tile_r1_c0 zooms onto the table (0.95).
    embs = np.array(
        [
            [0.60, 0.80, 0.0],   # V4 global
            [0.60, 0.80, 0.0],   # V4 tile_r0_c0
            [0.35, 0.9367, 0.0], # V3 global (weak!)
            [0.95, 0.3122, 0.0], # V3 tile_r1_c0 (strong small-object match!)
        ],
        dtype=np.float32,
    )
    records = [
        FrameRecord(video_id="V4", frame_index=360, time_s=12.0, region="global", bbox=(0.0, 0.0, 1.0, 1.0)),
        FrameRecord(video_id="V4", frame_index=360, time_s=12.0, region="tile_r0_c0", bbox=(0.0, 0.0, 0.6, 0.6)),
        FrameRecord(video_id="V3", frame_index=240, time_s=8.0, region="global", bbox=(0.0, 0.0, 1.0, 1.0)),
        FrameRecord(video_id="V3", frame_index=240, time_s=8.0, region="tile_r1_c0", bbox=(0.0, 0.4, 0.6, 1.0)),
    ]
    index = VideoIndex(embeddings=embs, records=records, manifest={"model_name": "m", "pretrained": "p"})
    encoder = FixedTextEncoder(query_vec)

    # Global-only baseline would pick V4 (0.60 > 0.35).
    # Multi-scale blend (0.7 * max + 0.3 * global): V3 = 0.7*0.95 + 0.3*0.35 = 0.77 > V4 = 0.60.
    results = search_index(
        index=index,
        encoder=encoder,
        queries=[QueryItem(id="Q08", text="silver drink dispensers")],
        top_k=2,
        warmup=False,
        fusion="blend",
        global_weight=0.3,
    )
    best = results[0].best
    assert best.video_id == "V3"
    assert best.time_s == 8.0
    assert best.region == "tile_r1_c0"
    assert best.score > 0.76
    # Verify deduplication: top-2 must return distinct frames, not two views of V3.
    assert len({(c.video_id, c.frame_index) for c in results[0].candidates}) == 2


def test_legacy_stage1_record_defaults_to_global() -> None:
    rec = FrameRecord.from_dict({"video_id": "V1", "frame_index": 30, "time_s": 1.0})
    assert rec.region == "global"
    assert rec.bbox is None
