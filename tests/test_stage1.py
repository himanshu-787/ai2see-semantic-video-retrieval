"""Unit tests for Stage 1 video index, query validation, and cosine retrieval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.retrieval import load_queries, save_answers, search_index
from src.video_index import FrameRecord, VideoIndex
from src.video_processor import discover_videos, get_video_metadata


class DummyEncoder:
    """Deterministic encoder mapping query text to known unit vectors."""

    def __init__(self, mapping: dict[str, np.ndarray]) -> None:
        self.mapping = mapping

    def encode_texts(self, texts, batch_size: int = 32) -> np.ndarray:
        rows = []
        for t in texts:
            vec = self.mapping[t]
            vec = vec / np.linalg.norm(vec)
            rows.append(vec.astype(np.float32))
        return np.stack(rows, axis=0)


def test_video_index_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((5, 8)).astype(np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    records = [
        FrameRecord(video_id="V1", frame_index=i * 30, time_s=float(i))
        for i in range(5)
    ]
    manifest = {"model_name": "test-model", "pretrained": "test-weights"}

    idx = VideoIndex(embeddings=embs, records=records, manifest=manifest)
    written = idx.save(tmp_path / "idx")
    assert written > 0

    loaded = VideoIndex.load(tmp_path / "idx")
    assert loaded.size == 5
    assert loaded.embedding_dim == 8
    np.testing.assert_allclose(loaded.embeddings, embs, atol=1e-6)
    assert loaded.records[3].video_id == "V1"
    assert loaded.records[3].time_s == 3.0
    assert loaded.manifest["total_frames"] == 5
    assert loaded.manifest["index_size_bytes"] > 0


def test_video_index_mismatch_raises() -> None:
    embs = np.zeros((3, 4), dtype=np.float32)
    records = [FrameRecord(video_id="V1", frame_index=0, time_s=0.0)]
    with pytest.raises(ValueError, match="does not match"):
        VideoIndex(embeddings=embs, records=records, manifest={})


def test_search_index_ranking_and_answer_schema(tmp_path: Path) -> None:
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    records = [
        FrameRecord(video_id="V1", frame_index=0, time_s=0.0),
        FrameRecord(video_id="V1", frame_index=30, time_s=1.0),
        FrameRecord(video_id="V2", frame_index=60, time_s=2.0),
    ]
    index = VideoIndex(embeddings=embs, records=records, manifest={"model_name": "m", "pretrained": "p"})

    q_path = tmp_path / "queries.json"
    q_path.write_text(
        json.dumps([{"id": "Q1", "text": "axis z"}, {"id": "Q2", "text": "axis y"}]),
        encoding="utf-8",
    )
    queries = load_queries(q_path)
    encoder = DummyEncoder(
        {
            "axis z": np.array([0.0, 0.0, 1.0]),
            "axis y": np.array([0.0, 1.0, 0.0]),
        }
    )

    results = search_index(index, encoder, queries, top_k=2, warmup=True)
    assert len(results) == 2
    assert results[0].best.video_id == "V2"
    assert results[0].best.time_s == 2.0
    assert results[0].best.score == pytest.approx(1.0, abs=1e-5)
    assert results[1].best.video_id == "V1"
    assert results[1].best.time_s == 1.0

    out_path = tmp_path / "answers.json"
    save_answers(results, out_path)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(saved) == 2
    for item in saved:
        assert set(item.keys()) == {"id", "status", "video_id", "time_s", "score"}
        assert item["status"] == "FOUND"


def test_discover_videos_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_videos(tmp_path / "does-not-exist")


def test_get_video_metadata_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_video_metadata(tmp_path / "missing.mp4")
