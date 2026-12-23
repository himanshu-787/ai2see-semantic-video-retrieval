"""Cosine-similarity semantic retrieval over a saved VideoIndex."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.clip_encoder import ClipEncoder
from src.video_index import VideoIndex


@dataclass(frozen=True)
class QueryItem:
    """Single natural-language retrieval query."""

    id: str
    text: str


@dataclass(frozen=True)
class RetrievalCandidate:
    """One ranked frame match for a query."""

    rank: int
    video_id: str
    frame_index: int
    time_s: float
    score: float
    region: str = "global"
    bbox: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rank": self.rank,
            "video_id": self.video_id,
            "frame_index": self.frame_index,
            "time_s": round(self.time_s, 3),
            "score": round(float(self.score), 6),
            "region": self.region,
        }
        if self.bbox is not None:
            payload["bbox"] = [round(float(v), 4) for v in self.bbox]
        return payload


@dataclass(frozen=True)
class QueryResult:
    """Top-K matches and latency for a single query."""

    query: QueryItem
    candidates: list[RetrievalCandidate]
    all_scores: np.ndarray
    latency_ms: float

    @property
    def best(self) -> RetrievalCandidate:
        return self.candidates[0]

    def to_answer_dict(self) -> dict[str, Any]:
        best = self.best
        return {
            "id": self.query.id,
            "status": "FOUND",
            "video_id": best.video_id,
            "time_s": round(best.time_s, 3),
            "score": round(float(best.score), 6),
        }


def load_queries(queries_path: str | Path) -> list[QueryItem]:
    """Load and validate queries from a JSON array of ``{id, text}`` objects."""
    path = Path(queries_path)
    if not path.is_file():
        raise FileNotFoundError(f"Queries file does not exist: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array of queries in {path}")

    items: list[QueryItem] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict) or "id" not in entry or "text" not in entry:
            raise ValueError(f"Query entry {i} must be an object with 'id' and 'text' keys")
        items.append(QueryItem(id=str(entry["id"]), text=str(entry["text"])))
    return items


def aggregate_frame_scores(
    index: VideoIndex,
    view_scores: np.ndarray,
    fusion: str = "max",
    global_weight: float = 0.3,
) -> list[dict[str, Any]]:
    """Aggregate multiple view scores (global + tiles) into one score per frame.

    ``fusion='max'`` picks the single highest-scoring view for each frame.
    ``fusion='blend'`` computes ``(1 - global_weight) * best_tile + global_weight * global``
    when both exist (falling back to the available score otherwise), balancing
    small-object tile recall with whole-scene context.
    """
    if fusion not in {"max", "blend"}:
        raise ValueError(f"Unsupported fusion mode: {fusion!r} (expected 'max' or 'blend')")

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for rec, raw_score in zip(index.records, view_scores):
        s = float(raw_score)
        key = (rec.video_id, rec.frame_index)
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "video_id": rec.video_id,
                "frame_index": rec.frame_index,
                "time_s": rec.time_s,
                "global_score": None,
                "best_tile_score": None,
                "best_region": rec.region,
                "best_bbox": rec.bbox,
                "max_score": s,
            }
            grouped[key] = entry
        else:
            if s > entry["max_score"]:
                entry["max_score"] = s
                entry["best_region"] = rec.region
                entry["best_bbox"] = rec.bbox

        if rec.region == "global":
            entry["global_score"] = s
        else:
            if entry["best_tile_score"] is None or s > entry["best_tile_score"]:
                entry["best_tile_score"] = s

    results: list[dict[str, Any]] = []
    for entry in grouped.values():
        g = entry["global_score"]
        t = entry["best_tile_score"]
        if fusion == "blend" and g is not None and t is not None:
            score = (1.0 - global_weight) * max(g, t) + global_weight * g
        else:
            score = entry["max_score"]
        entry["score"] = float(score)
        results.append(entry)
    return results


def search_index(
    index: VideoIndex,
    encoder: ClipEncoder,
    queries: list[QueryItem],
    top_k: int = 5,
    warmup: bool = True,
    fusion: str = "blend",
    global_weight: float = 0.3,
) -> list[QueryResult]:
    """Retrieve the top-K unique frames per query using exact cosine similarity.

    Because both image and text embeddings are L2-normalized, the dot product
    ``q @ E.T`` equals the exact cosine similarity in ``[-1, 1]``. This score is
    a relative ranking score, NOT a calibrated probability of presence.
    """
    if index.size == 0:
        raise ValueError("Cannot search an empty VideoIndex")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    if warmup and queries:
        _ = encoder.encode_texts([queries[0].text])

    results: list[QueryResult] = []
    for query in queries:
        t0 = time.perf_counter()
        query_emb = encoder.encode_texts([query.text])[0]  # (D,)
        view_scores = index.embeddings @ query_emb  # (N_views,) exact cosine similarity
        frame_entries = aggregate_frame_scores(
            index=index,
            view_scores=view_scores,
            fusion=fusion,
            global_weight=global_weight,
        )
        ranked_entries = sorted(frame_entries, key=lambda e: -e["score"])
        k = min(top_k, len(ranked_entries))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        candidates = [
            RetrievalCandidate(
                rank=rank,
                video_id=e["video_id"],
                frame_index=e["frame_index"],
                time_s=e["time_s"],
                score=e["score"],
                region=e["best_region"],
                bbox=e["best_bbox"],
            )
            for rank, e in enumerate(ranked_entries[:k], start=1)
        ]
        results.append(
            QueryResult(
                query=query,
                candidates=candidates,
                all_scores=np.array([e["score"] for e in frame_entries], dtype=np.float32),
                latency_ms=elapsed_ms,
            )
        )
    return results


def save_answers(results: list[QueryResult], out_path: str | Path) -> None:
    """Write Stage 1 formatted ``answers.json`` with exactly one entry per query."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [res.to_answer_dict() for res in results]
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
