"""General temporal event-order reasoning over multi-scale CLIP video indexes.

Single-frame CLIP treats queries as bags of concepts and ignores temporal words
such as "after" and "before" as well as absence cues like "are gone".

This module parses natural-language queries for temporal clauses:
- ``"<target> after <anchor>"``
- ``"after <anchor>, <target>"``
- ``"<target>, before <anchor>"``

For each video independently, it scores both the target event and anchor
event(s) across sampled frames, enforces temporal precedence within the same
clip, and returns the timestamp of the **requested target event**.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.clip_encoder import ClipEncoder
from src.retrieval import QueryItem, QueryResult, RetrievalCandidate, aggregate_frame_scores
from src.video_index import VideoIndex

_LEADING_VERB_RE = re.compile(
    r"^\s*(?:find|show|locate|get|identify|spot|return)\s+(?:me\s+)?",
    flags=re.IGNORECASE,
)
_ABSENCE_SUFFIX_RE = re.compile(
    r"\s+(?:are|is|have|has)\s+(?:gone|left|disappeared|exited|passed)\s*$",
    flags=re.IGNORECASE,
)
_AFTER_PREFIX_RE = re.compile(
    r"^\s*after\s+(.+?),\s*(.+?)\s*$",
    flags=re.IGNORECASE,
)
_AFTER_INFIX_RE = re.compile(
    r"^\s*(.+?)[,]?\s+\bafter\b\s+(.+?)\s*$",
    flags=re.IGNORECASE,
)
_BEFORE_INFIX_RE = re.compile(
    r"^\s*(.+?)[,]?\s+\bbefore\b\s+(.+?)\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class TemporalPlan:
    """Structured temporal decomposition extracted from a natural-language query."""

    relation: str  # "none" | "after" | "before"
    target_text: str
    anchors: list[str]
    anchor_must_be_gone: bool = False


@dataclass(frozen=True)
class TemporalQueryResult(QueryResult):
    """QueryResult carrying the requested target text for downstream verification."""

    verify_text: str = ""
    temporal_plan: TemporalPlan | None = None


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip(" .,;:!?"))


def _split_compound_anchors(anchor_text: str) -> list[str]:
    """Split 'the bus and bicycle' into ['the bus', 'bicycle'] when concise."""
    cleaned = _clean(_ABSENCE_SUFFIX_RE.sub("", anchor_text))
    if " and " in cleaned.lower():
        parts = [_clean(p) for p in re.split(r"\band\b", cleaned, flags=re.IGNORECASE)]
        parts = [p for p in parts if p]
        if len(parts) >= 2 and all(len(p.split()) <= 5 for p in parts):
            return parts
    return [cleaned] if cleaned else []


def parse_temporal_query(query_text: str) -> TemporalPlan:
    """Parse temporal ordering clauses from any natural-language query."""
    stripped = _clean(query_text)

    # Pattern 1: "After <anchor>, show <target>."
    m = _AFTER_PREFIX_RE.match(stripped)
    if m:
        anchor_raw, target_raw = m.group(1), _LEADING_VERB_RE.sub("", m.group(2))
        gone = bool(_ABSENCE_SUFFIX_RE.search(anchor_raw))
        anchors = _split_compound_anchors(anchor_raw) if gone else [_clean(anchor_raw)]
        return TemporalPlan(
            relation="after",
            target_text=_clean(target_raw),
            anchors=anchors,
            anchor_must_be_gone=gone,
        )

    body = _LEADING_VERB_RE.sub("", stripped)

    # Pattern 2: "<target>, before <anchor>."
    m = _BEFORE_INFIX_RE.match(body)
    if m:
        target_raw, anchor_raw = m.group(1), m.group(2)
        return TemporalPlan(
            relation="before",
            target_text=_clean(target_raw),
            anchors=[_clean(anchor_raw)],
            anchor_must_be_gone=False,
        )

    # Pattern 3: "<target> after <anchor>."
    m = _AFTER_INFIX_RE.match(body)
    if m:
        target_raw, anchor_raw = m.group(1), m.group(2)
        gone = bool(_ABSENCE_SUFFIX_RE.search(anchor_raw))
        anchors = _split_compound_anchors(anchor_raw) if gone else [_clean(anchor_raw)]
        return TemporalPlan(
            relation="after",
            target_text=_clean(target_raw),
            anchors=anchors,
            anchor_must_be_gone=gone,
        )

    return TemporalPlan(relation="none", target_text=stripped, anchors=[], anchor_must_be_gone=False)


def _group_by_video(entries: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_video: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_video.setdefault(entry["video_id"], []).append(entry)
    for vid in by_video:
        by_video[vid].sort(key=lambda e: e["time_s"])
    return by_video


def search_query_with_temporal(
    index: VideoIndex,
    encoder: ClipEncoder,
    query: QueryItem,
    top_k: int = 5,
    fusion: str = "blend",
    global_weight: float = 0.3,
    anchor_weight: float = 0.35,
    absence_penalty: float = 0.45,
) -> TemporalQueryResult:
    """Search one query using temporal event-order constraints when present."""
    t0 = time.perf_counter()
    plan = parse_temporal_query(query.text)

    if plan.relation == "none" or not plan.anchors:
        q_emb = encoder.encode_texts([query.text])[0]
        view_scores = index.embeddings @ q_emb
        frame_entries = aggregate_frame_scores(index, view_scores, fusion=fusion, global_weight=global_weight)
        ranked = sorted(frame_entries, key=lambda e: -e["score"])
        k = min(top_k, len(ranked))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        candidates = [
            RetrievalCandidate(
                rank=r,
                video_id=e["video_id"],
                frame_index=e["frame_index"],
                time_s=e["time_s"],
                score=e["score"],
                region=e["best_region"],
                bbox=e["best_bbox"],
            )
            for r, e in enumerate(ranked[:k], start=1)
        ]
        return TemporalQueryResult(
            query=query,
            candidates=candidates,
            all_scores=np.array([e["score"] for e in frame_entries], dtype=np.float32),
            latency_ms=elapsed_ms,
            verify_text=query.text,
            temporal_plan=plan,
        )

    # Encode target + all anchor phrases in a single batch (cache-friendly).
    texts = [plan.target_text] + list(plan.anchors)
    embs = encoder.encode_texts(texts)
    target_emb = embs[0]
    anchor_embs = embs[1:]

    target_entries = aggregate_frame_scores(
        index, index.embeddings @ target_emb, fusion=fusion, global_weight=global_weight
    )
    anchor_entry_lists = [
        aggregate_frame_scores(index, index.embeddings @ a_emb, fusion=fusion, global_weight=global_weight)
        for a_emb in anchor_embs
    ]

    target_by_vid = _group_by_video(target_entries)
    anchors_by_vid = [_group_by_video(lst) for lst in anchor_entry_lists]

    scored_entries: list[dict[str, Any]] = []
    for vid, t_frames in target_by_vid.items():
        n = len(t_frames)
        t_scores = np.array([e["score"] for e in t_frames], dtype=np.float32)
        a_curves = [
            np.array([e["score"] for e in a_vid[vid]], dtype=np.float32)
            for a_vid in anchors_by_vid
        ]

        if plan.relation == "after":
            if plan.anchor_must_be_gone:
                # Find the latest peak time among all anchor objects in this clip.
                # Require candidate frame strictly after all anchor peaks, and penalize
                # frames where any anchor object still scores high.
                peak_idx = max(int(np.argmax(c)) for c in a_curves)
                mean_anchor_peak = float(np.mean([float(np.max(c)) for c in a_curves]))
                for i in range(n):
                    cur_anchor = float(np.max([c[i] for c in a_curves]))
                    if i <= peak_idx:
                        combined = float(t_scores[i]) - absence_penalty * (1.0 + max(0.0, cur_anchor))
                    else:
                        combined = (
                            float(t_scores[i])
                            + anchor_weight * mean_anchor_peak
                            - absence_penalty * cur_anchor
                        )
                    entry = dict(t_frames[i])
                    entry["raw_target_score"] = float(t_scores[i])
                    entry["score"] = combined
                    scored_entries.append(entry)
            else:
                # Precedence: best anchor evidence strictly BEFORE frame i.
                for i in range(n):
                    if i == 0:
                        # No preceding frame available in this clip.
                        combined = float(t_scores[i]) - anchor_weight
                    else:
                        prev_best = float(np.mean([float(np.max(c[:i])) for c in a_curves]))
                        combined = float(t_scores[i]) + anchor_weight * prev_best
                    entry = dict(t_frames[i])
                    entry["raw_target_score"] = float(t_scores[i])
                    entry["score"] = combined
                    scored_entries.append(entry)
        elif plan.relation == "before":
            # Precedence: best anchor evidence strictly AFTER frame i.
            for i in range(n):
                if i == n - 1:
                    combined = float(t_scores[i]) - anchor_weight
                else:
                    next_best = float(np.mean([float(np.max(c[i + 1 :])) for c in a_curves]))
                    combined = float(t_scores[i]) + anchor_weight * next_best
                entry = dict(t_frames[i])
                entry["raw_target_score"] = float(t_scores[i])
                entry["score"] = combined
                scored_entries.append(entry)

    ranked = sorted(scored_entries, key=lambda e: -e["score"])
    k = min(top_k, len(ranked))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    candidates = [
        RetrievalCandidate(
            rank=r,
            video_id=e["video_id"],
            frame_index=e["frame_index"],
            time_s=e["time_s"],
            # Report the raw target similarity as the ranking score for interpretability.
            score=float(e.get("raw_target_score", e["score"])),
            region=e["best_region"],
            bbox=e["best_bbox"],
        )
        for r, e in enumerate(ranked[:k], start=1)
    ]
    return TemporalQueryResult(
        query=query,
        candidates=candidates,
        all_scores=np.array([e["score"] for e in scored_entries], dtype=np.float32),
        latency_ms=elapsed_ms,
        verify_text=plan.target_text,
        temporal_plan=plan,
    )
