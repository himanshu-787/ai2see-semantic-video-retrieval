"""Visualization helpers: contact sheet of top retrieved frames and similarity timelines."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.retrieval import QueryResult
from src.video_index import VideoIndex
from src.video_processor import discover_videos, extract_frame_at_time


def _map_video_paths(videos_dir: str | Path) -> dict[str, Path]:
    return {p.stem: p for p in discover_videos(videos_dir)}


def build_contact_sheet(
    results: list[QueryResult],
    videos_dir: str | Path,
    out_path: str | Path,
    cols: int = 3,
) -> Path:
    """Render a grid image showing the single best frame per query."""
    if not results:
        raise ValueError("Cannot build contact sheet with zero results")

    video_map = _map_video_paths(videos_dir)
    n = len(results)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5.8 * cols, 4.4 * rows))
    if rows == 1 and cols == 1:
        axes_list = [axes]
    else:
        axes_list = list(np.array(axes).reshape(-1))

    for ax, res in zip(axes_list, results):
        best = res.best
        video_path = video_map.get(best.video_id)
        if video_path is None:
            ax.text(
                0.5, 0.5, f"Missing video:\n{best.video_id}",
                ha="center", va="center", fontsize=11,
            )
            ax.set_axis_off()
            continue

        frame = extract_frame_at_time(video_path, best.time_s)
        ax.imshow(frame)
        ax.set_xticks([])
        ax.set_yticks([])

        wrapped_query = "\n".join(textwrap.wrap(res.query.text, width=48))
        title = (
            f"{res.query.id}  |  {best.video_id} @ {best.time_s:.2f}s  |  "
            f"cosine={best.score:.4f}\n{wrapped_query}"
        )
        ax.set_title(title, fontsize=9.5, loc="left", pad=8)

        for spine in ax.spines.values():
            spine.set_edgecolor("#2c3e50")
            spine.set_linewidth(1.2)

    for ax in axes_list[n:]:
        ax.set_axis_off()

    fig.suptitle(
        "AI2SEE Stage 1 — Best Retrieved Frame per Query (CLIP ViT-B-32, openai)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return target


def build_similarity_timeline(
    result: QueryResult,
    index: VideoIndex,
    out_path: str | Path,
) -> Path:
    """Plot per-video cosine similarity over time for diagnostic inspection."""
    by_video: dict[str, tuple[list[float], list[float]]] = {}
    for rec, score in zip(index.records, result.all_scores):
        ts, sc = by_video.setdefault(rec.video_id, ([], []))
        ts.append(rec.time_s)
        sc.append(float(score))

    fig, ax = plt.subplots(figsize=(10, 4.0))
    for vid in sorted(by_video):
        ts, sc = by_video[vid]
        ax.plot(ts, sc, marker="o", markersize=2.5, linewidth=1.6, label=vid)

    best = result.best
    ax.scatter(
        [best.time_s], [best.score],
        color="crimson", s=90, zorder=5,
        label=f"Selected: {best.video_id} @ {best.time_s:.2f}s ({best.score:.4f})",
    )
    ax.set_title(f"{result.query.id}: {result.query.text}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time in clip (s)")
    ax.set_ylabel("CLIP cosine similarity (uncalibrated)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=9)
    plt.tight_layout()

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return target
