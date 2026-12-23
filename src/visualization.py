"""Visualization helpers: contact sheet of top retrieved frames and similarity timelines."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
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
    title_text: str = "AI2SEE — Best Retrieved Frame per Query",
) -> Path:
    """Render a grid image showing the single best frame per query (with winning tile box)."""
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
        if best.region != "global" and best.bbox is not None:
            fw, fh = frame.size
            x1, y1, x2, y2 = best.bbox
            rect = patches.Rectangle(
                (x1 * fw, y1 * fh),
                (x2 - x1) * fw,
                (y2 - y1) * fh,
                linewidth=2.4,
                edgecolor="#00e676",
                facecolor="none",
            )
            ax.add_patch(rect)

        ax.set_xticks([])
        ax.set_yticks([])

        wrapped_query = "\n".join(textwrap.wrap(res.query.text, width=48))
        region_tag = f"  [{best.region}]" if best.region != "global" else ""
        title = (
            f"{res.query.id}  |  {best.video_id} @ {best.time_s:.2f}s  |  "
            f"score={best.score:.4f}{region_tag}\n{wrapped_query}"
        )
        ax.set_title(title, fontsize=9.2, loc="left", pad=8)

        for spine in ax.spines.values():
            spine.set_edgecolor("#2c3e50")
            spine.set_linewidth(1.2)

    for ax in axes_list[n:]:
        ax.set_axis_off()

    fig.suptitle(title_text, fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return target


def build_before_after_comparison(
    baseline_details: list[dict],
    improved_details: list[dict],
    videos_dir: str | Path,
    out_path: str | Path,
    query_ids: list[str] | None = None,
) -> Path:
    """Render side-by-side Stage 1 baseline vs Stage 2 multi-scale winning frames."""
    video_map = _map_video_paths(videos_dir)
    base_by_id = {d["id"]: d for d in baseline_details}
    imp_by_id = {d["id"]: d for d in improved_details}
    ids = query_ids if query_ids is not None else [d["id"] for d in improved_details]

    rows = len(ids)
    fig, axes = plt.subplots(rows, 2, figsize=(11.8, 3.6 * rows))
    if rows == 1:
        axes = np.array([axes])

    for r_idx, qid in enumerate(ids):
        b = base_by_id[qid]
        im = imp_by_id[qid]
        b_top = b["top_k"][0]
        i_top = im["top_k"][0]
        changed = (b_top["video_id"], b_top["time_s"]) != (i_top["video_id"], i_top["time_s"])

        for c_idx, (top, label) in enumerate([(b_top, "BEFORE (Stage 1 global)"), (i_top, "AFTER (Stage 2 multi-scale)")]):
            ax = axes[r_idx, c_idx]
            frame = extract_frame_at_time(video_map[top["video_id"]], top["time_s"])
            ax.imshow(frame)
            region = top.get("region", "global")
            bbox = top.get("bbox")
            if region != "global" and bbox is not None:
                fw, fh = frame.size
                x1, y1, x2, y2 = bbox
                rect = patches.Rectangle(
                    (x1 * fw, y1 * fh),
                    (x2 - x1) * fw,
                    (y2 - y1) * fh,
                    linewidth=2.4,
                    edgecolor="#00e676",
                    facecolor="none",
                )
                ax.add_patch(rect)
            ax.set_xticks([])
            ax.set_yticks([])
            border_color = "#e67e22" if changed and c_idx == 1 else "#2c3e50"
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.0 if (changed and c_idx == 1) else 1.2)
            region_str = f" [{region}]" if region != "global" else ""
            ax.set_title(
                f"{qid} {label}: {top['video_id']} @ {top['time_s']:.1f}s (score={top['score']:.4f}){region_str}",
                fontsize=9.2,
                loc="left",
            )

    fig.suptitle(
        "Stage 1 Global Baseline vs. Stage 2 Multi-Scale Overlapping Tiles",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=125, bbox_inches="tight")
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
