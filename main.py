"""CLI entrypoint for AI2SEE Semantic Video Retrieval.

Required interface:
    python main.py index --videos <videos_dir> --out <index_dir>
    python main.py search --index <index_dir> --queries <queries.json> --out <answers.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from src.clip_encoder import ClipEncoder
from src.retrieval import load_queries, save_answers, search_index
from src.temporal import search_query_with_temporal
from src.verifier import CompositionalVerifier
from src.video_index import FrameRecord, VideoIndex
from src.video_processor import (
    discover_videos,
    generate_multiscale_views,
    get_video_metadata,
    sample_video_frames,
)
from src.visualization import build_contact_sheet, build_similarity_timeline


def cmd_index(args: argparse.Namespace) -> int:
    """Index all videos in ``args.videos`` and persist the vector index to ``args.out``."""
    t_start = time.perf_counter()
    video_paths = discover_videos(args.videos)
    encoder = ClipEncoder(
        model_name=args.model,
        pretrained=args.pretrained,
        device=args.device,
    )

    all_embeddings: list[np.ndarray] = []
    all_records: list[FrameRecord] = []
    video_summaries: list[dict] = []
    total_sampled_frames = 0

    for video_path in video_paths:
        meta = get_video_metadata(video_path)
        video_summaries.append(meta.to_dict())
        frames = list(sample_video_frames(video_path, sample_fps=args.sample_fps))
        if not frames:
            print(f"[warn] No frames sampled from {video_path.name}", file=sys.stderr)
            continue

        total_sampled_frames += len(frames)
        images_to_encode = []
        frame_records: list[FrameRecord] = []
        for f in frames:
            views = generate_multiscale_views(
                f.image,
                tile_grid=args.tile_grid,
                tile_overlap=args.tile_overlap,
            )
            for view in views:
                images_to_encode.append(view.image)
                frame_records.append(
                    FrameRecord(
                        video_id=f.video_id,
                        frame_index=f.frame_index,
                        time_s=f.time_s,
                        region=view.region,
                        bbox=view.bbox,
                    )
                )

        embs = encoder.encode_images(images_to_encode, batch_size=args.batch_size)
        all_embeddings.append(embs)
        all_records.extend(frame_records)
        print(
            f"[index] {meta.video_id}: {len(frames)} frames x "
            f"{len(images_to_encode) // len(frames)} views = {len(images_to_encode)} embeddings "
            f"(fps={meta.fps:.2f}, duration={meta.duration_s:.2f}s, "
            f"res={meta.width}x{meta.height})"
        )

    if not all_embeddings:
        raise RuntimeError(f"No frames were indexed from {args.videos}")

    matrix = np.concatenate(all_embeddings, axis=0)
    elapsed_s = time.perf_counter() - t_start

    manifest = {
        "model_name": encoder.model_name,
        "pretrained": encoder.pretrained,
        "device": encoder.device,
        "sample_fps": args.sample_fps,
        "tile_grid": args.tile_grid,
        "tile_overlap": args.tile_overlap,
        "views_per_frame": 1 + (args.tile_grid ** 2 if args.tile_grid > 1 else 0),
        "sampled_frames": total_sampled_frames,
        "batch_size": args.batch_size,
        "videos": video_summaries,
        "indexing_time_s": round(elapsed_s, 3),
    }

    index = VideoIndex(embeddings=matrix, records=all_records, manifest=manifest)
    size_bytes = index.save(args.out)

    print(
        f"[index] Saved {index.size} embeddings ({total_sampled_frames} frames, "
        f"dim={index.embedding_dim}) to {args.out} "
        f"| size={size_bytes / 1024:.1f} KiB | time={elapsed_s:.2f}s | device={encoder.device}"
    )
    return 0


def _find_view_embedding(index: VideoIndex, video_id: str, frame_index: int, region: str) -> np.ndarray:
    """Look up the exact indexed embedding for a winning candidate view."""
    for i, rec in enumerate(index.records):
        if rec.video_id == video_id and rec.frame_index == frame_index and rec.region == region:
            return index.embeddings[i]
    for i, rec in enumerate(index.records):
        if rec.video_id == video_id and rec.frame_index == frame_index:
            return index.embeddings[i]
    raise KeyError(f"View embedding not found for {(video_id, frame_index, region)}")


def cmd_search(args: argparse.Namespace) -> int:
    """Load an existing index from disk and answer every query in ``args.queries``."""
    index = VideoIndex.load(args.index)
    queries = load_queries(args.queries)

    model_name = args.model or index.manifest["model_name"]
    pretrained = args.pretrained or index.manifest["pretrained"]

    encoder = ClipEncoder(
        model_name=model_name,
        pretrained=pretrained,
        device=args.device,
        cache_enabled=args.text_cache,
    )

    if args.temporal:
        results = [
            search_query_with_temporal(
                index=index,
                encoder=encoder,
                query=q,
                top_k=args.top_k,
                fusion=args.fusion,
                global_weight=args.global_weight,
            )
            for q in queries
        ]
    else:
        results = search_index(
            index=index,
            encoder=encoder,
            queries=queries,
            top_k=args.top_k,
            warmup=True,
            fusion=args.fusion,
            global_weight=args.global_weight,
        )

    verifier = None
    if args.reject:
        verifier = CompositionalVerifier(
            encoder=encoder,
            min_entity_sim=args.min_entity_sim,
            min_raw_score=args.min_raw_score,
        )

    answers_payload: list[dict] = []
    verifications: list[dict] = []
    n_found = 0
    n_not_found = 0

    for res in results:
        best = res.best
        if verifier is not None:
            view_emb = _find_view_embedding(index, best.video_id, best.frame_index, best.region)
            verify_text = getattr(res, "verify_text", res.query.text)
            vr = verifier.verify(verify_text, view_emb, best.score)
            accepted = vr.accepted
            verifications.append({
                "accepted": vr.accepted,
                "reason": vr.reason,
                "min_entity_sim": round(vr.min_entity_sim, 6) if vr.min_entity_sim is not None else None,
                "weakest_phrase": vr.weakest_phrase,
                "checked_phrases": vr.checked_phrases,
            })
        else:
            accepted = True
            verifications.append({
                "accepted": True,
                "reason": "rejection_disabled",
                "min_entity_sim": None,
                "weakest_phrase": None,
                "checked_phrases": [],
            })

        if accepted:
            n_found += 1
            answers_payload.append(res.to_answer_dict())
            print(
                f"[search] {res.query.id}: FOUND {best.video_id} @ {best.time_s:.2f}s "
                f"(score={best.score:.4f}, region={best.region}, {res.latency_ms:.1f} ms) | {res.query.text}"
            )
        else:
            n_not_found += 1
            answers_payload.append({"id": res.query.id, "status": "NOT_FOUND"})
            print(
                f"[search] {res.query.id}: NOT_FOUND "
                f"(top={best.video_id}@{best.time_s:.2f}s, score={best.score:.4f}, "
                f"reason={verifications[-1]['reason']}) | {res.query.text}"
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(answers_payload, indent=2), encoding="utf-8")

    latencies = [r.latency_ms for r in results]
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print(
        f"[search] Wrote {len(results)} answers ({n_found} FOUND, {n_not_found} NOT_FOUND) to {args.out} "
        f"| mean warm retrieval latency={mean_latency:.1f} ms/query | fusion={args.fusion} "
        f"| reject={args.reject} | device={encoder.device}"
    )

    if args.details_out:
        details_payload = {
            "index_manifest": index.manifest,
            "search_device": encoder.device,
            "mean_warm_latency_ms": round(mean_latency, 2),
            "reject_enabled": args.reject,
            "min_entity_sim": args.min_entity_sim,
            "min_raw_score": args.min_raw_score,
            "results": [
                {
                    "id": res.query.id,
                    "text": res.query.text,
                    "status": "FOUND" if ver["accepted"] else "NOT_FOUND",
                    "verification": ver,
                    "latency_ms": round(res.latency_ms, 2),
                    "top_k": [c.to_dict() for c in res.candidates],
                }
                for res, ver in zip(results, verifications)
            ],
        }
        details_path = Path(args.details_out)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(details_payload, indent=2), encoding="utf-8")
        print(f"[search] Saved detailed top-{args.top_k} report to {details_path}")

    if args.contact_sheet:
        if not args.videos:
            raise ValueError("--videos is required when generating --contact-sheet")
        sheet_path = build_contact_sheet(results, args.videos, args.contact_sheet)
        print(f"[search] Saved contact sheet to {sheet_path}")

    if args.timeline_dir:
        out_dir = Path(args.timeline_dir)
        for res in results:
            plot_path = build_similarity_timeline(res, index, out_dir / f"{res.query.id}_timeline.png")
            print(f"[search] Saved timeline plot to {plot_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI2SEE Semantic Video Retrieval (Stage 1 CLIP baseline)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser("index", help="Build and save a semantic video index.")
    p_index.add_argument("--videos", required=True, help="Directory containing input MP4 videos.")
    p_index.add_argument("--out", required=True, help="Output directory for index artifacts.")
    p_index.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Target frames per second to sample from each video (default: 1.0).",
    )
    p_index.add_argument(
        "--model",
        default="ViT-B-32",
        help="OpenCLIP model architecture name (default: ViT-B-32).",
    )
    p_index.add_argument(
        "--pretrained",
        default="openai",
        help="OpenCLIP pretrained weights tag (default: openai).",
    )
    p_index.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Image encoding batch size (default: 16).",
    )
    p_index.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )
    p_index.add_argument(
        "--tile-grid",
        type=int,
        default=2,
        help="Overlapping tile grid per frame (0=global only, 2=1 global + 2x2 tiles, default: 2).",
    )
    p_index.add_argument(
        "--tile-overlap",
        type=float,
        default=0.2,
        help="Overlap fraction between adjacent tiles in [0.0, 0.5) (default: 0.2).",
    )
    p_index.set_defaults(func=cmd_index)

    p_search = subparsers.add_parser("search", help="Query a saved video index.")
    p_search.add_argument("--index", required=True, help="Directory containing saved index.")
    p_search.add_argument("--queries", required=True, help="JSON file with [{id, text}, ...].")
    p_search.add_argument("--out", required=True, help="Output path for answers JSON.")
    p_search.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top candidates to retain in detailed diagnostics (default: 5).",
    )
    p_search.add_argument(
        "--model",
        default=None,
        help="Optional OpenCLIP model override (defaults to index manifest).",
    )
    p_search.add_argument(
        "--pretrained",
        default=None,
        help="Optional OpenCLIP pretrained tag override (defaults to index manifest).",
    )
    p_search.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto, cpu, cuda, or mps (default: auto).",
    )
    p_search.add_argument(
        "--fusion",
        choices=["max", "blend"],
        default="blend",
        help="Multi-scale view aggregation mode (default: blend).",
    )
    p_search.add_argument(
        "--global-weight",
        type=float,
        default=0.3,
        help="Weight on the global frame score when --fusion=blend (default: 0.3).",
    )
    p_search.add_argument(
        "--reject",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable compositional negative-query rejection (default: enabled).",
    )
    p_search.add_argument(
        "--min-entity-sim",
        type=float,
        default=0.205,
        help="Minimum cosine similarity for the weakest extracted query phrase (default: 0.205).",
    )
    p_search.add_argument(
        "--min-raw-score",
        type=float,
        default=0.215,
        help="Minimum overall retrieval score to return FOUND (default: 0.215).",
    )
    p_search.add_argument(
        "--temporal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable temporal event-order reasoning for after/before queries (default: enabled).",
    )
    p_search.add_argument(
        "--text-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bounded LRU text-embedding cache for repeated queries (default: enabled).",
    )
    p_search.add_argument(
        "--details-out",
        default=None,
        help="Optional path to save detailed top-K results and timing JSON.",
    )
    p_search.add_argument(
        "--contact-sheet",
        default=None,
        help="Optional path to save a PNG contact sheet (requires --videos).",
    )
    p_search.add_argument(
        "--videos",
        default=None,
        help="Directory containing MP4 videos (used only for --contact-sheet).",
    )
    p_search.add_argument(
        "--timeline-dir",
        default=None,
        help="Optional directory to save per-query similarity timeline PNGs.",
    )
    p_search.set_defaults(func=cmd_search)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
