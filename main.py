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
from src.video_index import FrameRecord, VideoIndex
from src.video_processor import discover_videos, get_video_metadata, sample_video_frames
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

    for video_path in video_paths:
        meta = get_video_metadata(video_path)
        video_summaries.append(meta.to_dict())
        frames = list(sample_video_frames(video_path, sample_fps=args.sample_fps))
        if not frames:
            print(f"[warn] No frames sampled from {video_path.name}", file=sys.stderr)
            continue

        images = [f.image for f in frames]
        embs = encoder.encode_images(images, batch_size=args.batch_size)
        all_embeddings.append(embs)
        all_records.extend(
            FrameRecord(video_id=f.video_id, frame_index=f.frame_index, time_s=f.time_s)
            for f in frames
        )
        print(
            f"[index] {meta.video_id}: {len(frames)} frames sampled "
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
        "batch_size": args.batch_size,
        "videos": video_summaries,
        "indexing_time_s": round(elapsed_s, 3),
    }

    index = VideoIndex(embeddings=matrix, records=all_records, manifest=manifest)
    size_bytes = index.save(args.out)

    print(
        f"[index] Saved {index.size} embeddings (dim={index.embedding_dim}) to {args.out} "
        f"| size={size_bytes / 1024:.1f} KiB | time={elapsed_s:.2f}s | device={encoder.device}"
    )
    return 0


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
    )

    results = search_index(
        index=index,
        encoder=encoder,
        queries=queries,
        top_k=args.top_k,
        warmup=True,
    )
    save_answers(results, args.out)

    latencies = [r.latency_ms for r in results]
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0

    for res in results:
        best = res.best
        print(
            f"[search] {res.query.id}: {best.video_id} @ {best.time_s:.2f}s "
            f"(score={best.score:.4f}, {res.latency_ms:.1f} ms) | {res.query.text}"
        )
    print(
        f"[search] Wrote {len(results)} answers to {args.out} "
        f"| mean warm latency={mean_latency:.1f} ms/query | device={encoder.device}"
    )

    if args.details_out:
        details_payload = {
            "index_manifest": index.manifest,
            "search_device": encoder.device,
            "mean_warm_latency_ms": round(mean_latency, 2),
            "results": [
                {
                    "id": res.query.id,
                    "text": res.query.text,
                    "latency_ms": round(res.latency_ms, 2),
                    "top_k": [c.to_dict() for c in res.candidates],
                }
                for res in results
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
