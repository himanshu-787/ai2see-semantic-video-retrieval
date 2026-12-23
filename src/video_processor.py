"""Video discovery, metadata extraction, and timestamp-preserving frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
from PIL import Image

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from a single video file."""

    video_id: str
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_s: float

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "filename": Path(self.path).name,
            "fps": round(self.fps, 4),
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "duration_s": round(self.duration_s, 3),
        }


@dataclass(frozen=True)
class SampledFrame:
    """A decoded video frame tied to its original clip timestamp."""

    video_id: str
    frame_index: int
    time_s: float
    image: Image.Image


@dataclass(frozen=True)
class FrameView:
    """A full-frame or cropped-tile view derived from a sampled frame."""

    region: str
    bbox: tuple[float, float, float, float]  # normalized (x1, y1, x2, y2) in [0, 1]
    image: Image.Image


def generate_multiscale_views(
    image: Image.Image,
    tile_grid: int = 2,
    tile_overlap: float = 0.2,
) -> list[FrameView]:
    """Generate a global view plus optional overlapping ``tile_grid x tile_grid`` crops.

    When ``tile_grid <= 0``, returns only the full global frame (Stage 1 behavior).
    For ``tile_grid=2, tile_overlap=0.2``, produces 1 global view + 4 overlapping
    tiles covering ``[0.0, 0.6]`` and ``[0.4, 1.0]`` along each axis so objects
    near the center line are never split and each tile preserves ~2.8x more pixel
    area after resizing to the CLIP input resolution.
    """
    views: list[FrameView] = [
        FrameView(region="global", bbox=(0.0, 0.0, 1.0, 1.0), image=image)
    ]
    if tile_grid <= 0:
        return views
    if tile_grid == 1:
        return views
    if not (0.0 <= tile_overlap < 0.5):
        raise ValueError(f"tile_overlap must be in [0.0, 0.5), got {tile_overlap}")

    width, height = image.size
    # Tile span in normalized coordinates so adjacent tiles overlap by tile_overlap.
    step = (1.0 - tile_overlap) / (tile_grid - 1) if tile_grid > 1 else 1.0
    span = min(1.0, 1.0 / tile_grid + tile_overlap * (1.0 - 1.0 / tile_grid))
    # Guarantee full coverage with uniform spacing across [0, 1].
    if tile_grid > 1:
        span = max(span, 1.0 - step * (tile_grid - 1))
        step = (1.0 - span) / (tile_grid - 1)

    for row in range(tile_grid):
        y1_n = round(row * step, 4)
        y2_n = round(min(1.0, y1_n + span), 4)
        y1 = int(round(y1_n * height))
        y2 = int(round(y2_n * height))
        for col in range(tile_grid):
            x1_n = round(col * step, 4)
            x2_n = round(min(1.0, x1_n + span), 4)
            x1 = int(round(x1_n * width))
            x2 = int(round(x2_n * width))
            crop = image.crop((x1, y1, x2, y2))
            views.append(
                FrameView(
                    region=f"tile_r{row}_c{col}",
                    bbox=(x1_n, y1_n, x2_n, y2_n),
                    image=crop,
                )
            )
    return views


def discover_videos(videos_dir: str | Path) -> list[Path]:
    """Return sorted list of supported video files inside ``videos_dir``."""
    root = Path(videos_dir)
    if not root.exists():
        raise FileNotFoundError(f"Videos directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Videos path is not a directory: {root}")

    videos = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not videos:
        raise ValueError(
            f"No supported video files ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {root}"
        )
    return videos


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read video metadata using OpenCV and validate basic integrity."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    if fps <= 0.0:
        raise ValueError(f"Invalid FPS ({fps}) reported for video: {path}")
    if frame_count < 0:
        frame_count = 0

    duration_s = frame_count / fps if frame_count > 0 else 0.0
    return VideoMetadata(
        video_id=path.stem,
        path=str(path),
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        duration_s=duration_s,
    )


def sample_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
) -> Iterator[SampledFrame]:
    """Yield sampled RGB PIL frames at roughly ``sample_fps`` intervals.

    Reads sequentially using ``grab()`` for skipped frames and ``retrieve()``
    only for selected frames so memory stays constant and decoding stays fast.
    Timestamps are computed from the exact source frame index and MP4 FPS:
    ``time_s = round(frame_index / fps, 3)``.
    """
    if sample_fps <= 0.0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")

    path = Path(video_path)
    meta = get_video_metadata(path)
    stride = max(1, int(round(meta.fps / sample_fps)))

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path}")

    try:
        frame_idx = 0
        while True:
            grabbed = cap.grab()
            if not grabbed:
                break

            if frame_idx % stride == 0:
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    frame_idx += 1
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb)
                time_s = round(frame_idx / meta.fps, 3)
                yield SampledFrame(
                    video_id=meta.video_id,
                    frame_index=frame_idx,
                    time_s=time_s,
                    image=image,
                )

            frame_idx += 1
    finally:
        cap.release()


def extract_frame_at_time(video_path: str | Path, time_s: float) -> Image.Image:
    """Decode the frame closest to ``time_s`` seconds from the start of ``video_path``."""
    path = Path(video_path)
    meta = get_video_metadata(path)
    target_idx = max(0, int(round(time_s * meta.fps)))
    if meta.frame_count > 0:
        target_idx = min(target_idx, meta.frame_count - 1)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {path}")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Could not read frame {target_idx} ({time_s}s) from {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    finally:
        cap.release()
