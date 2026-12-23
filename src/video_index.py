"""Disk-backed semantic video index storing L2-normalized embeddings and timestamps."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

EMBEDDINGS_FILENAME = "embeddings.npy"
METADATA_FILENAME = "metadata.json"
MANIFEST_FILENAME = "manifest.json"


@dataclass
class FrameRecord:
    """Metadata row aligned 1:1 with a row of the embedding matrix."""

    video_id: str
    frame_index: int
    time_s: float
    region: str = "global"
    bbox: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "video_id": self.video_id,
            "frame_index": self.frame_index,
            "time_s": self.time_s,
            "region": self.region,
        }
        if self.bbox is not None:
            payload["bbox"] = [round(float(v), 4) for v in self.bbox]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameRecord":
        raw_bbox = data.get("bbox")
        bbox = tuple(float(v) for v in raw_bbox) if raw_bbox is not None else None
        return cls(
            video_id=str(data["video_id"]),
            frame_index=int(data["frame_index"]),
            time_s=float(data["time_s"]),
            region=str(data.get("region", "global")),
            bbox=bbox,  # type: ignore[arg-type]
        )


def compute_dir_size_bytes(directory: Path) -> int:
    """Sum byte sizes of all files directly inside ``directory``."""
    return sum(p.stat().st_size for p in directory.iterdir() if p.is_file())


class VideoIndex:
    """Vector index mapping CLIP frame embeddings back to ``(video_id, frame_index, time_s)``."""

    def __init__(
        self,
        embeddings: np.ndarray,
        records: list[FrameRecord],
        manifest: dict[str, Any],
    ) -> None:
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}")
        if embeddings.shape[0] != len(records):
            raise ValueError(
                f"Embedding count ({embeddings.shape[0]}) does not match metadata count ({len(records)})"
            )
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.records = records
        self.manifest = manifest

    @property
    def size(self) -> int:
        return len(self.records)

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1])

    def save(self, out_dir: str | Path) -> int:
        """Persist embeddings, metadata, and manifest to ``out_dir``. Returns total bytes written."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)

        emb_path = target / EMBEDDINGS_FILENAME
        meta_path = target / METADATA_FILENAME
        manifest_path = target / MANIFEST_FILENAME

        np.save(emb_path, self.embeddings)
        meta_path.write_text(
            json.dumps([r.to_dict() for r in self.records], indent=2),
            encoding="utf-8",
        )

        # Write manifest once to compute accurate total size on disk, then record it.
        manifest_payload = dict(self.manifest)
        manifest_payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        manifest_payload["total_frames"] = self.size
        manifest_payload["embedding_dim"] = self.embedding_dim
        manifest_payload["index_size_bytes"] = 0
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        total_bytes = compute_dir_size_bytes(target)
        manifest_payload["index_size_bytes"] = total_bytes
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
        self.manifest = manifest_payload
        return compute_dir_size_bytes(target)

    @classmethod
    def load(cls, index_dir: str | Path) -> "VideoIndex":
        """Load a previously saved index from ``index_dir`` without re-indexing."""
        source = Path(index_dir)
        if not source.is_dir():
            raise FileNotFoundError(f"Index directory does not exist: {source}")

        emb_path = source / EMBEDDINGS_FILENAME
        meta_path = source / METADATA_FILENAME
        manifest_path = source / MANIFEST_FILENAME

        for required in (emb_path, meta_path, manifest_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing index artifact: {required}")

        embeddings = np.load(emb_path)
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = [FrameRecord.from_dict(item) for item in raw_meta]
        return cls(embeddings=embeddings, records=records, manifest=manifest)
