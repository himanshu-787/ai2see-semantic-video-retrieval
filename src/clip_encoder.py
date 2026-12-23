"""CLIP multimodal encoder wrapper built on OpenCLIP."""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch
from PIL import Image


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'`` to the best available PyTorch device."""
    normalized = device.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class ClipEncoder:
    """Encodes images and text queries into L2-normalized CLIP embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str = "auto",
        cache_enabled: bool = True,
        max_cache_size: int = 1024,
    ) -> None:
        import open_clip

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = resolve_device(device)
        self.cache_enabled = cache_enabled
        self.max_cache_size = max_cache_size
        self._text_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=pretrained,
            device=self.device,
        )
        model.eval()

        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.embedding_dim = self._infer_embedding_dim()

    def _infer_embedding_dim(self) -> int:
        with torch.inference_mode():
            tokens = self.tokenizer(["probe"]).to(self.device)
            feat = self.model.encode_text(tokens)
            return int(feat.shape[-1])

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (vectors / norms).astype(np.float32, copy=False)

    def encode_images(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode PIL images into L2-normalized float32 embeddings of shape ``(N, D)``."""
        if not images:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                chunk = images[start : start + batch_size]
                tensor = torch.stack([self.preprocess(img) for img in chunk]).to(self.device)
                feats = self.model.encode_image(tensor)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                batches.append(feats.cpu().numpy().astype(np.float32, copy=False))

        embeddings = np.concatenate(batches, axis=0)
        return self._l2_normalize(embeddings)

    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode text queries into L2-normalized float32 embeddings of shape ``(M, D)``.

        When ``self.cache_enabled`` is True, uses a bounded in-memory LRU cache keyed
        by exact text string so repeated searches and verification clauses reuse
        identical embeddings without re-running the Transformer text encoder.
        """
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        if not self.cache_enabled:
            return self._encode_texts_uncached(texts, batch_size=batch_size)

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_indices: list[int] = []

        for idx, text in enumerate(texts):
            cached = self._text_cache.get(text)
            if cached is not None:
                self._text_cache.move_to_end(text)
                results[idx] = cached
                self.cache_hits += 1
            else:
                missing_texts.append(text)
                missing_indices.append(idx)
                self.cache_misses += 1

        if missing_texts:
            computed = self._encode_texts_uncached(missing_texts, batch_size=batch_size)
            for idx, text, vec in zip(missing_indices, missing_texts, computed):
                self._text_cache[text] = vec
                self._text_cache.move_to_end(text)
                while len(self._text_cache) > self.max_cache_size:
                    self._text_cache.popitem(last=False)
                results[idx] = vec

        return np.stack(results, axis=0)  # type: ignore[arg-type]

    def _encode_texts_uncached(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                tokens = self.tokenizer(chunk).to(self.device)
                feats = self.model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                batches.append(feats.cpu().numpy().astype(np.float32, copy=False))

        embeddings = np.concatenate(batches, axis=0)
        return self._l2_normalize(embeddings)
