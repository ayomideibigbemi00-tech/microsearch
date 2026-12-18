"""Multimodal embedding engine: ONNX CLIP (via fastembed) with deterministic offline fallback."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from .config import Settings

log = logging.getLogger(__name__)

DEFAULT_EMBED_DIM = 512
_TOKEN_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


class MultimodalEmbedder(Protocol):
    @property
    def backend_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]: ...

    def embed_images(
        self, image_paths: list[Path], captions: list[str] | None = None
    ) -> list[np.ndarray]: ...


class FallbackMultimodalEmbedder:
    """Zero-download deterministic 512-D multimodal embedder.

    Uses signed feature hashing over word + char n-grams for text (first 384 dims)
    and spatial RGB/luminance/edge histograms for images (last 128 dims), while
    also projecting image filenames/OCR captions into the shared text subspace
    so text-to-image search still works cleanly even before ONNX weights download.
    """

    def __init__(self, dim: int = DEFAULT_EMBED_DIM) -> None:
        self._dim = dim
        self._text_dims = 384
        self._visual_dims = dim - self._text_dims

    @property
    def backend_name(self) -> str:
        return "fallback_hash_clip"

    @property
    def model_name(self) -> str:
        return "deterministic-local-512d"

    @property
    def dimension(self) -> int:
        return self._dim

    def _hash_text_into(self, vec: np.ndarray, text: str, weight: float = 1.0) -> None:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"g:{tok[i : i + 3]}")
        for i in range(len(tokens) - 1):
            features.append(f"b:{tokens[i]}_{tokens[i + 1]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._text_dims
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

    def _visual_descriptor(self, image_path: Path) -> np.ndarray:
        desc = np.zeros(self._visual_dims, dtype=np.float32)
        try:
            with Image.open(image_path) as img:
                rgb = img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
                arr = np.asarray(rgb, dtype=np.float32) / 255.0

            # 3-channel 16-bin histograms = 48 dims
            offset = 0
            for ch in range(3):
                hist, _ = np.histogram(arr[:, :, ch], bins=16, range=(0.0, 1.0))
                desc[offset : offset + 16] = hist.astype(np.float32)
                offset += 16

            # 4x4 spatial RGB grid means = 48 dims
            grid = arr.reshape(4, 4, 4, 4, 3).mean(axis=(1, 3)).ravel()
            desc[offset : offset + 48] = grid
            offset += 48

            # Horizontal + vertical gradient energy on 4x4 grid = 32 dims
            gray = arr.mean(axis=2)
            gx = np.abs(np.diff(gray, axis=1))
            gy = np.abs(np.diff(gray, axis=0))
            gx_grid = gx[:, :15].reshape(4, 4, 3, 5).mean(axis=(1, 3))
            gy_grid = gy[:15, :].reshape(3, 5, 4, 4).mean(axis=(1, 3))
            # Fit into remaining 32 dims
            edge_feat = np.concatenate([gx_grid.ravel(), gy_grid.ravel()])
            desc[offset : offset + min(32, len(edge_feat))] = edge_feat[:32]
        except Exception as exc:
            log.debug("Visual descriptor fallback failed for %s: %s", image_path, exc)
        return _l2_normalize(desc)

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            self._hash_text_into(vec, text, weight=1.0)
            out.append(_l2_normalize(vec))
        return out

    def embed_images(
        self, image_paths: list[Path], captions: list[str] | None = None
    ) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for i, path in enumerate(image_paths):
            vec = np.zeros(self._dim, dtype=np.float32)
            caption = captions[i] if captions and i < len(captions) else path.stem
            if caption:
                self._hash_text_into(vec, caption, weight=1.0)
                vec[: self._text_dims] = _l2_normalize(vec[: self._text_dims]) * 0.72
            vec[self._text_dims :] = self._visual_descriptor(path) * 0.69
            out.append(_l2_normalize(vec))
        return out


class FastEmbedCLIPEmbedder:
    """Lazy-loaded ONNX CLIP dual encoder (Qdrant/clip-ViT-B-32 vision + text)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._text_model: Any = None
        self._vision_model: Any = None
        self._dim = DEFAULT_EMBED_DIM

    @property
    def backend_name(self) -> str:
        return "onnx_clip"

    @property
    def model_name(self) -> str:
        return self.settings.clip_vision_model

    @property
    def dimension(self) -> int:
        return self._dim

    def _get_text_model(self) -> Any:
        with self._lock:
            if self._text_model is None:
                from fastembed import TextEmbedding  # type: ignore

                self._text_model = TextEmbedding(model_name=self.settings.clip_text_model)
            return self._text_model

    def _get_vision_model(self) -> Any:
        with self._lock:
            if self._vision_model is None:
                from fastembed import ImageEmbedding  # type: ignore

                self._vision_model = ImageEmbedding(model_name=self.settings.clip_vision_model)
            return self._vision_model

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        model = self._get_text_model()
        vecs = [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in model.embed(texts)]
        if vecs:
            self._dim = int(vecs[0].shape[0])
        return vecs

    def embed_images(
        self, image_paths: list[Path], captions: list[str] | None = None
    ) -> list[np.ndarray]:
        if not image_paths:
            return []
        model = self._get_vision_model()
        str_paths = [str(p) for p in image_paths]
        vecs = [_l2_normalize(np.asarray(v, dtype=np.float32)) for v in model.embed(str_paths)]
        if vecs:
            self._dim = int(vecs[0].shape[0])
        return vecs


class AutoMultimodalEmbedder:
    """Selects ONNX CLIP via fastembed when available, gracefully degrading to local fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._fallback = FallbackMultimodalEmbedder()
        self._clip: FastEmbedCLIPEmbedder | None = None
        self._active: MultimodalEmbedder = self._fallback
        self._onnx_installed = False

        if settings.embed_backend != "fallback":
            try:
                import fastembed  # type: ignore  # noqa: F401
                import onnxruntime  # type: ignore  # noqa: F401

                self._onnx_installed = True
                self._clip = FastEmbedCLIPEmbedder(settings)
                self._active = self._clip
            except Exception:
                self._onnx_installed = False
                self._active = self._fallback

    @property
    def onnx_installed(self) -> bool:
        return self._onnx_installed

    @property
    def backend_name(self) -> str:
        return self._active.backend_name

    @property
    def model_name(self) -> str:
        return self._active.model_name

    @property
    def dimension(self) -> int:
        return self._active.dimension

    def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        if self._active is self._clip and self._clip is not None:
            try:
                return self._clip.embed_texts(texts)
            except Exception as exc:
                log.warning("ONNX CLIP text embed failed (%s); falling back locally.", exc)
                self._active = self._fallback
        return self._fallback.embed_texts(texts)

    def embed_images(
        self, image_paths: list[Path], captions: list[str] | None = None
    ) -> list[np.ndarray]:
        if self._active is self._clip and self._clip is not None:
            try:
                return self._clip.embed_images(image_paths, captions=captions)
            except Exception as exc:
                log.warning("ONNX CLIP vision embed failed (%s); falling back locally.", exc)
                self._active = self._fallback
        return self._fallback.embed_images(image_paths, captions=captions)
