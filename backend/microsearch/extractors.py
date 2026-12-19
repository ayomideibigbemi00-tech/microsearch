"""Multimodal file classification, text/PDF extraction, chunking, thumbnails, and optional OCR."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

log = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
PDF_EXTS = {".pdf"}
NOTE_EXTS = {".md", ".markdown", ".txt", ".rst", ".csv", ".log"}
CODE_EXTS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".html",
    ".css",
    ".scss",
    ".sql",
    ".sh",
    ".ps1",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
}

SUPPORTED_EXTS = IMAGE_EXTS | PDF_EXTS | NOTE_EXTS | CODE_EXTS


@dataclass(frozen=True)
class ExtractedChunk:
    locator: str
    content: str
    modality: str


@dataclass(frozen=True)
class ExtractedDocument:
    modality: str
    mime_type: str
    title: str
    preview_text: str
    chunks: list[ExtractedChunk]
    width: int | None = None
    height: int | None = None
    page_count: int | None = None
    metadata: dict[str, Any] | None = None


def classify_extension(ext: str) -> str | None:
    low = ext.lower()
    if low in IMAGE_EXTS:
        return "image"
    if low in PDF_EXTS:
        return "pdf"
    if low in NOTE_EXTS:
        return "note"
    if low in CODE_EXTS:
        return "code"
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def chunk_text_with_lines(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    prefix: str = "",
) -> list[tuple[str, str]]:
    """Split text into overlapping chunks while preserving 1-based line ranges."""
    lines = text.splitlines()
    if not lines:
        return []

    results: list[tuple[str, str]] = []
    start_idx = 0
    n = len(lines)

    while start_idx < n:
        buf: list[str] = []
        char_count = 0
        end_idx = start_idx

        while end_idx < n:
            line = lines[end_idx]
            projected = char_count + len(line) + 1
            if buf and projected > chunk_size:
                break
            buf.append(line)
            char_count = projected
            end_idx += 1

        content = "\n".join(buf).strip()
        if content:
            loc = f"{prefix}Lines {start_idx + 1}–{end_idx}"
            results.append((loc, content))

        if end_idx >= n:
            break

        # Step back by overlap characters
        back_chars = 0
        next_start = end_idx
        while next_start > start_idx + 1 and back_chars < chunk_overlap:
            next_start -= 1
            back_chars += len(lines[next_start]) + 1
        start_idx = next_start if next_start > start_idx else end_idx

    return results


class OptionalOCR:
    """Lazy wrapper around rapidocr-onnxruntime if installed."""

    def __init__(self) -> None:
        self._engine: Any = None
        self._checked = False
        self._available = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                from rapidocr import RapidOCR  # type: ignore

                self._engine = RapidOCR()
                self._available = True
            except Exception:
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore

                    self._engine = RapidOCR()
                    self._available = True
                except Exception:
                    self._available = False
        return self._available

    def extract_text(self, image_path: Path) -> str:
        if not self.is_available() or self._engine is None:
            return ""
        try:
            raw = self._engine(str(image_path))
            # rapidocr v2+ returns a RapidOCROutput object with .txts
            if hasattr(raw, "txts") and raw.txts:
                return "\n".join(str(t).strip() for t in raw.txts if t)
            # rapidocr-onnxruntime returns (result_list, elapse)
            result = raw[0] if isinstance(raw, tuple) else raw
            if not result:
                return ""
            lines = [str(item[1]).strip() for item in result if len(item) >= 2 and item[1]]
            return "\n".join(lines)
        except Exception as exc:
            log.debug("OCR failed for %s: %s", image_path, exc)
            return ""


def generate_thumbnail(image_path: Path, thumb_path: Path, max_size: int = 480) -> tuple[int, int]:
    """Create a WebP/JPEG thumbnail and return original (width, height)."""
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        width, height = img.size
        thumb = img.copy()
        thumb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        if thumb.mode not in ("RGB", "L"):
            thumb = thumb.convert("RGB")
        thumb.save(thumb_path, format="WEBP", quality=82, method=4)
    return width, height


def _filename_to_tokens(filename: str) -> str:
    stem = Path(filename).stem
    words = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
    words = re.sub(r"[_\-\.]+", " ", words)
    return " ".join(words.split())


DATA_PREVIEW_EXTS = {".csv", ".log", ".json"}
DATA_PREVIEW_MAX_BYTES = 16 * 1024
DATA_PREVIEW_MAX_CHUNKS = 6
CODE_MAX_BYTES = 64 * 1024
CODE_MAX_CHUNKS = 32
NOTE_PDF_MAX_CHUNKS = 120


def _read_text_bounded(path: Path, max_bytes: int | None = None) -> str:
    if max_bytes is None:
        return path.read_text(encoding="utf-8", errors="replace")
    with path.open("rb") as f:
        raw = f.read(max_bytes)
    return raw.decode("utf-8", errors="replace")


def extract_document(
    path: Path,
    *,
    thumbs_dir: Path,
    doc_id: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    thumbnail_size: int = 480,
    ocr: OptionalOCR | None = None,
) -> tuple[ExtractedDocument, Path | None]:
    """Extract structured chunks, metadata, and optional thumbnail for a supported file."""
    ext = path.suffix.lower()
    modality = classify_extension(ext)
    if modality is None:
        raise ValueError(f"Unsupported file extension: {ext}")

    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    title = path.name

    if modality == "image":
        thumb_path = thumbs_dir / f"{doc_id}.webp"
        width, height = generate_thumbnail(path, thumb_path, max_size=thumbnail_size)
        ocr_text = ocr.extract_text(path) if ocr else ""
        friendly_name = _filename_to_tokens(path.name)
        combined = f"{friendly_name}\n{ocr_text}".strip() if ocr_text else friendly_name
        preview = (
            ocr_text[:280] if ocr_text else f"{width}×{height} image · {friendly_name}"
        ).strip()
        chunks = [
            ExtractedChunk(
                locator=f"{width}×{height}",
                content=combined,
                modality="image",
            )
        ]
        return (
            ExtractedDocument(
                modality="image",
                mime_type=mime_type,
                title=title,
                preview_text=preview,
                chunks=chunks,
                width=width,
                height=height,
                metadata={"has_ocr": bool(ocr_text), "ocr_chars": len(ocr_text)},
            ),
            thumb_path,
        )

    if modality == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        chunks: list[ExtractedChunk] = []
        preview_parts: list[str] = []

        for page_num, page in enumerate(reader.pages, start=1):
            if len(chunks) >= NOTE_PDF_MAX_CHUNKS:
                break
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue
            if len(preview_parts) < 2:
                preview_parts.append(raw_text)
            for loc, content in chunk_text_with_lines(
                raw_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                prefix=f"Page {page_num} · ",
            ):
                chunks.append(ExtractedChunk(locator=loc, content=content, modality="pdf"))
                if len(chunks) >= NOTE_PDF_MAX_CHUNKS:
                    break

        if not chunks:
            chunks.append(
                ExtractedChunk(
                    locator="Page 1",
                    content=_filename_to_tokens(path.name),
                    modality="pdf",
                )
            )
        preview = " ".join(" ".join(preview_parts).split())[:300] or f"PDF ({page_count} pages)"
        return (
            ExtractedDocument(
                modality="pdf",
                mime_type="application/pdf",
                title=title,
                preview_text=preview,
                chunks=chunks,
                page_count=page_count,
                metadata={"pages": page_count},
            ),
            None,
        )

    # Note or Code (cap huge CSV/log/JSON datasets to headers + top rows)
    if ext in DATA_PREVIEW_EXTS:
        raw_text = _read_text_bounded(path, DATA_PREVIEW_MAX_BYTES)
        max_chunks = DATA_PREVIEW_MAX_CHUNKS
    elif modality == "code":
        raw_text = _read_text_bounded(path, CODE_MAX_BYTES)
        max_chunks = CODE_MAX_CHUNKS
    else:
        raw_text = _read_text_bounded(path, 256 * 1024)
        max_chunks = NOTE_PDF_MAX_CHUNKS

    # Extract markdown H1 as title if available
    if modality == "note":
        for line in raw_text.splitlines()[:10]:
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip() or path.name
                break

    raw_chunks = chunk_text_with_lines(
        raw_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )[:max_chunks]
    chunks = [
        ExtractedChunk(locator=loc, content=content, modality=modality)
        for loc, content in raw_chunks
    ]
    if not chunks:
        chunks.append(
            ExtractedChunk(
                locator="Lines 1–1",
                content=_filename_to_tokens(path.name),
                modality=modality,
            )
        )
    preview = " ".join(raw_text.split())[:300] or title
    return (
        ExtractedDocument(
            modality=modality,
            mime_type=mime_type,
            title=title,
            preview_text=preview,
            chunks=chunks,
            metadata={"line_count": len(raw_text.splitlines()), "language": ext.lstrip(".")},
        ),
        None,
    )
