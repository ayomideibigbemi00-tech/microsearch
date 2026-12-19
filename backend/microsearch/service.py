"""Core MicroSearch indexing and file management orchestration service."""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import DEFAULT_IGNORED_FILES, DEFAULT_IGNORED_SUFFIXES, Settings
from .db import Database
from .embedder import AutoMultimodalEmbedder, MultimodalEmbedder
from .extractors import (
    SUPPORTED_EXTS,
    OptionalOCR,
    classify_extension,
    extract_document,
    sha256_file,
)
from .search import HybridSearchEngine

log = logging.getLogger(__name__)


def _safe_upload_name(filename: str) -> str:
    base = Path(filename or "file.txt").name
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".", " ") else "_" for ch in base)
    return cleaned.strip() or "upload.txt"


class MicroSearchService:
    """High-level coordinator for indexing folders/uploads and executing multimodal search."""

    def __init__(
        self,
        settings: Settings,
        db: Database | None = None,
        embedder: MultimodalEmbedder | None = None,
        ocr: OptionalOCR | None = None,
    ) -> None:
        self.settings = settings
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.settings.thumbs_dir.mkdir(parents=True, exist_ok=True)

        self.db = db or Database(settings.db_path)
        self.embedder: MultimodalEmbedder = embedder or AutoMultimodalEmbedder(settings)
        self.ocr = ocr or OptionalOCR()
        self.search_engine = HybridSearchEngine(self.db, self.embedder)

    def index_single_file(
        self,
        file_path: Path,
        *,
        folder_id: str | None = None,
        force: bool = False,
        use_ocr: bool = True,
    ) -> dict[str, Any]:
        resolved = file_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            raise FileNotFoundError(f"File not found: {resolved}")

        ext = resolved.suffix.lower()
        if classify_extension(ext) is None:
            raise ValueError(f"Unsupported file type: {ext}")

        stat = resolved.stat()
        max_bytes = self.settings.max_file_mb * 1024 * 1024
        if stat.st_size > max_bytes:
            raise ValueError(f"File exceeds {self.settings.max_file_mb} MB limit: {resolved.name}")

        digest = sha256_file(resolved)
        existing = self.db.get_document_by_path(str(resolved))
        if existing and not force and existing["sha256"] == digest:
            return {"status": "skipped", "document_id": existing["id"], "path": str(resolved)}

        doc_id = existing["id"] if existing else secrets.token_hex(8)
        extracted, thumb_path = extract_document(
            resolved,
            thumbs_dir=self.settings.thumbs_dir,
            doc_id=doc_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            thumbnail_size=self.settings.thumbnail_size,
            ocr=self.ocr if use_ocr else None,
        )

        chunk_payloads: list[dict[str, Any]] = []
        if extracted.modality == "image":
            caption = extracted.chunks[0].content if extracted.chunks else resolved.stem
            vec = self.embedder.embed_images([resolved], captions=[caption])[0]
            chunk_payloads.append(
                {
                    "modality": "image",
                    "locator": extracted.chunks[0].locator if extracted.chunks else "",
                    "content": caption,
                    "vector": vec,
                    "embed_model": self.embedder.model_name,
                }
            )
        else:
            texts = [c.content for c in extracted.chunks]
            vecs = self.embedder.embed_texts(texts) if texts else []
            for chunk, vec in zip(extracted.chunks, vecs, strict=False):
                chunk_payloads.append(
                    {
                        "modality": chunk.modality,
                        "locator": chunk.locator,
                        "content": chunk.content,
                        "vector": vec,
                        "embed_model": self.embedder.model_name,
                    }
                )

        stored_id = self.db.upsert_document(
            doc_id=doc_id,
            folder_id=folder_id,
            path=str(resolved),
            filename=resolved.name,
            extension=ext,
            modality=extracted.modality,
            mime_type=extracted.mime_type,
            size_bytes=stat.st_size,
            mtime=stat.st_mtime,
            sha256=digest,
            title=extracted.title,
            preview_text=extracted.preview_text,
            thumbnail_path=str(thumb_path) if thumb_path else None,
            width=extracted.width,
            height=extracted.height,
            page_count=extracted.page_count,
            metadata=extracted.metadata or {},
            chunks=chunk_payloads,
        )
        return {"status": "indexed", "document_id": stored_id, "path": str(resolved)}

    def discover_supported_files(
        self,
        folder_path: str | Path,
        *,
        max_files: int = 50000,
    ) -> list[Path]:
        root = Path(folder_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        ignored_lower = {d.lower() for d in self.settings.ignored_dirs}
        ignored_files = {f.lower() for f in DEFAULT_IGNORED_FILES}
        discovered: list[Path] = []

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d.lower() not in ignored_lower and not d.startswith(".")
            ]
            for name in filenames:
                if len(discovered) >= max_files:
                    return discovered
                low_name = name.lower()
                if low_name in ignored_files or any(
                    low_name.endswith(suf) for suf in DEFAULT_IGNORED_SUFFIXES
                ):
                    continue
                ext = Path(name).suffix.lower()
                if ext in SUPPORTED_EXTS:
                    discovered.append(Path(dirpath) / name)
        return discovered

    def index_folder(
        self,
        folder_path: str | Path,
        *,
        label: str | None = None,
        force: bool = False,
        use_ocr: bool = True,
        max_files: int = 50000,
        pre_discovered: list[Path] | None = None,
        on_progress: Callable[[Path, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        root = Path(folder_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {root}")

        folder_label = (label or root.name or str(root)).strip()
        folder = self.db.upsert_folder(
            folder_id=secrets.token_hex(6),
            path=str(root),
            label=folder_label,
        )
        folder_id = folder["id"]
        existing_map = self.db.list_folder_document_paths(folder_id)
        files = (
            pre_discovered
            if pre_discovered is not None
            else self.discover_supported_files(root, max_files=max_files)
        )
        seen_paths: set[str] = set()

        indexed = 0
        skipped = 0
        errors: list[dict[str, str]] = []
        cancelled = False

        for fpath in files:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            resolved_str = str(fpath.resolve())
            seen_paths.add(resolved_str)
            try:
                res = self.index_single_file(
                    fpath, folder_id=folder_id, force=force, use_ocr=use_ocr
                )
                if res["status"] == "indexed":
                    indexed += 1
                else:
                    skipped += 1
                if on_progress:
                    on_progress(fpath, res["status"])
            except Exception as exc:
                log.debug("Failed to index %s: %s", fpath, exc)
                errors.append({"path": resolved_str, "error": str(exc)})
                if on_progress:
                    on_progress(fpath, "error")

        # Prune deleted files from this folder only when the full scan completed
        removed = 0
        if not cancelled:
            for old_path, meta in existing_map.items():
                if old_path not in seen_paths:
                    deleted = self.db.delete_document(meta["id"])
                    if deleted:
                        removed += 1
                        self._cleanup_thumbnail(deleted.get("thumbnail_path"))

        self.db.update_folder_stats(folder_id)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        updated_folder = self.db.get_folder(folder_id)
        return {
            "folder": updated_folder,
            "indexed": indexed,
            "skipped": skipped,
            "removed": removed,
            "cancelled": cancelled,
            "errors": errors[:20],
            "elapsed_ms": elapsed_ms,
        }

    def ingest_upload(self, *, file_bytes: bytes, filename: str) -> dict[str, Any]:
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(file_bytes) > max_bytes:
            raise ValueError(f"Uploaded file exceeds {self.settings.max_upload_mb} MB limit.")

        safe_name = _safe_upload_name(filename)
        ext = Path(safe_name).suffix.lower()
        if classify_extension(ext) is None:
            raise ValueError(f"Unsupported file extension: {ext or '(none)'}")

        folder = self.db.upsert_folder(
            folder_id="uploads",
            path=str(self.settings.uploads_dir.resolve()),
            label="Uploaded Files",
        )
        unique_name = f"{secrets.token_hex(4)}_{safe_name}"
        dest = self.settings.uploads_dir / unique_name
        dest.write_bytes(file_bytes)

        result = self.index_single_file(dest, folder_id=folder["id"], force=True)
        self.db.update_folder_stats(folder["id"])
        doc = self.db.get_document(result["document_id"])
        return {"document": doc, "status": result["status"]}

    def delete_document(self, doc_id: str) -> bool:
        deleted = self.db.delete_document(doc_id)
        if not deleted:
            return False
        self._cleanup_thumbnail(deleted.get("thumbnail_path"))
        # If file lives inside managed uploads dir, remove it cleanly
        try:
            doc_path = Path(deleted["path"]).resolve()
            if self.settings.uploads_dir.resolve() in doc_path.parents and doc_path.exists():
                doc_path.unlink(missing_ok=True)
        except Exception:
            pass
        if deleted.get("folder_id"):
            self.db.update_folder_stats(deleted["folder_id"])
        return True

    def delete_folder(self, folder_id: str) -> bool:
        docs = self.db.list_documents(folder_id=folder_id, limit=5000)
        ok = self.db.delete_folder(folder_id)
        if ok:
            for d in docs:
                self._cleanup_thumbnail(d.get("thumbnail_path"))
        return ok

    @staticmethod
    def _cleanup_thumbnail(thumb_path: str | None) -> None:
        if not thumb_path:
            return
        try:
            Path(thumb_path).unlink(missing_ok=True)
        except Exception:
            pass
