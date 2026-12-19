"""Configuration for MicroSearch."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IGNORED_DIRS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "site-packages",
    "node_modules",
    "dist",
    "build",
    "target",
    "coverage",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".next",
    ".cache",
    ".vscode",
    ".idea",
    "AppData",
    "Windows",
    "Program Files",
    "Program Files (x86)",
    "ProgramData",
    "$Recycle.Bin",
    "System Volume Information",
    "OneDriveTemp",
    "Recovery",
    "PerfLogs",
)

DEFAULT_IGNORED_FILES: tuple[str, ...] = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
)

DEFAULT_IGNORED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.css",
    ".map",
    ".tsbuildinfo",
)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    uploads_dir: Path
    thumbs_dir: Path
    db_path: Path
    embed_backend: str  # "auto" | "fastembed" | "fallback"
    clip_vision_model: str
    clip_text_model: str
    max_upload_mb: int
    max_file_mb: int
    chunk_size: int
    chunk_overlap: int
    thumbnail_size: int
    cors_origins: tuple[str, ...]
    ignored_dirs: tuple[str, ...] = DEFAULT_IGNORED_DIRS

    @classmethod
    def from_env(cls, data_dir: Path | None = None) -> Settings:
        root = (data_dir or Path(os.getenv("MICROSEARCH_DATA_DIR", "data"))).resolve()
        uploads_dir = root / "uploads"
        thumbs_dir = root / "thumbnails"
        db_path = Path(os.getenv("MICROSEARCH_DB_PATH", str(root / "microsearch.db"))).resolve()
        raw_origins = os.getenv(
            "MICROSEARCH_CORS_ORIGINS",
            "http://127.0.0.1:5174,http://localhost:5174,http://127.0.0.1:8780,http://localhost:8780",
        )
        origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            data_dir=root,
            uploads_dir=uploads_dir,
            thumbs_dir=thumbs_dir,
            db_path=db_path,
            embed_backend=os.getenv("MICROSEARCH_EMBED_BACKEND", "auto").strip().lower(),
            clip_vision_model=os.getenv(
                "MICROSEARCH_CLIP_VISION_MODEL", "Qdrant/clip-ViT-B-32-vision"
            ),
            clip_text_model=os.getenv("MICROSEARCH_CLIP_TEXT_MODEL", "Qdrant/clip-ViT-B-32-text"),
            max_upload_mb=int(os.getenv("MICROSEARCH_MAX_UPLOAD_MB", "50")),
            max_file_mb=int(os.getenv("MICROSEARCH_MAX_FILE_MB", "25")),
            chunk_size=int(os.getenv("MICROSEARCH_CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("MICROSEARCH_CHUNK_OVERLAP", "120")),
            thumbnail_size=int(os.getenv("MICROSEARCH_THUMBNAIL_SIZE", "480")),
            cors_origins=origins,
        )
