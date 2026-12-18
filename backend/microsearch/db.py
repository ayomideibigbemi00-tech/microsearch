"""SQLite WAL + FTS5 + float32 vector persistence layer for MicroSearch."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def pack_vector(vec: np.ndarray | list[float]) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    return arr.tobytes()


def unpack_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def sanitize_fts_query(query: str) -> str:
    """Convert raw user text into a safe FTS5 prefix/OR query."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in query:
        if ch.isalnum() or ch in ("_", "-"):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))

    cleaned = [t.strip("-") for t in tokens if len(t.strip("-")) >= 2]
    if not cleaned:
        return ""
    return " OR ".join(f'"{t}"*' for t in cleaned[:12])


class Database:
    """Thread-safe per-call SQLite WAL wrapper with FTS5 + float32 vectors."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS folders (
                    id TEXT PRIMARY KEY,
                    path TEXT NOT NULL UNIQUE,
                    label TEXT NOT NULL,
                    file_count INTEGER NOT NULL DEFAULT 0,
                    last_indexed_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    folder_id TEXT REFERENCES folders(id) ON DELETE CASCADE,
                    path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    mtime REAL NOT NULL DEFAULT 0.0,
                    sha256 TEXT NOT NULL,
                    title TEXT NOT NULL,
                    preview_text TEXT NOT NULL DEFAULT '',
                    thumbnail_path TEXT,
                    width INTEGER,
                    height INTEGER,
                    page_count INTEGER,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    indexed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_modality ON documents(modality);
                CREATE INDEX IF NOT EXISTS idx_documents_folder ON documents(folder_id);

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    modality TEXT NOT NULL,
                    locator TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    vector BLOB,
                    vector_dim INTEGER NOT NULL DEFAULT 0,
                    embed_model TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_modality ON chunks(modality);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    title,
                    filename,
                    content,
                    tokenize = 'unicode61'
                );
                """
            )

    # ---- Folders ----

    def upsert_folder(self, *, folder_id: str, path: str, label: str) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute("SELECT * FROM folders WHERE path = ?", (path,)).fetchone()
            if existing:
                conn.execute(
                    "UPDATE folders SET label = ? WHERE id = ?",
                    (label, existing["id"]),
                )
                row = conn.execute(
                    "SELECT * FROM folders WHERE id = ?", (existing["id"],)
                ).fetchone()
                return dict(row)
            conn.execute(
                """
                INSERT INTO folders (id, path, label, file_count, last_indexed_at, created_at)
                VALUES (?, ?, ?, 0, NULL, ?)
                """,
                (folder_id, path, label, now),
            )
            row = conn.execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
            return dict(row)

    def update_folder_stats(self, folder_id: str) -> None:
        now = utc_now_iso()
        with self.connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM documents WHERE folder_id = ?", (folder_id,)
            ).fetchone()["c"]
            conn.execute(
                "UPDATE folders SET file_count = ?, last_indexed_at = ? WHERE id = ?",
                (cnt, now, folder_id),
            )

    def list_folders(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM folders ORDER BY COALESCE(last_indexed_at, created_at) DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_folder(self, folder_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM folders WHERE id = ?", (folder_id,)).fetchone()
            return dict(row) if row else None

    def delete_folder(self, folder_id: str) -> bool:
        with self.connect() as conn:
            chunk_rows = conn.execute(
                """
                SELECT c.id FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.folder_id = ?
                """,
                (folder_id,),
            ).fetchall()
            for r in chunk_rows:
                conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (r["id"],))
            cur = conn.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
            return cur.rowcount > 0

    # ---- Documents & Chunks ----

    def get_document_by_path(self, path: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE path = ?", (path,)).fetchone()
            return self._hydrate_doc(row) if row else None

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not row:
                return None
            doc = self._hydrate_doc(row)
            chunks = conn.execute(
                """
                SELECT id, chunk_index, modality, locator, content, vector_dim, embed_model
                FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
            doc["chunks"] = [dict(c) for c in chunks]
            return doc

    def list_documents(
        self,
        *,
        modality: str | None = None,
        folder_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if modality and modality != "all":
            clauses.append("modality = ?")
            params.append(modality)
        if folder_id:
            clauses.append("folder_id = ?")
            params.append(folder_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents {where} ORDER BY indexed_at DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
            return [self._hydrate_doc(r) for r in rows]

    def list_folder_document_paths(self, folder_id: str) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, path, sha256, mtime FROM documents WHERE folder_id = ?",
                (folder_id,),
            ).fetchall()
            return {r["path"]: dict(r) for r in rows}

    def upsert_document(
        self,
        *,
        doc_id: str,
        folder_id: str | None,
        path: str,
        filename: str,
        extension: str,
        modality: str,
        mime_type: str,
        size_bytes: int,
        mtime: float,
        sha256: str,
        title: str,
        preview_text: str,
        thumbnail_path: str | None,
        width: int | None,
        height: int | None,
        page_count: int | None,
        metadata: dict[str, Any],
        chunks: list[dict[str, Any]],
    ) -> str:
        now = utc_now_iso()
        with self.connect() as conn:
            existing = conn.execute("SELECT id FROM documents WHERE path = ?", (path,)).fetchone()
            target_id = existing["id"] if existing else doc_id

            if existing:
                old_chunks = conn.execute(
                    "SELECT id FROM chunks WHERE document_id = ?", (target_id,)
                ).fetchall()
                for c in old_chunks:
                    conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (c["id"],))
                conn.execute("DELETE FROM chunks WHERE document_id = ?", (target_id,))
                conn.execute(
                    """
                    UPDATE documents SET
                        folder_id = ?, filename = ?, extension = ?, modality = ?,
                        mime_type = ?, size_bytes = ?, mtime = ?, sha256 = ?,
                        title = ?, preview_text = ?, thumbnail_path = ?,
                        width = ?, height = ?, page_count = ?, metadata_json = ?,
                        indexed_at = ?
                    WHERE id = ?
                    """,
                    (
                        folder_id,
                        filename,
                        extension,
                        modality,
                        mime_type,
                        size_bytes,
                        mtime,
                        sha256,
                        title,
                        preview_text,
                        thumbnail_path,
                        width,
                        height,
                        page_count,
                        json.dumps(metadata),
                        now,
                        target_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO documents (
                        id, folder_id, path, filename, extension, modality, mime_type,
                        size_bytes, mtime, sha256, title, preview_text, thumbnail_path,
                        width, height, page_count, metadata_json, indexed_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_id,
                        folder_id,
                        path,
                        filename,
                        extension,
                        modality,
                        mime_type,
                        size_bytes,
                        mtime,
                        sha256,
                        title,
                        preview_text,
                        thumbnail_path,
                        width,
                        height,
                        page_count,
                        json.dumps(metadata),
                        now,
                    ),
                )

            for idx, chunk in enumerate(chunks):
                vec = chunk.get("vector")
                blob = pack_vector(vec) if vec is not None else None
                dim = int(len(vec)) if vec is not None else 0
                cur = conn.execute(
                    """
                    INSERT INTO chunks (
                        document_id, chunk_index, modality, locator, content,
                        vector, vector_dim, embed_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_id,
                        idx,
                        chunk.get("modality", modality),
                        chunk.get("locator", ""),
                        chunk.get("content", ""),
                        blob,
                        dim,
                        chunk.get("embed_model", ""),
                    ),
                )
                rowid = cur.lastrowid
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, title, filename, content) VALUES (?, ?, ?, ?)",
                    (rowid, title, filename, chunk.get("content", "")),
                )

        return target_id

    def delete_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not row:
                return None
            doc = self._hydrate_doc(row)
            old_chunks = conn.execute(
                "SELECT id FROM chunks WHERE document_id = ?", (doc_id,)
            ).fetchall()
            for c in old_chunks:
                conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (c["id"],))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return doc

    # ---- Search Primitives ----

    def fts_search(
        self,
        query: str,
        *,
        modality: str | None = None,
        folder_id: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        match_expr = sanitize_fts_query(query)
        if not match_expr:
            return []

        clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [match_expr]
        if modality and modality != "all":
            clauses.append("d.modality = ?")
            params.append(modality)
        if folder_id:
            clauses.append("d.folder_id = ?")
            params.append(folder_id)

        where = " AND ".join(clauses)
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    c.chunk_index,
                    c.locator,
                    c.content,
                    d.path,
                    d.filename,
                    d.extension,
                    d.modality,
                    d.mime_type,
                    d.title,
                    d.preview_text,
                    d.thumbnail_path,
                    d.size_bytes,
                    d.width,
                    d.height,
                    d.page_count,
                    d.folder_id,
                    d.indexed_at,
                    bm25(chunks_fts, 2.5, 2.0, 1.0) AS bm25_score
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                JOIN documents d ON d.id = c.document_id
                WHERE {where}
                ORDER BY bm25_score ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def fetch_chunks_with_vectors(
        self,
        *,
        modality: str | None = None,
        folder_id: str | None = None,
        expected_dim: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["c.vector IS NOT NULL", "c.vector_dim > 0"]
        params: list[Any] = []
        if modality and modality != "all":
            clauses.append("d.modality = ?")
            params.append(modality)
        if folder_id:
            clauses.append("d.folder_id = ?")
            params.append(folder_id)
        if expected_dim:
            clauses.append("c.vector_dim = ?")
            params.append(expected_dim)

        where = " AND ".join(clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.id AS chunk_id,
                    c.document_id,
                    c.chunk_index,
                    c.locator,
                    c.content,
                    c.vector,
                    c.vector_dim,
                    d.path,
                    d.filename,
                    d.extension,
                    d.modality,
                    d.mime_type,
                    d.title,
                    d.preview_text,
                    d.thumbnail_path,
                    d.size_bytes,
                    d.width,
                    d.height,
                    d.page_count,
                    d.folder_id,
                    d.indexed_at
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE {where}
                """,
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_document_primary_vector(self, doc_id: str) -> np.ndarray | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT vector FROM chunks
                WHERE document_id = ? AND vector IS NOT NULL
                ORDER BY chunk_index ASC LIMIT 1
                """,
                (doc_id,),
            ).fetchone()
            if not row or not row["vector"]:
                return None
            return unpack_vector(row["vector"])

    def get_stats(self) -> dict[str, Any]:
        with self.connect() as conn:
            total_docs = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
            total_chunks = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
            total_folders = conn.execute("SELECT COUNT(*) AS c FROM folders").fetchone()["c"]
            by_mod_rows = conn.execute(
                "SELECT modality, COUNT(*) AS c FROM documents GROUP BY modality"
            ).fetchall()
            by_modality = {r["modality"]: r["c"] for r in by_mod_rows}
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_folders": total_folders,
            "by_modality": {
                "image": by_modality.get("image", 0),
                "pdf": by_modality.get("pdf", 0),
                "code": by_modality.get("code", 0),
                "note": by_modality.get("note", 0),
            },
            "db_size_bytes": db_size,
        }

    @staticmethod
    def _hydrate_doc(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["metadata"] = json.loads(d.pop("metadata_json", "{}") or "{}")
        except json.JSONDecodeError:
            d["metadata"] = {}
        return d
