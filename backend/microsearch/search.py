"""Hybrid multimodal search engine: SQLite FTS5 BM25 + vectorized CLIP cosine via RRF."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .db import Database, unpack_vector
from .embedder import MultimodalEmbedder


def reciprocal_rank_fusion(
    fts_hits: list[dict[str, Any]],
    vec_hits: list[dict[str, Any]],
    *,
    k: int = 60,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Fuse FTS5 keyword and CLIP vector rankings at document granularity."""
    doc_scores: dict[str, float] = {}
    doc_best: dict[str, dict[str, Any]] = {}
    doc_sources: dict[str, set[str]] = {}
    doc_sim: dict[str, float] = {}

    for rank, hit in enumerate(fts_hits, start=1):
        did = str(hit["document_id"])
        doc_scores[did] = doc_scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_sources.setdefault(did, set()).add("keyword")
        if did not in doc_best:
            doc_best[did] = hit

    for rank, hit in enumerate(vec_hits, start=1):
        did = str(hit["document_id"])
        doc_scores[did] = doc_scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_sources.setdefault(did, set()).add("semantic")
        sim = float(hit.get("cosine_score", 0.0))
        if sim > doc_sim.get(did, -1.0):
            doc_sim[did] = sim
        if did not in doc_best:
            doc_best[did] = hit

    ranked_ids = sorted(doc_scores, key=lambda did: doc_scores[did], reverse=True)[:limit]
    results: list[dict[str, Any]] = []
    for did in ranked_ids:
        entry = _format_hit(doc_best[did])
        entry["score"] = round(doc_scores[did], 5)
        entry["cosine_score"] = round(doc_sim.get(did, 0.0), 4)
        entry["match_sources"] = sorted(doc_sources.get(did, set()))
        results.append(entry)
    return results


def _format_hit(row: dict[str, Any]) -> dict[str, Any]:
    snippet = str(row.get("content") or row.get("preview_text") or "").strip()
    if len(snippet) > 360:
        snippet = snippet[:357].rstrip() + "..."
    return {
        "document_id": row["document_id"],
        "chunk_id": row.get("chunk_id"),
        "title": row["title"],
        "filename": row["filename"],
        "path": row["path"],
        "extension": row["extension"],
        "modality": row["modality"],
        "mime_type": row["mime_type"],
        "locator": row.get("locator", ""),
        "snippet": snippet,
        "has_thumbnail": bool(row.get("thumbnail_path")),
        "size_bytes": row.get("size_bytes", 0),
        "width": row.get("width"),
        "height": row.get("height"),
        "page_count": row.get("page_count"),
        "folder_id": row.get("folder_id"),
        "indexed_at": row.get("indexed_at"),
    }


class HybridSearchEngine:
    """Executes hybrid (FTS5 + CLIP), pure semantic, pure keyword, and image-similarity queries."""

    def __init__(self, db: Database, embedder: MultimodalEmbedder) -> None:
        self.db = db
        self.embedder = embedder

    def _vector_search(
        self,
        query_vec: np.ndarray,
        *,
        modality: str | None = None,
        folder_id: str | None = None,
        exclude_doc_id: str | None = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-12:
            return []
        q = q / q_norm

        rows = self.db.fetch_chunks_with_vectors(
            modality=modality,
            folder_id=folder_id,
            expected_dim=int(q.shape[0]),
        )
        if not rows:
            return []

        matrix = np.vstack([unpack_vector(r["vector"]) for r in rows])
        norms = np.linalg.norm(matrix, axis=1)
        valid = norms > 1e-12
        scores = np.zeros(len(rows), dtype=np.float32)
        if np.any(valid):
            scores[valid] = (matrix[valid] @ q) / norms[valid]

        order = np.argsort(-scores)
        hits: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for idx in order:
            row = rows[int(idx)]
            did = str(row["document_id"])
            if exclude_doc_id and did == exclude_doc_id:
                continue
            if did in seen_docs:
                continue
            sim = float(scores[int(idx)])
            if sim <= 0.0:
                continue
            seen_docs.add(did)
            item = dict(row)
            item.pop("vector", None)
            item["cosine_score"] = sim
            hits.append(item)
            if len(hits) >= limit:
                break
        return hits

    def search_text(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        modality: str | None = None,
        folder_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        clean_q = query.strip()
        clean_mode = mode.strip().lower()
        if clean_mode not in ("hybrid", "semantic", "keyword"):
            clean_mode = "hybrid"

        if not clean_q:
            return {
                "query": "",
                "mode": clean_mode,
                "backend": self.embedder.backend_name,
                "results": [],
                "timing_ms": {"fts_ms": 0.0, "vector_ms": 0.0, "total_ms": 0.0},
            }

        fts_ms = 0.0
        vec_ms = 0.0
        fts_hits: list[dict[str, Any]] = []
        vec_hits: list[dict[str, Any]] = []

        if clean_mode in ("hybrid", "keyword"):
            t_fts = time.perf_counter()
            fts_hits = self.db.fts_search(
                clean_q,
                modality=modality,
                folder_id=folder_id,
                limit=max(30, limit * 2),
            )
            fts_ms = (time.perf_counter() - t_fts) * 1000.0

        if clean_mode in ("hybrid", "semantic"):
            t_vec = time.perf_counter()
            q_vec = self.embedder.embed_texts([clean_q])[0]
            vec_hits = self._vector_search(
                q_vec,
                modality=modality,
                folder_id=folder_id,
                limit=max(30, limit * 2),
            )
            vec_ms = (time.perf_counter() - t_vec) * 1000.0

        if clean_mode == "keyword":
            seen: set[str] = set()
            results = []
            for rank, h in enumerate(fts_hits, start=1):
                did = str(h["document_id"])
                if did in seen:
                    continue
                seen.add(did)
                entry = _format_hit(h)
                entry["score"] = round(1.0 / (60 + rank), 5)
                entry["cosine_score"] = 0.0
                entry["match_sources"] = ["keyword"]
                results.append(entry)
                if len(results) >= limit:
                    break
        elif clean_mode == "semantic":
            results = []
            for h in vec_hits[:limit]:
                entry = _format_hit(h)
                entry["score"] = round(float(h.get("cosine_score", 0.0)), 4)
                entry["cosine_score"] = round(float(h.get("cosine_score", 0.0)), 4)
                entry["match_sources"] = ["semantic"]
                results.append(entry)
        else:
            results = reciprocal_rank_fusion(fts_hits, vec_hits, limit=limit)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": clean_q,
            "mode": clean_mode,
            "backend": self.embedder.backend_name,
            "results": results,
            "timing_ms": {
                "fts_ms": round(fts_ms, 2),
                "vector_ms": round(vec_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    def search_by_image_path(
        self,
        image_path: Path,
        *,
        modality: str | None = None,
        folder_id: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = self.embedder.embed_images([image_path], captions=[""])[0]
        vec_hits = self._vector_search(
            q_vec,
            modality=modality,
            folder_id=folder_id,
            limit=limit,
        )
        results = []
        for h in vec_hits:
            entry = _format_hit(h)
            entry["score"] = round(float(h.get("cosine_score", 0.0)), 4)
            entry["cosine_score"] = round(float(h.get("cosine_score", 0.0)), 4)
            entry["match_sources"] = ["visual"]
            results.append(entry)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": f"[image:{image_path.name}]",
            "mode": "visual",
            "backend": self.embedder.backend_name,
            "results": results,
            "timing_ms": {
                "fts_ms": 0.0,
                "vector_ms": round(total_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }

    def search_similar_document(
        self,
        doc_id: str,
        *,
        modality: str | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_vec = self.db.get_document_primary_vector(doc_id)
        if q_vec is None:
            return {
                "query": f"[similar:{doc_id}]",
                "mode": "visual",
                "backend": self.embedder.backend_name,
                "results": [],
                "timing_ms": {"fts_ms": 0.0, "vector_ms": 0.0, "total_ms": 0.0},
            }
        vec_hits = self._vector_search(
            q_vec,
            modality=modality,
            exclude_doc_id=doc_id,
            limit=limit,
        )
        results = []
        for h in vec_hits:
            entry = _format_hit(h)
            entry["score"] = round(float(h.get("cosine_score", 0.0)), 4)
            entry["cosine_score"] = round(float(h.get("cosine_score", 0.0)), 4)
            entry["match_sources"] = ["similar"]
            results.append(entry)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query": f"[similar:{doc_id}]",
            "mode": "similar",
            "backend": self.embedder.backend_name,
            "results": results,
            "timing_ms": {
                "fts_ms": 0.0,
                "vector_ms": round(total_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }
