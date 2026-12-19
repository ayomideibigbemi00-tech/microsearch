"""Unit tests for SQLite WAL/FTS5, incremental indexing, and hybrid RRF search."""

from __future__ import annotations

from pathlib import Path

from microsearch.db import sanitize_fts_query
from microsearch.search import reciprocal_rank_fusion
from microsearch.service import MicroSearchService


def test_sanitize_fts_query_strips_special_syntax() -> None:
    q = sanitize_fts_query("FastAPI: 422 (validation-error) *")
    assert '"FastAPI"*' in q
    assert '"422"*' in q
    assert '"validation-error"*' in q


def test_rrf_boosts_documents_present_in_both_lists() -> None:
    def _hit(doc_id: str, title: str) -> dict:
        return {
            "document_id": doc_id,
            "chunk_id": 1,
            "title": title,
            "filename": f"{title}.md",
            "path": f"/tmp/{title}.md",
            "extension": ".md",
            "modality": "note",
            "mime_type": "text/markdown",
            "locator": "Lines 1-3",
            "content": "sample snippet",
            "thumbnail_path": None,
            "size_bytes": 120,
            "cosine_score": 0.85,
        }

    fts = [_hit("a", "alpha"), _hit("b", "beta")]
    vec = [_hit("b", "beta"), _hit("c", "gamma")]
    fused = reciprocal_rank_fusion(fts, vec, limit=3)
    assert fused[0]["document_id"] == "b"
    assert set(fused[0]["match_sources"]) == {"keyword", "semantic"}


def test_incremental_folder_indexing_and_pruning(
    service: MicroSearchService, sample_corpus: Path
) -> None:
    first = service.index_folder(sample_corpus, label="My Corpus")
    assert first["indexed"] == 4
    assert first["skipped"] == 0
    assert first["removed"] == 0

    # Second pass skips unchanged files
    second = service.index_folder(sample_corpus, label="My Corpus")
    assert second["indexed"] == 0
    assert second["skipped"] == 4

    # Deleting a file prunes it on re-index
    (sample_corpus / "api_server.py").unlink()
    third = service.index_folder(sample_corpus, label="My Corpus")
    assert third["removed"] == 1
    assert service.db.get_stats()["total_documents"] == 3


def test_multimodal_hybrid_search_matches_images_and_text(
    service: MicroSearchService, sample_corpus: Path
) -> None:
    service.index_folder(sample_corpus)

    res = service.search_engine.search_text("federated learning diagram", mode="hybrid")
    assert len(res["results"]) >= 2
    modalities = {r["modality"] for r in res["results"]}
    assert "image" in modalities
    assert "note" in modalities

    img_only = service.search_engine.search_text(
        "fastapi error screenshot", mode="hybrid", modality="image"
    )
    assert len(img_only["results"]) >= 1
    assert img_only["results"][0]["filename"] == "fastapi_error_screenshot.png"
    assert img_only["results"][0]["has_thumbnail"] is True


def test_skips_lockfiles_and_caps_huge_csv_chunks(
    service: MicroSearchService, tmp_path: Path
) -> None:
    folder = tmp_path / "noisy"
    folder.mkdir()
    (folder / "package-lock.json").write_text('{"lockfileVersion": 3}', encoding="utf-8")
    (folder / "bundle.min.js").write_text("var x=1;", encoding="utf-8")
    # 100 KB CSV should be capped to <= 6 chunks instead of 100+ chunks
    csv_rows = ["name,role,salary"] + [f"User{i},Engineer,{50000 + i}" for i in range(4000)]
    (folder / "Salaries.csv").write_text("\n".join(csv_rows), encoding="utf-8")

    res = service.index_folder(folder)
    assert res["indexed"] == 1
    docs = service.db.list_documents()
    assert len(docs) == 1
    assert docs[0]["filename"] == "Salaries.csv"
    detail = service.db.get_document(docs[0]["id"])
    assert detail is not None
    assert len(detail["chunks"]) <= 6
