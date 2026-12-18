"""End-to-end FastAPI tests for MicroSearch."""

from __future__ import annotations

from pathlib import Path

from conftest import make_sample_png
from fastapi.testclient import TestClient


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["product"] == "MicroSearch"
    assert body["embed_dim"] == 512


def test_folder_index_search_thumbnail_and_similar_flow(
    client: TestClient, sample_corpus: Path
) -> None:
    idx = client.post(
        "/api/index/folder",
        json={"path": str(sample_corpus), "label": "Study Workspace"},
    )
    assert idx.status_code == 200
    data = idx.json()
    assert data["indexed"] == 4
    folder_id = data["folder"]["id"]

    # Hybrid search
    search = client.get("/api/search", params={"q": "FastAPI validation error", "mode": "hybrid"})
    assert search.status_code == 200
    hits = search.json()["results"]
    assert len(hits) >= 1
    assert any(h["filename"] == "api_server.py" for h in hits)

    # Image search & thumbnail serving
    img_search = client.get(
        "/api/search",
        params={"q": "fastapi error screenshot", "modality": "image"},
    )
    assert img_search.status_code == 200
    img_hit = img_search.json()["results"][0]
    doc_id = img_hit["document_id"]

    thumb = client.get(f"/api/documents/{doc_id}/thumbnail")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/webp"

    raw = client.get(f"/api/documents/{doc_id}/file")
    assert raw.status_code == 200

    # Similar documents
    sim = client.get(f"/api/documents/{doc_id}/similar")
    assert sim.status_code == 200
    assert all(r["document_id"] != doc_id for r in sim.json()["results"])

    # Delete folder cleans up
    deleted = client.delete(f"/api/folders/{folder_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_upload_and_reverse_image_search(client: TestClient, tmp_path: Path) -> None:
    img_path = make_sample_png(tmp_path / "gpu_chart.png", (15, 23, 42), (34, 197, 94))
    payload = img_path.read_bytes()

    up = client.post(
        "/api/index/upload",
        files={"file": ("gpu_chart.png", payload, "image/png")},
    )
    assert up.status_code == 201
    doc = up.json()["document"]
    assert doc["modality"] == "image"

    rev = client.post(
        "/api/search/image",
        files={"file": ("query.png", payload, "image/png")},
    )
    assert rev.status_code == 200
    results = rev.json()["results"]
    assert len(results) >= 1
    assert results[0]["document_id"] == doc["id"]
    assert results[0]["cosine_score"] > 0.4


def test_background_index_job_and_pc_presets(client: TestClient, sample_corpus: Path) -> None:
    import time

    presets = client.get("/api/presets/pc-folders")
    assert presets.status_code == 200
    assert "presets" in presets.json()

    start = client.post(
        "/api/index/jobs",
        json={"targets": [{"path": str(sample_corpus), "label": "BG Corpus"}]},
    )
    assert start.status_code == 202
    job_id = start.json()["job"]["id"]

    # Wait up to 5s for background job to finish
    final_job = None
    for _ in range(50):
        poll = client.get(f"/api/index/jobs/{job_id}")
        assert poll.status_code == 200
        final_job = poll.json()["job"]
        if final_job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.1)

    assert final_job is not None
    assert final_job["status"] == "completed"
    assert final_job["indexed"] == 4
    assert final_job["percent"] == 100.0

    # Re-index all runs cleanly in background
    reall = client.post("/api/index/reindex-all")
    assert reall.status_code == 202
    assert reall.json()["job"]["id"] != job_id
