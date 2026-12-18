"""FastAPI HTTP API for MicroSearch."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .embedder import AutoMultimodalEmbedder
from .service import MicroSearchService


class IndexFolderRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=2000)
    label: str | None = Field(default=None, max_length=120)
    force: bool = False
    max_files: int = Field(default=2000, ge=1, le=20000)


def create_app(
    settings: Settings | None = None,
    service: MicroSearchService | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    svc = service or MicroSearchService(cfg)

    app = FastAPI(title="MicroSearch", version=__version__)
    app.state.settings = cfg
    app.state.service = svc

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        stats = svc.db.get_stats()
        onnx_installed = (
            svc.embedder.onnx_installed
            if isinstance(svc.embedder, AutoMultimodalEmbedder)
            else False
        )
        return {
            "ok": True,
            "product": "MicroSearch",
            "version": __version__,
            "embed_backend": svc.embedder.backend_name,
            "embed_model": svc.embedder.model_name,
            "embed_dim": svc.embedder.dimension,
            "onnx_installed": onnx_installed,
            "ocr_available": svc.ocr.is_available(),
            "stats": stats,
        }

    @app.get("/api/folders")
    async def list_folders() -> dict[str, Any]:
        return {"folders": svc.db.list_folders()}

    @app.post("/api/index/folder")
    async def index_folder(req: IndexFolderRequest) -> dict[str, Any]:
        try:
            result = await asyncio.to_thread(
                svc.index_folder,
                req.path,
                label=req.label,
                force=req.force,
                max_files=req.max_files,
            )
            return result
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/folders/{folder_id}/reindex")
    async def reindex_folder(folder_id: str, force: bool = False) -> dict[str, Any]:
        folder = svc.db.get_folder(folder_id)
        if not folder:
            raise HTTPException(status_code=404, detail="Folder not found.")
        try:
            return await asyncio.to_thread(
                svc.index_folder,
                folder["path"],
                label=folder["label"],
                force=force,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/folders/{folder_id}")
    async def delete_folder(folder_id: str) -> dict[str, Any]:
        ok = svc.delete_folder(folder_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Folder not found.")
        return {"deleted": True, "folder_id": folder_id}

    @app.post("/api/index/upload", status_code=201)
    async def upload_file(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read()
        try:
            return await asyncio.to_thread(
                svc.ingest_upload,
                file_bytes=data,
                filename=file.filename or "upload.txt",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/search")
    async def search(
        q: str = Query(..., min_length=1, max_length=1000),
        mode: str = Query(default="hybrid"),
        modality: str | None = Query(default=None),
        folder_id: str | None = Query(default=None),
        limit: int = Query(default=24, ge=1, le=100),
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            svc.search_engine.search_text,
            q,
            mode=mode,
            modality=modality,
            folder_id=folder_id,
            limit=limit,
        )

    @app.post("/api/search/image")
    async def search_by_image(
        file: UploadFile = File(...),
        modality: str | None = Query(default=None),
        folder_id: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Query image is empty.")
        suffix = Path(file.filename or "query.png").suffix.lower() or ".png"

        def _run() -> dict[str, Any]:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            try:
                return svc.search_engine.search_by_image_path(
                    tmp_path,
                    modality=modality,
                    folder_id=folder_id,
                    limit=limit,
                )
            finally:
                tmp_path.unlink(missing_ok=True)

        return await asyncio.to_thread(_run)

    @app.get("/api/documents")
    async def list_documents(
        modality: str | None = Query(default=None),
        folder_id: str | None = Query(default=None),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        docs = svc.db.list_documents(
            modality=modality,
            folder_id=folder_id,
            limit=limit,
            offset=offset,
        )
        return {"documents": docs}

    @app.get("/api/documents/{doc_id}")
    async def get_document(doc_id: str) -> dict[str, Any]:
        doc = svc.db.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"document": doc}

    @app.get("/api/documents/{doc_id}/similar")
    async def similar_documents(
        doc_id: str,
        modality: str | None = Query(default=None),
        limit: int = Query(default=12, ge=1, le=50),
    ) -> dict[str, Any]:
        doc = svc.db.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        return await asyncio.to_thread(
            svc.search_engine.search_similar_document,
            doc_id,
            modality=modality,
            limit=limit,
        )

    @app.get("/api/documents/{doc_id}/thumbnail")
    async def get_thumbnail(doc_id: str) -> FileResponse:
        doc = svc.db.get_document(doc_id)
        if not doc or not doc.get("thumbnail_path"):
            raise HTTPException(status_code=404, detail="Thumbnail not found.")
        tpath = Path(doc["thumbnail_path"])
        if not tpath.exists():
            raise HTTPException(status_code=404, detail="Thumbnail file missing on disk.")
        return FileResponse(tpath, media_type="image/webp")

    @app.get("/api/documents/{doc_id}/file")
    async def get_file(doc_id: str) -> FileResponse:
        doc = svc.db.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        fpath = Path(doc["path"])
        if not fpath.exists():
            raise HTTPException(status_code=404, detail="Source file missing on disk.")
        return FileResponse(fpath, media_type=doc["mime_type"], filename=doc["filename"])

    @app.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, Any]:
        ok = svc.delete_document(doc_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": True, "document_id": doc_id}

    # Serve built React frontend if present
    dist_dir = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/", include_in_schema=False)
        async def serve_spa() -> FileResponse:
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
