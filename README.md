# MicroSearch

**100% offline multimodal local file & screenshot search** powered by **ONNX CLIP** (`Qdrant/clip-ViT-B-32-vision` + `Qdrant/clip-ViT-B-32-text`) and **SQLite WAL + FTS5 Hybrid Reciprocal Rank Fusion (RRF)**.

Search your local **screenshots, images, PDFs, Markdown notes, and code** in milliseconds—using plain English queries like *"screenshot of FastAPI error"* or *"federated learning diagram"*, or reverse-image visual similarity search—with zero cloud APIs.

## Architecture

- **Backend (`backend/microsearch/`):**
  - `db.py` — SQLite WAL persistence with FTS5 BM25 full-text index and packed float32 vector BLOBs.
  - `embedder.py` — Lazy-loaded **ONNX CLIP** dual encoder via `fastembed` + `onnxruntime` (shared 512-D vision/text vector space), with a zero-download deterministic 512-D local fallback.
  - `extractors.py` — Incremental file classifier for Images (WebP thumbnails + optional `rapidocr-onnxruntime` OCR), PDFs (`pypdf` per-page chunking), Notes, and Code (line-range chunks).
  - `search.py` — Vectorized NumPy cosine similarity fused with SQLite FTS5 BM25 via **Reciprocal Rank Fusion (RRF)**, plus reverse-image and document-to-document similarity search with per-stage latency telemetry (`fts_ms`, `vector_ms`, `total_ms`).
  - `main.py` — FastAPI server that also auto-serves the built React frontend.
- **Frontend (`frontend/`):** React 18 + TypeScript + Vite search studio with instant debounced search, modality filters, Hybrid/Semantic/Keyword switcher, drag-and-drop file upload, local folder management, reverse-image visual search, and slide-over document inspector.

## Quick Start

```powershell
# 1. Create virtualenv and install (add [onnx] for ONNX CLIP, [ocr] for screenshot OCR)
cd C:\Users\User\Projects\microsearch
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,onnx]"

# 2. Build the React frontend (served automatically by FastAPI)
cd frontend
npm install
npm run build
cd ..

# 3. Run MicroSearch
.\.venv\Scripts\uvicorn.exe microsearch.main:app --host 127.0.0.1 --port 8780
```

Open **http://127.0.0.1:8780**.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MICROSEARCH_DATA_DIR` | `data` | Directory for SQLite DB, thumbnails, and uploaded files |
| `MICROSEARCH_EMBED_BACKEND` | `auto` | `auto` (ONNX CLIP if installed, else local fallback) or `fallback` |
| `MICROSEARCH_CLIP_VISION_MODEL` | `Qdrant/clip-ViT-B-32-vision` | ONNX CLIP vision model |
| `MICROSEARCH_CLIP_TEXT_MODEL` | `Qdrant/clip-ViT-B-32-text` | ONNX CLIP text model |
| `MICROSEARCH_CHUNK_SIZE` | `800` | Target character size per text/code/PDF chunk |

## Running Tests & Lint

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
```
