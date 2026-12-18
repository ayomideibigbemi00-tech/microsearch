"""Shared pytest fixtures for MicroSearch."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from microsearch.config import Settings
from microsearch.embedder import FallbackMultimodalEmbedder
from microsearch.main import create_app
from microsearch.service import MicroSearchService
from PIL import Image, ImageDraw


def make_sample_png(path: Path, color: tuple[int, int, int], accent: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (320, 200), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 300, 90], fill=accent)
    draw.ellipse([110, 110, 210, 185], fill=(255, 255, 255))
    img.save(path, format="PNG")
    return path


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        thumbs_dir=tmp_path / "data" / "thumbnails",
        db_path=tmp_path / "data" / "microsearch.db",
        embed_backend="fallback",
        clip_vision_model="Qdrant/clip-ViT-B-32-vision",
        clip_text_model="Qdrant/clip-ViT-B-32-text",
        max_upload_mb=20,
        max_file_mb=10,
        chunk_size=400,
        chunk_overlap=60,
        thumbnail_size=240,
        cors_origins=("http://localhost:5174",),
    )


@pytest.fixture()
def sample_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)

    (corpus / "federated_notes.md").write_text(
        "# Federated Learning Notes\n\n"
        "Differential privacy clips per-school gradients and adds calibrated Gaussian noise.\n"
        "Rasch difficulty calibration converges across eight simulated schools.\n",
        encoding="utf-8",
    )
    (corpus / "api_server.py").write_text(
        "from fastapi import FastAPI, HTTPException\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/items/{item_id}')\n"
        "def read_item(item_id: int):\n"
        "    if item_id < 0:\n"
        "        raise HTTPException(status_code=422, detail='FastAPI validation error')\n"
        "    return {'id': item_id}\n",
        encoding="utf-8",
    )
    make_sample_png(
        corpus / "fastapi_error_screenshot.png",
        color=(20, 24, 34),
        accent=(220, 60, 60),
    )
    make_sample_png(
        corpus / "federated_learning_diagram.png",
        color=(18, 42, 74),
        accent=(56, 189, 248),
    )
    return corpus


@pytest.fixture()
def service(tmp_settings: Settings) -> MicroSearchService:
    return MicroSearchService(tmp_settings, embedder=FallbackMultimodalEmbedder())


@pytest.fixture()
def client(tmp_settings: Settings, service: MicroSearchService) -> TestClient:
    app = create_app(settings=tmp_settings, service=service)
    return TestClient(app)
