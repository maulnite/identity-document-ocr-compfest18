"""One web app: the project page plus a live OCR endpoint.

    uvicorn web.server:app --port 7860        (run from the repository root)

GET  /              project page (web/static)
GET  /api/health    whether the OCR models are loaded
POST /api/read      image file (+ optional preprocess) -> fields, evidence, boxes

Uploaded images are decoded in memory, written to a temporary directory only for
the duration of one request, and never logged or kept.
"""
from __future__ import annotations

import io
import os
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
MODEL_DIR = Path(os.environ.get("OCR_MODEL_DIR", ROOT / "models" / "ocr"))
RANKER = ROOT / "models" / "name_ranker.joblib"
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 40_000_000
PREPROCESS = {"raw", "auto", "gray", "gray_clahe"}
ROUTE_LABEL = {
    "MRZ_DOCUMENT": "Passport / ID with machine-readable zone",
    "MYKAD": "Malaysian MyKad",
    "UNKNOWN_ROUTE": "Unknown layout",
}

app = FastAPI(title="Identity Document OCR", docs_url=None, redoc_url=None)

_pipeline = None
_load_error: str | None = None
_ready = threading.Event()
_run_lock = threading.Lock()          # one OCR job at a time on a small CPU


def _load() -> None:
    global _pipeline, _load_error
    try:
        from identity_ocr.inference import RawImagePipeline
        _pipeline = RawImagePipeline(MODEL_DIR, ranker=RANKER if RANKER.exists() else None)
    except Exception as error:  # surfaced through /api/health
        _load_error = f"{type(error).__name__}: {error}"
    finally:
        _ready.set()


_started = threading.Lock()


@app.on_event("startup")
def _start_loading() -> None:
    if _started.acquire(blocking=False):
        threading.Thread(target=_load, daemon=True).start()


@app.get("/api/health")
def health() -> dict:
    return {"ready": _ready.is_set() and _pipeline is not None, "loading": not _ready.is_set(), "error": _load_error}


@app.post("/api/read")
def read_document(image: UploadFile = File(...), preprocess: str = Form("raw")) -> dict:
    if preprocess not in PREPROCESS:
        raise HTTPException(400, "Unknown preprocessing option.")
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 8 MB.")
    try:
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise HTTPException(400, "This file is not an image we can read.")

    return run_ocr(picture, preprocess)


def run_ocr(picture: Image.Image, preprocess: str = "raw") -> dict:
    """Run the image-only pipeline on a decoded RGB image (shared by the API and the HF Space)."""
    if preprocess not in PREPROCESS:
        raise HTTPException(400, "Unknown preprocessing option.")
    if not _ready.is_set():
        _start_loading()
    if not _ready.wait(timeout=300) or _pipeline is None:
        raise HTTPException(503, "The OCR models are still loading. Try again in a minute.")

    with _run_lock, tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.png"
        picture.save(path)
        result = _pipeline.predict(path, preprocess=preprocess)

    return {
        "name": result.get("name") or "",
        "birth_date": result.get("birth_date") or "",
        "address": result.get("address") or "",
        "route": result.get("route") or "",
        "route_label": ROUTE_LABEL.get(result.get("route"), (result.get("route") or "").replace("_", " ").title()),
        "review_reasons": result.get("review_reasons", []),
        "preprocessing": result.get("preprocessing"),
        "latency_ms": round(result.get("latency_ms", 0)),
        "model": result.get("model"),
        "width": picture.width,
        "height": picture.height,
        "lines": [{"text": it["text"], "confidence": round(it["confidence"], 3), "bbox": it["bbox"]}
                  for it in result.get("ocr_items", [])],
    }


app.mount("/", StaticFiles(directory=STATIC, html=True), name="site")
