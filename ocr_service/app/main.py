"""
main.py — FastAPI OCR service with added /ocr/raw endpoint.
"""

import base64
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
import structlog
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.pipeline import OCRPipeline
from app.schemas.request import OCRRequest
from app.schemas.response import OCRResponse, HealthResponse, DocTypesResponse

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.BoundLogger,
    logger_factory=structlog.PrintLoggerFactory(),
)
log = structlog.get_logger()
logging.basicConfig(level=getattr(logging, os.environ.get("LOG_LEVEL", "info").upper()))

pipeline: Optional[OCRPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    log.info("ocr_service.startup", message="Initialising OCR pipeline …")
    t0 = time.perf_counter()
    pipeline = OCRPipeline(
        model_dir=os.environ.get("MODEL_DIR", "/app/models"),
        confidence_threshold=float(os.environ.get("OCR_CONFIDENCE_THRESHOLD", "0.65")),
    )
    log.info("ocr_service.startup", message="Pipeline ready",
             load_time_s=round(time.perf_counter() - t0, 2))
    yield
    pipeline = None


app = FastAPI(
    title="Algerian Document OCR API",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper ────────────────────────────────────────────────────────────────────

def _decode_bytes(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        import io
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


# ── Standard OCR endpoint ─────────────────────────────────────────────────────

@app.post("/ocr", response_model=OCRResponse)
async def ocr_base64(request: OCRRequest):
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready.")
    try:
        image_bytes = base64.b64decode(request.image)
    except Exception:
        raise HTTPException(400, "Invalid base64 data.")
    try:
        return pipeline.process(image_bytes, doc_type_hint=request.doc_type)
    except Exception as e:
        log.error("ocr.error", error=str(e))
        raise HTTPException(500, str(e))


@app.post("/ocr/upload", response_model=OCRResponse)
async def ocr_upload(
    file: UploadFile = File(...),
    doc_type: Optional[str] = Form(None),
):
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready.")
    image_bytes = await file.read()
    try:
        return pipeline.process(image_bytes, doc_type_hint=doc_type)
    except Exception as e:
        raise HTTPException(500, str(e))


# ── RAW PaddleOCR debug endpoint ──────────────────────────────────────────────

@app.post("/ocr/raw", summary="Raw PaddleOCR output — debug view")
async def ocr_raw(
    file: UploadFile = File(..., description="Document image (JPEG/PNG)"),
    engine: str = Form("both", description="ar | en | both"),
):
    """
    Returns the raw PaddleOCR text-line detections BEFORE any field extraction.
    Useful to see exactly what PaddleOCR reads from the image.

    Response format:
    {
      "image_size": {"width": W, "height": H},
      "lines_ar": [{"text", "confidence", "bbox": [x1,y1,x2,y2], "cx", "cy"}, ...],
      "lines_en": [...],
      "lines_merged": [...],
      "full_text_ar": "...",
      "full_text_en": "..."
    }
    """
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready.")

    image_bytes = await file.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(413, "File too large (max 20 MB).")

    image = _decode_bytes(image_bytes)
    # Apply preprocessing
    preprocessed = pipeline.preprocessor.process(image)
    h, w = preprocessed.shape[:2]

    recognizer = pipeline.recognizer

    def fmt(lines):
        return [
            {
                "text":       l.text,
                "confidence": round(l.confidence, 4),
                "bbox":       [l.x1, l.y1, l.x2, l.y2],
                "cx":         round(l.cx, 4),
                "cy":         round(l.cy, 4),
            }
            for l in lines
        ]

    lines_ar, lines_en = [], []

    if engine in ("ar", "both"):
        lines_ar = recognizer._run_ocr(preprocessed, "ar")

    if engine in ("en", "both"):
        lines_en = recognizer._run_ocr(preprocessed, "en")

    lines_merged = recognizer._merge(lines_ar, lines_en, w, h)

    return {
        "image_size": {"width": w, "height": h},
        "engine": engine,
        "lines_ar":     fmt(lines_ar),
        "lines_en":     fmt(lines_en),
        "lines_merged": fmt(lines_merged),
        "full_text_ar": " | ".join(l.text for l in lines_ar),
        "full_text_en": " | ".join(l.text for l in lines_en),
        "full_text_merged": " | ".join(l.text for l in lines_merged),
        "count": {
            "ar":     len(lines_ar),
            "en":     len(lines_en),
            "merged": len(lines_merged),
        }
    }


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    if pipeline is None:
        raise HTTPException(503, "Pipeline not ready.")
    try:
        synthetic = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _, buf = cv2.imencode(".jpg", synthetic)
        pipeline.process(buf.tobytes())
        return HealthResponse(status="ok", pipeline_ready=True)
    except Exception as e:
        return JSONResponse(503, {"status": "degraded", "error": str(e)})


@app.get("/doc-types", response_model=DocTypesResponse)
async def doc_types():
    return DocTypesResponse(doc_types={
        "national_id_card":      ["card_number", "national_id_number", "name", "birth_date",
                                  "issue_date", "expiry_date", "gender", "blood_type", "birth_place"],
        "birth_certificate":     ["certificate_number", "place_of_birth_municipality", "date_of_birth",
                                  "time_of_birth", "full_name", "gender", "fathers_name", "mothers_name",
                                  "residence", "declaration_date", "declarant", "certification_date",
                                  "civil_status_officer"],
        "residence_certificate": ["ministry", "province", "district", "municipality",
                                  "reference_number", "full_name", "birth_date", "profession",
                                  "address", "residence_since", "issue_date", "purpose", "latin_name"],
        "driving_license":       ["license_number", "issue_date", "expiry_date", "surname",
                                  "given_name", "birth_date", "personal_number", "categories", "gender"],
    })


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
