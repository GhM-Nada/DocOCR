"""
pipeline.py — Simplified OCR pipeline using AlgerianDocumentOCR directly.
"""
import io
import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.preprocessing.processor import Preprocessor
from app.recognition.recognizer import AlgerianDocumentOCR
from app.schemas.response import OCRResponse

log = logging.getLogger(__name__)


class OCRPipeline:
    def __init__(self, model_dir: str = "/app/models", confidence_threshold: float = 0.65):
        self.model_dir = Path(model_dir)
        self.confidence_threshold = confidence_threshold
        self.preprocessor = Preprocessor()
        self.recognizer = AlgerianDocumentOCR()
        log.info("Pipeline ready.")

    def process(self, image_bytes: bytes, doc_type_hint: Optional[str] = None) -> OCRResponse:
        image = self._decode_image(image_bytes)
        preprocessed = self.preprocessor.process(image)
        result = self.recognizer.process_document(
            preprocessed,
            doc_type_hint=doc_type_hint or "auto"
        )
        detected   = result.pop("detected_doc_type", "unknown")
        confidence = result.pop("confidence", 0.0)
        return OCRResponse(
            doc_type=detected,
            confidence=confidence,
            fields=result,
            raw_lines=[],
        )

    def _decode_image(self, image_bytes: bytes) -> np.ndarray:
        if image_bytes[:4] == b"%PDF":
            return self._pdf_to_image(image_bytes)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return img

    def _pdf_to_image(self, pdf_bytes: bytes) -> np.ndarray:
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
            for img_obj in reader.pages[0].images:
                pil_img = Image.open(io.BytesIO(img_obj.data)).convert("RGB")
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"PDF decode failed: {e}")
