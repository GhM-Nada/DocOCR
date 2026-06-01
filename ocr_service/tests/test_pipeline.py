"""
tests/test_pipeline.py — Unit tests for the OCR pipeline stages.
Run with:  pytest ocr_service/tests/ -v
"""

import base64
import io
import pytest
import numpy as np
import cv2


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def white_image():
    """A plain white 800×1200 (portrait) image simulating a blank document."""
    img = np.ones((1200, 800, 3), dtype=np.uint8) * 255
    return img


@pytest.fixture
def white_image_bytes(white_image):
    _, buf = cv2.imencode(".jpg", white_image)
    return buf.tobytes()


@pytest.fixture
def white_image_b64(white_image_bytes):
    return base64.b64encode(white_image_bytes).decode()


# ── Stage 1: Preprocessing ───────────────────────────────────────────────────

class TestPreprocessor:
    def test_process_returns_same_shape(self, white_image):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor()
        result = p.process(white_image)
        assert result.shape == white_image.shape

    def test_deskew_no_lines(self, white_image):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor()
        result = p.deskew(white_image)
        assert result.shape == white_image.shape

    def test_clahe_does_not_crash_on_white(self, white_image):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor()
        result = p.apply_clahe(white_image)
        assert result is not None
        assert result.shape == white_image.shape

    def test_binarise_returns_3channel(self, white_image):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor(binarise_enabled=True)
        result = p.binarise(white_image)
        assert len(result.shape) == 3
        assert result.shape[2] == 3

    def test_resize_scales_down(self):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor()
        large = np.zeros((2000, 3000, 3), dtype=np.uint8)
        resized, scale = p.resize_for_inference(large, max_dim=1280)
        assert max(resized.shape[:2]) <= 1280
        assert scale < 1.0

    def test_resize_no_upscale(self):
        from app.preprocessing.processor import Preprocessor
        p = Preprocessor()
        small = np.zeros((100, 100, 3), dtype=np.uint8)
        resized, scale = p.resize_for_inference(small, max_dim=1280)
        assert scale == 1.0
        assert resized.shape == small.shape


# ── Stage 2: Layout detection ─────────────────────────────────────────────────

class TestLayoutDetector:
    def test_heuristic_fallback_returns_zones(self, white_image):
        from app.layout.detector import LayoutDetector
        from pathlib import Path
        # Use non-existent model path to force heuristic fallback
        detector = LayoutDetector(model_path=Path("/nonexistent/model.onnx"))
        result = detector.detect(white_image)
        assert len(result.zones) > 0

    def test_doc_type_default_to_portrait(self, white_image):
        from app.layout.detector import LayoutDetector
        from pathlib import Path
        detector = LayoutDetector(model_path=Path("/nonexistent/model.onnx"))
        result = detector.detect(white_image)
        # Portrait image → should be cert type
        assert result.doc_type in ("birth_cert", "residence_cert", "id_card")

    def test_hint_overrides_detection(self, white_image):
        from app.layout.detector import LayoutDetector
        from pathlib import Path
        detector = LayoutDetector(model_path=Path("/nonexistent/model.onnx"))
        result = detector.detect(white_image, doc_type_hint="driving_licence")
        assert result.doc_type == "driving_licence"

    def test_landscape_image_classified_as_id_card(self):
        from app.layout.detector import LayoutDetector
        from pathlib import Path
        landscape = np.ones((400, 700, 3), dtype=np.uint8) * 255
        detector = LayoutDetector(model_path=Path("/nonexistent/model.onnx"))
        result = detector.detect(landscape)
        assert result.doc_type == "id_card"


# ── Stage 3: Text segmentation ────────────────────────────────────────────────

class TestTextSegmentor:
    def test_segment_returns_list(self, white_image):
        from app.segmentation.segmentor import TextSegmentor
        from app.layout.detector import LayoutResult, Zone
        segmentor = TextSegmentor()
        layout = LayoutResult(
            zones=[Zone("field", 0, 0, 800, 1200, 0.9)],
            doc_type="birth_cert",
            image_width=800,
            image_height=1200,
        )
        segments = segmentor.segment(white_image, layout)
        assert isinstance(segments, list)

    def test_reading_order_assigned(self, white_image):
        from app.segmentation.segmentor import TextSegmentor, TextSegment
        import numpy as np
        segmentor = TextSegmentor()
        segs = [
            TextSegment((10, 100, 200, 130), "ar-rtl", "field", 0, np.zeros((30, 190, 3), dtype=np.uint8), 0),
            TextSegment((10, 50,  200,  80), "ar-rtl", "field", 0, np.zeros((30, 190, 3), dtype=np.uint8), 0),
        ]
        ordered = segmentor._sort_reading_order(segs, 800)
        # Upper segment (y=50) should come first
        assert ordered[0].text_bbox[1] < ordered[1].text_bbox[1]


# ── Stage 5: Reconstruction ───────────────────────────────────────────────────

class TestFieldReconstructor:
    def test_extract_nin(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        from pathlib import Path
        r = FieldReconstructor(config_dir=Path("/app/config"))
        assert r._extract_nin("رقم 109670555131040009 موصدق") == "109670555131040009"
        assert r._extract_nin("لا يوجد رقم") is None

    def test_extract_date_yyyy(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        from pathlib import Path
        r = FieldReconstructor(config_dir=Path("/app/config"))
        result = r._extract_date("بتاريخ 1982/01/18")
        assert result is not None
        assert "1982" in result

    def test_normalise_date_iso(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        assert FieldReconstructor._normalise_date("18/01/1982") == "1982-01-18"
        assert FieldReconstructor._normalise_date("1982/01/18") == "1982-01-18"

    def test_extract_gender_arabic(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        from pathlib import Path
        r = FieldReconstructor(config_dir=Path("/app/config"))
        assert r._extract_gender("الجنس ذكر تاجر") == "ذكر"
        assert r._extract_gender("الجنس أنثى") == "أنثى"

    def test_extract_latin_name_allcaps(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        from pathlib import Path
        r = FieldReconstructor(config_dir=Path("/app/config"))
        lines = [
            {"text": "HAREK ABDELAZIZ", "script": "fr-ltr", "conf": 0.9, "zone": "field", "zone_id": 0},
            {"text": "بتاريخ 1982/01/18", "script": "ar-rtl", "conf": 0.85, "zone": "field", "zone_id": 0},
        ]
        assert r._extract_latin_name(lines) == "HAREK ABDELAZIZ"

    def test_reconstruct_id_card(self):
        from app.reconstruction.reconstructor import FieldReconstructor
        from app.recognition.recognizer import OCRResult
        from pathlib import Path
        r = FieldReconstructor(config_dir=Path("/app/config"))
        results = [
            OCRResult("HAREK ABDELAZIZ", 0.9, "fr-ltr", "field", 0, (0,0,100,30), 0),
            OCRResult("109670555131040009", 0.88, "ar-rtl", "field", 0, (0,35,200,65), 1),
            OCRResult("1967/12/25", 0.85, "ar-rtl", "field", 0, (0,70,150,100), 2),
        ]
        response = r.reconstruct(results, "id_card", [])
        assert response.doc_type == "id_card"
        assert response.fields.get("full_name_fr") == "HAREK ABDELAZIZ"
        assert response.fields.get("nin") == "109670555131040009"


# ── Integration: full pipeline ────────────────────────────────────────────────

class TestPipeline:
    def test_pipeline_processes_white_image(self, white_image_bytes):
        """Smoke test: pipeline must not raise on a blank image."""
        from app.pipeline import OCRPipeline
        from pathlib import Path
        pipeline = OCRPipeline(model_dir="/nonexistent", confidence_threshold=0.65)
        result = pipeline.process(white_image_bytes, doc_type_hint="birth_cert")
        assert result is not None
        assert result.doc_type == "birth_cert"

    def test_pipeline_b64_decoding(self, white_image_b64):
        import base64
        decoded = base64.b64decode(white_image_b64)
        assert decoded is not None
        assert len(decoded) > 100
