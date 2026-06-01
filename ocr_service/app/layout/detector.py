"""
layout/detector.py — Stage 2: Layout detection using YOLOv8n ONNX.

Detects document zones (header, field, photo, stamp, table) and classifies:
  - Zone type
  - Script direction (ar-rtl | fr-ltr | mixed)
  - Document type (id_card | birth_cert | residence_cert | driving_licence)
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Zone class indices from the PubLayNet-based fine-tuned model
# (adapted for Algerian documents)
ZONE_CLASSES = {
    0: "text",
    1: "title",
    2: "list",
    3: "table",
    4: "figure",
    # Extended Algerian-specific classes
    5: "header",
    6: "field",
    7: "photo",
    8: "stamp",
    9: "barcode",
}

# Document type detection via title/header content heuristics
DOC_TYPE_KEYWORDS = {
    "id_card": ["بطاقة التعريف", "carte nationale", "رقم التعريف", "10967"],
    "birth_cert": ["شهادة الميلاد", "acte de naissance", "رقم الشهادة"],
    "residence_cert": ["شهادة إقامة", "certificat de résidence", "يقيم"],
    "driving_licence": ["رخصة السياقة", "permis de conduire", "driving licence"],
}

SUPPORTED_DOC_TYPES = list(DOC_TYPE_KEYWORDS.keys())


@dataclass
class Zone:
    """A detected layout zone."""
    zone_type: str          # header | field | photo | stamp | table | text | title
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    script: str = "ar-rtl"  # ar-rtl | fr-ltr | mixed
    zone_id: int = 0

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2, self.y2

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Return the image crop for this zone."""
        return image[self.y1:self.y2, self.x1:self.x2]


@dataclass
class LayoutResult:
    """Output from the layout detector."""
    zones: List[Zone] = field(default_factory=list)
    doc_type: str = "unknown"
    image_width: int = 0
    image_height: int = 0


class LayoutDetector:
    """
    YOLOv8n layout detector using ONNX Runtime for CPU/GPU-agnostic inference.

    Falls back to heuristic zone detection if the ONNX model is not available.
    """

    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.session = None
        self._load_model()

    def _load_model(self):
        """Load the ONNX model with automatic CPU/GPU provider selection."""
        try:
            import onnxruntime as ort

            providers = []
            if self._cuda_available():
                providers.append("CUDAExecutionProvider")
            providers.append("CPUExecutionProvider")

            if self.model_path.exists():
                self.session = ort.InferenceSession(
                    str(self.model_path),
                    providers=providers,
                )
                log.info(
                    f"Layout model loaded from {self.model_path} "
                    f"(providers: {providers})"
                )
            else:
                log.warning(
                    f"Layout ONNX model not found at {self.model_path}. "
                    "Using heuristic fallback."
                )
        except ImportError:
            log.warning("onnxruntime not available. Using heuristic fallback.")
        except Exception as e:
            log.error(f"Failed to load layout model: {e}. Using heuristic fallback.")

    def detect(
        self, image: np.ndarray, doc_type_hint: Optional[str] = None
    ) -> LayoutResult:
        """
        Detect layout zones in the image.

        Args:
            image: Preprocessed BGR image.
            doc_type_hint: Optional caller-supplied document type hint.

        Returns:
            LayoutResult with detected zones and inferred doc_type.
        """
        h, w = image.shape[:2]

        if self.session is not None:
            zones = self._detect_onnx(image)
        else:
            zones = self._detect_heuristic(image)

        # Assign script direction to each zone based on position heuristics
        for i, zone in enumerate(zones):
            zone.zone_id = i
            zone.script = self._infer_script(zone, w)

        doc_type = doc_type_hint if doc_type_hint in SUPPORTED_DOC_TYPES else None
        if doc_type is None:
            doc_type = self._classify_doc_type(image, zones)

        return LayoutResult(zones=zones, doc_type=doc_type, image_width=w, image_height=h)

    # ── ONNX inference ───────────────────────────────────────────────────────

    def _detect_onnx(self, image: np.ndarray) -> List[Zone]:
        """Run YOLOv8n inference via ONNX Runtime."""
        input_name = self.session.get_inputs()[0].name
        img_input, scale_x, scale_y = self._preprocess_for_yolo(image)

        outputs = self.session.run(None, {input_name: img_input})
        # YOLOv8 ONNX output shape: [1, num_classes+4, num_proposals]
        # or [1, num_proposals, 4+num_classes] depending on export version
        return self._parse_yolo_output(outputs[0], scale_x, scale_y, image.shape)

    def _preprocess_for_yolo(
        self, image: np.ndarray, size: int = 640
    ) -> Tuple[np.ndarray, float, float]:
        """Resize and normalise image for YOLOv8 input."""
        h, w = image.shape[:2]
        scale = size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h))

        # Pad to square
        pad_img = np.full((size, size, 3), 114, dtype=np.uint8)
        pad_img[:new_h, :new_w] = resized

        # HWC → CHW, normalise to [0,1], add batch dim
        img = pad_img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)

        scale_x = w / new_w
        scale_y = h / new_h
        return img, scale_x, scale_y

    def _parse_yolo_output(
        self,
        output: np.ndarray,
        scale_x: float,
        scale_y: float,
        orig_shape: Tuple,
    ) -> List[Zone]:
        """Parse YOLOv8 ONNX output into Zone objects."""
        zones: List[Zone] = []
        conf_threshold = 0.35
        nms_threshold = 0.45

        # Handle both output shapes
        if output.ndim == 3:
            # Shape: [1, 4+num_classes, num_proposals] — transpose
            output = output[0].T  # → [num_proposals, 4+num_classes]
        elif output.ndim == 2:
            pass  # already [num_proposals, 4+num_classes]
        else:
            output = output.reshape(-1, output.shape[-1])

        h_orig, w_orig = orig_shape[:2]
        boxes, scores, class_ids = [], [], []

        for row in output:
            cx, cy, bw, bh = row[:4]
            class_scores = row[4:]
            class_id = int(np.argmax(class_scores))
            confidence = float(class_scores[class_id])

            if confidence < conf_threshold:
                continue

            # Convert from 640×640 normalised to original pixel coords
            x1 = int((cx - bw / 2) * scale_x * (640 / w_orig) * w_orig)
            y1 = int((cy - bh / 2) * scale_y * (640 / h_orig) * h_orig)
            x2 = int((cx + bw / 2) * scale_x * (640 / w_orig) * w_orig)
            y2 = int((cy + bh / 2) * scale_y * (640 / h_orig) * h_orig)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_orig, x2), min(h_orig, y2)

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(confidence)
            class_ids.append(class_id)

        # NMS
        if boxes:
            indices = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, nms_threshold)
            for idx in (indices.flatten() if hasattr(indices, "flatten") else indices):
                x, y, bw, bh = boxes[idx]
                cls = ZONE_CLASSES.get(class_ids[idx], "text")
                zones.append(Zone(
                    zone_type=cls,
                    x1=x, y1=y, x2=x + bw, y2=y + bh,
                    confidence=float(scores[idx]),
                ))

        return zones

    # ── Heuristic fallback ───────────────────────────────────────────────────

    def _detect_heuristic(self, image: np.ndarray) -> List[Zone]:
        """
        Divide the document into coarse zones based on typical Algerian
        document layout (header top 20%, fields middle 60%, footer 20%).
        """
        h, w = image.shape[:2]
        zones = [
            Zone("header",  0, 0,          w, int(h * 0.20), 0.7),
            Zone("field",   0, int(h*0.20), w, int(h * 0.80), 0.6),
            Zone("footer",  0, int(h*0.80), w, h,             0.5),
        ]
        return zones

    # ── Document type classifier ─────────────────────────────────────────────

    def _classify_doc_type(self, image: np.ndarray, zones: List[Zone]) -> str:
        """
        Use the aspect ratio and top-zone content to infer document type.
        This is a fast heuristic; OCR-based confirmation happens in Stage 5.
        """
        h, w = image.shape[:2]
        aspect = w / max(h, 1)

        # ID cards and driving licences are landscape (aspect > 1)
        # Certificates are portrait (aspect < 1)
        if aspect > 1.2:
            # Landscape — likely ID card or driving licence
            # Driving licences often have "DZ" or category boxes
            return "id_card"
        else:
            # Portrait — likely a certificate
            # Use header zone height ratio to distinguish types
            if zones:
                header_zones = [z for z in zones if z.zone_type in ("header", "title")]
                if header_zones:
                    header_height = max(z.y2 for z in header_zones)
                    if header_height / h < 0.15:
                        return "residence_cert"
            return "birth_cert"

    # ── Script direction inference ───────────────────────────────────────────

    def _infer_script(self, zone: Zone, image_width: int) -> str:
        """
        Infer script direction from zone type and horizontal position.
        Top-level headers in Algerian documents are Arabic (RTL).
        Fields on the right half are more likely Arabic.
        """
        if zone.zone_type in ("photo", "stamp", "barcode", "figure"):
            return "mixed"
        cx = (zone.x1 + zone.x2) / 2
        return "ar-rtl" if cx > image_width / 2 else "fr-ltr"

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import onnxruntime as ort
            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False
