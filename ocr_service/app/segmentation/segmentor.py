"""
segmentation/segmentor.py — Stage 3: Text line detection using PaddleOCR DBNet++.

Detects individual text-line bounding boxes within each layout zone
and sorts them into correct reading order (RTL for Arabic, LTR for French).
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from app.layout.detector import LayoutResult, Zone

log = logging.getLogger(__name__)


@dataclass
class TextSegment:
    """A detected text line segment ready for OCR recognition."""
    text_bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in original image coords
    script: str                            # ar-rtl | fr-ltr | mixed
    zone_type: str                         # parent zone type
    zone_id: int                           # parent zone index
    crop: Optional[np.ndarray] = None      # cropped image patch
    reading_order: int = 0                 # position in reading order


class TextSegmentor:
    """
    Text line detection using PaddleOCR's DBNet++ detection head.
    Falls back to connected-component analysis if PaddleOCR is unavailable.
    """

    def __init__(self):
        self._ocr = None
        self._load_paddle()

    def _load_paddle(self):
        """Initialise the PaddleOCR detection-only instance."""
        try:
            from paddleocr import PaddleOCR
            # det-only mode — we run recognition separately
            self._ocr = PaddleOCR(
                use_angle_cls=True,
                lang="ar",
                use_gpu=self._gpu_available(),
                show_log=False,
                det=True,
                rec=False,
                cls=False,
            )
            log.info("PaddleOCR DBNet++ detection loaded.")
        except Exception as e:
            log.warning(f"PaddleOCR unavailable ({e}). Using CV2 fallback.")

    def segment(self, image: np.ndarray, layout: LayoutResult) -> List[TextSegment]:
        """
        Detect text lines in each layout zone and return sorted segments.

        Args:
            image: Preprocessed BGR image.
            layout: LayoutResult from Stage 2.

        Returns:
            List of TextSegment sorted in reading order.
        """
        all_segments: List[TextSegment] = []

        # Process non-photo, non-stamp zones
        skip_types = {"photo", "stamp", "barcode", "figure"}
        content_zones = [z for z in layout.zones if z.zone_type not in skip_types]

        if not content_zones:
            # No zone info — treat whole image as one field zone
            content_zones = [Zone("field", 0, 0, image.shape[1], image.shape[0], 1.0)]

        for zone in content_zones:
            crop = zone.crop(image)
            if crop.size == 0:
                continue

            line_boxes = self._detect_lines(crop)
            for order, (lx1, ly1, lx2, ly2) in enumerate(line_boxes):
                # Translate back to original image coordinates
                abs_x1 = zone.x1 + lx1
                abs_y1 = zone.y1 + ly1
                abs_x2 = zone.x1 + lx2
                abs_y2 = zone.y1 + ly2

                line_crop = image[abs_y1:abs_y2, abs_x1:abs_x2]
                if line_crop.size == 0:
                    continue

                seg = TextSegment(
                    text_bbox=(abs_x1, abs_y1, abs_x2, abs_y2),
                    script=zone.script,
                    zone_type=zone.zone_type,
                    zone_id=zone.zone_id,
                    crop=line_crop.copy(),
                    reading_order=order,
                )
                all_segments.append(seg)

        # Sort all segments into global reading order
        all_segments = self._sort_reading_order(all_segments, layout.image_width)
        for i, seg in enumerate(all_segments):
            seg.reading_order = i

        log.debug(f"Segmentor: {len(all_segments)} segments across {len(content_zones)} zones.")
        return all_segments

    # ── Line detection ───────────────────────────────────────────────────────

    def _detect_lines(self, crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect text line bounding boxes within a zone crop."""
        if self._ocr is not None:
            return self._detect_paddle(crop)
        return self._detect_cv2(crop)

    def _detect_paddle(self, crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Use PaddleOCR DBNet++ to detect text lines."""
        try:
            result = self._ocr.ocr(crop, det=True, rec=False, cls=False)
            boxes: List[Tuple[int, int, int, int]] = []
            if result and result[0]:
                for poly in result[0]:
                    pts = np.array(poly, dtype=np.int32)
                    x1, y1 = pts[:, 0].min(), pts[:, 1].min()
                    x2, y2 = pts[:, 0].max(), pts[:, 1].max()
                    h_crop, w_crop = crop.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w_crop, x2), min(h_crop, y2)
                    if (x2 - x1) > 5 and (y2 - y1) > 5:
                        boxes.append((x1, y1, x2, y2))
            return boxes
        except Exception as e:
            log.warning(f"PaddleOCR detection failed: {e}. Using CV2 fallback.")
            return self._detect_cv2(crop)

    def _detect_cv2(self, crop: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Fallback: connected-component analysis on a binarised crop.
        Groups nearby components into line-level bounding boxes.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Dilate horizontally to merge characters into words and words into lines
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
        dilated = cv2.dilate(binary, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_crop, w_crop = crop.shape[:2]

        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            # Filter out very small or very large boxes
            if w > w_crop * 0.02 and h > 5 and h < h_crop * 0.5:
                margin = 2
                x1 = max(0, x - margin)
                y1 = max(0, y - margin)
                x2 = min(w_crop, x + w + margin)
                y2 = min(h_crop, y + h + margin)
                boxes.append((x1, y1, x2, y2))

        return boxes

    # ── Reading order sorting ────────────────────────────────────────────────

    def _sort_reading_order(
        self, segments: List[TextSegment], image_width: int
    ) -> List[TextSegment]:
        """
        Sort text segments into natural reading order.
        - Group segments into rows by vertical proximity.
        - Within each row: RTL zones sort right-to-left, LTR zones left-to-right.
        """
        if not segments:
            return segments

        # Compute line height threshold (median segment height × 0.6)
        heights = [s.text_bbox[3] - s.text_bbox[1] for s in segments]
        line_height = float(np.median(heights)) * 0.6 if heights else 15

        # Group into rows
        rows: List[List[TextSegment]] = []
        sorted_by_y = sorted(segments, key=lambda s: s.text_bbox[1])

        for seg in sorted_by_y:
            placed = False
            for row in rows:
                ref = row[0]
                cy = (seg.text_bbox[1] + seg.text_bbox[3]) / 2
                ref_cy = (ref.text_bbox[1] + ref.text_bbox[3]) / 2
                if abs(cy - ref_cy) <= line_height:
                    row.append(seg)
                    placed = True
                    break
            if not placed:
                rows.append([seg])

        # Sort segments within each row
        ordered: List[TextSegment] = []
        for row in rows:
            # Determine dominant script in this row
            rtl_count = sum(1 for s in row if s.script == "ar-rtl")
            dominant_rtl = rtl_count > len(row) / 2

            if dominant_rtl:
                row_sorted = sorted(row, key=lambda s: s.text_bbox[0], reverse=True)
            else:
                row_sorted = sorted(row, key=lambda s: s.text_bbox[0])

            ordered.extend(row_sorted)

        return ordered

    @staticmethod
    def _gpu_available() -> bool:
        try:
            import paddle
            return paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        except Exception:
            return False
