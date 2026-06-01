"""
preprocessing/processor.py — Enhanced preprocessing tuned for Algerian documents.
"""
import logging
from typing import Tuple
import cv2
import numpy as np

log = logging.getLogger(__name__)


class Preprocessor:
    def process(self, image: np.ndarray) -> np.ndarray:
        img = self._resize_for_ocr(image)
        img = self._deskew(img)
        img = self._enhance_contrast(img)
        img = self._denoise(img)
        return img

    def _resize_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """Ensure minimum resolution — PaddleOCR performs best at ~2000px wide."""
        h, w = image.shape[:2]
        target_w = 2000
        if w < target_w:
            scale = target_w / w
            new_w, new_h = int(w * scale), int(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        elif w > 3000:
            scale = 3000 / w
            image = cv2.resize(image, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        return image

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100,
                                minLineLength=image.shape[1]//4, maxLineGap=20)
        if lines is None:
            return image
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 != x1:
                a = np.degrees(np.arctan2(y2-y1, x2-x1))
                if abs(a) < 15:
                    angles.append(a)
        if not angles:
            return image
        angle = float(np.median(angles))
        if abs(angle) < 0.5:
            return image
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        return cv2.warpAffine(image, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """CLAHE on L channel — handles faded stamps and low-contrast areas."""
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)
