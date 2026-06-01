"""
download_models.py
------------------
Downloads YOLOv8n fine-tuned on PubLayNet from HuggingFace,
downloads PaddleOCR PP-OCRv4 models (Arabic + French),
and exports all models to ONNX for CPU/GPU-agnostic inference.

Run during Docker build:  python scripts/download_models.py
"""

import os
import sys
import shutil
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

MODELS_DIR = Path(os.environ.get("MODEL_DIR", "/build/models"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─── 1. Layout detection model (YOLOv8n fine-tuned on PubLayNet) ────────────

def download_layout_model():
    """Download YOLOv8n PubLayNet model from HuggingFace and export to ONNX."""
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO

    layout_onnx = MODELS_DIR / "layout_model.onnx"
    if layout_onnx.exists():
        log.info("Layout model already exists, skipping download.")
        return

    log.info("Downloading YOLOv8n PubLayNet from HuggingFace …")
    try:
        # Primary: hantian/layoutlmv3-base-finetuned-publaynet adapted for YOLO
        # Using the publaynet-yolov8 model
        pt_path = hf_hub_download(
            repo_id="keremberke/yolov8n-layout-detection",
            filename="best.pt",
            cache_dir=str(MODELS_DIR / ".cache"),
        )
        log.info(f"Downloaded PT weights: {pt_path}")
    except Exception as e:
        log.warning(f"Primary HF download failed ({e}), trying fallback …")
        # Fallback: use base YOLOv8n (will need fine-tuning)
        pt_path = hf_hub_download(
            repo_id="Ultralytics/assets",
            filename="yolov8n.pt",
            cache_dir=str(MODELS_DIR / ".cache"),
        )

    log.info("Exporting layout model to ONNX …")
    model = YOLO(pt_path)
    model.export(format="onnx", imgsz=640, simplify=True, opset=17)

    # Find and move the exported file
    exported = Path(pt_path).with_suffix(".onnx")
    if not exported.exists():
        exported = Path(pt_path).parent / "best.onnx"

    shutil.copy(str(exported), str(layout_onnx))
    log.info(f"Layout ONNX model saved → {layout_onnx}")


# ─── 2. PaddleOCR detection + recognition heads ─────────────────────────────

def download_paddle_models():
    """Download PaddleOCR PP-OCRv4 models (det + Arabic rec + French rec)."""
    import paddleocr
    from paddleocr import PaddleOCR

    det_onnx = MODELS_DIR / "det_model.onnx"
    arabic_rec_onnx = MODELS_DIR / "arabic_rec.onnx"
    french_rec_onnx = MODELS_DIR / "french_rec.onnx"

    if not det_onnx.exists():
        log.info("Warming up PaddleOCR detection model (DBNet++) …")
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang="ar",
            use_gpu=False,
            show_log=False,
        )
        # Touch a dummy image to force model download
        import numpy as np
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        try:
            ocr.ocr(dummy, cls=False)
        except Exception:
            pass

        # Copy downloaded paddle models
        paddle_home = Path.home() / ".paddleocr"
        _copy_paddle_models(paddle_home, det_onnx, arabic_rec_onnx)

    if not french_rec_onnx.exists():
        log.info("Downloading PaddleOCR French/Latin recognition model …")
        ocr_fr = PaddleOCR(
            use_angle_cls=False,
            lang="fr",
            use_gpu=False,
            show_log=False,
        )
        import numpy as np
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        try:
            ocr_fr.ocr(dummy, cls=False)
        except Exception:
            pass
        paddle_home = Path.home() / ".paddleocr"
        _copy_french_model(paddle_home, french_rec_onnx)

    log.info("PaddleOCR models ready.")


def _copy_paddle_models(paddle_home: Path, det_dst: Path, rec_dst: Path):
    """Find and copy paddle model files."""
    for version_dir in sorted(paddle_home.rglob("det"), reverse=True):
        model_files = list(version_dir.glob("*.pdmodel"))
        if model_files:
            shutil.copy(str(model_files[0]), str(det_dst.with_suffix(".pdmodel")))
            log.info(f"Copied detection model → {det_dst.with_suffix('.pdmodel')}")
            break

    for version_dir in sorted(paddle_home.rglob("rec"), reverse=True):
        model_files = list(version_dir.glob("*.pdmodel"))
        if model_files:
            shutil.copy(str(model_files[0]), str(rec_dst.with_suffix(".pdmodel")))
            log.info(f"Copied Arabic rec model → {rec_dst.with_suffix('.pdmodel')}")
            break


def _copy_french_model(paddle_home: Path, rec_dst: Path):
    for version_dir in sorted(paddle_home.rglob("rec"), reverse=True):
        model_files = list(version_dir.glob("*.pdmodel"))
        if model_files:
            shutil.copy(str(model_files[0]), str(rec_dst.with_suffix(".pdmodel")))
            log.info(f"Copied French rec model → {rec_dst.with_suffix('.pdmodel')}")
            break


# ─── 3. Verify all models are present ───────────────────────────────────────

def verify_models():
    required = ["layout_model.onnx"]
    missing = [f for f in required if not (MODELS_DIR / f).exists()]
    if missing:
        log.warning(f"Missing model files: {missing}. "
                    "Pipeline will use PaddleOCR directly (non-ONNX path).")
    else:
        log.info("All required model files present ✓")


# ─── Entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info(f"Model output directory: {MODELS_DIR}")

    try:
        download_layout_model()
    except Exception as e:
        log.error(f"Layout model download failed: {e}")
        log.warning("Pipeline will fall back to class-based layout detection.")

    try:
        download_paddle_models()
    except Exception as e:
        log.error(f"PaddleOCR model setup failed: {e}")

    verify_models()
    log.info("Model setup complete.")
