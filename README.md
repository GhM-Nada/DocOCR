# Algerian Document OCR — Odoo 17 Module + Docker Stack

End-to-end OCR pipeline for Algerian government documents, integrated with Odoo 17 via a FastAPI microservice and Docker Compose.

## Supported Documents

| Document | Arabic | Detection |
|---|---|---|
| National ID Card | بطاقة التعريف الوطني | ✅ |
| Birth Certificate | شهادة الميلاد | ✅ |
| Residence Certificate | شهادة إقامة | ✅ |
| Driving Licence | رخصة السياقة | ✅ |

## Architecture

```
Odoo 17 (port 8069)
    │  HTTP POST /ocr  (base64 image + doc_type)
    ▼
FastAPI OCR Service (port 8000)
    ├── Stage 1: Preprocessing  (OpenCV — deskew, denoise, CLAHE)
    ├── Stage 2: Layout         (YOLOv8n ONNX — PubLayNet fine-tuned)
    ├── Stage 3: Segmentation   (PaddleOCR DBNet++ — text line detection)
    ├── Stage 4: Recognition    (PP-OCRv4 SVTRv2 Arabic + French, EasyOCR fallback)
    └── Stage 5: Reconstruction (field mapping, normalisation, JSON schema)
    │
    └── Structured JSON → Odoo res.partner auto-fill
PostgreSQL 15
```

## Quick Start

### 1. Clone and start (CPU mode)

```bash
git clone <repo-url> algerian-ocr
cd algerian-ocr
docker compose up --build
```

First startup downloads models (~2 GB). Wait for:
```
ocr-api | INFO | Pipeline ready
```

### 2. Enable GPU acceleration (optional)

```bash
# Install NVIDIA Container Toolkit first
sudo apt install nvidia-container-toolkit
sudo systemctl restart docker

docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

### 3. Install the Odoo module

1. Open http://localhost:8069
2. Activate developer mode: Settings → General Settings → Developer Tools
3. Go to Apps → Update Apps List
4. Search for "Algerian Document OCR" and click **Install**

### 4. Use the OCR feature

1. Open any contact (res.partner) form
2. Click the **Scan Document** smart button (🪪)
3. Upload a document scan (JPEG, PNG, or PDF)
4. Select the document type (or leave on Auto-detect)
5. Click **Scan Document**
6. Fields are automatically populated and logged in the chatter

## Project Structure

```
algerian_ocr_project/
├── docker-compose.yml              # Main Compose stack
├── docker-compose.gpu.yml          # GPU override
├── docker/
│   └── odoo.conf                   # Odoo server configuration
├── ocr_service/
│   ├── Dockerfile                  # Two-stage builder + runtime
│   ├── requirements.txt
│   ├── scripts/
│   │   └── download_models.py      # HuggingFace model download + ONNX export
│   └── app/
│       ├── main.py                 # FastAPI application
│       ├── pipeline.py             # Pipeline orchestrator
│       ├── preprocessing/
│       │   └── processor.py        # Stage 1: deskew, denoise, CLAHE
│       ├── layout/
│       │   └── detector.py         # Stage 2: YOLOv8n ONNX layout detection
│       ├── segmentation/
│       │   └── segmentor.py        # Stage 3: DBNet++ text line detection
│       ├── recognition/
│       │   └── recognizer.py       # Stage 4: Arabic + French OCR
│       ├── reconstruction/
│       │   └── reconstructor.py    # Stage 5: field extraction + normalisation
│       └── schemas/
│           ├── request.py
│           └── response.py
└── odoo_addon/
    └── algerian_ocr/
        ├── __manifest__.py
        ├── models/
        │   ├── res_partner_ocr.py  # res.partner extension
        │   └── ocr_result.py       # OCR history log
        ├── wizards/
        │   ├── ocr_upload_wizard.py
        │   └── ocr_upload_wizard_views.xml
        ├── views/
        │   └── res_partner_ocr_views.xml
        ├── security/
        │   └── ir.model.access.csv
        ├── data/
        │   └── ocr_config_data.xml
        └── static/src/
            ├── css/algerian_ocr.css
            └── js/ocr_widget.js
```

## API Reference

### POST /ocr

```bash
curl -X POST http://localhost:8000/ocr \
  -H "Content-Type: application/json" \
  -d '{
    "image": "<base64-encoded-image>",
    "doc_type": "id_card"
  }'
```

**Response:**
```json
{
  "doc_type": "id_card",
  "confidence": 0.87,
  "fields": {
    "full_name_ar": "حارك عبد العزيز",
    "full_name_fr": "HAREK ABDELAZIZ",
    "nin": "109670555131040009",
    "birth_date": "1967-12-25",
    "birth_place": "الجزائر",
    "gender": "ذكر",
    "expiry_date": "2026-12-11"
  },
  "raw_lines": ["..."]
}
```

### POST /ocr/upload (multipart)

```bash
curl -X POST http://localhost:8000/ocr/upload \
  -F "file=@scan.jpg" \
  -F "doc_type=id_card"
```

### GET /health

```bash
curl http://localhost:8000/health
# {"status":"ok","pipeline_ready":true}
```

## Running Tests

```bash
# OCR service unit tests
docker compose exec ocr-api pytest /app/tests/ -v

# Or locally
cd ocr_service && pip install -r requirements.txt
pytest tests/ -v
```

## Performance Targets

| Metric | CPU | GPU |
|---|---|---|
| Arabic CER | < 3% | < 3% |
| French CER | < 2% | < 2% |
| Field accuracy | > 92% | > 92% |
| Layout mAP@50 | > 0.80 | > 0.80 |
| Latency (A4 scan) | < 700 ms | < 100 ms |
| Docker image size | < 2.5 GB | < 2.5 GB |

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OCR_CONFIDENCE_THRESHOLD` | `0.65` | Min confidence before EasyOCR fallback |
| `OCR_MAX_WORKERS` | `2` | Uvicorn worker processes |
| `MODEL_DIR` | `/app/models` | ONNX model directory |
| `LOG_LEVEL` | `info` | Logging level |
| `CUDA_VISIBLE_DEVICES` | _(unset)_ | Set to `""` to force CPU even on GPU host |

## Fine-tuning the Layout Model

```bash
# 1. Annotate data with CVAT (export YOLO format)
# 2. Place dataset in ocr_service/datasets/algerian_docs/

cd ocr_service
python scripts/finetune_layout.py \
  --data datasets/algerian_docs/data.yaml \
  --epochs 50 \
  --imgsz 640
```

## Security Notes

- Only `base.group_user` and above can trigger OCR scans (enforced via Odoo groups)
- Every scan is logged in the chatter with user, timestamp, and fields modified
- Original document is stored as an `ir.attachment` linked to the partner record
- The OCR service runs as a non-root user inside the container
- Communication between Odoo and OCR service is on an internal Docker bridge network (not exposed externally)
