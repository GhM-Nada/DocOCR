"""schemas/response.py — Response models."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class OCRResponse(BaseModel):
    doc_type: str = Field(..., description="Detected document type.")
    confidence: float = Field(..., description="Mean OCR confidence score (0–1).")
    fields: Dict[str, Any] = Field(..., description="Extracted document fields.")
    raw_lines: List[str] = Field(default_factory=list, description="Raw OCR text lines.")

    model_config = {"json_schema_extra": {
        "examples": [{
            "doc_type": "id_card",
            "confidence": 0.87,
            "fields": {
                "full_name_ar": "حارك عبد العزيز",
                "full_name_fr": "HAREK ABDELAZIZ",
                "nin": "109670555131040009",
                "birth_date": "1967-12-25",
                "birth_place": "الجزائر",
                "gender": "ذكر",
                "expiry_date": "2026-12-11",
            },
            "raw_lines": ["بطاقة التعريف الوطني", "HAREK ABDELAZIZ", "..."]
        }]
    }}


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    error: Optional[str] = None


class DocTypesResponse(BaseModel):
    doc_types: Dict[str, List[str]]
