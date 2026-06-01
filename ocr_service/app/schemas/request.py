"""schemas/request.py — Request models."""
from typing import Optional
from pydantic import BaseModel, Field


class OCRRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded document image (JPEG, PNG, or PDF).")
    doc_type: Optional[str] = Field(
        None,
        description="Optional hint: id_card | birth_cert | residence_cert | driving_licence",
    )

    model_config = {"json_schema_extra": {
        "examples": [{
            "image": "<base64-encoded-image>",
            "doc_type": "id_card"
        }]
    }}
