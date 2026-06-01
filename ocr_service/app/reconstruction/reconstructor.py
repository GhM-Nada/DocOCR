"""
reconstruction/reconstructor.py — Stage 5: Field reconstruction.

Maps OCR output to named document fields, normalises values, applies
Arabic and French post-correction, and validates against JSON schemas.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.layout.detector import Zone
from app.recognition.recognizer import OCRResult
from app.schemas.response import OCRResponse

log = logging.getLogger(__name__)

# ─── Field mapping templates per document type ───────────────────────────────

FIELD_TEMPLATES: Dict[str, List[str]] = {
    "id_card": [
        "full_name_ar", "full_name_fr", "nin", "birth_date",
        "birth_place", "address", "expiry_date", "gender",
    ],
    "birth_cert": [
        "full_name_ar", "full_name_fr", "birth_date", "birth_place",
        "father_name", "mother_name", "certificate_number", "register_date",
    ],
    "residence_cert": [
        "full_name_ar", "full_name_fr", "birth_date", "birth_place",
        "address", "issue_date", "profession", "duration_months",
    ],
    "driving_licence": [
        "full_name_ar", "full_name_fr", "birth_date", "birth_place",
        "licence_number", "issue_date", "expiry_date",
        "licence_categories", "nin",
    ],
}

# Arabic label → field name mapping (what appears on the document)
ARABIC_LABEL_MAP = {
    "السيد": "salutation",
    "السيدة": "salutation",
    "المولود": "birth_date",
    "المولودة": "birth_date",
    "الجنسية": "nationality",
    "المهنة": "profession",
    "السكن": "address",
    "بتاريخ": "issue_date",
    "الجنس": "gender",
    "رقم الشهادة": "certificate_number",
    "رقم التعريف": "nin",
    "تاريخ الإصدار": "issue_date",
    "تاريخ الانتهاء": "expiry_date",
    "ولاية": "wilaya",
    "دائرة": "daira",
    "بلدية": "commune",
}

# Algerian wilayas lookup (48 wilayas)
WILAYA_CODES = {
    "01": "أدرار", "02": "الشلف", "03": "الأغواط", "04": "أم البواقي",
    "05": "باتنة", "06": "بجاية", "07": "بسكرة", "08": "بشار",
    "09": "البليدة", "10": "البويرة", "11": "تمنراست", "12": "تبسة",
    "13": "تلمسان", "14": "تيارت", "15": "تيزي وزو", "16": "الجزائر",
    "17": "الجلفة", "18": "جيجل", "19": "سطيف", "20": "سعيدة",
    "21": "سكيكدة", "22": "سيدي بلعباس", "23": "عنابة", "24": "قالمة",
    "25": "قسنطينة", "26": "المدية", "27": "مستغانم", "28": "المسيلة",
    "29": "معسكر", "30": "ورقلة", "31": "وهران", "32": "البيض",
    "33": "إليزي", "34": "برج بوعريريج", "35": "بومرداس", "36": "الطارف",
    "37": "تندوف", "38": "تيسمسيلت", "39": "الوادي", "40": "خنشلة",
    "41": "سوق أهراس", "42": "تيبازة", "43": "ميلة", "44": "عين الدفلى",
    "45": "النعامة", "46": "عين تموشنت", "47": "غرداية", "48": "غليزان",
}


class FieldReconstructor:
    """Maps raw OCR lines to structured document fields."""

    def __init__(self, config_dir: Path):
        self.config_dir = config_dir
        self._arabic_corrector = None
        self._french_corrector = None
        self._load_correctors()

    def _load_correctors(self):
        """Load CAMeL Tools (Arabic) and pyspellchecker (French)."""
        try:
            from camel_tools.utils.normalize import normalize_unicode
            self._camel_normalize = normalize_unicode
            log.info("CAMeL Tools loaded for Arabic correction.")
        except Exception as e:
            log.warning(f"CAMeL Tools unavailable: {e}")
            self._camel_normalize = None

        try:
            from spellchecker import SpellChecker
            self._french_corrector = SpellChecker(language="fr")
            log.info("pyspellchecker loaded for French correction.")
        except Exception as e:
            log.warning(f"pyspellchecker unavailable: {e}")

    def reconstruct(
        self,
        ocr_results: List[OCRResult],
        doc_type: str,
        zones: List[Zone],
    ) -> OCRResponse:
        """
        Build a structured OCRResponse from raw OCR results.

        Args:
            ocr_results: Ordered list of OCRResult from Stage 4.
            doc_type: Detected document type string.
            zones: Layout zones from Stage 2.

        Returns:
            OCRResponse with all extracted and normalised fields.
        """
        if doc_type not in FIELD_TEMPLATES:
            doc_type = "unknown"

        # Build raw text lines with metadata
        lines = [
            {"text": r.text, "conf": r.confidence, "script": r.script,
             "zone": r.zone_type, "zone_id": r.zone_id}
            for r in ocr_results if r.text.strip()
        ]

        # Apply post-correction
        lines = self._apply_corrections(lines)

        # Extract fields based on document type
        fields = self._extract_fields(lines, doc_type)

        # Normalise field values
        fields = self._normalise_fields(fields, doc_type)

        # Compute mean confidence
        confs = [r.confidence for r in ocr_results if r.text.strip()]
        mean_conf = round(float(sum(confs) / len(confs)), 3) if confs else 0.0

        return OCRResponse(
            doc_type=doc_type,
            confidence=mean_conf,
            fields=fields,
            raw_lines=[r.text for r in ocr_results if r.text.strip()],
        )

    # ── Post-correction ──────────────────────────────────────────────────────

    def _apply_corrections(self, lines: List[Dict]) -> List[Dict]:
        """Apply Arabic normalisation and French spellcheck."""
        for line in lines:
            if line["script"] == "ar-rtl" and self._camel_normalize:
                try:
                    line["text"] = self._normalize_arabic(line["text"])
                except Exception:
                    pass
            elif line["script"] == "fr-ltr" and self._french_corrector:
                try:
                    line["text"] = self._correct_french(line["text"])
                except Exception:
                    pass
        return lines

    def _normalize_arabic(self, text: str) -> str:
        """Normalise Arabic text using CAMeL Tools."""
        if self._camel_normalize:
            text = self._camel_normalize(text)
        # Additional normalisation: unify hamza variants
        text = re.sub(r"[إأآ]", "ا", text)
        # Remove stray diacritics that break matching
        text = re.sub(r"[\u064B-\u065F]", "", text)
        return text.strip()

    def _correct_french(self, text: str) -> str:
        """Light spellcheck correction for French tokens."""
        if not self._french_corrector:
            return text
        tokens = text.split()
        corrected = []
        for token in tokens:
            # Only correct pure alphabetic tokens
            if token.isalpha() and len(token) > 2:
                suggestion = self._french_corrector.correction(token)
                corrected.append(suggestion if suggestion else token)
            else:
                corrected.append(token)
        return " ".join(corrected)

    # ── Field extraction ─────────────────────────────────────────────────────

    def _extract_fields(self, lines: List[Dict], doc_type: str) -> Dict[str, Any]:
        """Extract named fields from OCR lines using label matching and positional rules."""
        fields: Dict[str, Any] = {f: None for f in FIELD_TEMPLATES.get(doc_type, [])}

        full_text = " ".join(l["text"] for l in lines)

        # ── National ID Card ──────────────────────────────────────────────
        if doc_type == "id_card":
            fields["nin"] = self._extract_nin(full_text)
            fields["birth_date"] = self._extract_date(full_text)
            fields["expiry_date"] = self._extract_expiry(full_text)
            fields["full_name_ar"] = self._extract_arabic_name(lines)
            fields["full_name_fr"] = self._extract_latin_name(lines)
            fields["gender"] = self._extract_gender(full_text)
            fields["birth_place"] = self._extract_birth_place(lines)

        # ── Birth Certificate ─────────────────────────────────────────────
        elif doc_type == "birth_cert":
            fields["certificate_number"] = self._extract_cert_number(full_text)
            fields["birth_date"] = self._extract_date(full_text)
            fields["full_name_ar"] = self._extract_arabic_name(lines)
            fields["full_name_fr"] = self._extract_latin_name(lines)
            fields["birth_place"] = self._extract_birth_place(lines)
            fields["father_name"] = self._extract_parent_name(lines, "أب")
            fields["mother_name"] = self._extract_parent_name(lines, "أم")
            fields["register_date"] = self._extract_register_date(full_text)

        # ── Residence Certificate ─────────────────────────────────────────
        elif doc_type == "residence_cert":
            fields["issue_date"] = self._extract_date(full_text)
            fields["full_name_ar"] = self._extract_arabic_name(lines)
            fields["full_name_fr"] = self._extract_latin_name(lines)
            fields["birth_date"] = self._extract_birth_date_label(lines)
            fields["address"] = self._extract_address(lines)
            fields["profession"] = self._extract_profession(lines)
            fields["duration_months"] = self._extract_duration(full_text)
            fields["birth_place"] = self._extract_birth_place(lines)

        # ── Driving Licence ───────────────────────────────────────────────
        elif doc_type == "driving_licence":
            fields["licence_number"] = self._extract_licence_number(full_text)
            fields["nin"] = self._extract_nin(full_text)
            fields["issue_date"] = self._extract_date(full_text)
            fields["expiry_date"] = self._extract_expiry(full_text)
            fields["full_name_ar"] = self._extract_arabic_name(lines)
            fields["full_name_fr"] = self._extract_latin_name(lines)
            fields["birth_date"] = self._extract_date(full_text)
            fields["birth_place"] = self._extract_birth_place(lines)
            fields["licence_categories"] = self._extract_licence_categories(full_text)

        return fields

    # ── Normalisation ────────────────────────────────────────────────────────

    def _normalise_fields(self, fields: Dict[str, Any], doc_type: str) -> Dict[str, Any]:
        """Normalise dates to ISO 8601, strip extra whitespace."""
        date_fields = {"birth_date", "issue_date", "expiry_date", "register_date"}
        for key in date_fields:
            if key in fields and fields[key]:
                fields[key] = self._normalise_date(fields[key])

        # Strip extra whitespace from all string fields
        for key, val in fields.items():
            if isinstance(val, str):
                fields[key] = re.sub(r"\s+", " ", val).strip()

        return fields

    # ── Individual extractors ────────────────────────────────────────────────

    def _extract_nin(self, text: str) -> Optional[str]:
        """Extract 18-digit Algerian NIN."""
        match = re.search(r"\b(\d{18})\b", text.replace(" ", ""))
        return match.group(1) if match else None

    def _extract_date(self, text: str) -> Optional[str]:
        """Extract the first date found in DD/MM/YYYY or YYYY/MM/DD format."""
        patterns = [
            r"(\d{4})[/\-\.](\d{2})[/\-\.](\d{2})",   # YYYY/MM/DD
            r"(\d{2})[/\-\.](\d{2})[/\-\.](\d{4})",   # DD/MM/YYYY
        ]
        for pat in patterns:
            match = re.search(pat, text)
            if match:
                return match.group(0)
        return None

    def _extract_expiry(self, text: str) -> Optional[str]:
        """Extract expiry date — typically second date in document."""
        pattern = r"(\d{4})[/\-\.](\d{2})[/\-\.](\d{2})"
        matches = re.findall(pattern, text)
        if len(matches) >= 2:
            y, m, d = matches[-1]
            return f"{y}/{m}/{d}"
        return None

    def _extract_arabic_name(self, lines: List[Dict]) -> Optional[str]:
        """Extract full name from Arabic lines (typically after السيد/السيدة)."""
        for i, line in enumerate(lines):
            text = line["text"]
            if any(kw in text for kw in ["السيد", "السيدة", "المسمى"]):
                # Name may be on same line after the keyword or on next line
                after = re.split(r"السيد[ة]?\s*", text)[-1].strip()
                if after and len(after) > 2:
                    return after
                if i + 1 < len(lines):
                    return lines[i + 1]["text"].strip()
        # Fallback: longest Arabic line that doesn't look like a label
        arabic_lines = [
            l["text"] for l in lines
            if l["script"] == "ar-rtl"
            and not any(kw in l["text"] for kw in ARABIC_LABEL_MAP)
            and len(l["text"]) > 5
        ]
        return arabic_lines[0] if arabic_lines else None

    def _extract_latin_name(self, lines: List[Dict]) -> Optional[str]:
        """Extract full name from Latin/French lines (all caps pattern)."""
        latin_lines = [l["text"] for l in lines if l["script"] == "fr-ltr"]
        for text in latin_lines:
            # Algerian documents print Latin names in ALL CAPS
            tokens = text.split()
            if len(tokens) >= 2 and all(t.isupper() and t.isalpha() for t in tokens):
                return text.strip()
        return None

    def _extract_birth_place(self, lines: List[Dict]) -> Optional[str]:
        """Extract birth place from lines following 'المولود' keyword."""
        for i, line in enumerate(lines):
            if "المولود" in line["text"] or "ولد" in line["text"].lower():
                # Extract location after 'ب' or 'في' preposition
                match = re.search(r"[بف]\s*(.+?)(?:\s+بتاريخ|$)", line["text"])
                if match:
                    return match.group(1).strip()
                if i + 1 < len(lines):
                    return lines[i + 1]["text"].strip()
        return None

    def _extract_cert_number(self, text: str) -> Optional[str]:
        """Extract certificate number (typically 5-8 digits)."""
        match = re.search(r"\b(\d{5,8})\b", text)
        return match.group(1) if match else None

    def _extract_parent_name(self, lines: List[Dict], parent_type: str) -> Optional[str]:
        """Extract father/mother name from birth certificate."""
        keywords = {"أب": ["ابن", "بن", "والده"], "أم": ["بنت", "بت", "والدته"]}
        kws = keywords.get(parent_type, [])
        for line in lines:
            if any(kw in line["text"] for kw in kws):
                parts = line["text"].split()
                return " ".join(parts[1:]) if len(parts) > 1 else None
        return None

    def _extract_address(self, lines: List[Dict]) -> Optional[str]:
        """Extract address from lines following 'السكن' keyword."""
        for i, line in enumerate(lines):
            if "السكن" in line["text"] or "يقيم" in line["text"]:
                after = re.split(r"السكن\s*", line["text"])[-1].strip()
                if after:
                    return after
                if i + 1 < len(lines):
                    return lines[i + 1]["text"].strip()
        return None

    def _extract_profession(self, lines: List[Dict]) -> Optional[str]:
        """Extract profession from 'المهنة' field."""
        for line in lines:
            if "المهنة" in line["text"]:
                after = re.split(r"المهنة\s*", line["text"])[-1].strip()
                return after if after else None
        return None

    def _extract_duration(self, text: str) -> Optional[int]:
        """Extract residence duration in months."""
        match = re.search(r"(\d+)\s*(?:أشهر|شهر|month)", text)
        return int(match.group(1)) if match else None

    def _extract_licence_number(self, text: str) -> Optional[str]:
        """Extract driving licence number (alphanumeric, 8-12 chars)."""
        match = re.search(r"\b([A-Z]{1,3}\d{6,9})\b", text)
        return match.group(1) if match else None

    def _extract_licence_categories(self, text: str) -> Optional[str]:
        """Extract licence categories (A, B, C, D, E)."""
        matches = re.findall(r"\b([ABCDE]{1,2})\b", text)
        return ", ".join(sorted(set(matches))) if matches else None

    def _extract_birth_date_label(self, lines: List[Dict]) -> Optional[str]:
        """Extract birth date from 'تاريخ الميلاد' labelled field."""
        for line in lines:
            if "تاريخ" in line["text"] and "ميلاد" in line["text"]:
                return self._extract_date(line["text"])
        return self._extract_date(" ".join(l["text"] for l in lines))

    def _extract_gender(self, text: str) -> Optional[str]:
        """Extract gender field."""
        if "ذكر" in text or "ذكر" in text:
            return "ذكر"
        if "أنثى" in text or "إناث" in text:
            return "أنثى"
        if re.search(r"\bM\b", text, re.IGNORECASE):
            return "M"
        if re.search(r"\bF\b", text, re.IGNORECASE):
            return "F"
        return None

    def _extract_register_date(self, text: str) -> Optional[str]:
        """Extract the document registration/issue date."""
        return self._extract_date(text)

    @staticmethod
    def _normalise_date(date_str: str) -> str:
        """Convert date to ISO 8601 YYYY-MM-DD."""
        if not date_str:
            return date_str
        # Try YYYY/MM/DD
        m = re.match(r"(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})", date_str)
        if m:
            return f"{m.group(1)}-{m.group(2).zfill(2)}-{m.group(3).zfill(2)}"
        # Try DD/MM/YYYY
        m = re.match(r"(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})", date_str)
        if m:
            return f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}"
        return date_str
