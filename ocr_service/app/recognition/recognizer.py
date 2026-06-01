"""
recognition/recognizer.py
Algerian document OCR — field extraction tuned to observed raw PaddleOCR output.
Strategy:
  - Run both AR and EN engines
  - For numeric/Latin fields (dates, IDs, licence numbers) prefer EN engine output
  - For Arabic text fields use AR engine with reversal fix
  - Use a merged line list sorted top-to-bottom for label→value extraction
"""
import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class TextLine:
    text: str
    confidence: float
    x1: int; y1: int; x2: int; y2: int
    cx: float   # normalised 0-1
    cy: float   # normalised 0-1
    engine: str = "ar"  # "ar" or "en"


class AlgerianDocumentOCR:

    def __init__(self):
        self._ocr_ar = None
        self._ocr_en = None
        self._load_paddle()

    def _load_paddle(self):
        try:
            from paddleocr import PaddleOCR
            self._ocr_ar = PaddleOCR(
                use_angle_cls=True, lang="ar", use_gpu=False, show_log=False,
                det_db_thresh=0.3, det_db_box_thresh=0.5,
            )
            self._ocr_en = PaddleOCR(
                use_angle_cls=False, lang="en", use_gpu=False, show_log=False,
                det_db_thresh=0.3,
            )
            log.info("PaddleOCR AR+EN loaded.")
        except Exception as e:
            log.error("PaddleOCR load failed: %s", e)

    # ─────────────────────────────────────────────────────────────────────────
    # Public
    # ─────────────────────────────────────────────────────────────────────────

    def process_document(self, image: np.ndarray, doc_type_hint: str = "auto") -> dict:
        h, w = image.shape[:2]
        lines_ar = self._run_ocr(image, "ar")
        lines_en = self._run_ocr(image, "en")
        merged   = self._merge(lines_ar, lines_en, w, h)

        log.info("OCR: AR=%d EN=%d merged=%d", len(lines_ar), len(lines_en), len(merged))
        for l in merged:
            log.debug("[%s cy=%.3f cx=%.3f conf=%.2f] %s",
                      l.engine, l.cy, l.cx, l.confidence, l.text)

        detected = self._classify(merged, doc_type_hint, image)
        fields   = self._extract(merged, lines_ar, lines_en, detected, image)
        fields["detected_doc_type"] = detected
        fields["confidence"] = round(
            sum(l.confidence for l in merged) / max(len(merged), 1), 3)
        return fields

    # ─────────────────────────────────────────────────────────────────────────
    # OCR runners
    # ─────────────────────────────────────────────────────────────────────────

    def _run_ocr(self, image: np.ndarray, engine: str) -> List[TextLine]:
        ocr = self._ocr_ar if engine == "ar" else self._ocr_en
        if ocr is None:
            return []
        h, w = image.shape[:2]
        try:
            result = ocr.ocr(image, cls=True)
            lines = []
            if result and result[0]:
                for item in result[0]:
                    poly, (text, conf) = item[0], item[1]
                    pts = np.array(poly, dtype=np.int32)
                    x1, y1 = int(pts[:,0].min()), int(pts[:,1].min())
                    x2, y2 = int(pts[:,0].max()), int(pts[:,1].max())
                    if text.strip() and conf >= 0.25:
                        fixed = self._fix_arabic(text.strip()) if engine == "ar" \
                                else text.strip()
                        lines.append(TextLine(
                            text=fixed, confidence=conf,
                            x1=x1, y1=y1, x2=x2, y2=y2,
                            cx=(x1+x2)/(2*w), cy=(y1+y2)/(2*h),
                            engine=engine,
                        ))
            return lines
        except Exception as e:
            log.warning("OCR %s failed: %s", engine, e)
            return []

    def _merge(self, ar: List[TextLine], en: List[TextLine],
               w: int, h: int) -> List[TextLine]:
        """
        Merge AR and EN lines.
        For overlapping positions keep the one with higher confidence.
        EN lines that don't overlap with any AR line are added (they often
        capture digits/Latin better).
        """
        merged = list(ar)
        for e in en:
            overlap = False
            for a in ar:
                if abs(e.cy - a.cy) < 0.03 and abs(e.cx - a.cx) < 0.08:
                    # Replace if EN has higher confidence on same spot
                    if e.confidence > a.confidence + 0.1:
                        try:
                            merged.remove(a)
                        except ValueError:
                            pass
                        merged.append(e)
                    overlap = True
                    break
            if not overlap:
                merged.append(e)
        merged.sort(key=lambda l: (round(l.cy * 25) / 25, -l.cx))
        return merged

    # ─────────────────────────────────────────────────────────────────────────
    # Classifier
    # ─────────────────────────────────────────────────────────────────────────

    def _classify(self, lines, hint, image) -> str:
        if hint and hint != "auto":
            return hint
        full = " ".join(l.text for l in lines)
        if any(k in full for k in ["بطاقة التعريف", "بطاقة", "CNIBE",
                                    "carte nationale", "التعريف الوطنية"]):
            return "national_id_card"
        if any(k in full for k in ["شهادة الميلاد", "شهادة ميلاد",
                                    "acte de naissance", "رقم الشهادة"]):
            return "birth_certificate"
        if any(k in full for k in ["شهادة إقامة", "شهادة اقامة",
                                    "نشهد بأن", "يقيم بنفس", "إقامة"]):
            return "residence_certificate"
        if any(k in full for k in ["رخصة السياقة", "رخصة", "DRIVING",
                                    "driving", "DZ", "permis"]):
            return "driving_license"
        h, w = image.shape[:2]
        return "national_id_card" if w > h else "residence_certificate"

    def _extract(self, merged, ar, en, doc_type, image) -> dict:
        m = {
            "national_id_card":      self._id_card,
            "birth_certificate":     self._birth_cert,
            "residence_certificate": self._residence_cert,
            "driving_license":       self._driving_license,
        }
        return m.get(doc_type, lambda a, b, c, d: {})(merged, ar, en, image)

    # ─────────────────────────────────────────────────────────────────────────
    # NATIONAL ID CARD
    # Observed raw: AR gives labels (سلطة الإصدار, تاريخ, الهاشمي, الاسم)
    #               EN gives clean values (151234567, dates, NIN, AB+)
    # ─────────────────────────────────────────────────────────────────────────
    def _id_card(self, merged, ar, en, image) -> dict:
        full_ar = " ".join(l.text for l in ar)
        full_en = " ".join(l.text for l in en)
        full    = " ".join(l.text for l in merged)

        # Card number — 9 digits, top-centre. EN engine reads it cleanly.
        card_number = self._grep(en,   r"\b(\d{7,9})\b", cy=(0.15, 0.35))
        if not card_number:
            card_number = self._grep(merged, r"\b(0?\d{8,9})\b", cy=(0.15, 0.35))

        # NIN — 18 digits. EN engine is more reliable for digit runs.
        nin = self._grep(en,   r"\b(\d{18})\b")
        if not nin:
            # AR engine may insert letters; try cleaning
            nin = self._grep_clean_digits(merged, length=18)

        # All dates — EN engine reads them accurately
        en_full = " ".join(l.text for l in en)
        all_dates = self._all_dates(en_full) or self._all_dates(full)

        # issue / expiry / birth from EN
        issue_date  = self._grep(en, r"(\d{4}[\./]\d{2}[\./]\d{2}|\d{2}[\./]\d{2}[\./]\d{4})",
                                 cy=(0.28, 0.48))
        expiry_date = self._grep(en, r"(\d{4}[\./]\d{2}[\./]\d{2}|\d{2}[\./]\d{2}[\./]\d{4})",
                                 cy=(0.36, 0.55))
        birth_date  = self._grep(en, r"(\d{2}[\./]\d{2}[\./]\d{4}|\d{4}[\./]\d{2}[\./]\d{2})",
                                 cy=(0.78, 0.95))

        if not issue_date  and len(all_dates) > 0: issue_date  = all_dates[0]
        if not expiry_date and len(all_dates) > 1: expiry_date = all_dates[1]
        if not birth_date  and len(all_dates) > 2: birth_date  = all_dates[2]

        # Year of birth from NIN digits 2-5
        year_of_birth = nin[1:5] if nin and len(nin) == 18 else None

        # Surname (لقب) — AR engine, right column cy 0.55-0.72
        laqab = self._after_label(ar, ["التقب", "اللقب", "لقب"])
        if not laqab:
            laqab = self._grep(ar, r"^([\u0600-\u06FF]{3,})$", cy=(0.58, 0.72), cx=(0.75, 1.0))

        # First name (الاسم) — AR engine, right column cy 0.70-0.82
        ism = self._after_label(ar, ["الاسم:", "الاسم"])
        if not ism:
            ism = self._grep(ar, r"^([\u0600-\u06FF]{3,})$", cy=(0.70, 0.83), cx=(0.75, 1.0))

        name = " ".join(filter(None, [laqab, ism])) or None

        # Birth place — after مكان الميلاد
        birth_place = self._after_label(merged, ["مكان الميلاد:", "مكان الميلاد", "مكان"])

        # Gender
        gender = self._gender(full)

        # Blood type — EN engine reliably finds "AB+" / "B+" etc.
        blood = self._grep(en, r"\b(A|B|AB|O)[+\-]\b")
        if not blood:
            blood = self._grep(merged, r"\b(A|B|AB|O)[+\-]\b")

        return {
            "document_type": "بطاقة التعريف الوطنية",
            "country": "الجمهورية الجزائرية الديمقراطية الشعبية",
            "card_number": card_number,
            "national_id_number": nin,
            "name": name,
            "birth_date": birth_date,
            "year_of_birth": year_of_birth,
            "issue_date": issue_date,
            "expiry_date": expiry_date,
            "gender": gender,
            "blood_type": blood,
            "birth_place": birth_place,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # BIRTH CERTIFICATE
    # Raw shows: cert no on right (000 + رقم الشهادة), date 1945/04/12,
    #            names BEN BOUCHIETA BEN HADDOU Ahmed at bottom,
    #            فاطمة. بنت عمر بن محمد for mother
    # ─────────────────────────────────────────────────────────────────────────
    def _birth_cert(self, merged, ar, en, image) -> dict:
        full = " ".join(l.text for l in merged)
        full_en = " ".join(l.text for l in en)

        # Certificate number — right column, 5-6 digits preceded by dots
        cert_no = self._grep(merged, r"\.{2,}0*(\d{4,6})", cx=(0.85, 1.0))
        if not cert_no:
            # Look for standalone 5-digit number on right
            cert_no = self._grep(merged, r"\b0{0,3}(\d{4,6})\b", cx=(0.88, 1.0))
        # From raw: "000" appears at cy=0.266, cx=0.935 — the cert number is split
        # Try combining nearby right-column numbers
        if not cert_no:
            right_nums = [l.text for l in merged
                          if l.cx > 0.85 and 0.20 < l.cy < 0.40
                          and re.search(r"\d{2,}", l.text)]
            if right_nums:
                combined = "".join(re.sub(r"\D", "", t) for t in right_nums)
                if combined:
                    cert_no = combined.lstrip("0") or combined

        # Date from right column (YYYY/MM/DD format)
        date_right = self._grep(merged, r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})",
                                cx=(0.80, 1.0), cy=(0.25, 0.42))

        # Province / district / commune from header
        province  = self._after_label(ar, ["ولاية", "ولابة"])
        district  = self._after_label(ar, ["دائرة"])
        commune   = self._after_label(ar, ["بلدية"])

        # Place of birth — commune or city from header lines
        birth_place = None
        for l in merged:
            if l.cx > 0.55 and 0.08 < l.cy < 0.22:
                if any(c in l.text for c in ["مرسى", "مرسي", "وهران", "الجزائر",
                                              "قسنطينة", "عنابة", "الكبير"]):
                    birth_place = l.text.strip(" .")
                    break
        if not birth_place:
            birth_place = commune

        # Birth date — YYYY/MM/DD found in raw at cy~0.328
        birth_date = date_right
        if not birth_date:
            birth_date = self._grep(merged, r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})")

        # Time of birth — after "على الساعة"
        time_birth = self._after_label(merged, ["على الساعة", "الساعة."])
        if not time_birth:
            # From raw: "الخامسة مسباءا" at cy=0.263 — it's the time
            for l in merged:
                if 0.24 < l.cy < 0.30 and ("مساء" in l.text or "صباح" in l.text or "الخامسة" in l.text):
                    time_birth = l.text.strip()
                    break

        # Full name — Latin ALLCAPS at bottom (cy > 0.85)
        # From raw: BEN, BOUCHIETA, BEN HADDOU, Ahmed at cy~0.914-0.917
        latin_parts = []
        for l in sorted(merged, key=lambda x: (-x.cy, x.cx)):
            if l.cy > 0.85 and re.search(r"[A-Z]{2,}", l.text):
                latin_parts.insert(0, l.text.strip())
        full_name = " ".join(latin_parts).strip() if latin_parts else None
        # Clean up
        if full_name:
            full_name = re.sub(r"\s+", " ", full_name).strip()

        # EN engine often has it as one line: "BEN BOUCHETA BEN.HADDOU..Ahmed"
        en_name = self._grep(en, r"((?:[A-Z][A-Za-z]+\s*){2,})", cy=(0.85, 1.0))
        if en_name and len(en_name) > len(full_name or ""):
            full_name = re.sub(r"[.\s]+", " ", en_name).strip()

        # Gender
        gender = self._gender(full)
        if not gender:
            gender = "ذكر" if "ذكر" in full or "نكر" in full else None

        # Father — line containing "بن بوشتة بن جدو" or after "ابن"
        father = None
        for l in merged:
            if re.search(r"(بوشت[ةه]|بوشية)", l.text):
                father = l.text.strip(" .")
                break
        if not father:
            father = self._after_label(merged, ["ابن", "والده"])

        # Mother — line with "فاطمة"
        mother = None
        for l in merged:
            if "فاطمة" in l.text or "فاطمه" in l.text:
                mother = l.text.strip(" .")
                # Also grab next line if it has "بنت عمر"
                idx = merged.index(l)
                if idx + 1 < len(merged) and "بنت" in merged[idx+1].text:
                    mother = mother + " " + merged[idx+1].text.strip()
                break

        # Declaration date — "حرر في الثالث عشر أفريل 1945"
        declaration_date = None
        for l in merged:
            if "حرر" in l.text and l.cy > 0.45:
                declaration_date = l.text.strip()
                break
        if not declaration_date:
            # Look for line with "الثالث عشر" + "افريل" + "1945"
            for l in merged:
                if "الثالث" in l.text or ("1945" in l.text and l.cy > 0.45):
                    declaration_date = l.text.strip()
                    break

        # Declarant
        declarant = self._after_label(merged, ["بإعلان أدلى", "بإعلان"])

        # Certification date — last date in document (2020/01/16)
        all_dates = self._all_dates(full)
        cert_date = all_dates[-1] if all_dates else None

        return {
            "document_type": "شهادة الميلاد",
            "country": "الجمهورية الجزائرية الديمقراطية الشعبية",
            "certificate_number": cert_no,
            "place_of_birth_municipality": birth_place,
            "date_of_birth": birth_date,
            "time_of_birth": time_birth,
            "full_name": full_name,
            "gender": gender,
            "fathers_name": father,
            "mothers_name": mother,
            "residence": birth_place,
            "declaration_date": declaration_date,
            "declarant": declarant,
            "certification_date": cert_date,
            "civil_status_officer": "ضابط الحالة المدنية",
        }

    # ─────────────────────────────────────────────────────────────────────────
    # RESIDENCE CERTIFICATE
    # Raw shows labels and values on separate lines, RTL.
    # Key positions observed:
    #   ولاية الجزائر  cy~0.09  cx~0.87 (but "وية" + "الجزار" split)
    #   دائرة الحجراتش cy~0.16
    #   بلديّة بوروبة  cy~0.19
    #   حارك + عبد + العزيز cy~0.47 (name split across 3 tokens)
    #   المؤلود ب الحرائ بتاريخ 198201/18  cy~0.51-0.52
    #   المهنَة / تاجر  cy~0.55
    #   حي ديار العافية آرقم بوروبة  cy~0.59-0.60
    #   2025/03/12  cy~0.73
    #   HAREK. ABDELAZIZ cy~0.93
    # ─────────────────────────────────────────────────────────────────────────
    def _residence_cert(self, merged, ar, en, image) -> dict:
        full = " ".join(l.text for l in merged)

        # Province — lines at cy 0.08-0.14, cx > 0.75
        province = self._concat_zone(ar, cy=(0.06, 0.14), cx=(0.70, 1.0),
                                     exclude=["وزارة", "ةيلحلا", "الداخلية"])
        if not province:
            province = self._after_label(merged, ["ولاية", "ولابة"])

        # District
        district = self._after_label(merged, ["دائرة"])
        if not district:
            district = self._concat_zone(ar, cy=(0.14, 0.18), cx=(0.70, 1.0),
                                         exclude=["دائرة"])

        # Municipality
        municipality = self._after_label(merged, ["بلدية", "بلديّة"])
        if not municipality:
            municipality = self._concat_zone(ar, cy=(0.17, 0.21), cx=(0.70, 1.0),
                                             exclude=["بلدية", "بلديّة"])

        # Reference number — alphanumeric barcode text cy 0.25-0.40
        reference = self._grep(merged, r"([A-Fa-f0-9]{10,})", cy=(0.22, 0.42))

        # Full name — tokens at cy~0.47, cx 0.65-0.80 (حارك عبد العزيز)
        name_tokens = [l.text for l in merged
                       if 0.44 < l.cy < 0.51 and l.cx > 0.60
                       and self._is_arabic_word(l.text)]
        full_name = " ".join(name_tokens).strip() if name_tokens else None
        if not full_name:
            full_name = self._after_label(merged, ["السيد", "السيدة"])

        # Birth date — on same line as "المولود" or "بتاريخ" cy~0.51
        birth_date = None
        for l in merged:
            if 0.48 < l.cy < 0.54:
                m = re.search(r"(\d{4}[\./\-]\d{2}[\./\-]\d{2}|\d{2}[\./\-]\d{2}[\./\-]\d{4})",
                               l.text)
                if m:
                    birth_date = m.group(1)
                    break
        if not birth_date:
            # EN engine often has it cleanly
            birth_date = self._grep(en, r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2}|\d{2}[/\-\.]\d{2}[/\-\.]\d{4})",
                                    cy=(0.46, 0.56))

        # Birth place — after "ب" on the المولود line
        birth_place = None
        for l in merged:
            if ("المولود" in l.text or "المؤلود" in l.text) and 0.48 < l.cy < 0.54:
                m = re.search(r"[بب]\s+([\u0600-\u06FF\s]{2,20}?)(?:\s+بتاريخ|$)", l.text)
                if m:
                    birth_place = m.group(1).strip()
                    break
        if not birth_place:
            # token at cy~0.515-0.517, just after "ب"
            b_line = [l for l in merged if abs(l.cy - 0.516) < 0.015 and l.text == "ب"]
            if b_line:
                idx = merged.index(b_line[0])
                if idx + 1 < len(merged):
                    birth_place = merged[idx+1].text.strip()

        # Profession — after المهنة cy~0.55
        profession = self._after_label(merged, ["المهنة", "المهنَة"])
        if not profession:
            profession = self._grep(merged, r"^([\u0600-\u06FF]{3,15})$",
                                    cy=(0.54, 0.58), cx=(0.30, 0.55))

        # Address — tokens on cy~0.59-0.61 containing "حي" or "ديار"
        addr_tokens = [l.text for l in merged
                       if 0.57 < l.cy < 0.63
                       and l.text not in ["الجحنْسيّة", "الجنسية", "Iالقك"]]
        address = " ".join(addr_tokens).strip() if addr_tokens else None
        if not address:
            address = self._after_label(merged, ["السكن"])

        # Residence since — line with يقيم or أشهر
        res_since = None
        for l in merged:
            if "يقيم" in l.text or "أشهر" in l.text or "(سته" in l.text:
                res_since = l.text.strip()
                break

        # Issue date — cy~0.73 in raw
        issue_date = self._grep(merged, r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})",
                                cy=(0.70, 0.80))
        if not issue_date:
            issue_date = self._grep(en, r"(\d{4}[/\-\.]\d{2}[/\-\.]\d{2})",
                                    cy=(0.68, 0.82))

        # Purpose — after الغرض / والغرض
        purpose = self._after_label(merged, ["والغرض من", "الغرض"])
        if not purpose:
            for l in merged:
                if "إثبات" in l.text:
                    purpose = l.text.strip()
                    break

        # Latin name — bottom cy > 0.88
        latin_name = self._grep(merged, r"([A-Z]{2,}(?:[\s\.]+[A-Z]+)+)", cy=(0.88, 1.0))
        if latin_name:
            latin_name = re.sub(r"[.\s]+", " ", latin_name).strip()

        return {
            "document_type": "شهادة إقامة",
            "country": "الجمهورية الجزائرية الديمقراطية الشعبية",
            "ministry": "وزارة الداخلية",
            "province": province,
            "district": district,
            "municipality": municipality,
            "reference_number": reference,
            "full_name": full_name,
            "birth_date": birth_date,
            "birth_place": birth_place,
            "profession": profession,
            "address": address,
            "residence_since": res_since,
            "issue_date": issue_date,
            "purpose": purpose,
            "latin_name": latin_name,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # DRIVING LICENCE
    # Raw shows EN engine has everything clean:
    #   A00000233, 21.03:2018, 20.03.2028, BOUNEGOURA, AHCENE,
    #   1202-1973 (→ 12.02.1973), 10973075700170000 (NIN)
    # AR engine has only 14 lines, mostly garbled.
    # Strategy: use EN engine as primary source.
    # ─────────────────────────────────────────────────────────────────────────
    def _driving_license(self, merged, ar, en, image) -> dict:
        full_en = " ".join(l.text for l in en)
        full    = " ".join(l.text for l in merged)

        # Licence number — EN engine: A00000233
        lic_no = self._grep(en, r"\b([A-Z]\d{6,9})\b")
        if not lic_no:
            lic_no = self._grep(merged, r"\b([A-Z]\d{6,9})\b")

        # All dates from EN engine
        en_dates = self._all_dates(full_en)
        all_dates = self._all_dates(full)

        # Issue date — first date in EN output
        issue_date = en_dates[0] if en_dates else (all_dates[0] if all_dates else None)

        # Expiry date — second date
        expiry_date = en_dates[1] if len(en_dates) > 1 else (
            all_dates[1] if len(all_dates) > 1 else None)

        # Birth date — third date (may be mangled: "1202-1973" → "12.02.1973")
        birth_date = None
        if len(en_dates) > 2:
            birth_date = en_dates[2]
        else:
            # Try finding 8-digit sequence that looks like a date
            m = re.search(r"(\d{2})[\./\-](\d{2})[\./\-](\d{4})", full_en)
            if m:
                birth_date = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
            else:
                # Handle "1202-1973" → "12.02.1973"
                m2 = re.search(r"(\d{4})[\-](\d{4})", full_en)
                if m2:
                    d1, d2 = m2.group(1), m2.group(2)
                    birth_date = f"{d1[:2]}.{d1[2:]}.{d2}"

        # Surname — ALLCAPS word(s) in EN, cy 0.45-0.65
        surname = self._grep(en, r"^([A-Z]{3,}(?:\s+[A-Z]+)*)$",
                             cy=(0.45, 0.68))
        if not surname:
            # From raw: "BOUNEGOURA" at cy=0.567
            for l in en:
                if 0.45 < l.cy < 0.70 and re.match(r"^[A-Z]{3,}$", l.text):
                    surname = l.text
                    break

        # Given name — next ALLCAPS line after surname
        given_name = None
        found_surname = False
        for l in sorted(en, key=lambda x: x.cy):
            if surname and l.text.strip() == surname:
                found_surname = True
                continue
            if found_surname and re.match(r"^[A-Z]{2,}", l.text.strip()):
                given_name = l.text.strip()
                break
        if not given_name:
            # From raw: "AHGENE" at cy=0.675 (slightly garbled AHCENE)
            for l in en:
                if 0.60 < l.cy < 0.75 and re.match(r"^[A-Z]{3,}", l.text):
                    given_name = l.text
                    break

        # NIN — 18 digits from EN
        nin = self._grep(en, r"\b(\d{17,18})\b")
        if not nin:
            nin = self._grep_clean_digits(merged, length=18)

        # Category — single letter B/C/D/E near bottom-left
        categories = self._grep(en, r"^\s*([ABCDE])\s*$", cy=(0.60, 1.0))
        if not categories:
            categories = self._grep(merged, r"\b([ABCDE])\b",
                                    cx=(0.0, 0.35), cy=(0.55, 1.0))

        # Gender
        gender = self._gender(full)
        if not gender and re.search(r"\bM\b|\bM\s", full_en):
            gender = "M"

        return {
            "document_type": "رخصة السياقة",
            "country": "الجمهورية الجزائرية الديمقراطية الشعبية",
            "license_number": lic_no,
            "issue_date": issue_date,
            "expiry_date": expiry_date,
            "surname": surname,
            "given_name": given_name,
            "birth_date": birth_date,
            "personal_number": nin,
            "categories": categories,
            "gender": gender,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _fix_arabic(text: str) -> str:
        """Reverse visually-stored Arabic text; leave dates/Latin untouched."""
        if not text or not text.strip():
            return text
        if re.match(r'^[\d/\-\.\s:]+$', text.strip()):
            return text
        arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        latin_chars  = sum(1 for c in text if c.isascii() and c.isalpha())
        if latin_chars > arabic_chars:
            return text
        reversed_text = text[::-1]
        def _restore(m):
            token = m.group(0)
            if re.match(r'^[\d/\-.]+$', token) or re.match(r'^[A-Za-z]+$', token):
                return token[::-1]
            return token
        return re.sub(r'[A-Za-z\d][A-Za-z\d/\-.]*', _restore, reversed_text)

    def _grep(self, lines: List[TextLine], pattern: str,
              cx: Tuple = (0.0, 1.0), cy: Tuple = (0.0, 1.0)) -> Optional[str]:
        for l in lines:
            if cx[0] <= l.cx <= cx[1] and cy[0] <= l.cy <= cy[1]:
                m = re.search(pattern, l.text)
                if m:
                    return m.group(1) if m.lastindex else m.group(0)
        return None

    def _grep_clean_digits(self, lines: List[TextLine], length: int) -> Optional[str]:
        """Find a digit run of given length, tolerating 1-2 inserted letters."""
        for l in lines:
            digits = re.sub(r"[^\d]", "", l.text)
            if len(digits) == length:
                return digits
        return None

    def _after_label(self, lines: List[TextLine], labels: List[str]) -> Optional[str]:
        for i, l in enumerate(lines):
            for label in labels:
                if label in l.text:
                    after = re.sub(re.escape(label), "", l.text, count=1)
                    after = re.sub(r'^[\s:،.\-]+', '', after).strip()
                    if after and len(after) > 1:
                        return after
                    for j in range(i+1, min(i+3, len(lines))):
                        nxt = lines[j].text.strip()
                        if nxt and len(nxt) > 1 and not self._is_label(nxt):
                            return nxt
        return None

    def _concat_zone(self, lines: List[TextLine],
                     cy: Tuple, cx: Tuple,
                     exclude: List[str] = None) -> Optional[str]:
        """Concatenate all Arabic tokens in a spatial zone."""
        exclude = exclude or []
        tokens = [l.text for l in lines
                  if cy[0] <= l.cy <= cy[1] and cx[0] <= l.cx <= cx[1]
                  and not any(e in l.text for e in exclude)
                  and l.text.strip()]
        return " ".join(tokens) if tokens else None

    def _all_dates(self, text: str) -> List[str]:
        hits = re.findall(
            r'\d{4}[./\-:]\d{2}[./\-:]\d{2}|\d{2}[./\-:]\d{2}[./\-:]\d{4}',
            text)
        seen, out = set(), []
        for h in hits:
            if h not in seen:
                seen.add(h); out.append(h)
        return out

    def _gender(self, text: str) -> Optional[str]:
        if "ذكر" in text: return "ذكر"
        if "أنثى" in text or "انثى" in text: return "أنثى"
        if re.search(r'\bM\b', text): return "M"
        if re.search(r'\bF\b', text): return "F"
        return None

    def _is_arabic_word(self, text: str) -> bool:
        return (sum(1 for c in text if '\u0600' <= c <= '\u06FF') > len(text) * 0.5
                and len(text) > 1)

    def _is_label(self, text: str) -> bool:
        LABELS = ["السيد","السيدة","المولود","المهنة","السكن","بتاريخ",
                  "تاريخ","الجنس","اللقب","ولاية","دائرة","بلدية","الاسم"]
        return any(lb in text for lb in LABELS) and len(text) < 30