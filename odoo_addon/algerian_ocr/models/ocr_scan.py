# -*- coding: utf-8 -*-
"""
models/ocr_scan.py
------------------
Standalone OCR scan using PaddleOCR via the local OCR microservice.
All fields match the exact JSON structure from the architecture document.
"""

import base64
import json
import logging
import re

import requests
from odoo import api, fields, models
from odoo.exceptions import UserError

_logger = logging.getLogger(__name__)

OCR_API_URL  = "http://ocr-api:8000/ocr"
OCR_TIMEOUT  = 60



class AlgerianOCRScan(models.Model):
    _name        = "algerian.ocr.scan"
    _description = "Algerian Document OCR Scan"
    _order       = "create_date desc"
    _rec_name    = "display_name"

    # ── Input ─────────────────────────────────────────────────────────────────
    doc_type = fields.Selection([
        ("auto",             "Auto-detect"),
        ("national_id_card", "National ID Card — بطاقة التعريف الوطني"),
        ("birth_certificate","Birth Certificate — شهادة الميلاد"),
        ("residence_certificate","Residence Certificate — شهادة إقامة"),
        ("driving_license",  "Driving Licence — رخصة السياقة"),
    ], string="Document Type", default="auto", required=True)

    document_file     = fields.Binary(string="Document Scan", attachment=True)
    document_filename = fields.Char(string="File Name")

    # ── State ─────────────────────────────────────────────────────────────────
    state              = fields.Selection([
        ("draft","Ready"),("done","Scanned"),("error","Error")
    ], default="draft")
    scanned_by         = fields.Many2one("res.users", default=lambda s: s.env.user, readonly=True)
    scan_date          = fields.Datetime(readonly=True)
    confidence         = fields.Float(digits=(6,3), readonly=True)
    detected_doc_type  = fields.Char(readonly=True)
    error_message      = fields.Text(readonly=True)
    raw_json           = fields.Text(readonly=True)
    raw_debug_json     = fields.Text(
        string="Raw PaddleOCR Debug",
        readonly=True,
        help="Raw PaddleOCR detections before field extraction (AR + EN engines)."
    )
    display_name       = fields.Char(compute="_compute_display_name", store=False)

    def _compute_display_name(self):
        labels = {
            "national_id_card":       "National ID Card",
            "birth_certificate":      "Birth Certificate",
            "residence_certificate":  "Residence Certificate",
            "driving_license":        "Driving Licence",
        }
        for rec in self:
            dt    = rec.scan_date.strftime("%Y-%m-%d %H:%M") if rec.scan_date else "New"
            label = labels.get(rec.detected_doc_type or "", "Scan")
            rec.display_name = f"{label} — {dt}"

    # ══ National ID Card fields ═══════════════════════════════════════════════
    id_document_type    = fields.Char("نوع الوثيقة / Document Type",   readonly=True)
    id_country          = fields.Char("الدولة / Country",               readonly=True)
    id_card_number      = fields.Char("رقم البطاقة / Card Number",      readonly=True)
    id_national_id_number = fields.Char("الرقم الوطني / NIN",           readonly=True)
    id_name             = fields.Char("الاسم / Name",                   readonly=True)
    id_birth_date       = fields.Char("تاريخ الميلاد / Birth Date",     readonly=True)
    id_year_of_birth    = fields.Char("سنة الميلاد / Year of Birth",    readonly=True)
    id_issue_date       = fields.Char("تاريخ الإصدار / Issue Date",     readonly=True)
    id_expiry_date      = fields.Char("تاريخ الانتهاء / Expiry Date",   readonly=True)
    id_gender           = fields.Char("الجنس / Gender",                 readonly=True)
    id_blood_type       = fields.Char("فصيلة الدم / Blood Type",            readonly=True)
    id_birth_place      = fields.Char("مكان الميلاد / Birth Place",          readonly=True)

    # ══ Birth Certificate fields ══════════════════════════════════════════════
    bc_document_type         = fields.Char("نوع الوثيقة / Document Type",       readonly=True)
    bc_country               = fields.Char("الدولة / Country",                   readonly=True)
    bc_certificate_number    = fields.Char("رقم الشهادة / Certificate No.",      readonly=True)
    bc_place_of_birth        = fields.Char("مكان الميلاد / Place of Birth",      readonly=True)
    bc_date_of_birth         = fields.Char("تاريخ الميلاد / Date of Birth",      readonly=True)
    bc_time_of_birth         = fields.Char("ساعة الميلاد / Time of Birth",       readonly=True)
    bc_full_name             = fields.Char("الاسم الكامل / Full Name",           readonly=True)
    bc_gender                = fields.Char("الجنس / Gender",                     readonly=True)
    bc_fathers_name          = fields.Char("اسم الأب / Father's Name",           readonly=True)
    bc_mothers_name          = fields.Char("اسم الأم / Mother's Name",           readonly=True)
    bc_residence             = fields.Char("محل الإقامة / Residence",            readonly=True)
    bc_declaration_date      = fields.Char("تاريخ التصريح / Declaration Date",   readonly=True)
    bc_declarant             = fields.Char("المصرّح / Declarant",                 readonly=True)
    bc_certification_date    = fields.Char("تاريخ التوثيق / Certification Date", readonly=True)
    bc_civil_status_officer  = fields.Char("ضابط الحالة المدنية / Civil Officer", readonly=True)

    # ══ Residence Certificate fields ══════════════════════════════════════════
    rc_document_type    = fields.Char("نوع الوثيقة / Document Type",          readonly=True)
    rc_country          = fields.Char("الدولة / Country",                      readonly=True)
    rc_ministry         = fields.Char("الوزارة / Ministry",                    readonly=True)
    rc_province         = fields.Char("الولاية / Province",                    readonly=True)
    rc_district         = fields.Char("الدائرة / District",                    readonly=True)
    rc_municipality     = fields.Char("البلدية / Municipality",                readonly=True)
    rc_reference_number = fields.Char("رقم المرجع / Reference Number",         readonly=True)
    rc_full_name        = fields.Char("الاسم الكامل / Full Name",              readonly=True)
    rc_birth_date       = fields.Char("تاريخ الميلاد / Birth Date",            readonly=True)
    rc_profession       = fields.Char("المهنة / Profession",                   readonly=True)
    rc_address          = fields.Char("العنوان / Address",                     readonly=True)
    rc_residence_since  = fields.Char("مدة الإقامة / Residence Since",         readonly=True)
    rc_issue_date       = fields.Char("تاريخ الإصدار / Issue Date",            readonly=True)
    rc_purpose          = fields.Char("الغرض / Purpose",                       readonly=True)
    rc_latin_name       = fields.Char("الاسم اللاتيني / Latin Name",           readonly=True)

    # ══ Driving Licence fields ════════════════════════════════════════════════
    dl_document_type    = fields.Char("نوع الوثيقة / Document Type",          readonly=True)
    dl_country          = fields.Char("الدولة / Country",                      readonly=True)
    dl_license_number   = fields.Char("رقم الرخصة / Licence Number",           readonly=True)
    dl_issue_date       = fields.Char("تاريخ الإصدار / Issue Date",            readonly=True)
    dl_expiry_date      = fields.Char("تاريخ الانتهاء / Expiry Date",          readonly=True)
    dl_surname          = fields.Char("اللقب / Surname",                       readonly=True)
    dl_given_name       = fields.Char("الاسم / Given Name",                    readonly=True)
    dl_birth_date       = fields.Char("تاريخ الميلاد / Birth Date",            readonly=True)
    dl_personal_number  = fields.Char("الرقم الشخصي / Personal Number",        readonly=True)
    dl_categories       = fields.Char("الفئات / Categories",                   readonly=True)
    dl_gender           = fields.Char("الجنس / Gender",                        readonly=True)

    # ── Scan action ───────────────────────────────────────────────────────────
    def action_scan(self):
        self.ensure_one()
        if not self.document_file:
            raise UserError("Please upload a document image first.")

        filename = (self.document_filename or "").lower()
        if not any(filename.endswith(e) for e in (".jpg",".jpeg",".png",".pdf")):
            raise UserError("Please upload a JPEG, PNG or PDF file.")

        # Call the local PaddleOCR service
        data = self._call_local_ocr()

        if not data:
            self.write({"state": "error",
                        "error_message": (
                            "OCR service unreachable. "
                            "Make sure the ocr-api container is running: "
                            "docker compose up ocr-api -d"
                        )})
            return self._reload()

        detected = data.get("detected_doc_type", "")
        vals = {
            "state":             "done",
            "scan_date":         fields.Datetime.now(),
            "confidence":        data.get("confidence", 0.95),
            "detected_doc_type": detected,
            "raw_json":          json.dumps(data, ensure_ascii=False, indent=2),
            "error_message":     False,
        }

        if detected == "national_id_card":
            vals.update({
                "id_document_type":      data.get("document_type"),
                "id_country":            data.get("country"),
                "id_card_number":        data.get("card_number"),
                "id_national_id_number": data.get("national_id_number"),
                "id_name":               data.get("name"),
                "id_birth_date":         data.get("birth_date"),
                "id_year_of_birth":      data.get("year_of_birth"),
                "id_issue_date":         data.get("issue_date"),
                "id_expiry_date":        data.get("expiry_date"),
                "id_gender":             data.get("gender"),
                "id_blood_type":         data.get("blood_type"),
                "id_birth_place":        data.get("birth_place"),
            })
        elif detected == "birth_certificate":
            vals.update({
                "bc_document_type":        data.get("document_type"),
                "bc_country":              data.get("country"),
                "bc_certificate_number":   data.get("certificate_number"),
                "bc_place_of_birth":       data.get("place_of_birth_municipality"),
                "bc_date_of_birth":        data.get("date_of_birth"),
                "bc_time_of_birth":        data.get("time_of_birth"),
                "bc_full_name":            data.get("full_name"),
                "bc_gender":               data.get("gender"),
                "bc_fathers_name":         data.get("fathers_name"),
                "bc_mothers_name":         data.get("mothers_name"),
                "bc_residence":            data.get("residence"),
                "bc_declaration_date":     data.get("declaration_date"),
                "bc_declarant":            data.get("declarant"),
                "bc_certification_date":   data.get("certification_date"),
                "bc_civil_status_officer": data.get("civil_status_officer"),
            })
        elif detected == "residence_certificate":
            vals.update({
                "rc_document_type":    data.get("document_type"),
                "rc_country":          data.get("country"),
                "rc_ministry":         data.get("ministry"),
                "rc_province":         data.get("province"),
                "rc_district":         data.get("district"),
                "rc_municipality":     data.get("municipality"),
                "rc_reference_number": data.get("reference_number"),
                "rc_full_name":        data.get("full_name"),
                "rc_birth_date":       data.get("birth_date"),
                "rc_profession":       data.get("profession"),
                "rc_address":          data.get("address"),
                "rc_residence_since":  data.get("residence_since"),
                "rc_issue_date":       data.get("issue_date"),
                "rc_purpose":          data.get("purpose"),
                "rc_latin_name":       data.get("latin_name"),
            })
        elif detected == "driving_license":
            vals.update({
                "dl_document_type":   data.get("document_type"),
                "dl_country":         data.get("country"),
                "dl_license_number":  data.get("license_number"),
                "dl_issue_date":      data.get("issue_date"),
                "dl_expiry_date":     data.get("expiry_date"),
                "dl_surname":         data.get("surname"),
                "dl_given_name":      data.get("given_name"),
                "dl_birth_date":      data.get("birth_date"),
                "dl_personal_number": data.get("personal_number"),
                "dl_categories":      data.get("categories"),
                "dl_gender":          data.get("gender"),
            })

        self.write(vals)
        return self._reload()

    # ── Local OCR service (PaddleOCR) ────────────────────────────────────────────
    def _call_local_ocr(self):
        """Call the local PaddleOCR FastAPI microservice."""
        doc_type_hint = self.doc_type if self.doc_type != "auto" else None
        payload = {
            "image": self.document_file.decode()
                     if isinstance(self.document_file, bytes)
                     else self.document_file,
        }
        if doc_type_hint:
            payload["doc_type"] = doc_type_hint

        try:
            resp = requests.post(OCR_API_URL, json=payload, timeout=OCR_TIMEOUT)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise UserError(
                "Cannot connect to the OCR service at %s.\n"
                "Run: docker compose up ocr-api -d" % OCR_API_URL
            )
        except requests.exceptions.Timeout:
            raise UserError("OCR service timed out after %ds." % OCR_TIMEOUT)
        except requests.exceptions.HTTPError as e:
            raise UserError("OCR service error: %s" % e)

        data = resp.json()
        f = data.get("fields", {})
        f["detected_doc_type"] = data.get("doc_type", "unknown")
        f["confidence"] = data.get("confidence", 0.0)
        return f

    # ── Reset ─────────────────────────────────────────────────────────────────
    def action_show_raw_ocr(self):
        """Call /ocr/raw and store the raw PaddleOCR lines for inspection."""
        self.ensure_one()
        if not self.document_file:
            raise UserError("Please upload a document image first.")

        filename = (self.document_filename or "document.jpg").lower()
        import base64 as _b64, io as _io

        raw_bytes = _b64.b64decode(self.document_file)

        # Determine MIME type
        if filename.endswith(".png"):
            mime = "image/png"
        else:
            mime = "image/jpeg"

        try:
            import requests as _req
            resp = _req.post(
                "http://ocr-api:8000/ocr/raw",
                files={"file": (filename, _io.BytesIO(raw_bytes), mime)},
                data={"engine": "both"},
                timeout=120,
            )
            resp.raise_for_status()
            import json as _json
            data = resp.json()

            # Format nicely for display
            lines = data.get("lines_merged", [])
            formatted = []
            formatted.append(f"Image size: {data['image_size']['width']}×{data['image_size']['height']}px")
            formatted.append(f"Lines detected — AR:{data['count']['ar']}  EN:{data['count']['en']}  Merged:{data['count']['merged']}")
            formatted.append("─" * 60)
            formatted.append(f"{'#':<4} {'cy':>6} {'cx':>6} {'conf':>6}  text")
            formatted.append("─" * 60)
            for i, l in enumerate(lines):
                formatted.append(
                    f"{i+1:<4} {l['cy']:>6.3f} {l['cx']:>6.3f} {l['confidence']:>6.3f}  {l['text']}"
                )
            formatted.append("─" * 60)
            formatted.append("\nFULL TEXT (AR engine):")
            formatted.append(data.get("full_text_ar", ""))
            formatted.append("\nFULL TEXT (EN engine):")
            formatted.append(data.get("full_text_en", ""))

            self.raw_debug_json = "\n".join(formatted)

        except Exception as e:
            self.raw_debug_json = f"Error calling /ocr/raw: {e}"

        return self._reload()

    def action_reset(self):
        clear = {f: False for f in self._fields
                 if f.startswith(("id_","bc_","rc_","dl_"))}
        clear.update({
            "state": "draft", "document_file": False, "document_filename": False,
            "detected_doc_type": False, "confidence": 0,
            "raw_json": False, "error_message": False,
        })
        self.write(clear)
        return self._reload()

    def _reload(self):
        return {
            "type": "ir.actions.act_window",
            "res_model": self._name,
            "res_id": self.id,
            "view_mode": "form",
            "target": "current",
        }