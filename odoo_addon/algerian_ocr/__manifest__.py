# -*- coding: utf-8 -*-
{
    "name": "Algerian Document OCR",
    "version": "17.0.2.0.0",
    "category": "Tools",
    "summary": "Scan Algerian documents and extract structured fields via OCR",
    "description": """
Standalone OCR scanner for Algerian government documents.
Upload a scan → choose document type → view extracted fields instantly.

Supported:
  - National ID Card       (بطاقة التعريف الوطني)
  - Birth Certificate      (شهادة الميلاد)
  - Residence Certificate  (شهادة إقامة)
  - Driving Licence        (رخصة السياقة)
    """,
    "author": "Banque Al Baraka d'Algérie",
    "license": "LGPL-3",
    "depends": ["base", "mail", "web"],
    "data": [
        "security/ir.model.access.csv",
        "views/ocr_scan_views.xml",
        "views/menus.xml",
    ],
    "assets": {
        "web.assets_backend": [
            "algerian_ocr/static/src/css/ocr_scan.css",
        ],
    },
    "installable": True,
    "auto_install": False,
    "application": True,
}
