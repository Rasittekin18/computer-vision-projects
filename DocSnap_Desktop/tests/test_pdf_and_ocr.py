"""PDF dışa aktarım, OCR metin okuma ve fiş alan ayrıştırıcı testleri."""

from __future__ import annotations

import cv2
import numpy as np
import pymupdf

from docsnap.core.ocr_engine import (
    _parse_receipt_fields,
    extract_text_from_image,
    get_ocr_capabilities,
)
from docsnap.core.pdf_exporter import build_pdf_bytes
from docsnap.models import PageSizeOption


def _make_receipt_image() -> np.ndarray:
    img = np.full((420, 560, 3), 255, dtype=np.uint8)
    lines = [
        ("PYTHON MARKET A.S.", (40, 70), 1.0, 2),
        ("TARIH: 14.11.2026", (40, 140), 0.9, 2),
        ("KAHVE        85.50", (40, 210), 0.9, 2),
        ("KDV %10      15.00", (40, 275), 0.9, 2),
        ("TOPLAM      185.50 TRY", (40, 345), 1.0, 2),
    ]
    for text, pos, scale, thick in lines:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), thick, cv2.LINE_AA)
    return img


def test_receipt_field_parser():
    sample_text = (
        "DATAI KIRTASIYE LTD.\n"
        "Tarih: 14.11.2026 15:40\n"
        "Defter 2x       120,00 TL\n"
        "TOPKDV           24,00 TL\n"
        "GENEL TOPLAM    144,00 TL\n"
    )
    fields = _parse_receipt_fields(sample_text)
    assert fields.merchant_guess == "DATAI KIRTASIYE LTD."
    assert fields.date == "14.11.2026"
    assert fields.tax_amount == "24,00"
    assert fields.total_amount == "144,00"
    assert fields.currency == "TRY"


def test_multipage_pdf_export_sizes_and_orientation():
    portrait = np.full((900, 600, 3), 230, dtype=np.uint8)
    landscape = np.full((600, 1000, 3), 210, dtype=np.uint8)

    pdf_bytes = build_pdf_bytes(
        [portrait, landscape],
        page_size=PageSizeOption.A4,
        margin_mm=6.0,
        jpeg_quality=88,
        searchable_ocr=False,
    )
    assert pdf_bytes.startswith(b"%PDF")

    doc = pymupdf.open("pdf", pdf_bytes)
    try:
        assert doc.page_count == 2
        r0 = doc[0].rect
        r1 = doc[1].rect
        assert r0.height > r0.width  # Dikey A4
        assert r1.width > r1.height   # Yatay A4
    finally:
        doc.close()

    letter_bytes = build_pdf_bytes([portrait], page_size=PageSizeOption.LETTER)
    doc_l = pymupdf.open("pdf", letter_bytes)
    try:
        assert round(doc_l[0].rect.width) == 612
        assert round(doc_l[0].rect.height) == 792
    finally:
        doc_l.close()


def test_live_tesseract_ocr_and_searchable_pdf_if_installed():
    exe, langs = get_ocr_capabilities()
    if exe is None:
        return

    receipt_img = _make_receipt_image()
    res = extract_text_from_image(receipt_img)
    assert res.available is True
    assert res.error is None
    assert "PYTHON" in res.text.upper() or "185.50" in res.text
    assert res.receipt.date == "14.11.2026"

    searchable_pdf = build_pdf_bytes(
        [receipt_img],
        page_size=PageSizeOption.A4,
        searchable_ocr=True,
    )
    doc = pymupdf.open("pdf", searchable_pdf)
    try:
        embedded_text = doc[0].get_text()
        assert "185.50" in embedded_text or "PYTHON" in embedded_text.upper()
    finally:
        doc.close()
