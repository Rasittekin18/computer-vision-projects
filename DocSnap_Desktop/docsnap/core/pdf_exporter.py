"""PyMuPDF (fitz) tabanlı çok sayfalı ve opsiyonel OCR katmanlı PDF üretici."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pymupdf

from docsnap.core.image_utils import encode_image_bytes
from docsnap.core.ocr_engine import build_searchable_pdf_page
from docsnap.models import PageSizeOption

MM_TO_PT = 72.0 / 25.4
A4_PORTRAIT = (595.28, 841.89)
LETTER_PORTRAIT = (612.0, 792.0)


def _resolve_page_dimensions(
    img_w: int,
    img_h: int,
    page_size: PageSizeOption,
) -> Tuple[float, float]:
    """Görüntünün yatay/dikey yönelimine göre hedef PDF sayfa boyutunu (pt) belirler."""
    is_landscape = img_w > img_h
    if page_size == PageSizeOption.A4:
        w, h = A4_PORTRAIT
        return (h, w) if is_landscape else (w, h)
    if page_size == PageSizeOption.LETTER:
        w, h = LETTER_PORTRAIT
        return (h, w) if is_landscape else (w, h)

    # ORIGINAL: 150 DPI referansıyla makul PDF nokta ölçüsüne dönüştür
    scale = 72.0 / 150.0
    return max(72.0, img_w * scale), max(72.0, img_h * scale)


def _compute_inner_rect(
    page_w: float,
    page_h: float,
    img_w: int,
    img_h: int,
    margin_pt: float,
) -> pymupdf.Rect:
    """Kenar boşluğu içinde en-boy oranını koruyarak ortalanmış hedef dikdörtgen."""
    usable_w = max(20.0, page_w - 2.0 * margin_pt)
    usable_h = max(20.0, page_h - 2.0 * margin_pt)
    ratio = min(usable_w / max(1, img_w), usable_h / max(1, img_h))
    draw_w = img_w * ratio
    draw_h = img_h * ratio
    x0 = (page_w - draw_w) / 2.0
    y0 = (page_h - draw_h) / 2.0
    return pymupdf.Rect(x0, y0, x0 + draw_w, y0 + draw_h)


def build_pdf_bytes(
    images: Sequence[np.ndarray],
    page_size: PageSizeOption = PageSizeOption.A4,
    margin_mm: float = 6.0,
    jpeg_quality: int = 90,
    searchable_ocr: bool = False,
) -> bytes:
    """İşlenmiş BGR görüntüler listesinden çok sayfalı PDF bayt dizisi üretir."""
    if not images:
        raise ValueError("PDF oluşturmak için en az bir sayfa gereklidir.")

    margin_pt = max(0.0, margin_mm) * MM_TO_PT
    doc = pymupdf.open()
    try:
        for img in images:
            img_h, img_w = img.shape[:2]
            page_w, page_h = _resolve_page_dimensions(img_w, img_h, page_size)
            rect = _compute_inner_rect(page_w, page_h, img_w, img_h, margin_pt)

            ocr_pdf_bytes = build_searchable_pdf_page(img) if searchable_ocr else None
            if ocr_pdf_bytes:
                src_doc = pymupdf.open("pdf", ocr_pdf_bytes)
                try:
                    page = doc.new_page(width=page_w, height=page_h)
                    page.show_pdf_page(rect, src_doc, 0)
                finally:
                    src_doc.close()
            else:
                page = doc.new_page(width=page_w, height=page_h)
                jpg_bytes = encode_image_bytes(img, ext=".jpg", quality=jpeg_quality)
                page.insert_image(rect, stream=jpg_bytes, keep_proportion=True)

        return doc.tobytes(garbage=3, deflate=True)
    finally:
        doc.close()


def save_pdf_file(
    output_path: str | Path,
    images: Sequence[np.ndarray],
    page_size: PageSizeOption = PageSizeOption.A4,
    margin_mm: float = 6.0,
    jpeg_quality: int = 90,
    searchable_ocr: bool = False,
) -> Path:
    """Çok sayfalı PDF çıktısını Unicode uyumlu olarak diske yazar."""
    pdf_bytes = build_pdf_bytes(
        images=images,
        page_size=page_size,
        margin_mm=margin_mm,
        jpeg_quality=jpeg_quality,
        searchable_ocr=searchable_ocr,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(pdf_bytes)
    return target
