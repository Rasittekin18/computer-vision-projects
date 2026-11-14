"""Mevcut PDF belgelerini sayfa sayfa yüksek çözünürlüklü görüntülere dönüştürür."""

from __future__ import annotations

from typing import List, Tuple

import pymupdf

MAX_PDF_IMPORT_PAGES = 50


def extract_pdf_pages_as_png(
    pdf_bytes: bytes,
    filename: str = "belge.pdf",
    dpi: int = 200,
    max_pages: int = MAX_PDF_IMPORT_PAGES,
) -> List[Tuple[str, bytes]]:
    """PDF dosyasının sayfalarını DocSnap kuyruğuna eklenecek PNG baytlarına ayırır."""
    if not pdf_bytes:
        raise ValueError("Boş PDF verisi okunamadı.")

    stem = filename.rsplit(".", 1)[0] or "belge"
    pages_out: List[Tuple[str, bytes]] = []
    scale = max(72, min(dpi, 300)) / 72.0
    matrix = pymupdf.Matrix(scale, scale)

    with pymupdf.open("pdf", pdf_bytes) as doc:
        if doc.page_count == 0:
            raise ValueError("PDF içinde sayfa bulunamadı.")
        limit = min(doc.page_count, max_pages)
        for idx in range(limit):
            page = doc[idx]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            page_name = f"{stem}_s{idx + 1}.png"
            pages_out.append((page_name, pix.tobytes("png")))

    return pages_out
