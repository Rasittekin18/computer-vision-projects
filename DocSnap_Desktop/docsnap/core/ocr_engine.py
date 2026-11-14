"""Yerel Tesseract-OCR entegrasyonu ve fiş/fatura yapısal alan ayrıştırıcı."""

from __future__ import annotations

import csv
import io
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from docsnap.config import find_tesseract_executable
from docsnap.core.image_utils import encode_image_bytes
from docsnap.models import OcrResult, ReceiptFields


def get_ocr_capabilities() -> Tuple[Optional[Path], List[str]]:
    """Sistemdeki Tesseract yolunu ve yüklü dil paketlerini döndürür."""
    exe = find_tesseract_executable()
    if exe is None:
        return None, []
    try:
        proc = subprocess.run(
            [str(exe), "--list-langs"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        lines = [line.strip() for line in proc.stdout.splitlines()[1:] if line.strip()]
        return exe, lines
    except Exception:
        return exe, []


def _choose_lang_flag(langs: List[str]) -> str:
    available = set(langs)
    preferred = [lang for lang in ("tur", "eng") if lang in available]
    if preferred:
        return "+".join(preferred)
    usable = [lang for lang in langs if lang != "osd"]
    return usable[0] if usable else "eng"


def _parse_receipt_fields(text: str) -> ReceiptFields:
    """Ham OCR metninden işletme adı, tarih, KDV ve toplam tutar tahminleri çıkarır."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    merchant_guess: Optional[str] = None
    for line in lines[:5]:
        alpha_count = sum(ch.isalpha() for ch in line)
        if alpha_count >= 3:
            merchant_guess = line[:80]
            break

    # Tarih kalıpları: 14.11.2026, 14/11/2026, 2026-11-14
    date_match = re.search(
        r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{4}[./-]\d{1,2}[./-]\d{1,2})\b",
        text,
    )
    date_val = date_match.group(1) if date_match else None

    # Para birimi tespiti
    currency: Optional[str] = None
    upper_text = text.upper()
    if "₺" in text or "TRY" in upper_text or re.search(r"\bTL\b", upper_text):
        currency = "TRY"
    elif "$" in text or "USD" in upper_text:
        currency = "USD"
    elif "€" in text or "EUR" in upper_text:
        currency = "EUR"

    amount_pattern = re.compile(r"\*?\s*(\d{1,6}(?:[.,]\d{3})*[.,]\d{2})")
    total_amount: Optional[str] = None
    tax_amount: Optional[str] = None

    total_keywords = (
        "GENEL TOPLAM",
        "TOPLAM",
        "TOP ",
        "TOTAL",
        "TUTAR",
        "ODENECEK",
        "ÖDENECEK",
        "KREDI KARTI",
        "KREDİ KARTI",
        "NAKIT",
        "NAKİT",
        "AMOUNT",
        "SUM",
    )
    tax_keywords = ("TOPKDV", "KDV", "VAT", "TAX")

    for line in lines:
        u_line = line.upper()
        nums = amount_pattern.findall(line)
        if not nums:
            continue
        if tax_amount is None and any(kw in u_line for kw in tax_keywords):
            tax_amount = nums[-1]
        if any(kw in u_line for kw in total_keywords) and not any(kw in u_line for kw in tax_keywords):
            total_amount = nums[-1]

    if total_amount is None:
        all_nums = amount_pattern.findall(text)
        if all_nums:
            def _to_float(raw: str) -> float:
                normalized = raw.replace(",", ".")
                if normalized.count(".") > 1:
                    parts = normalized.split(".")
                    normalized = "".join(parts[:-1]) + "." + parts[-1]
                try:
                    return float(normalized)
                except ValueError:
                    return -1.0

            total_amount = max(all_nums, key=_to_float)

    return ReceiptFields(
        merchant_guess=merchant_guess,
        date=date_val,
        total_amount=total_amount,
        tax_amount=tax_amount,
        currency=currency,
    )


def extract_text_from_image(image: np.ndarray) -> OcrResult:
    """OpenCV görüntüsü üzerinden Tesseract ile metin ve fiş alanları çıkarır."""
    exe, langs = get_ocr_capabilities()
    if exe is None:
        return OcrResult(
            available=False,
            languages=[],
            text="",
            error="Tesseract-OCR sistemde bulunamadı.",
        )

    lang_arg = _choose_lang_flag(langs)
    try:
        png_bytes = encode_image_bytes(image, ext=".png")
        proc = subprocess.run(
            [str(exe), "stdin", "stdout", "-l", lang_arg, "--psm", "6"],
            input=png_bytes,
            capture_output=True,
            timeout=25,
        )
        if proc.returncode != 0:
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            return OcrResult(
                available=True,
                languages=langs,
                text="",
                error=err_msg or f"Tesseract hata kodu: {proc.returncode}",
            )
        text = proc.stdout.decode("utf-8", errors="replace").strip()
        receipt = _parse_receipt_fields(text)
        return OcrResult(
            available=True,
            languages=langs,
            text=text,
            receipt=receipt,
        )
    except Exception as exc:
        return OcrResult(
            available=True,
            languages=langs,
            text="",
            error=str(exc),
        )


def build_searchable_pdf_page(image: np.ndarray) -> Optional[bytes]:
    """Tek bir sayfayı Tesseract kullanarak aranabilir (OCR katmanlı) PDF baytına çevirir."""
    exe, langs = get_ocr_capabilities()
    if exe is None:
        return None
    lang_arg = _choose_lang_flag(langs)
    try:
        png_bytes = encode_image_bytes(image, ext=".png")
        proc = subprocess.run(
            [str(exe), "stdin", "stdout", "-l", lang_arg, "--psm", "6", "pdf"],
            input=png_bytes,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.startswith(b"%PDF"):
            return proc.stdout
        return None
    except Exception:
        return None


def build_receipts_csv(rows: Sequence[Dict[str, str]]) -> bytes:
    """Sayfa OCR ve fiş özetlerini Excel uyumlu UTF-8 BOM CSV dosyasına dönüştürür."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Sayfa No",
            "Dosya Adı",
            "Başlık / İşletme",
            "Tarih",
            "KDV",
            "Toplam Tutar",
            "Para Birimi",
            "Okunan Metin",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row.get("index", ""),
                row.get("filename", ""),
                row.get("merchant_guess", ""),
                row.get("date", ""),
                row.get("tax_amount", ""),
                row.get("total_amount", ""),
                row.get("currency", ""),
                row.get("text", ""),
            ]
        )
    return buf.getvalue().encode("utf-8-sig")
