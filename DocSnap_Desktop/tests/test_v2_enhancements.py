"""DocSnap Desktop v2.0 yenilikleri için birim ve REST API entegrasyon testleri."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from docsnap.api.main import create_app
from docsnap.core.deskew import deskew_image, estimate_skew_angle
from docsnap.core.filters import apply_document_filter, compute_histogram_data
from docsnap.core.image_utils import encode_image_bytes
from docsnap.core.ocr_engine import _parse_receipt_fields, build_receipts_csv
from docsnap.core.pdf_importer import extract_pdf_pages_as_png
from docsnap.models import FilterMode, FilterParams, UserSettings
from docsnap.services.settings_store import SettingsStore


def _make_pdf_bytes(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for idx, text in enumerate(page_texts, start=1):
        page = doc.new_page(width=420, height=595)
        page.insert_text((48, 84), text, fontsize=18)
        page.draw_rect(pymupdf.Rect(48, 120, 360, 220 + idx * 10), color=(0.1, 0.2, 0.7), width=2)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_text_page_image(skew_deg: float = 0.0) -> np.ndarray:
    img = np.full((720, 560, 3), 248, dtype=np.uint8)
    for row_idx in range(10):
        y = 110 + row_idx * 48
        cv2.putText(
            img,
            f"DOCSNAP LINE {row_idx + 1}: 14.11.2026 *125,50 TL",
            (55, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        cv2.line(img, (55, y + 8), (495, y + 8), (60, 60, 60), 1)

    if abs(skew_deg) > 0.01:
        mat = cv2.getRotationMatrix2D((280.0, 360.0), skew_deg, 1.0)
        img = cv2.warpAffine(
            img,
            mat,
            (560, 720),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
    return img


def test_pdf_importer_extracts_pages_and_validates():
    pdf_bytes = _make_pdf_bytes(["Ders Notu Sayfa 1", "Ders Notu Sayfa 2"])
    extracted = extract_pdf_pages_as_png(
        pdf_bytes, filename="fizik_ozet.pdf", dpi=150, max_pages=10
    )
    assert len(extracted) == 2
    assert extracted[0][0] == "fizik_ozet_s1.png"
    assert extracted[1][0] == "fizik_ozet_s2.png"

    for _, png_data in extracted:
        decoded = cv2.imdecode(np.frombuffer(png_data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[0] > 200 and decoded.shape[1] > 150

    capped = extract_pdf_pages_as_png(pdf_bytes, filename="fizik_ozet.pdf", max_pages=1)
    assert len(capped) == 1

    try:
        extract_pdf_pages_as_png(b"")
        assert False, "Boş PDF verisi ValueError fırlatmalıydı"
    except ValueError:
        pass


def test_deskew_sign_and_correction_both_directions():
    # OpenCV getRotationMatrix2D(+angle) satırları saat yönünün tersine (yukarı-sağa) eğer;
    # estimate_skew_angle negatif değer üretip deskew_image tekrar yataya döndürmeli,
    # ters yönde (-5°) da tam tersi işaret üreterek yataya getirmeli.
    for applied_rotation in (-5.0, 5.0):
        skewed = _make_text_page_image(skew_deg=applied_rotation)
        detected = estimate_skew_angle(skewed)
        assert abs(detected + applied_rotation) < 1.25

        corrected = deskew_image(skewed, detected)
        residual = estimate_skew_angle(corrected)
        assert abs(residual) < 1.0

    # Çok küçük açılarda deskew_image görüntüyü gereksiz yeniden örneklememeli
    level = _make_text_page_image(skew_deg=0.0)
    assert np.array_equal(deskew_image(level, 0.1), level)


def test_paper_whiten_brightens_gray_paper_while_preserving_color_and_dark_ink():
    img = np.full((360, 480, 3), (212, 212, 212), dtype=np.uint8)
    # Katı koyu grafik (içi oyulmamalı)
    cv2.rectangle(img, (40, 40), (130, 130), (18, 18, 18), -1)
    # Parlak sarı fosforlu kalem şeridi (BGR)
    cv2.rectangle(img, (180, 60), (420, 120), (50, 225, 240), -1)
    # Metin satırı
    cv2.putText(img, "ÖNEMLI NOT", (180, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (22, 22, 22), 2)

    whitened = apply_document_filter(
        img,
        FilterParams(mode=FilterMode.MAGIC_WHITE, paper_whiten=0.90, shadow_strength=0.45),
    )
    paper_patch = whitened[270:340, 250:440]
    dark_center = whitened[60:110, 60:110]
    yellow_patch = whitened[75:105, 220:360]

    assert float(paper_patch.mean()) >= 242.0
    assert float(dark_center.mean()) < 90.0
    # Sarı vurguda B kanalı G ve R kanallarından belirgin düşük kalmalı
    b_mean, g_mean, r_mean = yellow_patch.mean(axis=(0, 1))
    assert (g_mean - b_mean) > 80.0 and (r_mean - b_mean) > 80.0


def test_compute_histogram_data_bins_and_pixel_conservation():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    img[:, :60] = (230, 40, 20)
    img[:, 60:] = (30, 210, 220)

    hist = compute_histogram_data(img, bins=64)
    assert hist.bins == 64
    assert len(hist.luma) == 64
    assert len(hist.red) == 64
    assert len(hist.green) == 64
    assert len(hist.blue) == 64
    assert sum(hist.luma) == 100 * 120
    assert sum(hist.red) == 100 * 120

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist_gray = compute_histogram_data(gray, bins=64)
    assert sum(hist_gray.luma) == 100 * 120


def test_receipt_pos_asterisk_parser_and_utf8_bom_csv():
    receipt_text = (
        "ORNEK MARKET A.S.\n"
        "TARIH: 14/11/2026  SAAT: 14:32\n"
        "TOPKDV       *22,40 TL\n"
        "GENEL TOPLAM *1.245,90 TL\n"
        "KREDI KARTI  *1.245,90\n"
    )
    fields = _parse_receipt_fields(receipt_text)
    assert fields.merchant_guess == "ORNEK MARKET A.S."
    assert fields.date == "14/11/2026"
    assert fields.tax_amount == "22,40"
    assert fields.total_amount == "1.245,90"
    assert fields.currency == "TRY"

    csv_bytes = build_receipts_csv(
        [
            {
                "index": "1",
                "filename": "fis_01.jpg",
                "merchant_guess": fields.merchant_guess or "",
                "date": fields.date or "",
                "tax_amount": fields.tax_amount or "",
                "total_amount": fields.total_amount or "",
                "currency": fields.currency or "",
                "text": "ORNEK MARKET TOP *1.245,90",
            }
        ]
    )
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    parsed_rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8-sig"))))
    assert parsed_rows[0][0] == "Sayfa No"
    assert parsed_rows[1][1] == "fis_01.jpg"
    assert parsed_rows[1][5] == "1.245,90"


def test_settings_store_persists_and_recovers_corrupt_json(tmp_path: Path):
    settings_file = tmp_path / "nested" / "settings.json"
    store = SettingsStore(settings_path=settings_file)
    assert store.get().default_mode == FilterMode.MAGIC_WHITE

    updated = UserSettings(
        default_mode=FilterMode.BW_PRINT,
        pdf_margin_mm=12.0,
        pdf_jpeg_quality=82,
        pdf_searchable_ocr=True,
        last_batch_source_dir="C:/Notlar",
    )
    store.update(updated)
    assert settings_file.is_file()

    reloaded = SettingsStore(settings_path=settings_file)
    got = reloaded.get()
    assert got.default_mode == FilterMode.BW_PRINT
    assert got.pdf_margin_mm == 12.0
    assert got.pdf_jpeg_quality == 82
    assert got.pdf_searchable_ocr is True
    assert got.last_batch_source_dir == "C:/Notlar"

    # Bozuk JSON durumunda çökmeden varsayılanlara dönmeli
    settings_file.write_text("{bozuk-json", encoding="utf-8")
    recovered = SettingsStore(settings_path=settings_file)
    assert recovered.get().default_mode == FilterMode.MAGIC_WHITE


def test_api_v2_endpoints_pdf_upload_deskew_histogram_duplicate_settings_csv(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("docsnap.services.settings_store.get_user_data_dir", lambda: tmp_path)

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["version"] == "2.0.0"
        assert "settings" in hdata

        # Kalıcı ayar güncelle & geri oku
        put_settings = client.put(
            "/api/settings",
            json={
                "default_mode": "contrast_boost",
                "pdf_page_size": "letter",
                "pdf_margin_mm": 10.0,
                "pdf_jpeg_quality": 88,
                "pdf_searchable_ocr": False,
                "last_batch_source_dir": str(tmp_path),
            },
        )
        assert put_settings.status_code == 200
        assert put_settings.json()["default_mode"] == "contrast_boost"
        assert client.get("/api/settings").json()["pdf_page_size"] == "letter"

        # 2 sayfalık PDF + 1 eğik metin görseli yükle
        pdf_bytes = _make_pdf_bytes(["PDF Sayfa Bir", "PDF Sayfa Iki"])
        skewed_img = _make_text_page_image(skew_deg=-4.5)
        skewed_jpg = encode_image_bytes(skewed_img, ext=".jpg", quality=92)

        upload = client.post(
            "/api/pages/upload",
            files=[
                ("files", ("tarama.pdf", pdf_bytes, "application/pdf")),
                ("files", ("egik_sayfa.jpg", skewed_jpg, "image/jpeg")),
            ],
            data={"default_mode": "magic_white"},
        )
        assert upload.status_code == 200
        added = upload.json()["added"]
        assert len(added) == 3

        skew_page_id = added[2]["page_id"]

        # Otomatik hizalama (Deskew)
        deskew_res = client.post(f"/api/pages/{skew_page_id}/deskew")
        assert deskew_res.status_code == 200
        djson = deskew_res.json()
        assert djson["applied"] is True
        assert abs(djson["angle_deg"] - 4.5) < 1.5

        # Tekli JPG indirme
        dl_jpg = client.get(f"/api/pages/{skew_page_id}/download?fmt=jpg")
        assert dl_jpg.status_code == 200
        assert dl_jpg.content[:2] == b"\xff\xd8"

        # Canlı histogram
        hist_res = client.get(f"/api/pages/{skew_page_id}/histogram")
        assert hist_res.status_code == 200
        h_json = hist_res.json()
        assert h_json["bins"] == 64
        assert len(h_json["luma"]) == 64 and sum(h_json["luma"]) > 0

        # Sayfa çoğaltma (Duplicate)
        dup_res = client.post(f"/api/pages/{added[0]['page_id']}/duplicate")
        assert dup_res.status_code == 200
        assert "_kopya" in dup_res.json()["filename"]
        assert len(client.get("/api/pages").json()) == 4

        # Tüm sayfalara OCR ve UTF-8 BOM CSV harcama raporu
        ocr_all = client.post("/api/pages/ocr-all")
        assert ocr_all.status_code == 200
        assert len(ocr_all.json()) == 4

        csv_res = client.post("/api/export/receipts-csv")
        assert csv_res.status_code == 200
        assert csv_res.content.startswith(b"\xef\xbb\xbf")
        assert "Sayfa No" in csv_res.content.decode("utf-8-sig")
