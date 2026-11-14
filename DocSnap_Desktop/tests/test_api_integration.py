"""FastAPI uçtan uca oturum, köşe, filtre, PDF/ZIP ve toplu klasör işleme testleri."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from docsnap.api.main import create_app
from docsnap.core.image_utils import encode_image_bytes


def _sample_card_jpg(color_dot=(30, 60, 210)) -> bytes:
    img = np.full((480, 640, 3), (35, 42, 55), dtype=np.uint8)
    cv2.rectangle(img, (80, 60), (560, 420), (240, 240, 240), -1)
    cv2.putText(img, "DOCSNAP TEST", (130, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color_dot, 2)
    return encode_image_bytes(img, ext=".jpg", quality=92)


def test_full_rest_workflow_and_exports():
    app = create_app()
    with TestClient(app) as client:
        # Ana sayfa ve sağlık
        home = client.get("/")
        assert home.status_code == 200
        assert "DocSnap Desktop" in home.text

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert "magic_white" in health["presets"]

        # İki sayfa yükle
        up = client.post(
            "/api/pages/upload",
            files=[
                ("files", ("not_1.jpg", _sample_card_jpg((20, 40, 180)), "image/jpeg")),
                ("files", ("not_2.jpg", _sample_card_jpg((180, 40, 20)), "image/jpeg")),
                ("files", ("gecersiz.txt", b"metin", "text/plain")),
            ],
            data={"default_mode": "magic_white"},
        )
        assert up.status_code == 200
        payload = up.json()
        assert len(payload["added"]) == 2
        assert len(payload["skipped"]) == 1

        p1 = payload["added"][0]
        p2 = payload["added"][1]
        p1_id = p1["page_id"]

        # Köşe güncelle & Geri Al (Undo)
        new_corners = [
            {"x": 90, "y": 70},
            {"x": 550, "y": 70},
            {"x": 550, "y": 410},
            {"x": 90, "y": 410},
        ]
        upd = client.put(
            f"/api/pages/{p1_id}",
            json={"corners": new_corners, "record_undo": True},
        )
        assert upd.status_code == 200
        assert upd.json()["can_undo"] is True

        undo_res = client.post(f"/api/pages/{p1_id}/undo")
        assert undo_res.status_code == 200
        assert undo_res.json()["corners"] == p1["corners"]

        # Döndürme (CW)
        rot_res = client.post(f"/api/pages/{p1_id}/rotate", json={"direction": "cw"})
        assert rot_res.status_code == 200
        assert rot_res.json()["width"] == p1["height"]
        assert rot_res.json()["height"] == p1["width"]

        # Önizlemeler & Tekil PNG indirme
        for endpoint in (
            f"/api/pages/{p1_id}/source",
            f"/api/pages/{p1_id}/preview?filtered=0",
            f"/api/pages/{p1_id}/preview?filtered=1",
            f"/api/pages/{p1_id}/thumbnail",
            f"/api/pages/{p1_id}/download?fmt=png",
        ):
            r = client.get(endpoint)
            assert r.status_code == 200
            assert len(r.content) > 200

        # Sıralama & Tüm sayfalara filtre uygulama
        reordered = client.post(
            "/api/pages/reorder",
            json={"page_ids": [p2["page_id"], p1_id]},
        ).json()
        assert [p["page_id"] for p in reordered] == [p2["page_id"], p1_id]

        applied = client.post(
            "/api/pages/apply-filter-all",
            json={"mode": "bw_print", "block_size": 24, "c_constant": 11},
        ).json()
        assert all(p["filter_params"]["mode"] == "bw_print" for p in applied)
        assert all(p["filter_params"]["block_size"] == 25 for p in applied)

        # Çok sayfalı PDF dışa aktarım
        pdf_res = client.post(
            "/api/export/pdf",
            json={
                "page_size": "a4",
                "margin_mm": 6,
                "jpeg_quality": 85,
                "searchable_ocr": False,
                "filename": "Ders_Notum.pdf",
            },
        )
        assert pdf_res.status_code == 200
        assert pdf_res.content.startswith(b"%PDF")
        doc = pymupdf.open("pdf", pdf_res.content)
        assert doc.page_count == 2
        doc.close()

        # ZIP dışa aktarım
        zip_res = client.post("/api/export/zip", json={})
        assert zip_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
            assert len(zf.namelist()) == 2

        # Kamera kapatma çağrısı kamerasız ortamda güvenli dönmeli
        assert client.post("/api/webcam/stop").status_code == 200

        # Silme ve temizleme
        rem = client.delete(f"/api/pages/{p1_id}").json()
        assert len(rem) == 1
        assert client.post("/api/pages/clear").status_code == 200
        assert client.get("/api/pages").json() == []


def test_batch_folder_processing_to_pdf(tmp_path: Path):
    src_dir = tmp_path / "Türkçe Not Klasörü"
    src_dir.mkdir()
    for idx in range(1, 4):
        (src_dir / f"sayfa_{idx}.jpg").write_bytes(_sample_card_jpg())

    out_pdf = tmp_path / "cikti" / "Toplu_Notlar.pdf"

    app = create_app()
    with TestClient(app) as client:
        start = client.post(
            "/api/batch/start",
            json={
                "source_dir": str(src_dir),
                "output_pdf_path": str(out_pdf),
                "page_size": "a4",
                "save_processed_images": True,
                "searchable_ocr": False,
            },
        )
        assert start.status_code == 200
        job_id = start.json()["job_id"]

        final_job = None
        for _ in range(40):
            status = client.get(f"/api/batch/{job_id}").json()
            if status["status"] in ("completed", "failed"):
                final_job = status
                break
            time.sleep(0.1)

        assert final_job is not None
        assert final_job["status"] == "completed"
        assert final_job["succeeded"] == 3
        assert out_pdf.is_file()

        doc = pymupdf.open(str(out_pdf))
        assert doc.page_count == 3
        doc.close()

        saved_pages = list((out_pdf.parent / f"{out_pdf.stem}_Sayfalar").glob("*.jpg"))
        assert len(saved_pages) == 3
