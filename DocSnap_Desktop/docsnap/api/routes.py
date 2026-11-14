"""DocSnap Desktop REST API uç noktaları."""

from __future__ import annotations

import io
import os
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse

from docsnap import __version__
from docsnap.config import (
    MAX_PREVIEW_DIM,
    PRESET_DEFAULTS,
    PRESET_LABELS_TR,
    SUPPORTED_INPUT_EXTENSIONS,
)
from docsnap.core.corner_detector import detect_document_corners
from docsnap.core.image_utils import encode_image_bytes, resize_max_dim
from docsnap.core.ocr_engine import get_ocr_capabilities
from docsnap.core.pdf_exporter import build_pdf_bytes
from docsnap.models import (
    BatchJobStatus,
    BatchLocalRequest,
    DeskewResult,
    ExportPdfRequest,
    FilterParams,
    HistogramData,
    OcrResult,
    PageInfo,
    ReorderRequest,
    RotateRequest,
    UpdatePageRequest,
    UserSettings,
)
from docsnap.services.batch_processor import BatchProcessor, collect_folder_images
from docsnap.services.session_store import SessionStore
from docsnap.services.settings_store import SettingsStore

router = APIRouter(prefix="/api", tags=["docsnap"])


class WebcamManager:
    """OpenCV VideoCapture kaynağını güvenli şekilde açar, kare yakalar ve kapatır."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._camera_index: Optional[int] = None
        self._active = False

    def _ensure_open(self, camera_index: int = 0) -> cv2.VideoCapture:
        if self._cap is not None and self._camera_index != camera_index:
            self._cap.release()
            self._cap = None

        if self._cap is None or not self._cap.isOpened():
            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW if os.name == "nt" else 0)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                raise RuntimeError("Sistemde kullanılabilir bir kamera/webcam bulunamadı.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._cap = cap
            self._camera_index = camera_index
        self._active = True
        return self._cap

    def grab_frame_with_overlay(self, camera_index: int = 0, mirror: bool = False) -> bytes:
        with self._lock:
            cap = self._ensure_open(camera_index)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Kameradan görüntü karesi okunamadı.")

        if mirror:
            frame = cv2.flip(frame, 1)

        preview, _ = resize_max_dim(frame, 960)
        det = detect_document_corners(preview)
        if det.auto_detected:
            pts = [[int(round(p.x)), int(round(p.y))] for p in det.corners]
            poly = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(preview, [poly], True, (74, 222, 128), 3, cv2.LINE_AA)
            for cx, cy in pts:
                cv2.circle(preview, (cx, cy), 6, (56, 189, 248), -1, cv2.LINE_AA)
        return encode_image_bytes(preview, ext=".jpg", quality=85)

    def capture_highres_bytes(self, camera_index: int = 0, mirror: bool = False) -> bytes:
        with self._lock:
            cap = self._ensure_open(camera_index)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Kameradan fotoğraf yakalanamadı.")
        if mirror:
            frame = cv2.flip(frame, 1)
        return encode_image_bytes(frame, ext=".png")

    def stop(self) -> None:
        with self._lock:
            self._active = False
            self._camera_index = None
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    @property
    def is_active(self) -> bool:
        return self._active


def _store(request: Request) -> SessionStore:
    return request.app.state.session_store


def _batch(request: Request) -> BatchProcessor:
    return request.app.state.batch_processor


def _webcam(request: Request) -> WebcamManager:
    return request.app.state.webcam_manager


def _settings(request: Request) -> SettingsStore:
    return request.app.state.settings_store


def _attachment_headers(filename: str) -> Dict[str, str]:
    ascii_fallback = "".join(
        ch if ((ch.isascii() and ch.isalnum()) or ch in "._-") else "_" for ch in filename
    )
    encoded = quote(filename)
    return {
        "Content-Disposition": f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}",
        "Cache-Control": "no-store",
    }


@router.get("/health")
def health(request: Request) -> Dict[str, Any]:
    exe, langs = get_ocr_capabilities()
    return {
        "status": "ok",
        "version": __version__,
        "ocr_available": exe is not None,
        "ocr_languages": langs,
        "presets": PRESET_DEFAULTS,
        "preset_labels": PRESET_LABELS_TR,
        "settings": _settings(request).get().model_dump(),
    }


@router.get("/settings", response_model=UserSettings)
def get_settings(request: Request) -> UserSettings:
    return _settings(request).get()


@router.put("/settings", response_model=UserSettings)
def update_settings(request: Request, body: UserSettings) -> UserSettings:
    return _settings(request).update(body)


@router.get("/pages", response_model=List[PageInfo])
def list_pages(request: Request) -> List[PageInfo]:
    return _store(request).list_pages()


@router.post("/pages/upload")
async def upload_pages(
    request: Request,
    files: List[UploadFile] = File(...),
    default_mode: str = Form("magic_white"),
) -> JSONResponse:
    store = _store(request)
    added: List[Dict[str, Any]] = []
    skipped: List[str] = []

    for f in files:
        name = f.filename or "belge.jpg"
        ext = Path(name).suffix.lower()
        if ext and ext not in SUPPORTED_INPUT_EXTENSIONS:
            skipped.append(f"{name}: Desteklenmeyen uzantı")
            continue
        raw = await f.read()
        if not raw:
            skipped.append(f"{name}: Boş dosya")
            continue
        try:
            if ext == ".pdf":
                pdf_pages = store.add_pdf_bytes(name, raw, default_mode=default_mode)
                added.extend(p.model_dump() for p in pdf_pages)
            else:
                page_info = store.add_image_bytes(name, raw, default_mode=default_mode)
                added.append(page_info.model_dump())
        except Exception as exc:
            skipped.append(f"{name}: {exc}")

    return JSONResponse({"added": added, "skipped": skipped})


@router.post("/pages/import-local-folder")
def import_local_folder(
    request: Request,
    payload: Dict[str, Any],
) -> JSONResponse:
    folder_str = str(payload.get("source_dir", "")).strip()
    default_mode = str(payload.get("default_mode", "magic_white"))
    if not folder_str:
        raise HTTPException(status_code=400, detail="Klasör yolu boş olamaz.")
    folder = Path(folder_str)
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Klasör bulunamadı: {folder}")

    image_paths = collect_folder_images(folder)
    pdf_paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")

    store = _store(request)
    added: List[Dict[str, Any]] = []
    skipped: List[str] = []
    for file_path in [*image_paths, *pdf_paths]:
        try:
            raw = file_path.read_bytes()
            if file_path.suffix.lower() == ".pdf":
                pdf_pages = store.add_pdf_bytes(file_path.name, raw, default_mode=default_mode)
                added.extend(p.model_dump() for p in pdf_pages)
            else:
                page_info = store.add_image_bytes(
                    file_path.name, raw, default_mode=default_mode
                )
                added.append(page_info.model_dump())
        except Exception as exc:
            skipped.append(f"{file_path.name}: {exc}")

    return JSONResponse({"added": added, "skipped": skipped})


@router.post("/pages/clear")
def clear_pages(request: Request) -> Dict[str, str]:
    _store(request).clear_all()
    return {"status": "cleared"}


@router.post("/pages/reorder", response_model=List[PageInfo])
def reorder_pages(request: Request, body: ReorderRequest) -> List[PageInfo]:
    return _store(request).reorder_pages(body.page_ids)


@router.post("/pages/apply-filter-all", response_model=List[PageInfo])
def apply_filter_all(request: Request, params: FilterParams) -> List[PageInfo]:
    return _store(request).apply_filter_to_all(params)


@router.post("/pages/ocr-all", response_model=List[PageInfo])
def ocr_all_pages(request: Request) -> List[PageInfo]:
    return _store(request).run_ocr_all()


@router.put("/pages/{page_id}", response_model=PageInfo)
def update_page(request: Request, page_id: str, body: UpdatePageRequest) -> PageInfo:
    try:
        return _store(request).update_page(
            page_id=page_id,
            corners=body.corners,
            filter_params=body.filter_params,
            record_undo=body.record_undo,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/pages/{page_id}", response_model=List[PageInfo])
def delete_page(request: Request, page_id: str) -> List[PageInfo]:
    return _store(request).delete_page(page_id)


@router.post("/pages/{page_id}/duplicate", response_model=PageInfo)
def duplicate_page(request: Request, page_id: str) -> PageInfo:
    try:
        return _store(request).duplicate_page(page_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/pages/{page_id}/redetect", response_model=PageInfo)
def redetect_page(
    request: Request,
    page_id: str,
    full_page: bool = Query(False),
) -> PageInfo:
    try:
        return _store(request).redetect_corners(page_id, full_page=full_page)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/pages/{page_id}/deskew", response_model=DeskewResult)
def deskew_page(request: Request, page_id: str) -> DeskewResult:
    try:
        return _store(request).auto_deskew_page(page_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/pages/{page_id}/undo", response_model=PageInfo)
def undo_page_corners(request: Request, page_id: str) -> PageInfo:
    try:
        return _store(request).undo_corners(page_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/pages/{page_id}/rotate", response_model=PageInfo)
def rotate_page(request: Request, page_id: str, body: RotateRequest) -> PageInfo:
    try:
        return _store(request).rotate_page(page_id, direction=body.direction)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/pages/{page_id}/histogram", response_model=HistogramData)
def get_page_histogram(request: Request, page_id: str) -> HistogramData:
    try:
        return _store(request).compute_histogram(page_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/pages/{page_id}/source")
def get_page_source(
    request: Request,
    page_id: str,
    max_dim: int = Query(1800, ge=0, le=4000),
) -> Response:
    try:
        jpg = _store(request).render_source_bytes(page_id, max_dim=max_dim)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/pages/{page_id}/preview")
def get_page_preview(
    request: Request,
    page_id: str,
    filtered: bool = Query(True),
    max_dim: int = Query(MAX_PREVIEW_DIM, ge=100, le=4000),
) -> Response:
    try:
        jpg = _store(request).render_warped_bytes(
            page_id=page_id,
            apply_filter=filtered,
            max_dim=max_dim,
            quality=90,
        )
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/pages/{page_id}/thumbnail")
def get_page_thumbnail(request: Request, page_id: str) -> Response:
    try:
        jpg = _store(request).render_thumbnail_bytes(page_id)
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/pages/{page_id}/download")
def download_single_page(
    request: Request,
    page_id: str,
    fmt: str = Query("png", pattern="^(png|jpg)$"),
) -> Response:
    store = _store(request)
    try:
        info = store.get_page(page_id)
        img = store.render_processed_array(page_id, apply_filter=True, max_dim=0)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    ext = ".png" if fmt == "png" else ".jpg"
    media = "image/png" if fmt == "png" else "image/jpeg"
    out_bytes = encode_image_bytes(img, ext=ext, quality=95)
    stem = Path(info.filename).stem
    return Response(
        content=out_bytes,
        media_type=media,
        headers=_attachment_headers(f"{stem}_tarama{ext}"),
    )


@router.post("/pages/{page_id}/ocr", response_model=OcrResult)
def ocr_page(request: Request, page_id: str) -> OcrResult:
    try:
        return _store(request).run_ocr_for_page(page_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/export/pdf")
def export_pdf(request: Request, body: ExportPdfRequest) -> Response:
    images = _store(request).export_selected_arrays(body.page_ids)
    if not images:
        raise HTTPException(status_code=400, detail="Dışa aktarılacak sayfa bulunamadı.")
    pdf_bytes = build_pdf_bytes(
        images=images,
        page_size=body.page_size,
        margin_mm=body.margin_mm,
        jpeg_quality=body.jpeg_quality,
        searchable_ocr=body.searchable_ocr,
    )
    filename = body.filename if body.filename.lower().endswith(".pdf") else f"{body.filename}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers=_attachment_headers(filename),
    )


@router.post("/export/zip")
def export_zip(request: Request, body: ExportPdfRequest) -> Response:
    store = _store(request)
    pages = store.list_pages()
    target_ids = body.page_ids or [p.page_id for p in pages]
    page_map = {p.page_id: p for p in pages}

    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, pid in enumerate(target_ids, start=1):
            if pid not in page_map:
                continue
            arr = store.render_processed_array(pid, apply_filter=True, max_dim=0)
            png_bytes = encode_image_bytes(arr, ext=".png")
            stem = Path(page_map[pid].filename).stem
            zf.writestr(f"{idx:03d}_{stem}.png", png_bytes)
            count += 1

    if count == 0:
        raise HTTPException(status_code=400, detail="Dışa aktarılacak sayfa bulunamadı.")
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="application/zip",
        headers=_attachment_headers("DocSnap_Sayfalar.zip"),
    )


@router.post("/export/receipts-csv")
def export_receipts_csv(request: Request) -> Response:
    store = _store(request)
    if not store.list_pages():
        raise HTTPException(status_code=400, detail="Rapor oluşturmak için sayfa bulunamadı.")
    csv_bytes = store.export_receipts_csv()
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers=_attachment_headers("DocSnap_Fis_Raporu.csv"),
    )


@router.post("/batch/start", response_model=BatchJobStatus)
def start_batch(request: Request, body: BatchLocalRequest) -> BatchJobStatus:
    try:
        return _batch(request).start_job(body)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/batch/{job_id}", response_model=BatchJobStatus)
def get_batch_status(request: Request, job_id: str) -> BatchJobStatus:
    try:
        return _batch(request).get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/webcam/stream")
def webcam_stream(
    request: Request,
    camera: int = Query(0, ge=0, le=5),
    mirror: bool = Query(False),
) -> StreamingResponse:
    mgr = _webcam(request)
    try:
        first_frame = mgr.grab_frame_with_overlay(camera, mirror=mirror)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    def _generator():
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + first_frame + b"\r\n"
        )
        while mgr.is_active:
            try:
                jpg = mgr.grab_frame_with_overlay(camera, mirror=mirror)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                )
            except Exception:
                break
            time.sleep(0.05)

    return StreamingResponse(
        _generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/webcam/capture", response_model=PageInfo)
def webcam_capture(
    request: Request,
    camera: int = Query(0, ge=0, le=5),
    mirror: bool = Query(False),
    default_mode: str = Query("magic_white"),
) -> PageInfo:
    mgr = _webcam(request)
    try:
        png_bytes = mgr.capture_highres_bytes(camera, mirror=mirror)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    filename = f"Kamera_{int(time.time())}.png"
    return _store(request).add_image_bytes(filename, png_bytes, default_mode=default_mode)


@router.post("/webcam/stop")
def webcam_stop(request: Request) -> Dict[str, str]:
    _webcam(request).stop()
    return {"status": "stopped"}


@router.get("/system/pick-folder")
def pick_local_folder() -> Dict[str, Optional[str]]:
    """Windows yerel klasör seçici penceresini açar (yerel masaüstü kullanım için)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Taranacak Görüntü Klasörünü Seçin")
        root.destroy()
        return {"path": selected or None}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Klasör seçici açılamadı: {exc}")


@router.post("/system/reveal-path")
def reveal_path(payload: Dict[str, str]) -> Dict[str, str]:
    target = Path(payload.get("path", "")).resolve()
    if not target.exists():
        raise HTTPException(status_code=404, detail="Hedef yol bulunamadı.")
    if os.name == "nt":
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            os.startfile(str(target))
    return {"status": "opened"}
