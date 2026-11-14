"""Çoklu iş parçacıklı toplu klasör işleme ve çok sayfalı PDF oluşturma servisi."""

from __future__ import annotations

import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from docsnap.config import SUPPORTED_IMAGE_EXTENSIONS
from docsnap.core.corner_detector import detect_document_corners
from docsnap.core.filters import apply_document_filter
from docsnap.core.image_utils import load_image_unicode, save_image_unicode
from docsnap.core.pdf_exporter import save_pdf_file
from docsnap.core.perspective import warp_perspective
from docsnap.models import BatchJobStatus, BatchLocalRequest, FilterParams, PageSizeOption


def _natural_sort_key(path: Path):
    """'sayfa_2.jpg' dosyasının 'sayfa_10.jpg' öncesinde gelmesini sağlar."""
    return [
        int(chunk) if chunk.isdigit() else chunk.lower()
        for chunk in re.split(r"(\d+)", path.name)
    ]


def collect_folder_images(folder: Path) -> List[Path]:
    """Klasördeki desteklenen görüntü dosyalarını doğal sırada listeler."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Klasör bulunamadı: {folder}")
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]
    return sorted(files, key=_natural_sort_key)


def process_single_file(
    image_path: Path,
    filter_params: FilterParams,
) -> np.ndarray:
    """Tek bir görüntü dosyasını otomatik köşe tespiti + perspektif + filtre hattından geçirir."""
    bgr = load_image_unicode(image_path)
    detection = detect_document_corners(bgr)
    warped = warp_perspective(bgr, detection.corners)
    return apply_document_filter(warped, filter_params)


class BatchProcessor:
    """Arka planda çalışan toplu tarama işlerini yönetir."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: Dict[str, BatchJobStatus] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)

    def start_job(self, req: BatchLocalRequest) -> BatchJobStatus:
        source_dir = Path(req.source_dir)
        files = collect_folder_images(source_dir)
        if not files:
            raise ValueError(f"Klasörde desteklenen görüntü bulunamadı: {source_dir}")

        out_pdf = (
            Path(req.output_pdf_path)
            if req.output_pdf_path
            else source_dir / "DocSnap_Toplu_Tarama.pdf"
        )

        job_id = uuid.uuid4().hex[:10]
        status = BatchJobStatus(
            job_id=job_id,
            status="queued",
            total=len(files),
            processed=0,
            succeeded=0,
            failed=0,
            output_pdf_path=str(out_pdf),
        )
        with self._lock:
            self._jobs[job_id] = status

        self._executor.submit(self._run_job, job_id, files, out_pdf, req)
        return status.model_copy()

    def _run_job(
        self,
        job_id: str,
        files: List[Path],
        out_pdf: Path,
        req: BatchLocalRequest,
    ) -> None:
        with self._lock:
            self._jobs[job_id].status = "running"

        processed_images: List[Optional[np.ndarray]] = [None] * len(files)
        errors: List[str] = []

        cleaned_dir: Optional[Path] = None
        if req.save_processed_images:
            cleaned_dir = out_pdf.parent / f"{out_pdf.stem}_Sayfalar"
            cleaned_dir.mkdir(parents=True, exist_ok=True)

        def _worker(idx: int, path: Path) -> None:
            try:
                with self._lock:
                    self._jobs[job_id].current_file = path.name
                out_img = process_single_file(path, req.filter_params)
                processed_images[idx] = out_img
                if cleaned_dir is not None:
                    save_image_unicode(cleaned_dir / f"{idx + 1:03d}_{path.stem}.jpg", out_img, quality=92)
                with self._lock:
                    self._jobs[job_id].succeeded += 1
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
                with self._lock:
                    self._jobs[job_id].failed += 1
            finally:
                with self._lock:
                    self._jobs[job_id].processed += 1

        max_workers = min(4, max(1, os.cpu_count() or 2))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, idx, p) for idx, p in enumerate(files)]
            for fut in futures:
                fut.result()

        valid_images = [img for img in processed_images if img is not None]
        if not valid_images:
            with self._lock:
                self._jobs[job_id].status = "failed"
                self._jobs[job_id].errors = errors or ["Hiçbir sayfa işlenemedi."]
            return

        try:
            save_pdf_file(
                output_path=out_pdf,
                images=valid_images,
                page_size=req.page_size,
                margin_mm=req.margin_mm,
                jpeg_quality=90,
                searchable_ocr=req.searchable_ocr,
            )
            with self._lock:
                self._jobs[job_id].status = "completed"
                self._jobs[job_id].current_file = None
                self._jobs[job_id].errors = errors
        except Exception as exc:
            with self._lock:
                self._jobs[job_id].status = "failed"
                self._jobs[job_id].errors = errors + [f"PDF kaydı başarısız: {exc}"]

    def get_job(self, job_id: str) -> BatchJobStatus:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Toplu işlem bulunamadı: {job_id}")
            return job.model_copy()
