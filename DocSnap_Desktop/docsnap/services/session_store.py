"""Çok sayfalı belge oturumu, önbellek, geri alma (Undo) ve sayfa yönetimi."""

from __future__ import annotations

import shutil
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from docsnap.config import (
    MAX_PREVIEW_DIM,
    PRESET_DEFAULTS,
    TEMP_ROOT,
    THUMBNAIL_MAX_DIM,
)
from docsnap.core.corner_detector import (
    default_full_corners,
    detect_document_corners,
    order_points_clockwise,
)
from docsnap.core.deskew import deskew_image, estimate_skew_angle
from docsnap.core.filters import apply_document_filter, compute_histogram_data
from docsnap.core.image_utils import (
    encode_image_bytes,
    load_image_from_bytes,
    resize_max_dim,
    rotate_image_90,
)
from docsnap.core.ocr_engine import build_receipts_csv, extract_text_from_image
from docsnap.core.pdf_importer import extract_pdf_pages_as_png
from docsnap.core.perspective import rotate_corners_90, warp_perspective
from docsnap.models import (
    DeskewResult,
    FilterParams,
    HistogramData,
    OcrResult,
    PageInfo,
    Point2D,
    ReceiptFields,
)


@dataclass
class _PageEntry:
    page_id: str
    filename: str
    raw_image_path: Path
    base_width: int
    base_height: int
    rotation: int
    corners: List[Point2D]
    auto_detected: bool
    detection_confidence: float
    detection_strategy: str
    filter_params: FilterParams
    fine_angle_deg: float = 0.0
    undo_stack: List[List[Point2D]] = field(default_factory=list)
    ocr_text: Optional[str] = None
    receipt: Optional[ReceiptFields] = None


class SessionStore:
    """Yüklü sayfaları, köşe geçmişini ve işlenmiş görüntü önizlemelerini yönetir."""

    def __init__(self, session_dir: Path | None = None, cache_capacity: int = 8) -> None:
        self._lock = threading.RLock()
        self._session_dir = session_dir or (TEMP_ROOT / f"session_{uuid.uuid4().hex[:10]}")
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._pages: Dict[str, _PageEntry] = {}
        self._order: List[str] = []
        self._image_cache: OrderedDict[Tuple[str, int], np.ndarray] = OrderedDict()
        self._cache_capacity = cache_capacity

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    def _get_working_image(self, entry: _PageEntry) -> np.ndarray:
        """Sayfanın güncel döndürülmüş BGR matrisini LRU önbellekten döndürür."""
        key = (entry.page_id, entry.rotation % 4)
        if key in self._image_cache:
            self._image_cache.move_to_end(key)
            return self._image_cache[key]

        raw = load_image_from_bytes(entry.raw_image_path.read_bytes())
        rotated = rotate_image_90(raw, entry.rotation)
        self._image_cache[key] = rotated
        if len(self._image_cache) > self._cache_capacity:
            self._image_cache.popitem(last=False)
        return rotated

    def _current_dimensions(self, entry: _PageEntry) -> Tuple[int, int]:
        if (entry.rotation % 2) == 1:
            return entry.base_height, entry.base_width
        return entry.base_width, entry.base_height

    def _to_page_info(self, entry: _PageEntry) -> PageInfo:
        w, h = self._current_dimensions(entry)
        return PageInfo(
            page_id=entry.page_id,
            filename=entry.filename,
            width=w,
            height=h,
            rotation=(entry.rotation * 90) % 360,
            corners=[Point2D(x=c.x, y=c.y) for c in entry.corners],
            auto_detected=entry.auto_detected,
            detection_confidence=entry.detection_confidence,
            detection_strategy=entry.detection_strategy,
            filter_params=entry.filter_params.model_copy(),
            can_undo=len(entry.undo_stack) > 0,
            ocr_text=entry.ocr_text,
            receipt=entry.receipt.model_copy() if entry.receipt else None,
        )

    def _require_entry(self, page_id: str) -> _PageEntry:
        entry = self._pages.get(page_id)
        if entry is None:
            raise KeyError(f"Sayfa bulunamadı: {page_id}")
        return entry

    def add_image_bytes(
        self,
        filename: str,
        raw_bytes: bytes,
        default_mode: str = "magic_white",
    ) -> PageInfo:
        """Yeni bir sayfa ekler, EXIF düzeltir ve otomatik 4 köşe tespiti uygular."""
        bgr = load_image_from_bytes(raw_bytes)
        base_h, base_w = bgr.shape[:2]
        detection = detect_document_corners(bgr)

        page_id = uuid.uuid4().hex[:12]
        raw_path = self._session_dir / f"{page_id}.png"
        raw_path.write_bytes(encode_image_bytes(bgr, ext=".png"))

        preset = PRESET_DEFAULTS.get(default_mode, PRESET_DEFAULTS["magic_white"])
        entry = _PageEntry(
            page_id=page_id,
            filename=Path(filename).name or f"sayfa_{len(self._order) + 1}.png",
            raw_image_path=raw_path,
            base_width=base_w,
            base_height=base_h,
            rotation=0,
            corners=detection.corners,
            auto_detected=detection.auto_detected,
            detection_confidence=detection.confidence,
            detection_strategy=detection.strategy,
            filter_params=FilterParams(**preset),
        )

        with self._lock:
            self._pages[page_id] = entry
            self._order.append(page_id)
            self._image_cache[(page_id, 0)] = bgr
            if len(self._image_cache) > self._cache_capacity:
                self._image_cache.popitem(last=False)
            return self._to_page_info(entry)

    def list_pages(self) -> List[PageInfo]:
        with self._lock:
            return [self._to_page_info(self._pages[pid]) for pid in self._order]

    def get_page(self, page_id: str) -> PageInfo:
        with self._lock:
            return self._to_page_info(self._require_entry(page_id))

    def update_page(
        self,
        page_id: str,
        corners: Optional[List[Point2D]] = None,
        filter_params: Optional[FilterParams] = None,
        record_undo: bool = True,
    ) -> PageInfo:
        with self._lock:
            entry = self._require_entry(page_id)
            if corners is not None:
                if len(corners) != 4:
                    raise ValueError("Tam olarak 4 köşe noktası gönderilmelidir.")
                w, h = self._current_dimensions(entry)
                if record_undo:
                    entry.undo_stack.append([Point2D(x=c.x, y=c.y) for c in entry.corners])
                    if len(entry.undo_stack) > 25:
                        entry.undo_stack.pop(0)

                raw_pts = np.array(
                    [
                        [
                            np.clip(c.x, 0.0, float(max(0, w - 1))),
                            np.clip(c.y, 0.0, float(max(0, h - 1))),
                        ]
                        for c in corners
                    ],
                    dtype=np.float32,
                )
                ordered = order_points_clockwise(raw_pts)
                entry.corners = [
                    Point2D(x=round(float(p[0]), 2), y=round(float(p[1]), 2))
                    for p in ordered
                ]
                entry.fine_angle_deg = 0.0
            if filter_params is not None:
                entry.filter_params = filter_params.model_copy()
            return self._to_page_info(entry)

    def undo_corners(self, page_id: str) -> PageInfo:
        with self._lock:
            entry = self._require_entry(page_id)
            if entry.undo_stack:
                entry.corners = entry.undo_stack.pop()
            return self._to_page_info(entry)

    def redetect_corners(self, page_id: str, full_page: bool = False) -> PageInfo:
        with self._lock:
            entry = self._require_entry(page_id)
            entry.undo_stack.append([Point2D(x=c.x, y=c.y) for c in entry.corners])
            if len(entry.undo_stack) > 25:
                entry.undo_stack.pop(0)

            w, h = self._current_dimensions(entry)
            entry.fine_angle_deg = 0.0
            if full_page:
                entry.corners = default_full_corners(w, h, margin_ratio=0.0)
                entry.auto_detected = False
                entry.detection_confidence = 1.0
                entry.detection_strategy = "manual_full_page"
            else:
                img = self._get_working_image(entry)
                detection = detect_document_corners(img)
                entry.corners = detection.corners
                entry.auto_detected = detection.auto_detected
                entry.detection_confidence = detection.confidence
                entry.detection_strategy = detection.strategy
            return self._to_page_info(entry)

    def rotate_page(self, page_id: str, direction: str = "cw") -> PageInfo:
        with self._lock:
            entry = self._require_entry(page_id)
            old_w, old_h = self._current_dimensions(entry)
            entry.undo_stack.clear()
            entry.corners = rotate_corners_90(
                entry.corners, old_width=old_w, old_height=old_h, direction=direction
            )
            step = 1 if direction == "cw" else -1
            entry.rotation = (entry.rotation + step) % 4
            entry.fine_angle_deg = 0.0
            return self._to_page_info(entry)

    def add_pdf_bytes(
        self,
        filename: str,
        pdf_bytes: bytes,
        default_mode: str = "magic_white",
    ) -> List[PageInfo]:
        """PDF dosyasının tüm sayfalarını çıkarıp kuyruğa ekler."""
        extracted = extract_pdf_pages_as_png(pdf_bytes, filename=filename)
        added: List[PageInfo] = []
        for page_name, png_bytes in extracted:
            added.append(self.add_image_bytes(page_name, png_bytes, default_mode=default_mode))
        return added

    def duplicate_page(self, page_id: str) -> PageInfo:
        """Seçili sayfayı bağımsız kopya olarak hemen sonrasına ekler."""
        with self._lock:
            src_entry = self._require_entry(page_id)
            new_id = uuid.uuid4().hex[:12]
            new_path = self._session_dir / f"{new_id}.png"
            shutil.copy2(src_entry.raw_image_path, new_path)

            stem = Path(src_entry.filename).stem
            suffix = Path(src_entry.filename).suffix or ".png"
            cloned = _PageEntry(
                page_id=new_id,
                filename=f"{stem}_kopya{suffix}",
                raw_image_path=new_path,
                base_width=src_entry.base_width,
                base_height=src_entry.base_height,
                rotation=src_entry.rotation,
                corners=[Point2D(x=c.x, y=c.y) for c in src_entry.corners],
                auto_detected=src_entry.auto_detected,
                detection_confidence=src_entry.detection_confidence,
                detection_strategy=src_entry.detection_strategy,
                filter_params=src_entry.filter_params.model_copy(),
                fine_angle_deg=src_entry.fine_angle_deg,
            )
            self._pages[new_id] = cloned
            idx = self._order.index(page_id)
            self._order.insert(idx + 1, new_id)
            return self._to_page_info(cloned)

    def auto_deskew_page(self, page_id: str) -> DeskewResult:
        """Perspektif sonrası kalan küçük satır eğikliği açısını tespit edip düzeltir."""
        with self._lock:
            entry = self._require_entry(page_id)
            src = self._get_working_image(entry)
            corners = [Point2D(x=c.x, y=c.y) for c in entry.corners]

        warped = warp_perspective(src, corners)
        angle = estimate_skew_angle(warped)
        applied = abs(angle) >= 0.35

        with self._lock:
            entry = self._require_entry(page_id)
            entry.fine_angle_deg = round(angle, 2) if applied else 0.0
            return DeskewResult(
                angle_deg=round(angle, 2),
                applied=applied,
                page=self._to_page_info(entry),
            )

    def apply_filter_to_all(self, filter_params: FilterParams) -> List[PageInfo]:
        with self._lock:
            for pid in self._order:
                self._pages[pid].filter_params = filter_params.model_copy()
            return self.list_pages()

    def reorder_pages(self, page_ids: List[str]) -> List[PageInfo]:
        with self._lock:
            existing = set(self._order)
            filtered = [pid for pid in page_ids if pid in existing]
            missing = [pid for pid in self._order if pid not in filtered]
            self._order = filtered + missing
            return self.list_pages()

    def delete_page(self, page_id: str) -> List[PageInfo]:
        with self._lock:
            entry = self._pages.pop(page_id, None)
            if entry is not None:
                self._order = [pid for pid in self._order if pid != page_id]
                for rot in range(4):
                    self._image_cache.pop((page_id, rot), None)
                entry.raw_image_path.unlink(missing_ok=True)
            return self.list_pages()

    def clear_all(self) -> None:
        with self._lock:
            self._pages.clear()
            self._order.clear()
            self._image_cache.clear()
            for p in self._session_dir.glob("*.png"):
                p.unlink(missing_ok=True)

    def render_source_bytes(self, page_id: str, max_dim: int = 0) -> bytes:
        with self._lock:
            entry = self._require_entry(page_id)
            img = self._get_working_image(entry)
        if max_dim > 0:
            img, _ = resize_max_dim(img, max_dim)
        return encode_image_bytes(img, ext=".jpg", quality=92)

    def render_warped_bytes(
        self,
        page_id: str,
        apply_filter: bool = True,
        max_dim: int = MAX_PREVIEW_DIM,
        quality: int = 90,
    ) -> bytes:
        img = self.render_processed_array(
            page_id=page_id, apply_filter=apply_filter, max_dim=max_dim
        )
        return encode_image_bytes(img, ext=".jpg", quality=quality)

    def render_processed_array(
        self,
        page_id: str,
        apply_filter: bool = True,
        max_dim: int = 0,
    ) -> np.ndarray:
        with self._lock:
            entry = self._require_entry(page_id)
            src = self._get_working_image(entry)
            corners = [Point2D(x=c.x, y=c.y) for c in entry.corners]
            params = entry.filter_params.model_copy()
            fine_angle = entry.fine_angle_deg

        warped = warp_perspective(src, corners)
        if abs(fine_angle) >= 0.15:
            warped = deskew_image(warped, fine_angle)
        if max_dim > 0:
            warped, _ = resize_max_dim(warped, max_dim)
        if apply_filter:
            return apply_document_filter(warped, params)
        return warped

    def compute_histogram(self, page_id: str, bins: int = 64) -> HistogramData:
        preview = self.render_processed_array(page_id=page_id, apply_filter=True, max_dim=800)
        return compute_histogram_data(preview, bins=bins)

    def render_thumbnail_bytes(self, page_id: str) -> bytes:
        return self.render_warped_bytes(
            page_id=page_id, apply_filter=True, max_dim=THUMBNAIL_MAX_DIM, quality=82
        )

    def run_ocr_for_page(self, page_id: str) -> OcrResult:
        processed = self.render_processed_array(page_id=page_id, apply_filter=True, max_dim=2200)
        result = extract_text_from_image(processed)
        with self._lock:
            entry = self._pages.get(page_id)
            if entry is not None and result.available and not result.error:
                entry.ocr_text = result.text
                entry.receipt = result.receipt
        return result

    def run_ocr_all(self) -> List[PageInfo]:
        with self._lock:
            page_ids = list(self._order)
        for pid in page_ids:
            self.run_ocr_for_page(pid)
        return self.list_pages()

    def export_receipts_csv(self) -> bytes:
        with self._lock:
            page_ids = list(self._order)

        rows: List[Dict[str, str]] = []
        for idx, pid in enumerate(page_ids, start=1):
            with self._lock:
                entry = self._pages.get(pid)
                if entry is None:
                    continue
                needs_ocr = entry.ocr_text is None
            if needs_ocr:
                self.run_ocr_for_page(pid)
            with self._lock:
                entry = self._pages.get(pid)
                if entry is None:
                    continue
                r = entry.receipt
                rows.append(
                    {
                        "index": str(idx),
                        "filename": entry.filename,
                        "merchant_guess": (r.merchant_guess or "") if r else "",
                        "date": (r.date or "") if r else "",
                        "tax_amount": (r.tax_amount or "") if r else "",
                        "total_amount": (r.total_amount or "") if r else "",
                        "currency": (r.currency or "") if r else "",
                        "text": (entry.ocr_text or "").replace("\r\n", " ").replace("\n", " "),
                    }
                )
        return build_receipts_csv(rows)

    def export_selected_arrays(self, page_ids: Optional[List[str]] = None) -> List[np.ndarray]:
        with self._lock:
            target_ids = page_ids if page_ids else list(self._order)
            ordered_ids = [pid for pid in target_ids if pid in self._pages]

        return [
            self.render_processed_array(page_id=pid, apply_filter=True, max_dim=0)
            for pid in ordered_ids
        ]

    def cleanup(self) -> None:
        shutil.rmtree(self._session_dir, ignore_errors=True)
