"""DocSnap Desktop için Pydantic veri modelleri."""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator


class FilterMode(str, Enum):
    """Desteklenen canlı belge ön işleme modları."""

    MAGIC_WHITE = "magic_white"
    BW_PRINT = "bw_print"
    CONTRAST_BOOST = "contrast_boost"
    CLEAN_GRAY = "clean_gray"
    ORIGINAL = "original"


class PageSizeOption(str, Enum):
    """PDF dışa aktarım sayfa boyutu seçenekleri."""

    A4 = "a4"
    LETTER = "letter"
    ORIGINAL = "original"


class Point2D(BaseModel):
    """Görüntü piksel uzayında 2 boyutlu nokta."""

    x: float
    y: float


class FilterParams(BaseModel):
    """Her sayfa için özelleştirilebilir ön işleme parametreleri."""

    mode: FilterMode = FilterMode.MAGIC_WHITE
    block_size: int = Field(default=25, ge=3, le=99)
    c_constant: int = Field(default=11, ge=-30, le=50)
    denoise: int = Field(default=2, ge=0, le=15)
    shadow_strength: float = Field(default=0.90, ge=0.0, le=1.0)
    paper_whiten: float = Field(default=0.42, ge=0.0, le=1.0)
    contrast: float = Field(default=1.15, ge=0.5, le=2.5)
    brightness: int = Field(default=8, ge=-60, le=60)
    sharpness: float = Field(default=0.45, ge=0.0, le=2.0)
    morph_clean: bool = False

    @field_validator("block_size")
    @classmethod
    def ensure_odd_block_size(cls, value: int) -> int:
        return value if value % 2 == 1 else value + 1


class CornerDetectionResult(BaseModel):
    """Otomatik köşe tespiti sonucu ve güven skoru."""

    corners: List[Point2D]
    confidence: float = Field(ge=0.0, le=1.0)
    strategy: str
    auto_detected: bool


class ReceiptFields(BaseModel):
    """OCR metninden ayrıştırılan yapısal fiş/fatura alanları."""

    merchant_guess: Optional[str] = None
    date: Optional[str] = None
    total_amount: Optional[str] = None
    tax_amount: Optional[str] = None
    currency: Optional[str] = None


class OcrResult(BaseModel):
    """Sayfa bazlı OCR metin ve fiş analizi sonucu."""

    available: bool
    languages: List[str] = Field(default_factory=list)
    text: str = ""
    receipt: ReceiptFields = Field(default_factory=ReceiptFields)
    error: Optional[str] = None


class PageInfo(BaseModel):
    """Arayüze dönülen sayfa durum özeti."""

    page_id: str
    filename: str
    width: int
    height: int
    rotation: int = 0
    corners: List[Point2D]
    auto_detected: bool
    detection_confidence: float
    detection_strategy: str
    filter_params: FilterParams
    can_undo: bool = False
    ocr_text: Optional[str] = None
    receipt: Optional[ReceiptFields] = None


class UpdatePageRequest(BaseModel):
    """Sayfa köşe ve/veya filtre güncelleme isteği."""

    corners: Optional[List[Point2D]] = None
    filter_params: Optional[FilterParams] = None
    record_undo: bool = True


class ReorderRequest(BaseModel):
    """Sayfa kuyruğu sıralama isteği."""

    page_ids: List[str]


class RotateRequest(BaseModel):
    """90 derece saat yönü / tersi döndürme isteği."""

    direction: Literal["cw", "ccw"] = "cw"


class ExportPdfRequest(BaseModel):
    """PDF dışa aktarım ayarları."""

    page_ids: Optional[List[str]] = None
    page_size: PageSizeOption = PageSizeOption.A4
    margin_mm: float = Field(default=6.0, ge=0.0, le=30.0)
    jpeg_quality: int = Field(default=90, ge=40, le=100)
    searchable_ocr: bool = False
    filename: str = "DocSnap_Tarama.pdf"


class BatchLocalRequest(BaseModel):
    """Yerel disk klasöründen toplu işleme isteği."""

    source_dir: str
    output_pdf_path: Optional[str] = None
    filter_params: FilterParams = Field(default_factory=FilterParams)
    page_size: PageSizeOption = PageSizeOption.A4
    margin_mm: float = Field(default=6.0, ge=0.0, le=30.0)
    searchable_ocr: bool = False
    save_processed_images: bool = False


class BatchJobStatus(BaseModel):
    """Toplu işleme görev durumu."""

    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    total: int = 0
    processed: int = 0
    succeeded: int = 0
    failed: int = 0
    current_file: Optional[str] = None
    output_pdf_path: Optional[str] = None
    errors: List[str] = Field(default_factory=list)


class HistogramData(BaseModel):
    """Önizleme görüntüsünün 64 dilimli RGB/Luma histogram dağılımı."""

    bins: int = 64
    luma: List[int]
    red: List[int]
    green: List[int]
    blue: List[int]


class DeskewResult(BaseModel):
    """Otomatik eğrilik hizalama sonucu."""

    angle_deg: float
    applied: bool
    page: PageInfo


class UserSettings(BaseModel):
    """Kalıcı kullanıcı tercihleri."""

    default_mode: FilterMode = FilterMode.MAGIC_WHITE
    pdf_page_size: PageSizeOption = PageSizeOption.A4
    pdf_margin_mm: float = Field(default=6.0, ge=0.0, le=30.0)
    pdf_jpeg_quality: int = Field(default=90, ge=40, le=100)
    pdf_searchable_ocr: bool = False
    last_batch_source_dir: str = ""
