"""Merkezi yapılandırma, ön tanımlı filtre profilleri ve dış araç keşfi."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMP_ROOT = Path(tempfile.gettempdir()) / "docsnap_desktop"

SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

SUPPORTED_PDF_EXTENSIONS = {".pdf"}
SUPPORTED_INPUT_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


def get_user_data_dir() -> Path:
    """Kalıcı ayarlar ve tercihlerin saklandığı kullanıcı dizinini döndürür."""
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "DocSnapDesktop"
    return Path.home() / ".docsnap_desktop"

MAX_PREVIEW_DIM = 1400
MAX_DETECTION_DIM = 900
THUMBNAIL_MAX_DIM = 240

PRESET_LABELS_TR: Dict[str, str] = {
    "magic_white": "Belge Beyazlatma",
    "bw_print": "Siyah-Beyaz Baskı",
    "contrast_boost": "Kontrast Artırılmış",
    "clean_gray": "Temiz Gri Tarama",
    "original": "Orijinal",
}

PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "magic_white": {
        "mode": "magic_white",
        "block_size": 25,
        "c_constant": 11,
        "denoise": 2,
        "shadow_strength": 0.90,
        "paper_whiten": 0.42,
        "contrast": 1.15,
        "brightness": 8,
        "sharpness": 0.45,
        "morph_clean": False,
    },
    "bw_print": {
        "mode": "bw_print",
        "block_size": 25,
        "c_constant": 9,
        "denoise": 1,
        "shadow_strength": 1.0,
        "paper_whiten": 0.0,
        "contrast": 1.20,
        "brightness": 0,
        "sharpness": 0.30,
        "morph_clean": True,
    },
    "contrast_boost": {
        "mode": "contrast_boost",
        "block_size": 25,
        "c_constant": 10,
        "denoise": 1,
        "shadow_strength": 0.45,
        "paper_whiten": 0.12,
        "contrast": 1.35,
        "brightness": 4,
        "sharpness": 0.65,
        "morph_clean": False,
    },
    "clean_gray": {
        "mode": "clean_gray",
        "block_size": 25,
        "c_constant": 10,
        "denoise": 2,
        "shadow_strength": 0.85,
        "paper_whiten": 0.25,
        "contrast": 1.20,
        "brightness": 6,
        "sharpness": 0.40,
        "morph_clean": False,
    },
    "original": {
        "mode": "original",
        "block_size": 25,
        "c_constant": 10,
        "denoise": 0,
        "shadow_strength": 0.0,
        "paper_whiten": 0.0,
        "contrast": 1.0,
        "brightness": 0,
        "sharpness": 0.0,
        "morph_clean": False,
    },
}


def find_tesseract_executable() -> Path | None:
    """Yerel sistemde Tesseract-OCR çalıştırılabilir dosyasını bulur."""
    env_path = os.environ.get("DOCSNAP_TESSERACT_PATH")
    if env_path and Path(env_path).is_file():
        return Path(env_path)

    which_path = shutil.which("tesseract")
    if which_path:
        return Path(which_path)

    candidates = [
        Path.home() / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
