"""Türkçe/Unicode dosya yolu güvenli görüntü G/Ç, EXIF yön düzeltme ve boyutlandırma."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def _pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """PIL görüntüsünü EXIF yönü düzeltilmiş 3 kanallı BGR uint8 matrise dönüştürür."""
    transposed = ImageOps.exif_transpose(pil_image)

    if transposed.mode in ("RGBA", "LA") or (
        transposed.mode == "P" and "transparency" in transposed.info
    ):
        rgba = transposed.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba).convert("RGB")
    elif transposed.mode != "RGB":
        composited = transposed.convert("RGB")
    else:
        composited = transposed

    rgb = np.asarray(composited, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Ham bayt verisinden EXIF yönü düzeltilmiş BGR NumPy görüntüsü yükler."""
    if not data:
        raise ValueError("Boş görüntü verisi okunamadı.")
    try:
        with Image.open(io.BytesIO(data)) as pil_img:
            return _pil_to_bgr(pil_img)
    except Exception:
        arr = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("Görüntü formatı çözümlenemedi.")
        return decoded


def load_image_unicode(path: str | Path) -> np.ndarray:
    """Türkçe veya boşluk içeren Windows dosya yollarından güvenli görüntü okur."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {file_path}")
    return load_image_from_bytes(file_path.read_bytes())


def encode_image_bytes(
    image: np.ndarray,
    ext: str = ".jpg",
    quality: int = 92,
) -> bytes:
    """OpenCV BGR/Gray görüntüsünü JPEG veya PNG bayt dizisine kodlar."""
    normalized_ext = ext if ext.startswith(".") else f".{ext}"
    ext_lower = normalized_ext.lower()
    params: list[int] = []
    if ext_lower in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(quality, 10, 100))]
    elif ext_lower == ".webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, int(np.clip(quality, 10, 100))]
    elif ext_lower == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]

    success, encoded = cv2.imencode(normalized_ext, image, params)
    if not success:
        raise ValueError(f"Görüntü '{normalized_ext}' formatında kodlanamadı.")
    return encoded.tobytes()


def save_image_unicode(
    path: str | Path,
    image: np.ndarray,
    quality: int = 92,
) -> Path:
    """Türkçe dosya yollarına güvenli şekilde görüntü kaydeder."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ext = target.suffix or ".png"
    target.write_bytes(encode_image_bytes(image, ext=ext, quality=quality))
    return target


def resize_max_dim(image: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """En büyük kenarı `max_dim` olacak şekilde oran koruyarak küçültür.

    Returns:
        (resized_image, scale): `scale = resized_width / original_width`.
        Görüntü zaten `max_dim` değerinden küçükse ölçek `1.0` döner.
    """
    h, w = image.shape[:2]
    largest = max(h, w)
    if max_dim <= 0 or largest <= max_dim:
        return image.copy(), 1.0
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def rotate_image_90(image: np.ndarray, steps_cw: int) -> np.ndarray:
    """Görüntüyü saat yönünde `steps_cw * 90` derece döndürür."""
    normalized = steps_cw % 4
    if normalized == 0:
        return image
    rotate_codes = {
        1: cv2.ROTATE_90_CLOCKWISE,
        2: cv2.ROTATE_180,
        3: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    return cv2.rotate(image, rotate_codes[normalized])
