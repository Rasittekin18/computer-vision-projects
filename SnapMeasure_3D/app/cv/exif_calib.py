"""EXIF meta verisinden gerçek kamera odak uzaklığı (35mm eşdeğeri -> piksel) çıkarma modülü."""

from dataclasses import dataclass
from io import BytesIO
import math
from typing import Optional

from PIL import ExifTags, Image


@dataclass(frozen=True)
class ExifCameraInfo:
    """Fotoğraftan çıkarılan kamera odak ve lens bilgisi."""

    has_exif: bool
    focal_35mm: Optional[float]
    focal_mm: Optional[float]
    focal_length_px: Optional[float]
    hfov_deg: Optional[float]
    suggested_lens_mode: str  # 'wide' | 'standard' | 'tele'
    camera_model: Optional[str]
    summary: str


def _ratio_to_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        if hasattr(val, "numerator") and hasattr(val, "denominator"):
            return float(val.numerator) / float(val.denominator) if val.denominator else None
        if isinstance(val, (tuple, list)) and len(val) == 2 and val[1]:
            return float(val[0]) / float(val[1])
        return float(val)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def extract_camera_exif(raw_bytes: bytes, image_width: int, image_height: int) -> ExifCameraInfo:
    """
    Yüklenen fotoğrafın EXIF verisini okuyarak 35mm eşdeğer odak uzaklığını
    piksel odak uzaklığına (f_px = f_35mm / 36.0 * max(W, H)) dönüştürür.
    """
    max_dim = float(max(image_width, image_height, 1))
    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            exif = im.getexif()
    except Exception:
        exif = None

    if not exif:
        return ExifCameraInfo(
            has_exif=False,
            focal_35mm=None,
            focal_mm=None,
            focal_length_px=None,
            hfov_deg=None,
            suggested_lens_mode="standard",
            camera_model=None,
            summary="EXIF kamera verisi yok (varsayılan 1× lens kullanılıyor).",
        )

    make = str(exif.get(271, "") or "").strip()
    model = str(exif.get(272, "") or "").strip()
    cam_model = f"{make} {model}".strip() or None

    # Exif IFD alt tablosundan (0x8769) odak uzaklıklarını oku
    exif_ifd = {}
    try:
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif) or {}
    except Exception:
        exif_ifd = {}

    focal_35 = _ratio_to_float(exif_ifd.get(41989) or exif.get(41989))
    focal_mm = _ratio_to_float(exif_ifd.get(37386) or exif.get(37386))

    if focal_35 is not None and 8.0 <= focal_35 <= 200.0:
        f_px = round((focal_35 / 36.0) * max_dim, 1)
        hfov = round(math.degrees(2.0 * math.atan(36.0 / (2.0 * focal_35))), 1)
        if focal_35 < 21.0:
            lens_mode = "wide"
        elif focal_35 > 38.0:
            lens_mode = "tele"
        else:
            lens_mode = "standard"

        label = f"{cam_model} · " if cam_model else ""
        return ExifCameraInfo(
            has_exif=True,
            focal_35mm=round(focal_35, 1),
            focal_mm=round(focal_mm, 2) if focal_mm else None,
            focal_length_px=f_px,
            hfov_deg=hfov,
            suggested_lens_mode=lens_mode,
            camera_model=cam_model,
            summary=f"EXIF ({label}{focal_35:.0f}mm eşdeğer, FOV {hfov:.0f}°, f≈{f_px:.0f}px).",
        )

    return ExifCameraInfo(
        has_exif=bool(cam_model or focal_mm),
        focal_35mm=None,
        focal_mm=round(focal_mm, 2) if focal_mm else None,
        focal_length_px=None,
        hfov_deg=None,
        suggested_lens_mode="standard",
        camera_model=cam_model,
        summary=f"EXIF bulundu ({cam_model or 'Kamera'}), ancak 35mm odak etiketi yok — lens seçimi manuel.",
    )
