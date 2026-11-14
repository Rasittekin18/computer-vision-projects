"""Unicode G/Ç, EXIF yön düzeltme ve 5 belge iyileştirme filtresi testleri."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from docsnap.config import PRESET_DEFAULTS
from docsnap.core.filters import apply_document_filter
from docsnap.core.image_utils import (
    load_image_from_bytes,
    load_image_unicode,
    save_image_unicode,
)
from docsnap.models import FilterMode, FilterParams


def _make_uneven_shadow_page() -> np.ndarray:
    """Soldan sağa gölgeli ve koyu metinli belge görüntüsü oluşturur."""
    h, w = 500, 400
    grad = np.linspace(95, 245, w, dtype=np.float32)[None, :]
    paper = np.repeat(grad, h, axis=0)
    bgr = np.stack([paper, paper, paper], axis=-1).astype(np.uint8)
    cv2.putText(bgr, "OPEN CV", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 170), 3)
    cv2.putText(bgr, "BELGE", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (25, 25, 25), 3)
    # Sol ve sağ üstte birkaç 1 piksellik parazit nokta
    bgr[40, 40] = (0, 0, 0)
    bgr[40, 350] = (0, 0, 0)
    return bgr


def test_unicode_save_and_load_roundtrip(tmp_path: Path):
    img = _make_uneven_shadow_page()
    unicode_file = tmp_path / "Türkçe Klasör üğişöç" / "fiş_örneği_01.png"
    save_image_unicode(unicode_file, img)
    assert unicode_file.is_file()

    reloaded = load_image_unicode(unicode_file)
    assert reloaded.shape == img.shape
    assert np.array_equal(reloaded, img)


def test_exif_transpose_and_rgba_transparency():
    # Genişliği 80, yüksekliği 40 olan resmi EXIF Orientation=6 (90° CW) ile kaydet -> 40x80 dönmeli
    pil_img = Image.new("RGB", (80, 40), color=(20, 120, 220))
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif.tobytes())

    decoded = load_image_from_bytes(buf.getvalue())
    assert decoded.shape[:2] == (80, 40)

    # Saydam PNG'nin beyaz zemin üzerine birleştirilmesi
    rgba = Image.new("RGBA", (60, 50), color=(0, 0, 0, 0))
    png_buf = io.BytesIO()
    rgba.save(png_buf, format="PNG")
    composited = load_image_from_bytes(png_buf.getvalue())
    assert composited.shape == (50, 60, 3)
    assert np.all(composited == 255)


def test_all_five_filter_modes_and_shadow_reduction():
    shadowed = _make_uneven_shadow_page()
    left_before = float(shadowed[20, 20:60].mean())
    right_before = float(shadowed[20, 330:370].mean())
    assert right_before - left_before > 110.0

    # magic_white sol-sağ gölge farkını ciddi oranda azaltmalı
    magic = apply_document_filter(shadowed, FilterParams(**PRESET_DEFAULTS["magic_white"]))
    left_after = float(magic[20, 20:60].mean())
    right_after = float(magic[20, 330:370].mean())
    assert abs(right_after - left_after) < 35.0
    assert magic.shape == shadowed.shape

    # bw_print ikili değerler üretmeli ve morph_clean 1px lekeyi silmeli
    bw = apply_document_filter(shadowed, FilterParams(**PRESET_DEFAULTS["bw_print"]))
    assert set(np.unique(bw).tolist()).issubset({0, 255})
    assert np.all(bw[40, 40] == 255)

    for mode in ("contrast_boost", "clean_gray", "original"):
        out = apply_document_filter(shadowed, FilterParams(**PRESET_DEFAULTS[mode]))
        assert out.shape == shadowed.shape
        assert out.dtype == np.uint8

    # Orijinal varsayılan parametrelerle piksel eşitliği
    orig_exact = apply_document_filter(shadowed, FilterParams(mode=FilterMode.ORIGINAL, contrast=1.0, brightness=0, sharpness=0.0))
    assert np.array_equal(orig_exact, shadowed)

    # Katı koyu damga/logo içleri Belge Beyazlatma modunda oyulmamalı
    logo_page = np.full((420, 420, 3), 245, dtype=np.uint8)
    cv2.rectangle(logo_page, (140, 140), (280, 280), (15, 15, 15), -1)
    logo_magic = apply_document_filter(logo_page, FilterParams(**PRESET_DEFAULTS["magic_white"]))
    assert float(logo_magic[200:220, 200:220].mean()) < 65.0
