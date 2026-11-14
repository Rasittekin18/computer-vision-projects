"""Bölüm 3 OpenCV teknikleriyle canlı belge iyileştirme ve temizleme filtreleri."""

from __future__ import annotations

import cv2
import numpy as np

from docsnap.models import FilterMode, FilterParams, HistogramData


def _normalize_odd_kernel(value: int, min_val: int = 3) -> int:
    k = max(min_val, int(value))
    return k if k % 2 == 1 else k + 1


def _estimate_illumination_bg(channel: np.ndarray) -> np.ndarray:
    """Geniş çekirdekli morfolojik genişletme ile kağıt aydınlatma/gölge haritası çıkarır.

    Katı siyah damga/logo içlerinin oyulmaması için kağıt parlaklığının
    %35'inin altına düşmeyen alt sınır korunur ve çekirdek geniş tutulur.
    """
    h, w = channel.shape[:2]
    scale_w = max(32, w // 4)
    scale_h = max(32, h // 4)
    small = cv2.resize(channel, (scale_w, scale_h), interpolation=cv2.INTER_AREA)

    k_size = _normalize_odd_kernel(max(9, min(scale_w, scale_h) // 7), min_val=9)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    dilated = cv2.dilate(small, kernel)
    blur_k = _normalize_odd_kernel(max(k_size, 15), min_val=15)
    bg_small = cv2.GaussianBlur(dilated, (blur_k, blur_k), 0)

    paper_peak = float(np.percentile(small, 92))
    floor_val = max(35.0, 0.35 * paper_peak)
    bg_small = np.maximum(bg_small.astype(np.float32), floor_val).astype(np.uint8)

    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.maximum(bg, 1)


def _remove_shadows(image: np.ndarray, strength: float) -> np.ndarray:
    """Eşitsiz ışık ve telefon gölgelerini bölme normalizasyonu ile dengeler."""
    if strength <= 0.01:
        return image

    if image.ndim == 2:
        bg = _estimate_illumination_bg(image)
        divided = cv2.divide(image, bg, scale=255)
        return cv2.addWeighted(divided, strength, image, 1.0 - strength, 0.0)

    # Renkli mürekkep/kalem tonlarını korumak için aydınlatmayı her BGR kanalına uygula
    planes = cv2.split(image)
    normalized_planes = []
    for plane in planes:
        bg = _estimate_illumination_bg(plane)
        norm = cv2.divide(plane, bg, scale=255)
        blended = cv2.addWeighted(norm, strength, plane, 1.0 - strength, 0.0)
        normalized_planes.append(blended)
    return cv2.merge(normalized_planes)


def _apply_denoise(image: np.ndarray, denoise: int) -> np.ndarray:
    """Yumuşak gürültü azaltma uygular (medyan + Gauss dengeli)."""
    if denoise <= 0:
        return image
    if denoise <= 3:
        k = 3
        return cv2.GaussianBlur(image, (k, k), 0)
    k = _normalize_odd_kernel(min(7, denoise if denoise % 2 == 1 else denoise - 1))
    return cv2.medianBlur(image, k)


def _apply_contrast_brightness(
    image: np.ndarray,
    contrast: float,
    brightness: int,
) -> np.ndarray:
    if abs(contrast - 1.0) < 0.01 and brightness == 0:
        return image
    return cv2.convertScaleAbs(image, alpha=float(contrast), beta=float(brightness))


def _apply_clahe_luminance(image: np.ndarray, clip_limit: float) -> np.ndarray:
    """LAB L kanalında (veya gri görüntüde) uyarlamalı histogram eşitleme (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=max(0.5, clip_limit), tileGridSize=(8, 8))
    if image.ndim == 2:
        return clahe.apply(image)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _apply_sharpen(image: np.ndarray, sharpness: float) -> np.ndarray:
    """Unsharp masking yöntemiyle metin kenarlarını keskinleştirir."""
    if sharpness <= 0.02:
        return image
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.4)
    return cv2.addWeighted(image, 1.0 + sharpness, blurred, -sharpness, 0.0)


def _despeckle_binary(binary: np.ndarray) -> np.ndarray:
    """Siyah-beyaz belgede tek piksellik izole karabiber parazitlerini temizler."""
    kernel = np.ones((2, 2), np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Küçük izole siyah lekeleri (alan <= 3 px) temizle; büyük harf/noktalama kalır
    inverted = cv2.bitwise_not(closed)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    cleaned = closed.copy()
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] <= 2:
            cleaned[labels == label_id] = 255
    return cleaned


def _whiten_paper_highlights(image: np.ndarray, strength: float) -> np.ndarray:
    """Düşük doygunluklu açık gri kağıt lekelerini saf beyaza yaklaştırırken renkli yazıyı korur."""
    if strength <= 0.01:
        return image

    img_f = image.astype(np.float32)
    if image.ndim == 2:
        val_weight = np.clip((img_f - 195.0) / 55.0, 0.0, 1.0)
        blend = val_weight * float(np.clip(strength, 0.0, 1.0))
        out = img_f + (255.0 - img_f) * blend
        return np.clip(out, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat_weight = np.clip((52.0 - hsv[:, :, 1]) / 30.0, 0.0, 1.0)
    val_weight = np.clip((hsv[:, :, 2] - 195.0) / 55.0, 0.0, 1.0)
    mask = (sat_weight * val_weight * float(np.clip(strength, 0.0, 1.0)))[:, :, None]
    out = img_f + (255.0 - img_f) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_histogram_data(image: np.ndarray, bins: int = 64) -> HistogramData:
    """OpenCV `cv2.calcHist` ile Luma ve R/G/B kanal dağılımlarını hesaplar."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def _hist_channel(src: np.ndarray, ch: int) -> list[int]:
        h = cv2.calcHist([src], [ch], None, [bins], [0, 256]).flatten()
        return [int(v) for v in h.tolist()]

    return HistogramData(
        bins=bins,
        luma=_hist_channel(gray, 0),
        blue=_hist_channel(bgr, 0),
        green=_hist_channel(bgr, 1),
        red=_hist_channel(bgr, 2),
    )


def apply_document_filter(image: np.ndarray, params: FilterParams) -> np.ndarray:
    """Belge ön işleme filtre hattını uygular ve 3 kanallı BGR uint8 görüntü döndürür."""
    mode = params.mode

    if mode == FilterMode.ORIGINAL:
        out = _apply_contrast_brightness(image, params.contrast, params.brightness)
        out = _apply_sharpen(out, params.sharpness)
        return out

    if mode == FilterMode.MAGIC_WHITE:
        denoised = _apply_denoise(image, params.denoise)
        lit = _remove_shadows(denoised, params.shadow_strength)
        contrasted = _apply_contrast_brightness(lit, params.contrast, params.brightness)
        clahe_img = _apply_clahe_luminance(contrasted, clip_limit=1.6)
        blended = cv2.addWeighted(contrasted, 0.72, clahe_img, 0.28, 0.0)
        whitened = _whiten_paper_highlights(blended, params.paper_whiten)
        return _apply_sharpen(whitened, params.sharpness)

    if mode == FilterMode.BW_PRINT:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lit = _remove_shadows(gray, params.shadow_strength)
        denoised = _apply_denoise(lit, params.denoise)
        adjusted = _apply_contrast_brightness(denoised, params.contrast, params.brightness)
        block_size = _normalize_odd_kernel(params.block_size, min_val=3)
        binary = cv2.adaptiveThreshold(
            adjusted,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            params.c_constant,
        )
        if params.morph_clean:
            binary = _despeckle_binary(binary)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    if mode == FilterMode.CONTRAST_BOOST:
        denoised = _apply_denoise(image, params.denoise)
        lit = _remove_shadows(denoised, params.shadow_strength)
        clahe_img = _apply_clahe_luminance(lit, clip_limit=2.2 * params.contrast)
        adjusted = _apply_contrast_brightness(clahe_img, params.contrast, params.brightness)
        whitened = _whiten_paper_highlights(adjusted, params.paper_whiten)
        return _apply_sharpen(whitened, params.sharpness)

    if mode == FilterMode.CLEAN_GRAY:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lit = _remove_shadows(gray, params.shadow_strength)
        denoised = _apply_denoise(lit, params.denoise)
        clahe_gray = _apply_clahe_luminance(denoised, clip_limit=1.8)
        adjusted = _apply_contrast_brightness(clahe_gray, params.contrast, params.brightness)
        whitened = _whiten_paper_highlights(adjusted, params.paper_whiten)
        sharpened = _apply_sharpen(whitened, params.sharpness)
        return cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    return image.copy()
