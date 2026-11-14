"""Metin satırı yöneliminden ince eğrilik açısı kestirimi ve hizalama (Deskew)."""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    sorted_vals = values[order]
    sorted_w = weights[order]
    cum = np.cumsum(sorted_w)
    cutoff = 0.5 * cum[-1]
    idx = int(np.searchsorted(cum, cutoff))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def _projection_profile_angle(binary_inv: np.ndarray, max_angle: float = 12.0) -> float:
    """Yatay projeksiyon varyansını enbüyükleyen ince eğrilik açısını bulur.

    Pozitif dönüş değeri metin satırlarının saat yönünde (aşağı-sağa) eğik olduğunu gösterir.
    """
    h, w = binary_inv.shape[:2]
    scale = min(1.0, 480.0 / max(h, w, 1))
    if scale < 1.0:
        work = cv2.resize(
            binary_inv,
            (max(32, int(w * scale)), max(32, int(h * scale))),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        work = binary_inv

    wh, ww = work.shape[:2]
    center = (ww / 2.0, wh / 2.0)

    def _score_angle(ang: float) -> float:
        mat = cv2.getRotationMatrix2D(center, ang, 1.0)
        rot = cv2.warpAffine(work, mat, (ww, wh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    coarse_angles = np.arange(-max_angle, max_angle + 0.5, 1.0)
    best_coarse = max(coarse_angles, key=_score_angle)

    fine_angles = np.arange(best_coarse - 1.0, best_coarse + 1.05, 0.25)
    best_fine = max(fine_angles, key=_score_angle)
    return round(float(best_fine), 2)


def estimate_skew_angle(image: np.ndarray, max_angle: float = 15.0) -> float:
    """Belgedeki metin satırlarının yatay eksenden sapma açısını (derece) kestirir.

    Not: OpenCV görüntü uzayında (x sağa, y aşağı) metin soldan sağa aşağı eğiliyorsa
    pozitif açı döndürür; `cv2.getRotationMatrix2D(..., angle, 1.0)` pozitif açıda
    saat yönünün tersine döndürdüğü için döndürme sonrası metin tam yatay (0°) olur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0.0

    # Kenar çerçeve gürültüsünü önlemek için iç bölge üzerinde çalış
    pad_y, pad_x = max(4, int(h * 0.04)), max(4, int(w * 0.04))
    crop = gray[pad_y : h - pad_y, pad_x : w - pad_x]
    if crop.size == 0:
        crop = gray

    bin_inv = cv2.adaptiveThreshold(
        crop,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        12,
    )

    ch, cw = bin_inv.shape[:2]
    kernel_w = max(9, min(31, cw // 30))
    dilated = cv2.dilate(
        bin_inv, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 2)), iterations=1
    )

    lines = cv2.HoughLinesP(
        dilated,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(35, cw // 14),
        minLineLength=max(35, cw // 10),
        maxLineGap=16,
    )

    angles: List[float] = []
    weights: List[float] = []
    if lines is not None:
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            length = math.hypot(dx, dy)
            if length < 20.0:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            if ang > 90.0:
                ang -= 180.0
            elif ang < -90.0:
                ang += 180.0
            if abs(ang) <= max_angle:
                angles.append(ang)
                weights.append(length)

    if len(angles) >= 4:
        hough_ang = _weighted_median(np.array(angles), np.array(weights))
        return round(float(hough_ang), 2)

    return _projection_profile_angle(bin_inv, max_angle=min(max_angle, 12.0))


def deskew_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Verilen derece açısı kadar ince dönüş uygulayarak metni yatay hizalar."""
    if abs(angle_deg) < 0.15:
        return image

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    bg_color = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )
