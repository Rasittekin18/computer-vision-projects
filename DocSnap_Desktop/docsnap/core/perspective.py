"""Perspektif düzeltme (warpPerspective) ve 90° köşe dönüşümü modülü."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from docsnap.core.corner_detector import order_points_clockwise
from docsnap.models import Point2D


def _corners_to_array(corners: Sequence[Point2D] | np.ndarray) -> np.ndarray:
    if isinstance(corners, np.ndarray):
        arr = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    else:
        arr = np.array([[c.x, c.y] for c in corners], dtype=np.float32)
    return order_points_clockwise(arr)


def compute_target_size(corners: Sequence[Point2D] | np.ndarray) -> Tuple[int, int]:
    """4 köşe noktasından doğal belge genişlik ve yüksekliğini hesaplar."""
    ordered = _corners_to_array(corners)
    tl, tr, br, bl = ordered

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(16, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(16, int(round(max(height_right, height_left))))

    return max_width, max_height


def warp_perspective(
    image: np.ndarray,
    corners: Sequence[Point2D] | np.ndarray,
    output_size: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Seçili 4 köşeyi dikdörtgen kuşbakışı belge görünümüne düzeltir."""
    src = _corners_to_array(corners)
    target_w, target_h = output_size if output_size is not None else compute_target_size(src)

    dst = np.array(
        [
            [0.0, 0.0],
            [float(target_w - 1), 0.0],
            [float(target_w - 1), float(target_h - 1)],
            [0.0, float(target_h - 1)],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rotate_corners_90(
    corners: Sequence[Point2D],
    old_width: int,
    old_height: int,
    direction: str = "cw",
) -> List[Point2D]:
    """Görüntü 90° döndürüldüğünde 4 köşe koordinatını eşzamanlı günceller."""
    rotated: List[List[float]] = []
    for pt in corners:
        if direction == "cw":
            nx = float(old_height - 1) - pt.y
            ny = pt.x
        else:
            nx = pt.y
            ny = float(old_width - 1) - pt.x
        rotated.append([nx, ny])

    ordered = order_points_clockwise(np.array(rotated, dtype=np.float32))
    return [Point2D(x=round(float(p[0]), 2), y=round(float(p[1]), 2)) for p in ordered]
