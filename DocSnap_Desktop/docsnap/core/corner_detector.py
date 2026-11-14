"""Çoklu stratejili akıllı belge sınır (4 köşe) tespiti ve nokta sıralama."""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

from docsnap.config import MAX_DETECTION_DIM
from docsnap.core.image_utils import resize_max_dim
from docsnap.models import CornerDetectionResult, Point2D


def default_full_corners(
    width: int,
    height: int,
    margin_ratio: float = 0.0,
) -> List[Point2D]:
    """Verilen boyut için [TL, TR, BR, BL] köşe listesi üretir."""
    dx = max(0.0, width * margin_ratio)
    dy = max(0.0, height * margin_ratio)
    w_end = max(dx + 1.0, float(width - 1) - dx)
    h_end = max(dy + 1.0, float(height - 1) - dy)
    return [
        Point2D(x=round(dx, 2), y=round(dy, 2)),
        Point2D(x=round(w_end, 2), y=round(dy, 2)),
        Point2D(x=round(w_end, 2), y=round(h_end, 2)),
        Point2D(x=round(dx, 2), y=round(h_end, 2)),
    ]


def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    """4 noktayı kendi merkezine göre tutarlı saat yönünde [TL, TR, BR, BL] sıralar.

    Görüntü koordinatlarında (x sağa, y aşağı artar) merkez etrafındaki atan2
    açısı saat yönünde sıralama sağlar; ardından (x + y) toplamı en küçük olan
    tepe noktası Sol-Üst (TL) kabul edilerek döngü kaydırılır.
    """
    pts_arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centroid = pts_arr.mean(axis=0)
    angles = np.arctan2(pts_arr[:, 1] - centroid[1], pts_arr[:, 0] - centroid[0])
    cyclic = pts_arr[np.argsort(angles)]
    tl_idx = int(np.argmin(cyclic.sum(axis=1)))
    return np.roll(cyclic, -tl_idx, axis=0)


def _angle_cosine(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """p1 köşesindeki p1->p0 ve p1->p2 vektörlerinin mutlak kosinüsünü döndürür."""
    v1 = p0 - p1
    v2 = p2 - p1
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-6:
        return 1.0
    return abs(float(np.dot(v1, v2)) / denom)


def _evaluate_quad_score(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    edge_map: np.ndarray,
) -> float | None:
    """Aday dörtgenin geçerliliğini denetler ve kalite skoru hesaplar."""
    ordered = order_points_clockwise(quad)
    contour = ordered.reshape(-1, 1, 2).astype(np.float32)

    if not cv2.isContourConvex(contour):
        return None

    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(contour))
    area_ratio = area / max(img_area, 1.0)
    if area_ratio < 0.08 or area_ratio > 0.985:
        return None

    # Kenar uzunlukları ve iç açılar (aşırı sivri/bozuk şekilleri ele)
    cosines: List[float] = []
    min_side = float("inf")
    for idx in range(4):
        p_prev = ordered[(idx - 1) % 4]
        p_curr = ordered[idx]
        p_next = ordered[(idx + 1) % 4]
        side_len = float(np.linalg.norm(p_next - p_curr))
        min_side = min(min_side, side_len)
        cos_val = _angle_cosine(p_prev, p_curr, p_next)
        if cos_val > 0.88:  # ~28 dereceden küçük / 152'den büyük iç açıyı reddet
            return None
        cosines.append(cos_val)

    if min_side < min(img_w, img_h) * 0.10:
        return None

    # Dörtgen çevresi boyunca kenar haritası örtüşmesi
    edge_support = _border_edge_support(ordered, edge_map)
    orthogonality = max(0.0, 1.0 - float(np.mean(cosines)))

    # Yalnızca tüm çerçeveyi (area_ratio > 0.92) kaplayan dış kenarlara ceza uygula
    xs = ordered[:, 0]
    ys = ordered[:, 1]
    border_hits = int(
        np.sum((xs <= 2) | (xs >= img_w - 3) | (ys <= 2) | (ys >= img_h - 3))
    )
    border_penalty = 0.28 if (area_ratio > 0.92 and border_hits >= 3) else 0.0

    score = (
        0.48 * min(area_ratio / 0.72, 1.0)
        + 0.34 * orthogonality
        + 0.28 * edge_support
        - border_penalty
    )
    return float(max(0.0, score))


def _border_edge_support(ordered: np.ndarray, edge_map: np.ndarray) -> float:
    """Dörtgen kenarları boyunca kenar piksellerinin destek oranını ölçer."""
    h, w = edge_map.shape[:2]
    hits = 0
    total = 0
    for idx in range(4):
        p1 = ordered[idx]
        p2 = ordered[(idx + 1) % 4]
        for t in np.linspace(0.05, 0.95, 16):
            cx = int(round(p1[0] + (p2[0] - p1[0]) * t))
            cy = int(round(p1[1] + (p2[1] - p1[1]) * t))
            x0, x1 = max(0, cx - 2), min(w, cx + 3)
            y0, y1 = max(0, cy - 2), min(h, cy + 3)
            if x1 > x0 and y1 > y0 and np.any(edge_map[y0:y1, x0:x1] > 0):
                hits += 1
            total += 1
    return hits / max(total, 1)


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Görüntü medyanına göre dinamik alt/üst Canny eşikleri hesaplar."""
    med = float(np.median(gray))
    lower = int(max(15, (1.0 - sigma) * med))
    upper = int(min(240, max(lower + 30, (1.0 + sigma) * med)))
    return cv2.Canny(gray, lower, upper)


def _generate_candidate_maps(work_bgr: np.ndarray) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Farklı aydınlatma ve arka planlar için aday kenar/ikili haritalar üretir."""
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    lab_l = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    hsv_s = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    k9 = np.ones((9, 9), np.uint8)

    maps: List[Tuple[str, np.ndarray, np.ndarray]] = []

    # 1. Morfolojik Kapatma + Dinamik Canny (metin/yazı detaylarını silip sayfa kenarını korur)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k9, iterations=2)
    blurred_close = cv2.GaussianBlur(closed, (5, 5), 0)
    edges_close = cv2.dilate(_auto_canny(blurred_close), k3, iterations=1)
    maps.append(("morph_canny", edges_close, edges_close))

    # 2. Bilateral Filtre + Canny (dokulu masa zemininde keskin sınır)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
    edges_bilateral = cv2.dilate(cv2.Canny(bilateral, 35, 130), k3, iterations=1)
    maps.append(("bilateral_canny", edges_bilateral, edges_bilateral))

    # 3. Otsu Eşikleme (LAB L kanalı — koyu masada beyaz kağıt veya tersi)
    blur_l = cv2.GaussianBlur(lab_l, (7, 7), 0)
    _, otsu_light = cv2.threshold(blur_l, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_light = cv2.morphologyEx(otsu_light, cv2.MORPH_CLOSE, k5, iterations=2)
    otsu_edges = cv2.dilate(cv2.Canny(otsu_light, 50, 150), k3, iterations=1)
    maps.append(("otsu_light", otsu_light, otsu_edges))

    _, otsu_dark = cv2.threshold(blur_l, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    otsu_dark = cv2.morphologyEx(otsu_dark, cv2.MORPH_CLOSE, k5, iterations=2)
    otsu_dark_edges = cv2.dilate(cv2.Canny(otsu_dark, 50, 150), k3, iterations=1)
    maps.append(("otsu_dark", otsu_dark, otsu_dark_edges))

    # 4. Doygunluk farkı (renkli masa üzerinde beyaz kağıt)
    blur_s = cv2.GaussianBlur(hsv_s, (7, 7), 0)
    _, sat_inv = cv2.threshold(blur_s, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sat_inv = cv2.morphologyEx(sat_inv, cv2.MORPH_CLOSE, k5, iterations=2)
    sat_edges = cv2.dilate(cv2.Canny(sat_inv, 50, 150), k3, iterations=1)
    maps.append(("saturation_mask", sat_inv, sat_edges))

    # 5. Düşük eşikli ince kenar haritası (açık zemin üzerinde beyaz kağıt/kart)
    k15 = np.ones((15, 15), np.uint8)
    closed_subtle = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k15)
    subtle_blur = cv2.GaussianBlur(closed_subtle, (3, 3), 0)
    subtle_edges = cv2.dilate(cv2.Canny(subtle_blur, 8, 28), k3, iterations=1)
    maps.append(("subtle_canny", subtle_edges, subtle_edges))

    return maps


def _clip_points(pts: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = pts.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], 0.0, float(max(0, width - 1)))
    clipped[:, 1] = np.clip(clipped[:, 1], 0.0, float(max(0, height - 1)))
    return clipped


def detect_document_corners(image: np.ndarray) -> CornerDetectionResult:
    """Belge görüntüsünde en olası 4 köşeyi otomatik tespit eder."""
    orig_h, orig_w = image.shape[:2]
    work_bgr, scale = resize_max_dim(image, MAX_DETECTION_DIM)
    work_h, work_w = work_bgr.shape[:2]

    best_score = -1.0
    best_quad: np.ndarray | None = None
    best_strategy = "fallback_inset"

    largest_rect_score = -1.0
    largest_rect_quad: np.ndarray | None = None
    largest_rect_strategy = "min_area_rect"

    candidate_maps = _generate_candidate_maps(work_bgr)

    for strategy_name, binary_or_edge, edge_support_map in candidate_maps:
        contours, _ = cv2.findContours(
            binary_or_edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 0.08 * (work_w * work_h):
                continue

            peri = cv2.arcLength(contour, True)
            if peri <= 0:
                continue

            hull = cv2.convexHull(contour)
            hull_peri = cv2.arcLength(hull, True)

            for poly_target, base_peri in ((contour, peri), (hull, hull_peri)):
                for eps in (0.018, 0.028, 0.04, 0.055):
                    approx = cv2.approxPolyDP(poly_target, eps * base_peri, True)
                    if len(approx) == 4:
                        score = _evaluate_quad_score(
                            approx, work_w, work_h, edge_support_map
                        )
                        if score is not None and score > best_score:
                            best_score = score
                            best_quad = order_points_clockwise(approx)
                            best_strategy = strategy_name
                        break

            # Yedek aday: döndürülmüş minimum sınırlayıcı dikdörtgen
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            rect_score = _evaluate_quad_score(box, work_w, work_h, edge_support_map)
            if rect_score is not None and rect_score > largest_rect_score:
                largest_rect_score = rect_score
                largest_rect_quad = order_points_clockwise(box)
                largest_rect_strategy = f"{strategy_name}_rect"

    chosen_quad: np.ndarray | None = None
    confidence = 0.0
    auto_detected = False

    if best_quad is not None and best_score >= 0.32:
        chosen_quad = best_quad
        confidence = min(1.0, round(best_score, 3))
        auto_detected = True
    elif largest_rect_quad is not None and largest_rect_score >= 0.36:
        chosen_quad = largest_rect_quad
        confidence = min(0.82, round(largest_rect_score * 0.85, 3))
        best_strategy = largest_rect_strategy
        auto_detected = True

    if chosen_quad is not None:
        scaled = chosen_quad / scale if scale > 0 else chosen_quad
        ordered = order_points_clockwise(_clip_points(scaled, orig_w, orig_h))
        points = [
            Point2D(x=round(float(p[0]), 2), y=round(float(p[1]), 2)) for p in ordered
        ]
        return CornerDetectionResult(
            corners=points,
            confidence=confidence,
            strategy=best_strategy,
            auto_detected=auto_detected,
        )

    return CornerDetectionResult(
        corners=default_full_corners(orig_w, orig_h, margin_ratio=0.05),
        confidence=0.0,
        strategy="fallback_inset",
        auto_detected=False,
    )
