"""Referans etrafında renk ve kenar analiziyle boş oda zemin dörtgenini otomatik tahmin etme modülü."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .geometry import build_calibrator


@dataclass(frozen=True)
class AutoFloorResult:
    """Otomatik zemin tespiti sonucu."""

    found: bool
    floor_points: List[Tuple[float, float]]
    room_width_cm: float
    room_depth_cm: float
    confidence: float
    message: str


def _largest_rectangle_in_binary_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """
    2D ikili (0/1) ızgara içinde en büyük alana sahip eksen-hizalı dikdörtgeni
    (x0, y0, x1_excl, y1_excl) bulur (O(H*W) histogram yığını algoritması).
    """
    h, w = mask.shape
    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best_rect = (0, 0, 0, 0)

    for y in range(h):
        row = mask[y]
        heights = np.where(row > 0, heights + 1, 0)

        stack: List[Tuple[int, int]] = []  # (start_col, height)
        for x in range(w + 1):
            cur_h = int(heights[x]) if x < w else 0
            start = x
            while stack and stack[-1][1] > cur_h:
                idx, rect_h = stack.pop()
                rect_w = x - idx
                # İnce uzun şeritleri önlemek için kareye yakın alanlara hafif öncelik
                area = rect_h * rect_w
                if area > best_area and rect_h >= 6 and rect_w >= 6:
                    best_area = area
                    best_rect = (idx, y - rect_h + 1, x, y + 1)
                start = idx
            if not stack or stack[-1][1] < cur_h:
                stack.append((start, cur_h))

    return best_rect


def detect_floor_region_quad(
    image_bgr: np.ndarray,
    ref_corners_px: List[Tuple[float, float]],
    ref_long_cm: float,
    ref_short_cm: float,
    orientation: str = "auto",
) -> AutoFloorResult:
    """
    Zemindeki referans kart/A4 homografisini kullanarak fotoğrafı metrik kuş-bakışı
    ızgaraya çevirir, referans çevresindeki homojen zemin bölgesini duvar/mobilya
    kenarlarına kadar izler ve perspektifle uyumlu en büyük boş zemin dörtgenini döner.
    """
    img_h, img_w = image_bgr.shape[:2]
    cal = build_calibrator(ref_corners_px, ref_long_cm, ref_short_cm, orientation=orientation)

    # 1. Referansın hemen dışındaki halkadan (10..30 cm) zemin Lab rengi örnekle
    rw, rh = cal.ref_world_size_cm
    sample_pts_world: List[Tuple[float, float]] = []
    for t in np.linspace(-0.2, 1.2, 9):
        sample_pts_world.extend(
            [
                (float(t * rw), -14.0),
                (float(t * rw), float(rh + 14.0)),
                (-14.0, float(t * rh)),
                (float(rw + 14.0), float(t * rh)),
                (float(t * rw), -26.0),
                (float(t * rw), float(rh + 26.0)),
            ]
        )

    lab = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    sample_px = cal.world_to_img(np.array(sample_pts_world, dtype=np.float32))
    sampled_lab: List[np.ndarray] = []
    for px, py in sample_px:
        ix, iy = int(round(float(px))), int(round(float(py)))
        if 8 <= ix < img_w - 8 and 8 <= iy < img_h - 8:
            patch = lab[iy - 3 : iy + 4, ix - 3 : ix + 4].reshape(-1, 3)
            sampled_lab.append(np.median(patch, axis=0))

    if len(sampled_lab) < 3:
        # Görüntü içinde güvenli merkez yedek dörtgen
        fallback = [
            (round(img_w * 0.20, 1), round(img_h * 0.48, 1)),
            (round(img_w * 0.80, 1), round(img_h * 0.48, 1)),
            (round(img_w * 0.86, 1), round(img_h * 0.88, 1)),
            (round(img_w * 0.14, 1), round(img_h * 0.88, 1)),
        ]
        return AutoFloorResult(
            found=False,
            floor_points=fallback,
            room_width_cm=200.0,
            room_depth_cm=150.0,
            confidence=0.25,
            message="Referans çevresinde yeterli boş zemin görülemedi; tahmini alan yerleştirildi.",
        )

    samples_arr = np.vstack(sampled_lab)
    floor_med = np.median(samples_arr, axis=0)
    mad = np.median(np.abs(samples_arr - floor_med), axis=0)
    tol_L = max(24.0, float(mad[0]) * 4.2 + 12.0)
    tol_ab = max(14.0, float(max(mad[1], mad[2])) * 4.5 + 8.0)

    # 2. Renk benzerliği + Kenar bariyeri haritası
    dL = np.abs(lab[:, :, 0] - floor_med[0]) / tol_L
    da = np.abs(lab[:, :, 1] - floor_med[1]) / tol_ab
    db = np.abs(lab[:, :, 2] - floor_med[2]) / tol_ab
    color_dist = np.sqrt(dL * dL * 0.7 + da * da + db * db)
    floor_like = (color_dist <= 1.35).astype(np.uint8) * 255

    # Duvar süpürgelik & mobilya kenarlarını bariyer olarak çıkar
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    barrier = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    floor_like[barrier > 0] = 0

    # Referans nesnesinin kendi alanı zeminin parçasıdır (maskeyi bölmesin)
    ref_poly = np.round(cal.ref_quad_px).astype(np.int32)
    cv2.fillPoly(floor_like, [ref_poly], 255)

    # 3. Metrik kuş-bakışı ızgaraya warp et (4 cm/piksel, ±320 cm menzil -> 160x160)
    cell_cm = 4.0
    half_range_cm = 320.0
    grid_size = int(round((2.0 * half_range_cm) / cell_cm))  # 160
    cx_w, cy_w = rw * 0.5, rh * 0.5

    # world (cm) -> grid (px): gx = (wx - cx_w + half_range) / cell_cm
    W_to_grid = np.array(
        [
            [1.0 / cell_cm, 0.0, (half_range_cm - cx_w) / cell_cm],
            [0.0, 1.0 / cell_cm, (half_range_cm - cy_w) / cell_cm],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    img_to_grid = W_to_grid @ cal.h_img_to_world
    topdown_mask = cv2.warpPerspective(
        floor_like,
        img_to_grid,
        (grid_size, grid_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Fotoğraf sınırlarını aşan pikselleri de yasak bölge yap
    valid_fov = np.full((img_h, img_w), 255, dtype=np.uint8)
    valid_fov[: int(img_h * 0.03), :] = 0
    valid_fov[int(img_h * 0.97) :, :] = 0
    valid_fov[:, : int(img_w * 0.03)] = 0
    valid_fov[:, int(img_w * 0.97) :] = 0
    topdown_fov = cv2.warpPerspective(
        valid_fov,
        img_to_grid,
        (grid_size, grid_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    topdown_mask = cv2.bitwise_and(topdown_mask, topdown_fov)
    topdown_mask = cv2.morphologyEx(
        topdown_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )

    # Referans merkezinin bulunduğu bağlı zemin bileşenini seç
    seed = grid_size // 2
    num_labels, labels = cv2.connectedComponents((topdown_mask > 127).astype(np.uint8))
    seed_label = int(labels[seed, seed])
    if seed_label == 0:
        comp = (topdown_mask > 127).astype(np.uint8)
    else:
        comp = (labels == seed_label).astype(np.uint8)

    # Güvenli marj için 1 hücre içeri çek ve en büyük iç dikdörtgeni bul
    comp_eroded = cv2.erode(comp, np.ones((3, 3), dtype=np.uint8), iterations=1)
    gx0, gy0, gx1, gy1 = _largest_rectangle_in_binary_mask(comp_eroded)
    if (gx1 - gx0) < 12 or (gy1 - gy0) < 12:
        gx0, gy0, gx1, gy1 = _largest_rectangle_in_binary_mask(comp)

    if (gx1 - gx0) < 12 or (gy1 - gy0) < 12:
        # Kuş-bakışı bileşen çok küçük kaldıysa referans etrafında güvenli 180x140 cm öner
        u_min, u_max = cx_w - 90.0, cx_w + 90.0
        v_min, v_max = cy_w - 85.0, cy_w + 55.0
        found_flag = False
        conf = 0.42
        msg = "Zemin kenarları belirsizdi; referans merkezli tahmini 180×140 cm alan önerildi."
    else:
        u_min = gx0 * cell_cm - half_range_cm + cx_w
        u_max = gx1 * cell_cm - half_range_cm + cx_w
        v_min = gy0 * cell_cm - half_range_cm + cy_w
        v_max = gy1 * cell_cm - half_range_cm + cy_w
        found_flag = True
        area_m2 = ((u_max - u_min) * (v_max - v_min)) / 10000.0
        conf = min(0.95, 0.58 + 0.08 * min(4.5, area_m2))
        msg = f"Zemin otomatik algılandı: yaklaşık {round(u_max - u_min)} × {round(v_max - v_min)} cm boş alan."

    world_quad = np.array([(u_min, v_min), (u_max, v_min), (u_max, v_max), (u_min, v_max)], dtype=np.float32)
    img_pts = cal.world_to_img(world_quad)
    img_quad: List[Tuple[float, float]] = []
    for px, py in img_pts:
        px_clamped = max(6.0, min(float(img_w - 6), float(px)))
        py_clamped = max(6.0, min(float(img_h - 6), float(py)))
        img_quad.append((round(px_clamped, 1), round(py_clamped, 1)))

    return AutoFloorResult(
        found=found_flag,
        floor_points=img_quad,
        room_width_cm=round(float(abs(u_max - u_min)), 1),
        room_depth_cm=round(float(abs(v_max - v_min)), 1),
        confidence=round(float(conf), 2),
        message=msg,
    )
