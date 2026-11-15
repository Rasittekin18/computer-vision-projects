"""OpenCV tabanlı çok aşamalı otomatik 4-köşeli referans nesnesi tespiti."""

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class DetectionResult:
    """Referans kart/kağıt tespit sonucu."""

    found: bool
    corners: np.ndarray  # shape (4, 2), sıralı [TL, TR, BR, BL], float32 piksel
    confidence: float  # [0.0, 1.0]
    method: str
    message: str


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    4 köşe noktasını saat yönünde [sol-üst, sağ-üst, sağ-alt, sol-alt] olarak sıralar.
    Merkez açısına göre sıralama kullandığı için 45° döndürülmüş dörtgenlerde de papyon/çaprazlama hatası üretmez.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cw_order = np.argsort(angles)  # Görsel koordinatlarında (+y aşağı) artan açı saat yönüdür
    ordered = pts[cw_order]

    # Başlangıç noktasını sol-üst (x + y toplamı en küçük nokta) yap
    tl_idx = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -tl_idx, axis=0)
    return ordered.astype(np.float32)


def _is_valid_convex_quad(pts: np.ndarray, min_area: float, max_area: float) -> Tuple[bool, float]:
    """Dörtgenin dışbükey, yeterli alana ve makul iç açılara sahip olup olmadığını kontrol eder."""
    if not cv2.isContourConvex(pts.astype(np.float32)):
        return False, 0.0

    area = float(cv2.contourArea(pts))
    if area < min_area or area > max_area:
        return False, 0.0

    # İç açıları kontrol et (çok dar veya 180'e yakın bozuk dörtgenleri ele)
    ordered = order_quad_points(pts)
    cos_scores = []
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_curr = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 12.0 or n2 < 12.0:
            return False, 0.0
        cos_theta = abs(float(np.dot(v1, v2) / (n1 * n2)))
        if cos_theta > 0.88:  # ~28 dereceden dar veya 152'den geniş açı reddedilir
            return False, 0.0
        cos_scores.append(cos_theta)

    # Dikdörtgensellik / perspektif tutarlılığı
    ortho_score = max(0.0, 1.0 - float(np.mean(cos_scores)))
    return True, ortho_score


def _score_quad_candidate(
    quad: np.ndarray,
    gray: np.ndarray,
    grad_mag: np.ndarray,
    expected_aspect: float,
    img_area: float,
    ref_long_cm: float = 8.56,
) -> float:
    """Aday dörtgeni en-boy oranı, kenar gradyan desteği ve fiziksel ölçekle puanlar."""
    ordered = order_quad_points(quad)

    top_len = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_len = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_len = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_len = float(np.linalg.norm(ordered[2] - ordered[1]))

    h_avg = 0.5 * (top_len + bot_len)
    v_avg = 0.5 * (left_len + right_len)
    if min(h_avg, v_avg) < 12.0:
        return -1.0

    # Gözlenen oran: büyük alan/oda çekimlerinde zemindeki A4 perspektiften basık görünebilir
    max_aspect_err = 0.42 if ref_long_cm <= 12.0 else 1.25
    obs_aspect = max(h_avg, v_avg) / min(h_avg, v_avg)
    aspect_err = abs(obs_aspect - expected_aspect) / max(expected_aspect, 1.0)
    if aspect_err > max_aspect_err:
        return -1.0
    aspect_score = max(0.0, 1.0 - aspect_err / max_aspect_err) ** 1.8

    # Karşılıklı kenarlar aşırı tutarsızsa muhtemelen hatalı konturdur
    h_sym = min(top_len, bot_len) / max(top_len, bot_len)
    v_sym = min(left_len, right_len) / max(left_len, right_len)
    sym_score = 0.5 * (h_sym + v_sym)
    if min(h_sym, v_sym) < 0.45:
        return -1.0

    # 4 kenar boyunca ortalama gradyan enerjisi (gerçek fiziksel kenar mı?)
    h, w = grad_mag.shape[:2]
    edge_samples: List[float] = []
    for i in range(4):
        p1 = ordered[i]
        p2 = ordered[(i + 1) % 4]
        for t in np.linspace(0.1, 0.9, 12):
            px = int(round(p1[0] * (1.0 - t) + p2[0] * t))
            py = int(round(p1[1] * (1.0 - t) + p2[1] * t))
            x0, x1 = max(0, px - 1), min(w, px + 2)
            y0, y1 = max(0, py - 1), min(h, py + 2)
            if x1 > x0 and y1 > y0:
                edge_samples.append(float(np.max(grad_mag[y0:y1, x0:x1])))

    edge_strength = min(1.0, (float(np.mean(edge_samples)) if edge_samples else 0.0) / 85.0)

    # Fiziksel boyuta göre beklenen görüntü kaplama oranı
    area_ratio = float(cv2.contourArea(ordered)) / max(img_area, 1.0)
    if ref_long_cm <= 12.0:
        # Kredi kartı sahnede genelde %0.4–%12 yer kaplar; büyük mobilya/raf çerçevelerini baskıla
        if 0.004 <= area_ratio <= 0.12:
            size_bonus = 1.0
        elif area_ratio <= 0.16:
            size_bonus = 0.45
        else:
            size_bonus = 0.05
    else:
        # A4 / A5 kağıt masa veya oda zemininde (%0.8–%40)
        if 0.008 <= area_ratio <= 0.38:
            size_bonus = 1.0
        elif area_ratio < 0.008:
            size_bonus = 0.45
        else:
            size_bonus = 0.35

    total_score = (
        0.42 * aspect_score
        + 0.22 * edge_strength
        + 0.12 * sym_score
        + 0.24 * size_bonus
    )
    return float(total_score)


def _refine_quad_on_image_gradients(image_bgr: np.ndarray, approx_quad: np.ndarray) -> np.ndarray:
    """
    Orijinal tam çözünürlüklü görüntüde her kenarın normali boyunca yönlü gradyan zirvelerini
    parabolik alt-piksel hassasiyetle bulur, kenarlara Huber doğrusu oturtur ve doğruları kesiştirir.
    Yuvarlatılmış kart köşelerini ve ikili maske kaymalarını temizler.
    """
    ordered = order_quad_points(approx_quad)
    h, w = image_bgr.shape[:2]

    gray = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0.7)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    search_r = max(5, min(10, int(round(max(w, h) * 0.006))))
    offsets = np.arange(-search_r, search_r + 1, dtype=np.float32)

    lines = []
    for i in range(4):
        a = ordered[i]
        b = ordered[(i + 1) % 4]
        ab = b - a
        ab_len = float(np.linalg.norm(ab))
        if ab_len < 16.0:
            return ordered

        t_dir = ab / ab_len
        n_dir = np.array([-t_dir[1], t_dir[0]], dtype=np.float32)  # kenara dik birim normal

        edge_pts = []
        for frac in np.linspace(0.15, 0.85, 24):
            base_pt = a + frac * ab
            # Normal boyunca her ofset için |grad . n| profili çıkar
            profile = []
            valid_coords = []
            for d in offsets:
                px = base_pt[0] + d * n_dir[0]
                py = base_pt[1] + d * n_dir[1]
                ix, iy = int(round(px)), int(round(py))
                if 1 <= ix < w - 1 and 1 <= iy < h - 1:
                    proj_g = abs(float(gx[iy, ix] * n_dir[0] + gy[iy, ix] * n_dir[1]))
                    profile.append(proj_g)
                    valid_coords.append((px, py))
            if len(profile) < 5:
                continue

            prof_arr = np.asarray(profile, dtype=np.float32)
            k = int(np.argmax(prof_arr))
            if prof_arr[k] < 12.0:
                continue

            sub_off = 0.0
            if 0 < k < len(prof_arr) - 1:
                denom = float(prof_arr[k - 1] - 2.0 * prof_arr[k] + prof_arr[k + 1])
                if denom < -1e-3:
                    sub_off = max(-0.5, min(0.5, 0.5 * float(prof_arr[k - 1] - prof_arr[k + 1]) / denom))

            best_x = valid_coords[k][0] + sub_off * float(n_dir[0])
            best_y = valid_coords[k][1] + sub_off * float(n_dir[1])
            edge_pts.append([best_x, best_y])

        if len(edge_pts) < 6:
            return ordered

        line = cv2.fitLine(np.array(edge_pts, dtype=np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01)
        vx, vy, x0, y0 = [float(v) for v in line.reshape(4)]
        lines.append((vx, vy, x0, y0))

    refined = []
    for i in range(4):
        vx1, vy1, x1, y1 = lines[(i - 1) % 4]
        vx2, vy2, x2, y2 = lines[i]
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-6:
            return ordered
        dx = x2 - x1
        dy = y2 - y1
        t = (dx * (-vy2) - dy * (-vx2)) / det
        ix = x1 + t * vx1
        iy = y1 + t * vy1
        if math.hypot(ix - ordered[i][0], iy - ordered[i][1]) > max(12.0, search_r * 1.8):
            return ordered
        refined.append([ix, iy])

    return order_quad_points(np.array(refined, dtype=np.float32))


def _generate_binary_candidates(bgr: np.ndarray) -> List[Tuple[str, np.ndarray]]:
    """Farklı ışık ve zemin koşulları için 3 tamamlayıcı kenar/ikili harita üretir."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    candidates: List[Tuple[str, np.ndarray]] = []
    kernel_tight = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # 1. Bilateral + CLAHE Dengeli Canny (hem karanlık hem aydınlık oda zeminlerinde kararlı)
    smooth = cv2.bilateralFilter(enhanced, 9, 75, 75)
    canny1 = cv2.Canny(smooth, 20, 65)
    canny1_closed = cv2.morphologyEx(canny1, cv2.MORPH_CLOSE, kernel_tight, iterations=1)
    candidates.append(("bilateral_canny", canny1_closed))

    # 2. Adaptif Eşikleme (hem koyu kart hem beyaz kağıt için ikili polarite)
    blur = cv2.GaussianBlur(enhanced, (7, 7), 0)
    adapt_inv = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 6
    )
    adapt_inv = cv2.morphologyEx(adapt_inv, cv2.MORPH_CLOSE, kernel_tight, iterations=1)
    candidates.append(("adaptive_thresh", adapt_inv))

    adapt_bright = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, -8
    )
    adapt_bright = cv2.morphologyEx(adapt_bright, cv2.MORPH_OPEN, kernel_tight, iterations=1)
    candidates.append(("adaptive_bright", adapt_bright))

    # 3. Çoklu Kanal Renk/Doygunluk Kenarı (beyaz masa üstünde renkli kartlar için)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s_blur = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    canny_sat = cv2.Canny(s_blur, 15, 55)
    canny_sat = cv2.morphologyEx(canny_sat, cv2.MORPH_CLOSE, kernel_tight, iterations=1)
    candidates.append(("saturation_canny", canny_sat))

    return candidates


def detect_aruco_quad(
    image_bgr: np.ndarray,
    marker_id: Optional[int] = None,
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Görüntü içinde DICT_4X4_50 ArUco işaretçisini sub-pixel doğrulukla arar.
    Bulursa (4x2 float32 [TL, TR, BR, BL], detected_id) döner.
    """
    if not hasattr(cv2, "aruco"):
        return None

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 40
    detector = cv2.aruco.ArucoDetector(dictionary, params)

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)

    best_corners = None
    best_id = -1
    best_area = -1.0

    for cand_img in (gray, clahe):
        corners_list, ids, _ = detector.detectMarkers(cand_img)
        if ids is None or len(ids) == 0:
            continue
        for c, mid_val in zip(corners_list, np.asarray(ids).flatten()):
            mid = int(mid_val)
            if marker_id is not None and mid != marker_id:
                continue
            pts = np.asarray(c, dtype=np.float32).reshape(4, 2)
            area = abs(float(cv2.contourArea(pts)))
            if area > best_area:
                best_area = area
                best_corners = pts
                best_id = mid

    if best_corners is None:
        return None
    return best_corners, best_id


def detect_reference_quad(
    image_bgr: np.ndarray,
    ref_width_cm: float,
    ref_height_cm: float,
    ref_type: str = "",
) -> DetectionResult:
    """
    Fotoğraf içindeki en olası dikdörtgen referans nesnesini (kredi kartı, A4, ArUco vb.) otomatik bulur.
    Bulamazsa kullanıcının sürükleyebileceği merkez yedek dörtgen ve found=False döner.
    """
    if ref_type == "aruco_15":
        aruco_hit = detect_aruco_quad(image_bgr)
        if aruco_hit is not None:
            pts, mid = aruco_hit
            return DetectionResult(
                found=True,
                corners=pts,
                confidence=0.99,
                method=f"aruco_4x4_id{mid}",
                message=f"ArUco ID#{mid} (15×15 cm) sub-pixel hassasiyetle tespit edildi.",
            )

    orig_h, orig_w = image_bgr.shape[:2]
    max_dim = 1400.0
    scale = min(1.0, max_dim / float(max(orig_h, orig_w)))

    if scale < 1.0:
        work = cv2.resize(
            image_bgr,
            (int(round(orig_w * scale)), int(round(orig_h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = image_bgr.copy()

    wh, ww = work.shape[:2]
    img_area = float(wh * ww)
    min_area = img_area * 0.0018
    max_area = img_area * 0.65

    expected_aspect = max(ref_width_cm, ref_height_cm) / max(min(ref_width_cm, ref_height_cm), 1e-6)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)

    best_score = -1.0
    best_quad = None
    best_method = "none"

    ref_long_cm = max(ref_width_cm, ref_height_cm)
    for method_name, binary in _generate_binary_candidates(work):
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:80]

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue

            peri = float(cv2.arcLength(cnt, True))
            if peri <= 0:
                continue

            for eps_ratio in (0.02, 0.035, 0.05):
                approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True)
                if len(approx) != 4:
                    continue

                quad_pts = approx.reshape(4, 2)
                valid, ortho_score = _is_valid_convex_quad(quad_pts, min_area, max_area)
                if not valid:
                    continue

                score = _score_quad_candidate(
                    quad_pts, gray, grad_mag, expected_aspect, img_area, ref_long_cm=ref_long_cm
                )
                if score > 0:
                    score = 0.85 * score + 0.15 * ortho_score
                if score > best_score:
                    best_score = score
                    best_quad = order_quad_points(quad_pts)
                    best_method = method_name

    # Yeterli güven yoksa kullanıcı için güvenli merkez yedek dörtgen döndür
    if best_quad is None or best_score < 0.42:
        box_w = orig_w * 0.28
        box_h = box_w / expected_aspect
        if box_h > orig_h * 0.45:
            box_h = orig_h * 0.35
            box_w = box_h * expected_aspect
        cx, cy = orig_w * 0.5, orig_h * 0.5
        fallback = np.array(
            [
                [cx - box_w / 2, cy - box_h / 2],
                [cx + box_w / 2, cy - box_h / 2],
                [cx + box_w / 2, cy + box_h / 2],
                [cx - box_w / 2, cy + box_h / 2],
            ],
            dtype=np.float32,
        )
        return DetectionResult(
            found=False,
            corners=fallback,
            confidence=max(0.0, float(best_score)) if best_score > 0 else 0.0,
            method="manual_fallback",
            message="Referans kart otomatik olarak net bulunamadı. Lütfen ekrandaki 4 köşeyi kartın köşelerine sürükleyin.",
        )

    # Koordinatları orijinal çözünürlüğe ölçekle ve yönlü gradyan Huber çizgileriyle alt-piksel iyileştir
    full_quad = (best_quad / scale).astype(np.float32)
    full_quad = _refine_quad_on_image_gradients(image_bgr, full_quad)

    confidence = min(0.99, max(0.45, float(best_score)))
    return DetectionResult(
        found=True,
        corners=full_quad,
        confidence=round(confidence, 3),
        method=best_method,
        message="Referans nesnesi otomatik tespit edildi. Gerekirse köşeleri sürükleyerek ince ayar yapabilirsiniz.",
    )
