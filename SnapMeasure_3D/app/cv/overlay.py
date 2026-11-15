"""Ölçü çizgileri, referans çerçevesi ve perspektifli AR 'Sığar mı?' kutusu çizim modülü."""

from typing import List, Optional, Tuple
import cv2
import numpy as np

from .geometry import FitAnalysis, PolygonMeasurement, SegmentMeasurement


def _draw_badge(
    img: np.ndarray,
    text: str,
    center: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.65,
) -> None:
    """Okunaklı arkaplan kutulu etiket çizer."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 10, 7
    x = int(center[0] - tw / 2)
    y = int(center[1] + th / 2)

    h, w = img.shape[:2]
    x = max(pad_x + 4, min(w - tw - pad_x - 4, x))
    y = max(th + pad_y + 4, min(h - baseline - pad_y - 4, y))

    cv2.rectangle(
        img,
        (x - pad_x, y - th - pad_y),
        (x + tw + pad_x, y + baseline + pad_y),
        bg_color,
        -1,
    )
    cv2.putText(img, text, (x, y), font, scale, text_color, thickness, cv2.LINE_AA)


def render_annotated_image(
    image_bgr: np.ndarray,
    ref_quad_px: List[Tuple[float, float]],
    ref_label: str,
    segments: Optional[List[SegmentMeasurement]] = None,
    polygon: Optional[PolygonMeasurement] = None,
    fit: Optional[FitAnalysis] = None,
) -> np.ndarray:
    """Orijinal fotoğraf üzerine referans, ölçüm ve AR 'Sığar mı?' sonucunu çizer."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.55, min(1.1, max(w, h) / 1400.0))

    # 1. Referans çerçevesini çiz (Mavi-Camgöbeği)
    ref_pts = np.asarray(ref_quad_px, dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [ref_pts], True, (255, 200, 0), 3, cv2.LINE_AA)
    for pt in ref_pts.reshape(-1, 2):
        cv2.circle(canvas, (int(pt[0]), int(pt[1])), 6, (255, 230, 80), -1, cv2.LINE_AA)
    ref_center = ref_pts.reshape(-1, 2).mean(axis=0)
    _draw_badge(canvas, ref_label, (int(ref_center[0]), int(ref_center[1]) - 18), (180, 120, 0), scale=font_scale * 0.85)

    # 2. Alan çokgenini çiz (Sarı)
    if polygon and len(polygon.points_px) >= 3:
        poly_pts = np.asarray(polygon.points_px, dtype=np.int32).reshape(-1, 1, 2)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly_pts], (0, 215, 255))
        cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
        cv2.polylines(canvas, [poly_pts], True, (0, 215, 255), 3, cv2.LINE_AA)

        pc = poly_pts.reshape(-1, 2).mean(axis=0)
        _draw_badge(
            canvas,
            f"{polygon.width_cm:.1f} x {polygon.height_cm:.1f} cm ({polygon.area_cm2:.0f} cm2)",
            (int(pc[0]), int(pc[1])),
            (30, 120, 160),
            scale=font_scale,
        )

    # 3. Mesafe çizgilerini çiz (Turuncu-Mor)
    if segments:
        for seg in segments:
            p1 = (int(round(seg.p1_px[0])), int(round(seg.p1_px[1])))
            p2 = (int(round(seg.p2_px[0])), int(round(seg.p2_px[1])))
            cv2.line(canvas, p1, p2, (0, 140, 255), 4, cv2.LINE_AA)
            cv2.circle(canvas, p1, 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 7, (255, 255, 255), -1, cv2.LINE_AA)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            _draw_badge(
                canvas,
                f"{seg.length_cm:.1f} cm ({seg.angle_deg:+.1f} deg)",
                mid,
                (20, 90, 200),
                scale=font_scale,
            )

    # 4. AR 'Sığar mı?' Sanal Kutusunu çiz (Yeşil = Sığar, Kırmızı = Sığmaz)
    if fit and len(fit.projected_item_quad_px) == 4:
        box_pts = np.asarray(fit.projected_item_quad_px, dtype=np.int32).reshape(-1, 1, 2)
        color = (50, 205, 60) if fit.fits else (50, 50, 235)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [box_pts], color)
        cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0, canvas)
        cv2.polylines(canvas, [box_pts], True, color, 4, cv2.LINE_AA)

        status_txt = "SIGAR!" if fit.fits else "SIGMIYOR!"
        bc = box_pts.reshape(-1, 2).mean(axis=0)
        _draw_badge(
            canvas,
            f"{status_txt} ({fit.item_width_cm:.0f}x{fit.item_height_cm:.0f} cm)",
            (int(bc[0]), int(bc[1]) + 24),
            (25, 130, 35) if fit.fits else (30, 30, 180),
            scale=font_scale,
        )

    return canvas


def generate_demo_scene() -> Tuple[np.ndarray, dict]:
    """
    Kullanıcının kamerasız/kartız hemen deneyebilmesi için gerçekçi 25° perspektifli bir sahne üretir.
    İçinde 8.56×5.398 cm referans kart + 45.0×30.0 cm hedef alan (masa/raf nişi) bulunur.
    """
    # Dünya düzlemi: 80 cm × 56 cm (1 cm = 15 px -> 1200 × 840 px)
    px_per_cm = 15.0
    w_cm, h_cm = 80.0, 56.0
    ww, wh = int(w_cm * px_per_cm), int(h_cm * px_per_cm)

    # Ahşap doku + ışık gradyanı
    rng = np.random.default_rng(42)
    base = np.zeros((wh, ww, 3), dtype=np.uint8)
    base[:, :] = (165, 190, 210)
    # Hafif ahşap çizgileri
    for y in range(0, wh, 6):
        delta = int(rng.integers(-10, 11))
        base[y : y + 6, :] = np.clip(base[y : y + 6, :].astype(np.int16) + delta, 0, 255).astype(np.uint8)

    # Hedef alan: 45 × 30 cm dikdörtgen ahşap raf çerçevesi (sol üst (26, 12), sağ alt (71, 42))
    area_world = np.array([[26.0, 12.0], [71.0, 12.0], [71.0, 42.0], [26.0, 42.0]], dtype=np.float32)
    area_px = (area_world * px_per_cm).astype(np.int32)
    cv2.rectangle(base, tuple(area_px[0]), tuple(area_px[2]), (55, 72, 92), -1)
    cv2.rectangle(base, tuple(area_px[0]), tuple(area_px[2]), (235, 235, 240), 4)

    # Referans kredi kartı: 8.56 × 5.398 cm (sol tarafta (8.0, 22.0) konumunda)
    card_x0, card_y0 = 8.0, 22.0
    card_w, card_h = 8.560, 5.398
    card_world = np.array(
        [
            [card_x0, card_y0],
            [card_x0 + card_w, card_y0],
            [card_x0 + card_w, card_y0 + card_h],
            [card_x0, card_y0 + card_h],
        ],
        dtype=np.float32,
    )
    cp = (card_world * px_per_cm).astype(np.int32)
    # Yumuşak gerçekçi gölge + net kenarlı koyu mavi kredi kartı (çip detayıyla)
    shadow_mask = np.zeros((wh, ww), dtype=np.float32)
    cv2.rectangle(shadow_mask, (cp[0][0] + 6, cp[0][1] + 8), (cp[2][0] + 6, cp[2][1] + 8), 1.0, -1)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (15, 15), 5.0)
    base = (base.astype(np.float32) * (1.0 - 0.30 * shadow_mask[:, :, None])).astype(np.uint8)

    cv2.rectangle(base, tuple(cp[0]), tuple(cp[2]), (155, 65, 22), -1)
    # Altın kart çipi
    chip_tl = (int((card_x0 + 1.2) * px_per_cm), int((card_y0 + 1.8) * px_per_cm))
    chip_br = (int((card_x0 + 2.4) * px_per_cm), int((card_y0 + 2.8) * px_per_cm))
    cv2.rectangle(base, chip_tl, chip_br, (80, 195, 230), -1)

    # Gerçekçi 25° perspektif eğimi uygula (üst kenar kameradan daha uzak -> daralmış)
    src_pts = np.array([[0, 0], [ww, 0], [ww, wh], [0, wh]], dtype=np.float32)
    out_w, out_h = 1280, 900
    dst_pts = np.array(
        [
            [180, 110],
            [1100, 130],
            [1220, 820],
            [60, 800],
        ],
        dtype=np.float32,
    )
    h_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(base, h_persp, (out_w, out_h), borderValue=(38, 42, 48))

    # Hafif kamera gürültüsü
    noise = rng.normal(0, 2.5, warped.shape).astype(np.int16)
    warped = np.clip(warped.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    area_warped = cv2.perspectiveTransform((area_world * px_per_cm).reshape(-1, 1, 2), h_persp).reshape(-1, 2)
    card_warped = cv2.perspectiveTransform((card_world * px_per_cm).reshape(-1, 1, 2), h_persp).reshape(-1, 2)

    meta = {
        "ref_type": "credit_card",
        "true_area_width_cm": 45.0,
        "true_area_height_cm": 30.0,
        "suggested_area_px": [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in area_warped],
        "true_card_corners_px": [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in card_warped],
    }
    return warped, meta


def generate_demo_room_scene() -> Tuple[np.ndarray, dict]:
    """
    3D oda demo sahnesi üretir: Gerçek kamera matrisi (standard 1x) ile render edilmiş
    parke zemin, arka/sağ duvar, süpürgelik, yerde A4 kalibrasyon kağıdı (29.7×21.0 cm)
    ve 300×200 cm oturma alanı içerir.
    """
    from .pose3d import build_camera_matrix

    out_w, out_h = 1280, 900
    K = build_camera_matrix(out_w, out_h, lens_mode="standard")

    # Dünya eksenleri (cm): +X sağa, +Y ileri (duvara doğru), +Z yukarı (tavana)
    # Kamera oda içinde ayakta insan boyu (-15, -185, 152) konumunda; odaya doğru ~26° aşağı bakıyor
    cam_pos = np.array([-15.0, -185.0, 152.0], dtype=np.float64)
    target = np.array([135.0, 95.0, 22.0], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_cam = (target - cam_pos)
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)  # OpenCV'de +y aşağı bakar
    R = np.vstack([x_cam, y_cam, z_cam])
    tvec = (-R @ cam_pos).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R)

    def proj(pts_xyz: np.ndarray) -> np.ndarray:
        p2d, _ = cv2.projectPoints(np.asarray(pts_xyz, dtype=np.float32), rvec, tvec, K, None)
        return p2d.reshape(-1, 2)

    img = np.full((out_h, out_w, 3), (218, 214, 206), dtype=np.uint8)

    # 1. Arka duvar (y = 220, z in [0, 260], x in [-120, 360]) ve Sağ duvar (x = 340, y in [-250, 220])
    back_wall = proj(np.array([[-140, 220, 0], [340, 220, 0], [340, 220, 260], [-140, 220, 260]])).astype(np.int32)
    right_wall = proj(np.array([[340, 220, 0], [340, -180, 0], [340, -180, 260], [340, 220, 260]])).astype(np.int32)
    floor_poly = proj(np.array([[-140, 220, 0], [340, 220, 0], [340, -220, 0], [-140, -220, 0]])).astype(np.int32)

    cv2.fillPoly(img, [floor_poly], (96, 126, 156))
    cv2.fillPoly(img, [back_wall], (228, 226, 220))
    cv2.fillPoly(img, [right_wall], (208, 205, 198))

    # Duvar köşe birleşimi ve süpürgelik çizgileri
    cv2.polylines(img, [back_wall], True, (180, 176, 170), 2, cv2.LINE_AA)
    cv2.polylines(img, [right_wall], True, (170, 166, 160), 2, cv2.LINE_AA)
    baseboard_back = proj(np.array([[-140, 220, 10], [340, 220, 10]])).astype(np.int32)
    cv2.line(img, tuple(baseboard_back[0]), tuple(baseboard_back[1]), (155, 150, 145), 3, cv2.LINE_AA)

    # İnce ahşap parke şeritleri (uzunlamasına döşeme tahtaları - dikdörtgen karo yanılgısı oluşturmaz)
    for gx_cm in range(-120, 360, 22):
        pts = proj(np.array([[gx_cm, -200, 0], [gx_cm, 220, 0]])).astype(np.int32)
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), (84, 112, 140), 1, cv2.LINE_AA)

    # Pencere çerçevesi + gökyüzü/perde gradyanı (arka duvarda z in [115, 225], x in [50, 240])
    win_pts = proj(np.array([[50, 220, 115], [240, 220, 115], [240, 220, 225], [50, 220, 225]])).astype(np.int32)
    cv2.fillPoly(img, [win_pts], (210, 226, 238))
    cv2.polylines(img, [win_pts], True, (140, 145, 152), 4, cv2.LINE_AA)
    for x_bar in (113, 177):
        bar = proj(np.array([[x_bar, 220, 115], [x_bar, 220, 225]])).astype(np.int32)
        cv2.line(img, tuple(bar[0]), tuple(bar[1]), (145, 150, 158), 4, cv2.LINE_AA)
    hbar = proj(np.array([[50, 220, 170], [240, 220, 170]])).astype(np.int32)
    cv2.line(img, tuple(hbar[0]), tuple(hbar[1]), (145, 150, 158), 4, cv2.LINE_AA)

    # 2. Yerde A4 Kalibrasyon Kağıdı (21.0 × 29.7 cm dikey -> perspektif altında yüksek çözünürlüklü taban çizgisi)
    a4_world = np.array(
        [
            [50.0, 32.0, 0.0],
            [71.0, 32.0, 0.0],
            [71.0, 2.3, 0.0],
            [50.0, 2.3, 0.0],
        ],
        dtype=np.float32,
    )
    a4_px = proj(a4_world)
    cv2.fillPoly(img, [a4_px.astype(np.int32)], (252, 253, 255))

    # 3. Önerilen oturma alanı (300 × 200 cm -> x in [20, 320], y in [10, 210])
    room_area_world = np.array(
        [
            [20.0, 210.0, 0.0],
            [320.0, 210.0, 0.0],
            [320.0, 10.0, 0.0],
            [20.0, 10.0, 0.0],
        ],
        dtype=np.float32,
    )
    room_area_px = proj(room_area_world)

    meta = {
        "ref_type": "a4",
        "orientation": "vertical",
        "lens_mode": "standard",
        "true_room_width_cm": 300.0,
        "true_room_depth_cm": 200.0,
        "true_camera_height_cm": float(cam_pos[2]),
        "suggested_area_px": [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in room_area_px],
        "true_a4_corners_px": [(round(float(p[0]), 1), round(float(p[1]), 1)) for p in a4_px],
    }
    return img, meta


def generate_aruco_a4_sheet_png(marker_id: int = 0) -> bytes:
    """
    A4 (21.0 x 29.7 cm @ 150 DPI = 1240 x 1754 px) boyutunda, ortasında birebir
    15.0 x 15.0 cm (886 x 886 px) ArUco (DICT_4X4_50) işareti içeren yazdırılabilir PNG üretir.
    """
    sheet_w, sheet_h = 1240, 1754
    marker_px = 886  # 15.0 cm * (150 px / 2.54 cm)
    sheet = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_gray = cv2.aruco.generateImageMarker(dictionary, int(marker_id), marker_px)
    marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

    x0 = (sheet_w - marker_px) // 2
    y0 = 360
    sheet[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr

    # Köşe kılavuz işaretleri
    tick = 26
    for cx, cy, label in [
        (x0, y0, "TL"),
        (x0 + marker_px, y0, "TR"),
        (x0 + marker_px, y0 + marker_px, "BR"),
        (x0, y0 + marker_px, "BL"),
    ]:
        cv2.line(sheet, (cx - tick, cy), (cx + tick, cy), (140, 140, 140), 2, cv2.LINE_AA)
        cv2.line(sheet, (cx, cy - tick), (cx, cy + tick), (140, 140, 140), 2, cv2.LINE_AA)
        cv2.putText(sheet, label, (cx - 18, cy - 12 if cy == y0 else cy + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 110, 110), 2, cv2.LINE_AA)

    # Üst & Alt Türkçe bilgilendirme
    cv2.putText(
        sheet,
        f"OLC & SIGAR MI?  -  ArUco ID#{int(marker_id)} (DICT_4X4_50)",
        (135, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (25, 25, 25),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Gercek Boyut: 15.0 x 15.0 cm  |  Kagit: A4 (21.0 x 29.7 cm)",
        (165, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (70, 70, 70),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "YAZDIRMA NOTU: Olcek %100 (Gercek Boyut / Actual Size) secin!",
        (145, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (30, 80, 200),
        2,
        cv2.LINE_AA,
    )

    # Doğrulama cetveli (15.0 cm)
    ruler_y = y0 + marker_px + 130
    cv2.line(sheet, (x0, ruler_y), (x0 + marker_px, ruler_y), (35, 35, 35), 3, cv2.LINE_AA)
    cv2.line(sheet, (x0, ruler_y - 18), (x0, ruler_y + 18), (35, 35, 35), 3, cv2.LINE_AA)
    cv2.line(sheet, (x0 + marker_px, ruler_y - 18), (x0 + marker_px, ruler_y + 18), (35, 35, 35), 3, cv2.LINE_AA)
    cv2.putText(
        sheet,
        "15.0 cm Dogrulama Cetveli (Baskidan sonra cetvelle olcebilirsiniz)",
        (x0 + 45, ruler_y + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (80, 80, 80),
        2,
        cv2.LINE_AA,
    )

    ok, buf = cv2.imencode(".png", sheet)
    if not ok:
        raise RuntimeError("ArUco A4 sayfası kodlanamadı.")
    return buf.tobytes()
