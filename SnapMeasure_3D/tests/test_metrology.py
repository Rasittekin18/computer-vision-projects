"""Otomatik OpenCV metroloji ve FastAPI PWA entegrasyon testleri."""

import base64
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

# Proje kökünü import yoluna ekle
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.cv import (
    CameraPose3D,
    analyze_fit,
    build_calibrator,
    detect_reference_quad,
    extract_camera_exif,
    generate_aruco_a4_sheet_png,
    generate_demo_room_scene,
    generate_demo_scene,
    get_reference_dimensions,
    order_quad_points,
    plan_room_placement,
)
from app.main import app


client = TestClient(app)


def test_order_quad_points_rotated():
    # 35 derece döndürülmüş dikdörtgenin karışık sıradaki köşeleri
    cx, cy = 400.0, 300.0
    pts = np.array([[320, 220], [500, 260], [470, 390], [290, 350]], dtype=np.float32)
    shuffled = pts[[2, 0, 3, 1]]
    ordered = order_quad_points(shuffled)

    # Sol-üst en küçük x+y toplamına sahip olmalı ve saat yönünde ilerlemeli
    sums = ordered[:, 0] + ordered[:, 1]
    assert int(np.argmin(sums)) == 0
    # Komşu kenarların çapraz çarpımı görsel koordinatlarında pozitif saat yönü vermeli
    v1 = ordered[1] - ordered[0]
    v2 = ordered[3] - ordered[0]
    cross_z = v1[0] * v2[1] - v1[1] * v2[0]
    assert cross_z > 0


def test_detect_and_measure_demo_perspective_scene():
    img, meta = generate_demo_scene()
    long_cm, short_cm = get_reference_dimensions("credit_card")

    det = detect_reference_quad(img, long_cm, short_cm)
    assert det.found is True, f"Referans kart tespit edilemedi: {det.message}"
    assert det.confidence >= 0.5

    # Tespit edilen köşeler gerçek kart köşelerine ortalama 6 pikselden yakın olmalı
    true_card = order_quad_points(np.array(meta["true_card_corners_px"], dtype=np.float32))
    mean_corner_err_px = float(np.mean(np.linalg.norm(det.corners - true_card, axis=1)))
    assert mean_corner_err_px < 6.0, f"Köşe hatası yüksek: {mean_corner_err_px:.2f} px"

    # Tespit edilen referansla 45×30 cm alanı ölç (perspektif altında <%2 hata beklenir)
    cal = build_calibrator(det.corners.tolist(), long_cm, short_cm)
    poly = cal.measure_polygon(meta["suggested_area_px"])
    assert abs(poly.width_cm - meta["true_area_width_cm"]) < 0.8
    assert abs(poly.height_cm - meta["true_area_height_cm"]) < 0.8
    expected_area = meta["true_area_width_cm"] * meta["true_area_height_cm"]
    assert abs(poly.area_cm2 - expected_area) / expected_area < 0.03

    # Üst kenar yatay açısı referansa paralel olduğundan 0°'a yakın olmalı
    seg_top = cal.measure_segment(meta["suggested_area_px"][0], meta["suggested_area_px"][1])
    assert abs(seg_top.length_cm - 45.0) < 0.8
    assert abs(seg_top.angle_deg) < 1.5


def test_analyze_fit_direct_rotated_and_overflow():
    img, meta = generate_demo_scene()
    long_cm, short_cm = get_reference_dimensions("credit_card")
    cal = build_calibrator(meta["true_card_corners_px"], long_cm, short_cm)

    # 1. Doğrudan sığar (42×28 -> 45×30 içine)
    fit_ok = analyze_fit(cal, 42.0, 28.0, area_points_px=meta["suggested_area_px"], allow_rotation=True)
    assert fit_ok.fits is True
    assert fit_ok.rotated_used is False
    assert math.isclose(fit_ok.margin_width_cm, 3.0, abs_tol=0.1)
    assert math.isclose(fit_ok.margin_height_cm, 2.0, abs_tol=0.1)

    # Projeksiyon kutusunu dünyaya geri çevirince 42×28 cm çıkmalı
    proj_poly = cal.measure_polygon(fit_ok.projected_item_quad_px)
    assert math.isclose(max(proj_poly.width_cm, proj_poly.height_cm), 42.0, abs_tol=0.2)
    assert math.isclose(min(proj_poly.width_cm, proj_poly.height_cm), 28.0, abs_tol=0.2)

    # 2. 90° döndürülerek sığar (28×42 -> 45×30 içine)
    fit_rot = analyze_fit(cal, 28.0, 42.0, area_points_px=meta["suggested_area_px"], allow_rotation=True)
    assert fit_rot.fits is True
    assert fit_rot.rotated_used is True

    # 3. Döndürme kapalıysa 28×42 sığmamalı
    fit_no_rot = analyze_fit(cal, 28.0, 42.0, area_points_px=meta["suggested_area_px"], allow_rotation=False)
    assert fit_no_rot.fits is False
    assert fit_no_rot.margin_height_cm < 0

    # 4. Hiçbir şekilde sığmaz (55×40 -> 45×30 içine)
    fit_big = analyze_fit(cal, 55.0, 40.0, area_points_px=meta["suggested_area_px"], allow_rotation=True)
    assert fit_big.fits is False
    assert "SIĞMIYOR" in fit_big.summary


def test_fastapi_endpoints_end_to_end():
    assert client.get("/api/health").status_code == 200
    refs = client.get("/api/references")
    assert refs.status_code == 200
    assert any(r["id"] == "credit_card" for r in refs.json())

    # PWA statik dosyaları erişilebilir olmalı
    assert client.get("/").status_code == 200
    assert client.get("/manifest.json").status_code == 200
    assert client.get("/sw.js").status_code == 200

    # Demo sahne uç noktası
    demo_resp = client.get("/api/demo-scene")
    assert demo_resp.status_code == 200
    demo = demo_resp.json()
    assert demo["detection"]["found"] is True

    # Detect & Measure & Export uç noktaları
    img, meta = generate_demo_scene()
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    det_resp = client.post(
        "/api/detect-reference",
        files={"image": ("demo.jpg", buf.tobytes(), "image/jpeg")},
        data={"ref_type": "credit_card"},
    )
    assert det_resp.status_code == 200
    det_json = det_resp.json()
    assert det_json["found"] is True

    measure_payload = {
        "ref_type": "credit_card",
        "ref_corners": det_json["corners"],
        "segments": [
            {
                "p1": {"x": meta["suggested_area_px"][0][0], "y": meta["suggested_area_px"][0][1]},
                "p2": {"x": meta["suggested_area_px"][1][0], "y": meta["suggested_area_px"][1][1]},
            }
        ],
        "area_points": [{"x": p[0], "y": p[1]} for p in meta["suggested_area_px"]],
        "fit_check": {"item_width_cm": 40.0, "item_height_cm": 25.0, "allow_rotation": True},
    }

    m_resp = client.post("/api/measure", json=measure_payload)
    assert m_resp.status_code == 200
    m_json = m_resp.json()
    # 1280px JPEG sıkıştırmasında 107x64px kartın 9x uzağa projeksiyonunda < 3.0 cm (~%6) tolerans
    assert abs(m_json["segments"][0]["length_cm"] - 45.0) < 3.0
    assert m_json["fit"]["fits"] is True

    exp_resp = client.post(
        "/api/export-annotated",
        files={"image": ("demo.jpg", buf.tobytes(), "image/jpeg")},
        data={"payload": json.dumps(measure_payload)},
    )
    assert exp_resp.status_code == 200
    assert exp_resp.headers["content-type"] == "image/png"
    assert len(exp_resp.content) > 5000


def test_3d_pose_and_sofa_room_placement():
    img, meta = generate_demo_room_scene()
    long_cm, short_cm = get_reference_dimensions("a4")

    det = detect_reference_quad(img, long_cm, short_cm)
    assert det.found is True

    true_a4 = order_quad_points(np.array(meta["true_a4_corners_px"], dtype=np.float32))
    assert float(np.mean(np.linalg.norm(det.corners - true_a4, axis=1))) < 5.0

    pose = CameraPose3D(
        ref_quad_px=det.corners,
        ref_long_cm=long_cm,
        ref_short_cm=short_cm,
        image_width=img.shape[1],
        image_height=img.shape[0],
        orientation=meta["orientation"],
        lens_mode=meta["lens_mode"],
    )
    # Gerçek kamera yüksekliği 152 cm civarında, eğim pozitif olmalı
    assert 135.0 <= pose.camera_height_cm() <= 170.0
    assert pose.camera_tilt_deg() > 10.0

    # 1. Standart 3'lü kanepe (220×95×85) otomatik Arka Duvara yaslanarak sığmalı
    res_fit = plan_room_placement(
        pose, meta["suggested_area_px"], 220.0, 95.0, 85.0, furniture_type="sofa"
    )
    assert res_fit.fits is True
    assert res_fit.wall_index == 0
    assert len(res_fit.faces_px) == 24  # 4 kanepe parçası × 6 yüzey
    assert len(res_fit.wireframe_edges_px) == 48
    # Yükseklik direğinin üst noktası görüntüde tabandan daha yukarıda (küçük y) olmalı
    (bx, by), (tx, ty) = res_fit.height_marker_px
    assert ty < by - 40.0

    # 2. Sağ duvara 90° döndürme (wall_index=1) -> 220 > 216 olduğu için taşma bildirmeli
    res_right = plan_room_placement(
        pose, meta["suggested_area_px"], 220.0, 95.0, 85.0, furniture_type="sofa", wall_index=1
    )
    assert res_right.rotated_90 is True
    assert res_right.wall_index == 1

    # 3. Çok büyük L-koltuk (360×175×85) sığmamalı
    res_big = plan_room_placement(
        pose, meta["suggested_area_px"], 360.0, 175.0, 85.0, furniture_type="l_sofa"
    )
    assert res_big.fits is False
    assert "SIĞMIYOR" in res_big.recommendation


def test_3d_room_endpoints_end_to_end():
    demo_room = client.get("/api/demo-room")
    assert demo_room.status_code == 200
    d = demo_room.json()
    assert d["detection"]["found"] is True

    m3d = client.post(
        "/api/measure-3d",
        json={
            "ref_type": d["ref_type"],
            "ref_orientation": d["orientation"],
            "ref_corners": d["detection"]["corners"],
            "image_width": d["image_width"],
            "image_height": d["image_height"],
            "lens_mode": d["lens_mode"],
            "floor_points": d["suggested_area"],
            "furniture_type": "sofa",
            "item_width_cm": 220.0,
            "item_depth_cm": 95.0,
            "item_height_cm": 85.0,
        },
    )
    assert m3d.status_code == 200
    out = m3d.json()
    assert out["fits"] is True
    assert len(out["faces"]) == 24
    assert out["height_marker"]["p2"]["y"] < out["height_marker"]["p1"]["y"]


def test_exif_focal_calibration_conversion():
    img = Image.new("RGB", (4000, 3000), color=(200, 200, 200))
    exif = Image.Exif()
    exif[271] = "TestPhone"
    exif[272] = "ProCam"
    # Exif IFD 0x8769 içine 35mm eşdeğer odak uzaklığı yaz (28mm -> standard, 16mm -> wide)
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[41989] = 28
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    info = extract_camera_exif(buf.getvalue(), 4000, 3000)
    assert info.has_exif is True
    assert info.focal_35mm == 28.0
    assert info.suggested_lens_mode == "standard"
    expected_f = round((28.0 / 36.0) * 4000.0, 1)
    assert abs(info.focal_length_px - expected_f) < 0.2

    exif_ifd[41989] = 16
    buf_wide = BytesIO()
    img.save(buf_wide, format="JPEG", exif=exif.tobytes())
    info_wide = extract_camera_exif(buf_wide.getvalue(), 4000, 3000)
    assert info_wide.suggested_lens_mode == "wide"


def test_aruco_sheet_and_detection():
    # Uç nokta üzerinden PNG indir
    resp = client.get("/api/aruco-sheet")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"

    png_bytes = generate_aruco_a4_sheet_png(marker_id=0)
    sheet = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert sheet is not None

    # A4 kağıdını hafifçe perspektifli sahne içine yerleştirip ArUco algılamayı doğrula
    sh, sw = sheet.shape[:2]
    src = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)
    dst = np.array([[280, 220], [720, 250], [780, 820], [220, 790]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    canvas = np.full((950, 1000, 3), 185, dtype=np.uint8)
    warped = cv2.warpPerspective(sheet, H, (1000, 950), borderMode=cv2.BORDER_TRANSPARENT, dst=canvas)

    det = detect_reference_quad(warped, 15.0, 15.0, ref_type="aruco_15")
    assert det.found is True
    assert det.confidence >= 0.98
    assert "aruco_4x4_id0" in det.method


def test_auto_floor_on_demo_room():
    demo_room = client.get("/api/demo-room").json()
    b64 = demo_room["image_data_url"].split(",", 1)[1]
    jpg_bytes = base64.b64decode(b64)

    resp = client.post(
        "/api/auto-floor",
        files={"image": ("room.jpg", jpg_bytes, "image/jpeg")},
        data={
            "ref_type": demo_room["ref_type"],
            "ref_orientation": demo_room["orientation"],
            "ref_corners_json": json.dumps(demo_room["detection"]["corners"]),
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["floor_points"]) == 4
    assert data["room_width_cm"] >= 100.0
    assert data["room_depth_cm"] >= 80.0


def test_multi_furniture_3d_collision_and_walkway():
    demo = client.get("/api/demo-room").json()
    base = {
        "ref_type": demo["ref_type"],
        "ref_orientation": demo["orientation"],
        "ref_corners": demo["detection"]["corners"],
        "image_width": demo["image_width"],
        "image_height": demo["image_height"],
        "lens_mode": demo["lens_mode"],
        "floor_points": demo["suggested_area"],
    }

    # 1. Aynı koordinata çakışan iki büyük kanepe -> çarpışma yakalamalı
    r_col = client.post(
        "/api/measure-scene-3d",
        json={
            **base,
            "items": [
                {
                    "item_id": "s1",
                    "name": "Kanepe #1",
                    "furniture_type": "sofa",
                    "width_cm": 200.0,
                    "depth_cm": 90.0,
                    "height_cm": 85.0,
                    "center_xy_cm": [20.0, 140.0],
                    "angle_deg": 0.0,
                },
                {
                    "item_id": "s2",
                    "name": "Kanepe #2",
                    "furniture_type": "sofa",
                    "width_cm": 200.0,
                    "depth_cm": 90.0,
                    "height_cm": 85.0,
                    "center_xy_cm": [40.0, 145.0],
                    "angle_deg": 0.0,
                },
            ],
        },
    )
    assert r_col.status_code == 200
    d_col = r_col.json()
    assert d_col["has_collisions"] is True
    assert d_col["all_fits"] is False
    assert len(d_col["clearance_warnings"]) >= 1

    # 2. Otomatik yerleşim: 1 Kanepe + 1 Sehpa -> çakışmasız ve derinlik sıralı yüzeyler dönmeli
    r_ok = client.post(
        "/api/measure-scene-3d",
        json={
            **base,
            "items": [
                {
                    "item_id": "sofa1",
                    "name": "Kanepe",
                    "furniture_type": "sofa",
                    "width_cm": 210.0,
                    "depth_cm": 90.0,
                    "height_cm": 85.0,
                },
                {
                    "item_id": "tbl1",
                    "name": "Orta Sehpa",
                    "furniture_type": "table",
                    "width_cm": 110.0,
                    "depth_cm": 65.0,
                    "height_cm": 45.0,
                },
            ],
        },
    )
    assert r_ok.status_code == 200
    d_ok = r_ok.json()
    assert d_ok["has_collisions"] is False
    assert d_ok["all_fits"] is True
    depths = [f["depth"] for f in d_ok["faces"]]
    assert depths == sorted(depths, reverse=True)
