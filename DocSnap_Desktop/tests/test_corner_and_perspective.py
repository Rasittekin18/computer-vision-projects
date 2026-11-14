"""Köşe tespiti, saat yönü sıralama ve perspektif düzeltme birim testleri."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from docsnap.core.corner_detector import (
    detect_document_corners,
    order_points_clockwise,
)
from docsnap.core.image_utils import load_image_unicode
from docsnap.core.perspective import (
    compute_target_size,
    rotate_corners_90,
    warp_perspective,
)
from docsnap.models import Point2D


def _make_skewed_document_scene() -> tuple[np.ndarray, np.ndarray]:
    """Koyu dokulu masa üzerinde eğik ve metin içeren sentetik beyaz belge oluşturur."""
    rng = np.random.default_rng(42)
    scene = np.full((900, 1100, 3), (42, 52, 68), dtype=np.uint8)
    noise = rng.integers(-8, 9, size=scene.shape, dtype=np.int16)
    scene = np.clip(scene.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    true_quad = np.array(
        [[210, 120], [835, 165], [910, 770], [155, 735]],
        dtype=np.float32,
    )
    paper = np.full((620, 480, 3), (242, 244, 246), dtype=np.uint8)
    cv2.putText(paper, "DERS NOTU #1", (45, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
    for y in range(150, 560, 48):
        cv2.line(paper, (40, y), (430, y), (60, 75, 95), 2)

    src_rect = np.array([[0, 0], [479, 0], [479, 619], [0, 619]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src_rect, true_quad)
    warped_paper = cv2.warpPerspective(paper, mat, (1100, 900))
    mask = np.zeros((900, 1100), dtype=np.uint8)
    cv2.fillConvexPoly(mask, true_quad.astype(np.int32), 255)
    scene[mask > 0] = warped_paper[mask > 0]
    return scene, true_quad


def test_order_points_clockwise_handles_shuffled_points():
    pts = np.array([[400, 500], [100, 120], [110, 490], [390, 130]], dtype=np.float32)
    ordered = order_points_clockwise(pts)
    assert np.allclose(ordered[0], [100, 120])  # TL
    assert np.allclose(ordered[1], [390, 130])  # TR
    assert np.allclose(ordered[2], [400, 500])  # BR
    assert np.allclose(ordered[3], [110, 490])  # BL


def test_detect_document_corners_on_skewed_synthetic_page():
    scene, true_quad = _make_skewed_document_scene()
    res = detect_document_corners(scene)
    assert res.auto_detected is True
    assert res.confidence >= 0.45
    assert len(res.corners) == 4

    detected = np.array([[c.x, c.y] for c in res.corners], dtype=np.float32)
    dists = np.linalg.norm(detected - true_quad, axis=1)
    assert float(dists.max()) < 22.0


def test_detect_document_corners_fallback_on_uniform_noise():
    rng = np.random.default_rng(7)
    blank = rng.integers(90, 105, size=(400, 500, 3), dtype=np.uint8)
    res = detect_document_corners(blank)
    assert len(res.corners) == 4
    for pt in res.corners:
        assert 0.0 <= pt.x < 500.0
        assert 0.0 <= pt.y < 400.0


def test_warp_perspective_and_rotation_roundtrip():
    scene, true_quad = _make_skewed_document_scene()
    w, h = compute_target_size(true_quad)
    assert w > 500 and h > 500

    warped = warp_perspective(scene, true_quad)
    assert warped.shape[:2] == (h, w)

    pts = [Point2D(x=float(p[0]), y=float(p[1])) for p in true_quad]
    cur = pts
    cur_w, cur_h = 1100, 900
    for _ in range(4):
        cur = rotate_corners_90(cur, old_width=cur_w, old_height=cur_h, direction="cw")
        cur_w, cur_h = cur_h, cur_w

    recovered = np.array([[p.x, p.y] for p in cur], dtype=np.float32)
    assert np.allclose(recovered, true_quad, atol=1.5)


def test_course_kart_sample_loads_from_unicode_path():
    repo_root = Path(__file__).resolve().parents[2]
    kart_path = (
        repo_root
        / "Python OpenCV ile Sıfırdan Uzmanlığa Görüntü İşleme (Gİ-1)"
        / "2_OpenCV ile Görüntü İşleme"
        / "7_warp perspective"
        / "kart.png"
    )
    if not kart_path.is_file():
        return
    img = load_image_unicode(kart_path)
    assert img.ndim == 3 and img.shape[0] > 100 and img.shape[1] > 100
    det = detect_document_corners(img)
    assert det.auto_detected is True
    assert det.confidence >= 0.85
    assert len(det.corners) == 4
    warped = warp_perspective(img, det.corners)
    assert warped.shape[0] > 50 and warped.shape[1] > 50
