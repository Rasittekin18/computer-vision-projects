"""Çift yönlü Homografi (H / H^-1) metroloji ve 'Sığar mı?' perspektif analiz motoru."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import cv2
import numpy as np

from .detector import order_quad_points


@dataclass
class SegmentMeasurement:
    """İki nokta arası gerçek dünya ölçüm sonucu."""

    p1_px: Tuple[float, float]
    p2_px: Tuple[float, float]
    length_cm: float
    dx_cm: float
    dy_cm: float
    angle_deg: float  # Referans düzlem yatayına göre eğim açısı [-90, 90]


@dataclass
class PolygonMeasurement:
    """Çokgen alan / dörtgen ölçüm sonucu."""

    points_px: List[Tuple[float, float]]
    edge_lengths_cm: List[float]
    width_cm: float
    height_cm: float
    diagonal_cm: float
    area_cm2: float


@dataclass
class FitAnalysis:
    """Sığar mı? analiz sonucu ve görsel projeksiyon köşeleri."""

    fits: bool
    rotated_used: bool
    available_width_cm: float
    available_height_cm: float
    item_width_cm: float
    item_height_cm: float
    margin_width_cm: float   # pozitif ise boşluk, negatif ise taşma miktarı
    margin_height_cm: float  # pozitif ise boşluk, negatif ise taşma miktarı
    summary: str
    projected_item_quad_px: List[Tuple[float, float]]  # Orijinal görüntü üzerindeki 4 köşe


class HomographyCalibrator:
    """
    Görüntü pikselleri ile fiziksel düzlem (cm) arasında çift yönlü Homografi dönüşümü sağlar.
    Görüntüyü kırpıp yeniden örneklemek yerine analitik projeksiyon kullandığı için
    referans karttan uzaktaki noktalar da kesilmeden yüksek doğrulukla ölçülür.
    """

    def __init__(
        self,
        ref_quad_px: np.ndarray,
        ref_long_cm: float,
        ref_short_cm: float,
        orientation: str = "auto",
    ) -> None:
        ordered = order_quad_points(ref_quad_px)
        self.ref_quad_px = ordered
        self.ref_long_cm = float(max(ref_long_cm, ref_short_cm))
        self.ref_short_cm = float(min(ref_long_cm, ref_short_cm))

        # Referansın fotoğrafta yatay mı dikey mi durduğunu kenar uzunluklarından anla
        h_px = 0.5 * (
            float(np.linalg.norm(ordered[1] - ordered[0]))
            + float(np.linalg.norm(ordered[2] - ordered[3]))
        )
        v_px = 0.5 * (
            float(np.linalg.norm(ordered[3] - ordered[0]))
            + float(np.linalg.norm(ordered[2] - ordered[1]))
        )

        if orientation == "horizontal" or (orientation == "auto" and h_px >= v_px):
            world_w, world_h = self.ref_long_cm, self.ref_short_cm
        else:
            world_w, world_h = self.ref_short_cm, self.ref_long_cm

        self.ref_world_size_cm = (world_w, world_h)
        world_quad = np.array(
            [
                [0.0, 0.0],
                [world_w, 0.0],
                [world_w, world_h],
                [0.0, world_h],
            ],
            dtype=np.float32,
        )

        self.h_img_to_world = cv2.getPerspectiveTransform(ordered, world_quad)
        self.h_world_to_img = np.linalg.inv(self.h_img_to_world)

    def img_to_world(self, points_px: np.ndarray) -> np.ndarray:
        """Piksel koordinatlarını (N, 2) -> fiziksel düzlemdeki (cm) koordinatlara çevirir."""
        pts = np.asarray(points_px, dtype=np.float32).reshape(-1, 1, 2)
        world = cv2.perspectiveTransform(pts, self.h_img_to_world)
        return world.reshape(-1, 2)

    def world_to_img(self, points_cm: np.ndarray) -> np.ndarray:
        """Fiziksel düzlemdeki (cm) koordinatları (N, 2) -> görüntü piksellerine yansıtır."""
        pts = np.asarray(points_cm, dtype=np.float32).reshape(-1, 1, 2)
        img_pts = cv2.perspectiveTransform(pts, self.h_world_to_img)
        return img_pts.reshape(-1, 2)

    def pixels_per_cm(self) -> float:
        """Referans kart merkezindeki ortalama piksel/cm ölçeğini hesaplar."""
        area_px = float(cv2.contourArea(self.ref_quad_px))
        area_cm2 = self.ref_long_cm * self.ref_short_cm
        return math.sqrt(max(area_px, 1.0) / max(area_cm2, 1e-6))

    def measure_segment(
        self, p1_px: Tuple[float, float], p2_px: Tuple[float, float]
    ) -> SegmentMeasurement:
        """İki görüntü noktası arasındaki gerçek mesafeyi (cm) ve düzlem açısını hesaplar."""
        world = self.img_to_world(np.array([p1_px, p2_px], dtype=np.float32))
        dx = float(world[1, 0] - world[0, 0])
        dy = float(world[1, 1] - world[0, 1])
        length_cm = math.hypot(dx, dy)

        # Referans yatay eksenine göre [-90, 90] aralığında eğim açısı
        angle_rad = math.atan2(dy, dx)
        angle_deg = math.degrees(angle_rad)
        if angle_deg > 90.0:
            angle_deg -= 180.0
        elif angle_deg < -90.0:
            angle_deg += 180.0

        return SegmentMeasurement(
            p1_px=(float(p1_px[0]), float(p1_px[1])),
            p2_px=(float(p2_px[0]), float(p2_px[1])),
            length_cm=round(length_cm, 2),
            dx_cm=round(dx, 2),
            dy_cm=round(dy, 2),
            angle_deg=round(angle_deg, 1),
        )

    def measure_polygon(self, points_px: List[Tuple[float, float]]) -> PolygonMeasurement:
        """Çokgenin (genellikle 4 noktalı alan) kenar uzunluklarını ve gerçek alanını (cm²) hesaplar."""
        if len(points_px) < 3:
            raise ValueError("Alan ölçümü için en az 3 nokta gereklidir.")

        pts_arr = np.asarray(points_px, dtype=np.float32)
        if len(pts_arr) == 4:
            pts_arr = order_quad_points(pts_arr)
        world = self.img_to_world(pts_arr)

        n = len(world)
        edge_lengths: List[float] = []
        for i in range(n):
            p1 = world[i]
            p2 = world[(i + 1) % n]
            edge_lengths.append(round(float(np.linalg.norm(p2 - p1)), 2))

        # Shoelace formülü ile gerçek düzlem alanı (cm²)
        x = world[:, 0]
        y = world[:, 1]
        area_cm2 = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

        if n == 4:
            width_cm = round(0.5 * (edge_lengths[0] + edge_lengths[2]), 2)
            height_cm = round(0.5 * (edge_lengths[1] + edge_lengths[3]), 2)
            diag1 = float(np.linalg.norm(world[2] - world[0]))
            diag2 = float(np.linalg.norm(world[3] - world[1]))
            diagonal_cm = round(0.5 * (diag1 + diag2), 2)
        else:
            width_cm = round(float(np.max(x) - np.min(x)), 2)
            height_cm = round(float(np.max(y) - np.min(y)), 2)
            diagonal_cm = round(math.hypot(width_cm, height_cm), 2)

        return PolygonMeasurement(
            points_px=[(float(p[0]), float(p[1])) for p in pts_arr],
            edge_lengths_cm=edge_lengths,
            width_cm=width_cm,
            height_cm=height_cm,
            diagonal_cm=diagonal_cm,
            area_cm2=round(area_cm2, 2),
        )


def build_calibrator(
    ref_quad_px: List[Tuple[float, float]],
    ref_long_cm: float,
    ref_short_cm: float,
    orientation: str = "auto",
) -> HomographyCalibrator:
    """Liste formatındaki 4 köşeden kalibratör nesnesi oluşturur."""
    if len(ref_quad_px) != 4:
        raise ValueError("Kalibrasyon için tam olarak 4 köşe noktası gereklidir.")
    arr = np.asarray(ref_quad_px, dtype=np.float32)
    return HomographyCalibrator(arr, ref_long_cm, ref_short_cm, orientation=orientation)


def analyze_fit(
    calibrator: HomographyCalibrator,
    item_width_cm: float,
    item_height_cm: float,
    area_points_px: Optional[List[Tuple[float, float]]] = None,
    segment_points_px: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    allow_rotation: bool = True,
) -> FitAnalysis:
    """
    Hedef eşyanın (item_width_cm × item_height_cm) ölçülen alana/çizgiye sığıp sığmadığını hesaplar
    ve eşyanın sanal kutusunu perspektife uygun şekilde orijinal fotoğraf koordinatlarına yansıtır.
    """
    if item_width_cm <= 0 or item_height_cm <= 0:
        raise ValueError("Eşya genişliği ve yüksekliği pozitif olmalıdır.")

    # 1. Durum: 4 noktalı alan verilmişse onun dünya merkezini ve boyutlarını kullan
    if area_points_px and len(area_points_px) == 4:
        ordered_px = order_quad_points(np.asarray(area_points_px, dtype=np.float32))
        world_poly = calibrator.img_to_world(ordered_px)
        poly_meas = calibrator.measure_polygon(ordered_px.tolist())
        avail_w = poly_meas.width_cm
        avail_h = poly_meas.height_cm

        # Alanın lokal eksenleri boyunca merkezlenmiş yönelim vektörleri
        top_vec = world_poly[1] - world_poly[0]
        bot_vec = world_poly[2] - world_poly[3]
        u_dir = 0.5 * (top_vec + bot_vec)
        u_norm = float(np.linalg.norm(u_dir))
        u_unit = u_dir / max(u_norm, 1e-6)

        left_vec = world_poly[3] - world_poly[0]
        right_vec = world_poly[2] - world_poly[1]
        v_dir = 0.5 * (left_vec + right_vec)
        v_norm = float(np.linalg.norm(v_dir))
        v_unit = v_dir / max(v_norm, 1e-6)

        center_world = world_poly.mean(axis=0)

    # 2. Durum: Sadece 2 noktalı çizgi (ör. bagaj genişliği veya duvar aralığı) verilmişse
    elif segment_points_px and len(segment_points_px) == 2:
        p1, p2 = segment_points_px
        world_seg = calibrator.img_to_world(np.array([p1, p2], dtype=np.float32))
        seg_vec = world_seg[1] - world_seg[0]
        avail_w = float(np.linalg.norm(seg_vec))
        # Çizgi modunda ikinci eksen sınırsız sayılmaz; kullanıcıya en boy uyumu için derinlik eşya derinliği alınır
        avail_h = avail_w
        u_unit = seg_vec / max(avail_w, 1e-6)
        v_unit = np.array([-u_unit[1], u_unit[0]], dtype=np.float32)
        center_world = 0.5 * (world_seg[0] + world_seg[1])
    else:
        raise ValueError("Sığar mı analizi için en az bir ölçüm alanı (4 nokta) veya çizgisi (2 nokta) gereklidir.")

    # Düz ve 90° döndürülmüş yerleştirme olasılıklarını kontrol et
    direct_mw = avail_w - item_width_cm
    direct_mh = avail_h - item_height_cm
    direct_fits = direct_mw >= 0 and direct_mh >= 0

    rot_mw = avail_w - item_height_cm
    rot_mh = avail_h - item_width_cm
    rot_fits = rot_mw >= 0 and rot_mh >= 0

    # Çizgi modunda yükseklik serbestliği yerine genişlik sığmasını önceliklendir
    is_line_only = not (area_points_px and len(area_points_px) == 4)
    if is_line_only:
        direct_fits = direct_mw >= 0
        rot_fits = rot_mw >= 0
        direct_mh = 0.0
        rot_mh = 0.0

    rotated_used = False
    if direct_fits:
        used_w, used_h = item_width_cm, item_height_cm
        mw, mh = direct_mw, direct_mh
        fits = True
    elif allow_rotation and rot_fits:
        used_w, used_h = item_height_cm, item_width_cm
        mw, mh = rot_mw, rot_mh
        fits = True
        rotated_used = True
    else:
        # Sığmıyorsa en az taşan yönelimi seç
        if allow_rotation and min(rot_mw, rot_mh) > min(direct_mw, direct_mh):
            used_w, used_h = item_height_cm, item_width_cm
            mw, mh = rot_mw, rot_mh
            rotated_used = True
        else:
            used_w, used_h = item_width_cm, item_height_cm
            mw, mh = direct_mw, direct_mh
        fits = False

    # Sanal kutu köşelerini dünya koordinatında oluştur ve görüntüye yansıt
    half_w = used_w * 0.5
    half_h = used_h * 0.5
    box_world = np.array(
        [
            center_world - u_unit * half_w - v_unit * half_h,
            center_world + u_unit * half_w - v_unit * half_h,
            center_world + u_unit * half_w + v_unit * half_h,
            center_world - u_unit * half_w + v_unit * half_h,
        ],
        dtype=np.float32,
    )
    box_img = calibrator.world_to_img(box_world)

    # Açıklayıcı Türkçe özet cümlesi üret
    if fits:
        if is_line_only:
            base = f"SIĞAR! Seçilen genişliğe {mw:.1f} cm boşlukla yerleşir."
        else:
            base = f"SIĞAR! En'den {mw:.1f} cm, Boy'dan {mh:.1f} cm boşluk kalır."
        if rotated_used:
            base = f"90° ÇEVİRİRSENİZ {base}"
    else:
        overflows = []
        if mw < 0:
            overflows.append(f"En'den {abs(mw):.1f} cm")
        if not is_line_only and mh < 0:
            overflows.append(f"Boy'dan {abs(mh):.1f} cm")
        base = f"SIĞMIYOR! {' ve '.join(overflows)} taşıyor."

    return FitAnalysis(
        fits=fits,
        rotated_used=rotated_used,
        available_width_cm=round(avail_w, 2),
        available_height_cm=round(avail_h, 2),
        item_width_cm=round(item_width_cm, 2),
        item_height_cm=round(item_height_cm, 2),
        margin_width_cm=round(mw, 2),
        margin_height_cm=round(mh, 2),
        summary=base,
        projected_item_quad_px=[(round(float(p[0]), 2), round(float(p[1]), 2)) for p in box_img],
    )
