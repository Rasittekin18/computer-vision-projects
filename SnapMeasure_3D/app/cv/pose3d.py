"""Tek fotoğraftan 3D kamera pozu (cv2.SOLVEPNP_IPPE), parametrik 3D mobilya modelleri ve oda yerleşim optimize edicisi."""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detector import order_quad_points
from .geometry import HomographyCalibrator


LENS_FOCAL_MULTIPLIERS: Dict[str, float] = {
    "standard": 0.90,  # ~26mm ana telefon kamerası
    "wide": 0.58,      # ~16mm 0.6x geniş açı oda çekimi
    "tele": 1.45,      # ~50mm dar açı
}


def build_camera_matrix(
    width_px: int,
    height_px: int,
    lens_mode: str = "standard",
    custom_focal_px: Optional[float] = None,
) -> np.ndarray:
    """Görüntü boyutundan (ve varsa EXIF odak uzaklığından) kamera iç matrisini (K) üretir."""
    if custom_focal_px is not None and custom_focal_px > 100.0:
        f = float(custom_focal_px)
    else:
        mult = LENS_FOCAL_MULTIPLIERS.get(lens_mode, 0.90)
        f = float(max(width_px, height_px)) * mult
    cx = float(width_px) * 0.5
    cy = float(height_px) * 0.5
    return np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


class CameraPose3D:
    """Zemin düzlemindeki dikdörtgen referanstan (A4/Kart) 3D kamera pozunu ve projeksiyonunu yönetir."""

    def __init__(
        self,
        ref_quad_px: np.ndarray,
        ref_long_cm: float,
        ref_short_cm: float,
        image_width: int,
        image_height: int,
        orientation: str = "auto",
        lens_mode: str = "standard",
        custom_focal_px: Optional[float] = None,
    ) -> None:
        self.calibrator = HomographyCalibrator(
            ref_quad_px, ref_long_cm, ref_short_cm, orientation=orientation
        )
        world_w, world_h = self.calibrator.ref_world_size_cm
        self.K = build_camera_matrix(
            image_width, height_px=image_height, lens_mode=lens_mode, custom_focal_px=custom_focal_px
        )
        self.dist = np.zeros((4, 1), dtype=np.float64)

        obj_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [world_w, 0.0, 0.0],
                [world_w, world_h, 0.0],
                [0.0, world_h, 0.0],
            ],
            dtype=np.float32,
        )
        img_pts = self.calibrator.ref_quad_px.astype(np.float32)

        # Düzlemsel 4 nokta için analitik çözüm üreten IPPE kullan
        _, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj_pts, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE
        )

        best_idx = 0
        best_err = float("inf")
        for idx, (rv, tv) in enumerate(zip(rvecs, tvecs)):
            R_cand, _ = cv2.Rodrigues(rv)
            # Tüm referans noktaları kamera önünde (Z_cam > 0) olmalı
            z_cams = (R_cand @ obj_pts.T + tv)[2, :]
            if np.all(z_cams > 1.0):
                err_val = float(errs[idx][0]) if errs is not None and len(errs) > idx else 0.0
                if err_val < best_err:
                    best_err = err_val
                    best_idx = idx

        self.rvec = rvecs[best_idx]
        self.tvec = tvecs[best_idx]
        self.R, _ = cv2.Rodrigues(self.rvec)

        # Kameranın dünya uzayındaki konumu: C_world = -R^T * t
        # Kamera her zaman zeminin üstünde olduğu için tavan yönü C_world[2] işaretindedir
        self.cam_pos_world = (-self.R.T @ self.tvec).reshape(3)
        self.up_sign = 1.0 if float(self.cam_pos_world[2]) >= 0.0 else -1.0

    def camera_height_cm(self) -> float:
        """Kameranın zemin düzleminden tahmini yüksekliği (cm)."""
        return round(abs(float(self.cam_pos_world[2])), 1)

    def camera_tilt_deg(self) -> float:
        """Kameranın zemine bakış eğim açısı (derece)."""
        # Kamera Z ekseninin (ileri bakış) dünya Z düzlemine açısı
        fwd_world = self.R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        horiz = math.hypot(float(fwd_world[0]), float(fwd_world[1]))
        tilt = math.degrees(math.atan2(abs(float(fwd_world[2])), max(horiz, 1e-6)))
        return round(tilt, 1)

    def world_to_camera_depth(self, pts_xyz_up: np.ndarray) -> np.ndarray:
        """(N, 3) boyutundaki (x_cm, y_cm, yukseklik_cm) noktalarının kamera derinliğini hesaplar."""
        world = np.asarray(pts_xyz_up, dtype=np.float64).copy()
        world[:, 2] *= self.up_sign
        cam_pts = (self.R @ world.T + self.tvec).T
        return cam_pts[:, 2]

    def project_3d(self, pts_xyz_up: np.ndarray) -> List[Tuple[float, float]]:
        """
        Dünya zeminindeki (x_cm, y_cm, zeminden_yukseklik_cm) noktalarını 2D görüntü pikseline yansıtır.
        Not: zeminden_yukseklik_cm >= 0 her zaman yukarı (tavana) doğru çıkar.
        """
        world = np.asarray(pts_xyz_up, dtype=np.float32).reshape(-1, 3).copy()
        world[:, 2] *= float(self.up_sign)
        proj, _ = cv2.projectPoints(world, self.rvec, self.tvec, self.K, self.dist)
        pts2d = proj.reshape(-1, 2)
        return [(round(float(p[0]), 2), round(float(p[1]), 2)) for p in pts2d]


@dataclass
class BoxSpec3D:
    """Lokal mobilya koordinatlarında (u: genişlik, v: derinlik, z: yükseklik) bir 3D prizma."""

    u0: float
    u1: float
    v0: float
    v1: float
    z0: float
    z1: float
    role: str  # 'backrest' | 'seat' | 'arm' | 'top' | 'leg' | 'body'


@dataclass
class ProjectedFace3D:
    points: List[Tuple[float, float]]
    depth: float
    role: str
    is_top: bool


@dataclass
class RoomPlacementResult:
    fits: bool
    wall_index: int
    wall_label: str
    rotated_90: bool
    available_width_cm: float
    available_depth_cm: float
    item_width_cm: float
    item_depth_cm: float
    item_height_cm: float
    front_clearance_cm: float
    side_clearance_cm: float
    camera_height_cm: float
    camera_tilt_deg: float
    recommendation: str
    footprint_px: List[Tuple[float, float]]
    faces_px: List[ProjectedFace3D]
    wireframe_edges_px: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    height_marker_px: Tuple[Tuple[float, float], Tuple[float, float]]


def build_furniture_parts(
    furniture_type: str, width_cm: float, depth_cm: float, height_cm: float
) -> List[BoxSpec3D]:
    """
    Mobilya tipine göre lokal koordinatlarda (merkez u=0, v=0; arka v=-D/2, ön v=+D/2, z>=0 yukarı)
    çok parçalı gerçekçi 3D kutu bileşenleri üretir.
    """
    w = float(width_cm)
    d = float(depth_cm)
    h = float(height_cm)
    hw, hd = w * 0.5, d * 0.5

    if furniture_type == "sofa":
        back_d = max(12.0, d * 0.24)
        arm_w = max(8.0, min(26.0, w * 0.095))
        seat_h = h * 0.48
        arm_h = h * 0.68
        return [
            BoxSpec3D(-hw, hw, -hd, -hd + back_d, 0.0, h, "backrest"),
            BoxSpec3D(-hw + arm_w, hw - arm_w, -hd + back_d, hd, 0.0, seat_h, "seat"),
            BoxSpec3D(-hw, -hw + arm_w, -hd + back_d, hd - 2.0, 0.0, arm_h, "arm"),
            BoxSpec3D(hw - arm_w, hw, -hd + back_d, hd - 2.0, 0.0, arm_h, "arm"),
        ]

    if furniture_type == "l_sofa":
        # L-Koltuk: Ana derinlik d*0.58 + sağ tarafta öne uzanan şezlong
        main_d = d * 0.58
        back_d = max(12.0, main_d * 0.26)
        arm_w = max(8.0, min(24.0, w * 0.085))
        chaise_w = max(arm_w + 30.0, w * 0.36)
        seat_h = h * 0.47
        arm_h = h * 0.68
        return [
            BoxSpec3D(-hw, hw, -hd, -hd + back_d, 0.0, h, "backrest"),
            BoxSpec3D(-hw + arm_w, hw - chaise_w, -hd + back_d, -hd + main_d, 0.0, seat_h, "seat"),
            BoxSpec3D(hw - chaise_w, hw - arm_w * 0.5, -hd + back_d, hd, 0.0, seat_h, "seat"),
            BoxSpec3D(-hw, -hw + arm_w, -hd + back_d, -hd + main_d - 2.0, 0.0, arm_h, "arm"),
            BoxSpec3D(hw - arm_w * 0.5, hw, -hd + back_d, hd - 2.0, 0.0, arm_h, "arm"),
        ]

    if furniture_type == "bed":
        head_d = max(8.0, d * 0.06)
        mattress_h = h * 0.45
        return [
            BoxSpec3D(-hw, hw, -hd, -hd + head_d, 0.0, h, "backrest"),
            BoxSpec3D(-hw, hw, -hd + head_d, hd, 0.0, mattress_h, "seat"),
        ]

    if furniture_type == "table":
        leg_t = max(4.0, min(10.0, min(w, d) * 0.07))
        top_t = max(4.0, min(8.0, h * 0.08))
        return [
            BoxSpec3D(-hw, -hw + leg_t, -hd, -hd + leg_t, 0.0, h - top_t, "leg"),
            BoxSpec3D(hw - leg_t, hw, -hd, -hd + leg_t, 0.0, h - top_t, "leg"),
            BoxSpec3D(-hw, -hw + leg_t, hd - leg_t, hd, 0.0, h - top_t, "leg"),
            BoxSpec3D(hw - leg_t, hw, hd - leg_t, hd, 0.0, h - top_t, "leg"),
            BoxSpec3D(-hw, hw, -hd, hd, h - top_t, h, "top"),
        ]

    # Varsayılan: Dolap / Kutu (tam blok + ön kapak vurgusu)
    return [BoxSpec3D(-hw, hw, -hd, hd, 0.0, h, "body")]


_BOX_FACE_INDICES = [
    (0, 1, 2, 3, False),  # taban
    (4, 5, 6, 7, True),   # tavan / üst yüzey
    (0, 1, 5, 4, False),  # arka duvar tarafı (-v)
    (2, 3, 7, 6, False),  # ön taraf (+v)
    (1, 2, 6, 5, False),  # sağ
    (3, 0, 4, 7, False),  # sol
]

_BOX_WIRE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _box_corners_local(b: BoxSpec3D) -> np.ndarray:
    return np.array(
        [
            [b.u0, b.v0, b.z0],
            [b.u1, b.v0, b.z0],
            [b.u1, b.v1, b.z0],
            [b.u0, b.v1, b.z0],
            [b.u0, b.v0, b.z1],
            [b.u1, b.v0, b.z1],
            [b.u1, b.v1, b.z1],
            [b.u0, b.v1, b.z1],
        ],
        dtype=np.float32,
    )


def _signed_area_2d(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _evaluate_wall_candidate(
    floor_poly_world: np.ndarray,
    wall_idx: int,
    item_w: float,
    item_d: float,
    extra_offset_uv: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[bool, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Seçilen kenar (wall_idx) boyunca sırtını duvara yaslayarak yerleştirme uygunluğunu ve boşlukları hesaplar.
    Dönüş: (fits, score, front_clear_cm, side_clear_cm, center_xy, u_axis, v_axis)
    """
    n = len(floor_poly_world)
    p_a = floor_poly_world[wall_idx]
    p_b = floor_poly_world[(wall_idx + 1) % n]
    edge = p_b - p_a
    edge_len = float(np.linalg.norm(edge))
    t_wall = edge / max(edge_len, 1e-6)

    # Poligonun içine bakan dik normali seç (Shoelace işaretine göre)
    sa = _signed_area_2d(floor_poly_world)
    # 2D dünyada saat yönü negatifse iç normal (-t_wall.y, t_wall.x) veya tam tersi
    cand_n1 = np.array([-t_wall[1], t_wall[0]], dtype=np.float32)
    cand_n2 = -cand_n1
    # Poligon merkezine yaklaşan normali seç
    poly_center = floor_poly_world.mean(axis=0)
    wall_mid = 0.5 * (p_a + p_b)
    v_inward = cand_n1 if float(np.dot(poly_center - wall_mid, cand_n1)) >= 0 else cand_n2

    # Mobilya sırtı duvardan 3 cm nefes payı bırakacak şekilde duvar ortasına hizalanır
    # veya oda içine tam oturması için v ekseninde derinliğin yarısı kadar içeri kayar
    back_gap = 3.0
    center_xy = (
        wall_mid
        + v_inward * (item_d * 0.5 + back_gap)
        + t_wall * float(extra_offset_uv[0])
        + v_inward * float(extra_offset_uv[1])
    )

    # 4 köşeyi oluştur ve poligon içinde mi kontrol et
    hw, hd = item_w * 0.5, item_d * 0.5
    footprint = np.array(
        [
            center_xy - t_wall * hw - v_inward * hd,
            center_xy + t_wall * hw - v_inward * hd,
            center_xy + t_wall * hw + v_inward * hd,
            center_xy - t_wall * hw + v_inward * hd,
        ],
        dtype=np.float32,
    )

    # Tüm köşelerin (ve kenar orta noktalarının) zemin poligonu içinde/üstünde olup olmadığını ölç
    # Küçük 1 cm tolerans için pointPolygonTest kullan
    poly_cv = floor_poly_world.reshape(-1, 1, 2).astype(np.float32)
    test_pts = list(footprint) + [
        0.5 * (footprint[i] + footprint[(i + 1) % 4]) for i in range(4)
    ]
    dists = [cv2.pointPolygonTest(poly_cv, (float(pt[0]), float(pt[1])), True) for pt in test_pts]
    min_dist = float(min(dists))
    fits = min_dist >= -0.5

    # Ön tarafta kalan yürüme mesafesi: poligonun v_inward eksenindeki maksimum uzanımı - (back_gap + item_d)
    rel_v = (floor_poly_world - wall_mid) @ v_inward
    max_room_depth = float(np.max(rel_v))
    front_clear = max_room_depth - (back_gap + item_d + float(extra_offset_uv[1]))

    # Duvar kenarı sağ/sol boşluk payı
    side_clear = edge_len - item_w

    # Yerleşim skoru: sığma + ön yürüme alanı + yan boşluk + iç mimari duvar tercihi (ön açık taraf yerine duvarlar)
    wall_pref = 25.0 if wall_idx == 0 else (15.0 if wall_idx in (1, 3) else 0.0)
    if fits:
        score = 1000.0 + wall_pref + min(front_clear, 150.0) * 1.4 + min(side_clear, 120.0) * 0.8 + min_dist
    else:
        score = min_dist + wall_pref * 0.1  # en az taşan yönelimi tercih et

    return fits, score, front_clear, side_clear, center_xy, t_wall, v_inward


def plan_room_placement(
    pose3d: CameraPose3D,
    floor_polygon_px: List[Tuple[float, float]],
    item_width_cm: float,
    item_depth_cm: float,
    item_height_cm: float,
    furniture_type: str = "sofa",
    wall_index: Optional[int] = None,
    offset_uv_cm: Tuple[float, float] = (0.0, 0.0),
) -> RoomPlacementResult:
    """
    Zemin alanını analiz ederek 3D mobilyayı uygun duvara yaslar (veya kullanıcının seçtiği duvara/öteleme
    konumuna yerleştirir) ve 3D yüzey + tel kafes projeksiyonlarını döner.
    """
    if len(floor_polygon_px) < 4:
        raise ValueError("3D oda yerleşimi için zemin alanı üzerinde 4 köşe seçilmelidir.")

    ordered_floor_px = order_quad_points(np.asarray(floor_polygon_px[:4], dtype=np.float32))
    floor_world = pose3d.calibrator.img_to_world(ordered_floor_px)
    poly_meas = pose3d.calibrator.measure_polygon(ordered_floor_px.tolist())

    wall_names = ["Arka Duvar (Üst)", "Sağ Duvar", "Ön Sınır (Alt)", "Sol Duvar"]

    if wall_index is not None:
        chosen_idx = int(wall_index) % 4
        eval_res = _evaluate_wall_candidate(
            floor_world, chosen_idx, item_width_cm, item_depth_cm, extra_offset_uv=offset_uv_cm
        )
    else:
        best_score = -1e12
        chosen_idx = 0
        eval_res = None
        for idx in range(4):
            res = _evaluate_wall_candidate(
                floor_world, idx, item_width_cm, item_depth_cm, extra_offset_uv=offset_uv_cm
            )
            if res[1] > best_score:
                best_score = res[1]
                chosen_idx = idx
                eval_res = res

    assert eval_res is not None
    fits, _, front_clear, side_clear, center_xy, u_axis, v_axis = eval_res
    wall_label = wall_names[chosen_idx]
    rotated_90 = chosen_idx in (1, 3)

    # 3D mobilya bileşenlerini dünya koordinatına (x_cm, y_cm, z_up_cm) dönüştür ve kamera derinliğine göre sırala
    parts = build_furniture_parts(furniture_type, item_width_cm, item_depth_cm, item_height_cm)
    projected_faces: List[ProjectedFace3D] = []
    wire_edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

    for part in parts:
        local_pts = _box_corners_local(part)
        # (u, v, z) -> (center_xy + u*u_axis + v*v_axis, z)
        xy = (
            center_xy[None, :]
            + local_pts[:, 0:1] * u_axis[None, :]
            + local_pts[:, 1:2] * v_axis[None, :]
        )
        world_3d = np.column_stack([xy, local_pts[:, 2]]).astype(np.float32)

        pts_2d = pose3d.project_3d(world_3d)
        depths = pose3d.world_to_camera_depth(world_3d)

        for i0, i1, i2, i3, is_top in _BOX_FACE_INDICES:
            face_depth = float(0.25 * (depths[i0] + depths[i1] + depths[i2] + depths[i3]))
            projected_faces.append(
                ProjectedFace3D(
                    points=[pts_2d[i0], pts_2d[i1], pts_2d[i2], pts_2d[i3]],
                    depth=face_depth,
                    role=part.role,
                    is_top=is_top,
                )
            )

        for e0, e1 in _BOX_WIRE_EDGES:
            wire_edges.append((pts_2d[e0], pts_2d[e1]))

    # Ressam algoritması: uzaktan yakına çizim
    projected_faces.sort(key=lambda f: f.depth, reverse=True)

    # Taban ayak izi + Sağ ön köşede yükseklik ölçüm direği
    hw, hd = item_width_cm * 0.5, item_depth_cm * 0.5
    foot_xy = np.array(
        [
            center_xy - u_axis * hw - v_axis * hd,
            center_xy + u_axis * hw - v_axis * hd,
            center_xy + u_axis * hw + v_axis * hd,
            center_xy - u_axis * hw + v_axis * hd,
        ],
        dtype=np.float32,
    )
    foot_3d = np.column_stack([foot_xy, np.zeros((4, 1), dtype=np.float32)])
    footprint_px = pose3d.project_3d(foot_3d)

    height_pole_3d = np.array(
        [
            [foot_xy[2][0], foot_xy[2][1], 0.0],
            [foot_xy[2][0], foot_xy[2][1], float(item_height_cm)],
        ],
        dtype=np.float32,
    )
    hm_pts = pose3d.project_3d(height_pole_3d)
    height_marker_px = (hm_pts[0], hm_pts[1])

    # Açıklayıcı Türkçe yerleşim önerisi
    if fits:
        rot_note = " (90° döndürülerek)" if rotated_90 else ""
        rec = (
            f"SIĞAR! Sırtını {wall_label} yönüne yaslayarak yerleştirmeniz uygun{rot_note}. "
            f"Yanlarda {side_clear:.1f} cm duvar payı, önünde {front_clear:.1f} cm yürüme alanı kalır "
            f"(Yükseklik: {item_height_cm:.0f} cm)."
        )
    else:
        issues = []
        if side_clear < 0:
            issues.append(f"genişlikten {abs(side_clear):.1f} cm")
        if front_clear < 0:
            issues.append(f"derinlikten {abs(front_clear):.1f} cm")
        detail = " ve ".join(issues) if issues else "alan sınırından"
        rec = (
            f"SIĞMIYOR! {wall_label} yerleşiminde {detail} taşıyor. "
            "Diğer duvar yönünü deneyin veya zemin alanını genişletin."
        )

    return RoomPlacementResult(
        fits=fits,
        wall_index=chosen_idx,
        wall_label=wall_label,
        rotated_90=rotated_90,
        available_width_cm=poly_meas.width_cm,
        available_depth_cm=poly_meas.height_cm,
        item_width_cm=round(item_width_cm, 1),
        item_depth_cm=round(item_depth_cm, 1),
        item_height_cm=round(item_height_cm, 1),
        front_clearance_cm=round(front_clear, 1),
        side_clearance_cm=round(side_clear, 1),
        camera_height_cm=pose3d.camera_height_cm(),
        camera_tilt_deg=pose3d.camera_tilt_deg(),
        recommendation=rec,
        footprint_px=footprint_px,
        faces_px=projected_faces,
        wireframe_edges_px=wire_edges,
        height_marker_px=height_marker_px,
    )


@dataclass
class SceneItemSpec:
    """Çoklu 3D sahne içindeki tek bir mobilya tanımı."""

    item_id: str
    name: str
    furniture_type: str
    width_cm: float
    depth_cm: float
    height_cm: float
    angle_deg: Optional[float] = None
    center_xy_cm: Optional[Tuple[float, float]] = None
    wall_index: Optional[int] = None


@dataclass(frozen=True)
class SceneFace3D:
    """Çoklu sahne içinde global derinlik sıralı 3D mobilya yüzeyi."""

    item_id: str
    points: List[Tuple[float, float]]
    depth: float
    role: str
    is_top: bool
    fits: bool


@dataclass(frozen=True)
class SceneItemOut:
    """Çoklu 3D sahnedeki bir mobilyanın yerleşim ve çarpışma sonucu."""

    item_id: str
    name: str
    furniture_type: str
    width_cm: float
    depth_cm: float
    height_cm: float
    center_xy_cm: Tuple[float, float]
    angle_deg: float
    fits_room: bool
    collides: bool
    narrow_walkway: bool
    min_clearance_cm: float
    footprint_px: List[Tuple[float, float]]
    height_marker_px: Tuple[Tuple[float, float], Tuple[float, float]]
    wireframe_edges_px: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    status_note: str


@dataclass(frozen=True)
class MultiScenePlacementResult:
    """Çoklu 3D mobilya + çarpışma + dar geçit sahne analizi sonucu."""

    all_fits: bool
    has_collisions: bool
    min_walkway_cm: float
    available_width_cm: float
    available_depth_cm: float
    camera_height_cm: float
    camera_tilt_deg: float
    homography_img_to_world: List[List[float]]
    summary: str
    items: List[SceneItemOut]
    faces: List[SceneFace3D]
    clearance_warnings: List[str]


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / denom)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _convex_polys_intersect(p1: np.ndarray, p2: np.ndarray) -> bool:
    """İki 2D konveks çokgen için SAT (Separating Axis Theorem) kesişim testi."""
    for poly in (p1, p2):
        n = len(poly)
        for i in range(n):
            edge = poly[(i + 1) % n] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float32)
            norm = float(np.linalg.norm(axis))
            if norm < 1e-6:
                continue
            axis /= norm
            proj1 = p1 @ axis
            proj2 = p2 @ axis
            if float(np.max(proj1)) < float(np.min(proj2)) - 0.1:
                return False
            if float(np.max(proj2)) < float(np.min(proj1)) - 0.1:
                return False
    return True


def _min_distance_between_polys(p1: np.ndarray, p2: np.ndarray) -> float:
    if _convex_polys_intersect(p1, p2):
        return 0.0
    best = 1e9
    for poly_a, poly_b in ((p1, p2), (p2, p1)):
        na = len(poly_a)
        nb = len(poly_b)
        for pt in poly_a:
            for j in range(nb):
                d = _point_to_segment_dist(pt, poly_b[j], poly_b[(j + 1) % nb])
                if d < best:
                    best = d
    return float(best)


def _axes_from_angle_deg(angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    u_axis = np.array([c, s], dtype=np.float32)
    v_axis = np.array([-s, c], dtype=np.float32)
    return u_axis, v_axis


def _footprint_world(center_xy: np.ndarray, u_axis: np.ndarray, v_axis: np.ndarray, w_cm: float, d_cm: float) -> np.ndarray:
    hw, hd = w_cm * 0.5, d_cm * 0.5
    return np.array(
        [
            center_xy - u_axis * hw - v_axis * hd,
            center_xy + u_axis * hw - v_axis * hd,
            center_xy + u_axis * hw + v_axis * hd,
            center_xy - u_axis * hw + v_axis * hd,
        ],
        dtype=np.float32,
    )


def plan_multi_furniture_scene(
    pose3d: CameraPose3D,
    floor_polygon_px: List[Tuple[float, float]],
    items: List[SceneItemSpec],
) -> MultiScenePlacementResult:
    """
    Zemin içine yerleştirilmiş birden fazla 3D mobilyayı global kamera derinliğine göre sıralar,
    oda taşımasını, mobilya-mobilya çarpışmalarını ve < 55 cm dar yürüme geçitlerini analiz eder.
    """
    if len(floor_polygon_px) < 4:
        raise ValueError("Çoklu 3D sahne için zemin alanı üzerinde 4 köşe seçilmelidir.")
    if not items:
        raise ValueError("En az 1 mobilya öğesi gönderilmelidir.")

    ordered_floor_px = order_quad_points(np.asarray(floor_polygon_px[:4], dtype=np.float32))
    floor_world = pose3d.calibrator.img_to_world(ordered_floor_px)
    poly_meas = pose3d.calibrator.measure_polygon(ordered_floor_px.tolist())
    poly_cv = floor_world.reshape(-1, 1, 2).astype(np.float32)
    floor_center = floor_world.mean(axis=0)

    resolved: List[Tuple[SceneItemSpec, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, bool]] = []
    placed_footprints: List[np.ndarray] = []

    for spec in items:
        if spec.center_xy_cm is not None and spec.angle_deg is not None:
            center_xy = np.array([float(spec.center_xy_cm[0]), float(spec.center_xy_cm[1])], dtype=np.float32)
            angle_deg = float(spec.angle_deg) % 360.0
            u_axis, v_axis = _axes_from_angle_deg(angle_deg)
        else:
            # Konumu verilmemiş yeni eşya için önceki eşyalarla çakışmayan en uygun duvar/alan konumu ara
            best_score = -1e12
            best_state = None
            wall_candidates = [int(spec.wall_index) % 4] if spec.wall_index is not None else [0, 1, 3, 2]
            offsets = [(0.0, 0.0), (-60.0, 0.0), (60.0, 0.0), (0.0, 75.0), (0.0, 130.0)]
            for w_idx in wall_candidates:
                for off_uv in offsets:
                    fits_w, sc_w, _, _, c_w, u_w, v_w = _evaluate_wall_candidate(
                        floor_world, w_idx, spec.width_cm, spec.depth_cm, extra_offset_uv=off_uv
                    )
                    fp_cand = _footprint_world(c_w, u_w, v_w, spec.width_cm, spec.depth_cm)
                    overlap_penalty = 0.0
                    for prev_fp in placed_footprints:
                        d_prev = _min_distance_between_polys(fp_cand, prev_fp)
                        if d_prev < 1e-3:
                            overlap_penalty += 2500.0
                        elif d_prev < 55.0:
                            overlap_penalty += (55.0 - d_prev) * 8.0
                    total_sc = sc_w - overlap_penalty
                    if total_sc > best_score:
                        best_score = total_sc
                        best_state = (c_w, u_w, v_w)

            assert best_state is not None
            center_xy, u_axis, v_axis = best_state
            if placed_footprints and spec.furniture_type == "table" and spec.center_xy_cm is None:
                # Sehpa/masa için oda merkezini de aday göster (çakışmıyorsa)
                fp_center = _footprint_world(floor_center, u_axis, v_axis, spec.width_cm, spec.depth_cm)
                if all(_min_distance_between_polys(fp_center, pf) >= 35.0 for pf in placed_footprints):
                    center_xy = floor_center.copy()
            angle_deg = math.degrees(math.atan2(float(u_axis[1]), float(u_axis[0]))) % 360.0

        fp = _footprint_world(center_xy, u_axis, v_axis, spec.width_cm, spec.depth_cm)
        test_pts = list(fp) + [0.5 * (fp[i] + fp[(i + 1) % 4]) for i in range(4)]
        fits_room = min(cv2.pointPolygonTest(poly_cv, (float(pt[0]), float(pt[1])), True) for pt in test_pts) >= -0.5

        placed_footprints.append(fp)
        resolved.append((spec, center_xy, u_axis, v_axis, angle_deg, fp, fits_room))

    # Çiftler arası çarpışma ve < 55 cm yürüme geçidi analizi
    n_items = len(resolved)
    collides_flags = [False] * n_items
    narrow_flags = [False] * n_items
    min_clears = [999.0] * n_items
    warnings: List[str] = []

    for i in range(n_items):
        for j in range(i + 1, n_items):
            d_ij = _min_distance_between_polys(resolved[i][5], resolved[j][5])
            min_clears[i] = min(min_clears[i], d_ij)
            min_clears[j] = min(min_clears[j], d_ij)
            if d_ij < 0.5:
                collides_flags[i] = True
                collides_flags[j] = True
                warnings.append(f"ÇARPIŞMA: '{resolved[i][0].name}' ile '{resolved[j][0].name}' çakışıyor!")
            elif d_ij < 55.0:
                narrow_flags[i] = True
                narrow_flags[j] = True
                warnings.append(
                    f"DAR GEÇİT: '{resolved[i][0].name}' ↔ '{resolved[j][0].name}' arası {d_ij:.0f} cm (önerilen ≥ 55 cm)."
                )

    all_faces: List[SceneFace3D] = []
    out_items: List[SceneItemOut] = []

    for idx, (spec, center_xy, u_axis, v_axis, angle_deg, fp, fits_room) in enumerate(resolved):
        is_ok = fits_room and not collides_flags[idx]
        parts = build_furniture_parts(spec.furniture_type, spec.width_cm, spec.depth_cm, spec.height_cm)
        item_wires: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []

        for part in parts:
            local_pts = _box_corners_local(part)
            xy = (
                center_xy[None, :]
                + local_pts[:, 0:1] * u_axis[None, :]
                + local_pts[:, 1:2] * v_axis[None, :]
            )
            world_3d = np.column_stack([xy, local_pts[:, 2]]).astype(np.float32)
            pts_2d = pose3d.project_3d(world_3d)
            depths = pose3d.world_to_camera_depth(world_3d)

            for i0, i1, i2, i3, is_top in _BOX_FACE_INDICES:
                face_depth = float(0.25 * (depths[i0] + depths[i1] + depths[i2] + depths[i3]))
                all_faces.append(
                    SceneFace3D(
                        item_id=spec.item_id,
                        points=[pts_2d[i0], pts_2d[i1], pts_2d[i2], pts_2d[i3]],
                        depth=face_depth,
                        role=part.role,
                        is_top=is_top,
                        fits=is_ok,
                    )
                )
            for e0, e1 in _BOX_WIRE_EDGES:
                item_wires.append((pts_2d[e0], pts_2d[e1]))

        foot_3d = np.column_stack([fp, np.zeros((4, 1), dtype=np.float32)])
        footprint_px = pose3d.project_3d(foot_3d)
        hm_3d = np.array(
            [
                [fp[2][0], fp[2][1], 0.0],
                [fp[2][0], fp[2][1], float(spec.height_cm)],
            ],
            dtype=np.float32,
        )
        hm_pts = pose3d.project_3d(hm_3d)

        if collides_flags[idx]:
            note = "Başka eşya ile çakışıyor!"
        elif not fits_room:
            note = "Zemin sınırından taşıyor!"
        elif narrow_flags[idx]:
            note = f"Dar geçit ({min_clears[idx]:.0f} cm)"
        else:
            note = "Uygun yerleşim"

        out_items.append(
            SceneItemOut(
                item_id=spec.item_id,
                name=spec.name,
                furniture_type=spec.furniture_type,
                width_cm=round(float(spec.width_cm), 1),
                depth_cm=round(float(spec.depth_cm), 1),
                height_cm=round(float(spec.height_cm), 1),
                center_xy_cm=(round(float(center_xy[0]), 2), round(float(center_xy[1]), 2)),
                angle_deg=round(float(angle_deg), 1),
                fits_room=fits_room,
                collides=collides_flags[idx],
                narrow_walkway=narrow_flags[idx],
                min_clearance_cm=round(float(min_clears[idx]), 1) if n_items > 1 else 999.0,
                footprint_px=footprint_px,
                height_marker_px=(hm_pts[0], hm_pts[1]),
                wireframe_edges_px=item_wires,
                status_note=note,
            )
        )

    # Global Painter's algorithm: tüm mobilya yüzeylerini uzaktan yakına sırala
    all_faces.sort(key=lambda f: f.depth, reverse=True)

    has_collisions = any(collides_flags)
    all_fits = all(it.fits_room for it in out_items) and not has_collisions
    global_min_walk = min(min_clears) if n_items > 1 else 999.0

    if has_collisions:
        summary = f"ÇAKIŞMA VAR! {warnings[0]} Eşyayı sahnede sürükleyerek veya döndürerek ayırın."
    elif not all_fits:
        summary = "TAŞMA VAR! Bir veya daha fazla mobilya zemin sınırının dışına taşıyor."
    elif warnings:
        summary = f"SIĞAR ancak {warnings[0]}"
    else:
        summary = f"TÜMÜ SIĞAR! {n_items} mobilya çakışmasız ve ferah yerleşti."

    return MultiScenePlacementResult(
        all_fits=all_fits,
        has_collisions=has_collisions,
        min_walkway_cm=round(float(global_min_walk), 1),
        available_width_cm=poly_meas.width_cm,
        available_depth_cm=poly_meas.height_cm,
        camera_height_cm=pose3d.camera_height_cm(),
        camera_tilt_deg=pose3d.camera_tilt_deg(),
        homography_img_to_world=[[float(v) for v in row] for row in pose3d.calibrator.h_img_to_world],
        summary=summary,
        items=out_items,
        faces=all_faces,
        clearance_warnings=warnings,
    )
