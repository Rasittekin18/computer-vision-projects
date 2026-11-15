"""OpenCV tabanli referans tespiti ve perspektif metroloji motoru."""

from .references import ReferencePreset, REFERENCE_PRESETS, get_reference_dimensions
from .detector import DetectionResult, detect_aruco_quad, detect_reference_quad, order_quad_points
from .geometry import (
    HomographyCalibrator,
    FitAnalysis,
    analyze_fit,
    build_calibrator,
)
from .overlay import (
    generate_aruco_a4_sheet_png,
    generate_demo_room_scene,
    generate_demo_scene,
    render_annotated_image,
)
from .pose3d import (
    CameraPose3D,
    MultiScenePlacementResult,
    RoomPlacementResult,
    SceneItemSpec,
    plan_multi_furniture_scene,
    plan_room_placement,
)
from .exif_calib import ExifCameraInfo, extract_camera_exif
from .floor_seg import AutoFloorResult, detect_floor_region_quad

__all__ = [
    "ReferencePreset",
    "REFERENCE_PRESETS",
    "get_reference_dimensions",
    "DetectionResult",
    "detect_aruco_quad",
    "detect_reference_quad",
    "order_quad_points",
    "HomographyCalibrator",
    "FitAnalysis",
    "analyze_fit",
    "build_calibrator",
    "render_annotated_image",
    "generate_demo_scene",
    "generate_demo_room_scene",
    "generate_aruco_a4_sheet_png",
    "CameraPose3D",
    "RoomPlacementResult",
    "MultiScenePlacementResult",
    "SceneItemSpec",
    "plan_room_placement",
    "plan_multi_furniture_scene",
    "ExifCameraInfo",
    "extract_camera_exif",
    "AutoFloorResult",
    "detect_floor_region_quad",
]
