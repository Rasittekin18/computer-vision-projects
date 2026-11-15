"""FastAPI uç noktaları için Pydantic v2 istek/yanıt şemaları."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Point2D(BaseModel):
    x: float
    y: float


class ReferencePresetOut(BaseModel):
    id: str
    name: str
    width_cm: float
    height_cm: float
    description: str


class DetectReferenceResponse(BaseModel):
    found: bool
    confidence: float
    method: str
    message: str
    image_width: int
    image_height: int
    corners: List[Point2D]
    ref_long_cm: float
    ref_short_cm: float
    exif_focal_px: Optional[float] = None
    exif_focal_35mm: Optional[float] = None
    exif_suggested_lens: str = "standard"
    exif_summary: str = ""


class SegmentInput(BaseModel):
    p1: Point2D
    p2: Point2D


class FitInput(BaseModel):
    item_width_cm: float = Field(..., gt=0, description="Yerleştirilecek eşyanın genişliği (cm)")
    item_height_cm: float = Field(..., gt=0, description="Yerleştirilecek eşyanın yüksekliği/derinliği (cm)")
    allow_rotation: bool = Field(True, description="90 derece çevirerek sığdırmayı dene")


class MeasureRequest(BaseModel):
    ref_type: str = Field("credit_card", description="credit_card | a4 | a5 | custom")
    custom_width_cm: Optional[float] = Field(None, gt=0)
    custom_height_cm: Optional[float] = Field(None, gt=0)
    ref_orientation: Literal["auto", "horizontal", "vertical"] = "auto"
    ref_corners: List[Point2D] = Field(..., min_length=4, max_length=4)
    segments: List[SegmentInput] = Field(default_factory=list)
    area_points: Optional[List[Point2D]] = Field(None, min_length=3)
    fit_check: Optional[FitInput] = None


class SegmentResultOut(BaseModel):
    p1: Point2D
    p2: Point2D
    length_cm: float
    dx_cm: float
    dy_cm: float
    angle_deg: float


class PolygonResultOut(BaseModel):
    points: List[Point2D]
    edge_lengths_cm: List[float]
    width_cm: float
    height_cm: float
    diagonal_cm: float
    area_cm2: float


class FitResultOut(BaseModel):
    fits: bool
    rotated_used: bool
    available_width_cm: float
    available_height_cm: float
    item_width_cm: float
    item_height_cm: float
    margin_width_cm: float
    margin_height_cm: float
    summary: str
    projected_item_quad: List[Point2D]


class MeasureResponse(BaseModel):
    pixels_per_cm: float
    ref_world_width_cm: float
    ref_world_height_cm: float
    segments: List[SegmentResultOut]
    polygon: Optional[PolygonResultOut] = None
    fit: Optional[FitResultOut] = None


class Measure3DRequest(BaseModel):
    ref_type: str = Field("a4", description="credit_card | a4 | a5 | custom")
    custom_width_cm: Optional[float] = Field(None, gt=0)
    custom_height_cm: Optional[float] = Field(None, gt=0)
    ref_orientation: Literal["auto", "horizontal", "vertical"] = "auto"
    ref_corners: List[Point2D] = Field(..., min_length=4, max_length=4)
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    lens_mode: Literal["standard", "wide", "tele"] = "standard"
    custom_focal_px: Optional[float] = Field(None, gt=50.0)
    floor_points: List[Point2D] = Field(..., min_length=4, max_length=4)
    furniture_type: Literal["sofa", "l_sofa", "bed", "table", "box"] = "sofa"
    item_width_cm: float = Field(220.0, gt=0)
    item_depth_cm: float = Field(95.0, gt=0)
    item_height_cm: float = Field(85.0, gt=0)
    wall_index: Optional[int] = Field(None, ge=0, le=3)
    offset_u_cm: float = 0.0
    offset_v_cm: float = 0.0


class Face3DOut(BaseModel):
    points: List[Point2D]
    depth: float
    role: str
    is_top: bool


class Edge2DOut(BaseModel):
    p1: Point2D
    p2: Point2D


class Measure3DResponse(BaseModel):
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
    footprint: List[Point2D]
    faces: List[Face3DOut]
    wireframe_edges: List[Edge2DOut]
    height_marker: Edge2DOut


class AutoFloorResponse(BaseModel):
    found: bool
    floor_points: List[Point2D]
    room_width_cm: float
    room_depth_cm: float
    confidence: float
    message: str


class SceneItem3DInput(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=40)
    name: str = Field("Mobilya", min_length=1, max_length=60)
    furniture_type: str = Field("sofa", pattern="^(sofa|l_sofa|bed|table|box)$")
    width_cm: float = Field(220.0, gt=0)
    depth_cm: float = Field(95.0, gt=0)
    height_cm: float = Field(85.0, gt=0)
    angle_deg: Optional[float] = None
    center_xy_cm: Optional[List[float]] = None  # [u_cm, v_cm]
    wall_index: Optional[int] = Field(None, ge=0, le=3)


class MeasureScene3DRequest(BaseModel):
    ref_type: str = "a4"
    custom_width_cm: Optional[float] = None
    custom_height_cm: Optional[float] = None
    ref_orientation: str = "auto"
    ref_corners: List[Point2D] = Field(..., min_length=4, max_length=4)
    image_width: int = Field(..., gt=0)
    image_height: int = Field(..., gt=0)
    lens_mode: str = Field("standard", pattern="^(wide|standard|tele)$")
    custom_focal_px: Optional[float] = Field(None, gt=100.0)
    floor_points: List[Point2D] = Field(..., min_length=4, max_length=4)
    items: List[SceneItem3DInput] = Field(..., min_length=1, max_length=16)


class SceneFace3DOut(BaseModel):
    item_id: str
    points: List[Point2D]
    depth: float
    role: str
    is_top: bool
    fits: bool


class SceneItem3DOut(BaseModel):
    item_id: str
    name: str
    furniture_type: str
    width_cm: float
    depth_cm: float
    height_cm: float
    center_xy_cm: List[float]
    angle_deg: float
    fits_room: bool
    collides: bool
    narrow_walkway: bool
    min_clearance_cm: float
    footprint: List[Point2D]
    height_marker: Edge2DOut
    wireframe_edges: List[Edge2DOut]
    status_note: str


class MeasureScene3DResponse(BaseModel):
    all_fits: bool
    has_collisions: bool
    min_walkway_cm: float
    available_width_cm: float
    available_depth_cm: float
    camera_height_cm: float
    camera_tilt_deg: float
    homography_img_to_world: List[List[float]]
    summary: str
    items: List[SceneItem3DOut]
    faces: List[SceneFace3DOut]
    clearance_warnings: List[str]
