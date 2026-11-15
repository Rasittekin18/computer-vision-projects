"""FastAPI backend: OpenCV metroloji API'si ve Mobil Web (PWA) sunucusu."""

import base64
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .cv import (
    CameraPose3D,
    REFERENCE_PRESETS,
    SceneItemSpec,
    analyze_fit,
    build_calibrator,
    detect_floor_region_quad,
    detect_reference_quad,
    extract_camera_exif,
    generate_aruco_a4_sheet_png,
    get_reference_dimensions,
    plan_multi_furniture_scene,
    plan_room_placement,
    render_annotated_image,
)
from .cv.overlay import generate_demo_room_scene, generate_demo_scene
from .schemas import (
    AutoFloorResponse,
    DetectReferenceResponse,
    Edge2DOut,
    Face3DOut,
    FitResultOut,
    Measure3DRequest,
    Measure3DResponse,
    MeasureRequest,
    MeasureResponse,
    MeasureScene3DRequest,
    MeasureScene3DResponse,
    Point2D,
    PolygonResultOut,
    ReferencePresetOut,
    SceneFace3DOut,
    SceneItem3DOut,
    SegmentResultOut,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Tek Referanslı Ölçü & Sığar mı? API",
    description="OpenCV Homografi tabanlı kamera ile anlık ölçü ve sanal eşya yerleştirme PWA servisi.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="Boş görüntü dosyası gönderildi.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Görüntü çözümlenemedi. Geçerli JPG/PNG/WEBP yükleyin.")
    return img


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "opencv_version": cv2.__version__,
        "service": "olcu_sigar_mi",
    }


@app.get("/api/references", response_model=List[ReferencePresetOut])
def list_references() -> List[ReferencePresetOut]:
    return [
        ReferencePresetOut(
            id=p.id,
            name=p.name,
            width_cm=p.width_cm,
            height_cm=p.height_cm,
            description=p.description,
        )
        for p in REFERENCE_PRESETS.values()
    ]


@app.get("/api/aruco-sheet")
def download_aruco_sheet(marker_id: int = 0) -> Response:
    """Yazdırılabilir A4 sayfa boyutunda 15x15 cm ArUco (DICT_4X4_50) işaretçi PNG'si döner."""
    png_bytes = generate_aruco_a4_sheet_png(marker_id=marker_id)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="olcu_sigar_mi_aruco_id{int(marker_id)}_15cm_A4.png"'},
    )


@app.post("/api/detect-reference", response_model=DetectReferenceResponse)
async def detect_reference_endpoint(
    image: UploadFile = File(...),
    ref_type: str = Form("credit_card"),
    custom_width_cm: Optional[float] = Form(None),
    custom_height_cm: Optional[float] = Form(None),
) -> DetectReferenceResponse:
    raw = await image.read()
    img = _decode_image_bytes(raw)
    try:
        long_cm, short_cm = get_reference_dimensions(ref_type, custom_width_cm, custom_height_cm)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    det = detect_reference_quad(img, long_cm, short_cm, ref_type=ref_type)
    h, w = img.shape[:2]
    exif_info = extract_camera_exif(raw, w, h)
    corners = [Point2D(x=round(float(p[0]), 2), y=round(float(p[1]), 2)) for p in det.corners]

    msg = det.message
    if exif_info.has_exif:
        msg = f"{det.message} ({exif_info.summary})"

    return DetectReferenceResponse(
        found=det.found,
        confidence=det.confidence,
        method=det.method,
        message=msg,
        image_width=w,
        image_height=h,
        corners=corners,
        ref_long_cm=long_cm,
        ref_short_cm=short_cm,
        exif_focal_px=exif_info.focal_length_px,
        exif_focal_35mm=exif_info.focal_35mm,
        exif_suggested_lens=exif_info.suggested_lens_mode,
        exif_summary=exif_info.summary,
    )


def _run_measurement(req: MeasureRequest):
    try:
        long_cm, short_cm = get_reference_dimensions(
            req.ref_type, req.custom_width_cm, req.custom_height_cm
        )
        cal = build_calibrator(
            [(p.x, p.y) for p in req.ref_corners],
            long_cm,
            short_cm,
            orientation=req.ref_orientation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    segments_res = [
        cal.measure_segment((s.p1.x, s.p1.y), (s.p2.x, s.p2.y))
        for s in req.segments
    ]

    poly_res = None
    if req.area_points and len(req.area_points) >= 3:
        poly_res = cal.measure_polygon([(p.x, p.y) for p in req.area_points])

    fit_res = None
    if req.fit_check is not None:
        area_pts = [(p.x, p.y) for p in req.area_points] if (req.area_points and len(req.area_points) == 4) else None
        seg_pts = ((req.segments[0].p1.x, req.segments[0].p1.y), (req.segments[0].p2.x, req.segments[0].p2.y)) if req.segments else None
        if area_pts is None and seg_pts is None:
            raise HTTPException(
                status_code=422,
                detail="Sığar mı kontrolü için önce fotoğraf üzerinde bir alan (4 nokta) veya çizgi (2 nokta) seçin.",
            )
        fit_res = analyze_fit(
            calibrator=cal,
            item_width_cm=req.fit_check.item_width_cm,
            item_height_cm=req.fit_check.item_height_cm,
            area_points_px=area_pts,
            segment_points_px=seg_pts,
            allow_rotation=req.fit_check.allow_rotation,
        )

    return cal, segments_res, poly_res, fit_res


@app.post("/api/measure", response_model=MeasureResponse)
def measure_endpoint(req: MeasureRequest) -> MeasureResponse:
    cal, segments_res, poly_res, fit_res = _run_measurement(req)

    return MeasureResponse(
        pixels_per_cm=round(cal.pixels_per_cm(), 2),
        ref_world_width_cm=cal.ref_world_size_cm[0],
        ref_world_height_cm=cal.ref_world_size_cm[1],
        segments=[
            SegmentResultOut(
                p1=Point2D(x=s.p1_px[0], y=s.p1_px[1]),
                p2=Point2D(x=s.p2_px[0], y=s.p2_px[1]),
                length_cm=s.length_cm,
                dx_cm=s.dx_cm,
                dy_cm=s.dy_cm,
                angle_deg=s.angle_deg,
            )
            for s in segments_res
        ],
        polygon=(
            PolygonResultOut(
                points=[Point2D(x=p[0], y=p[1]) for p in poly_res.points_px],
                edge_lengths_cm=poly_res.edge_lengths_cm,
                width_cm=poly_res.width_cm,
                height_cm=poly_res.height_cm,
                diagonal_cm=poly_res.diagonal_cm,
                area_cm2=poly_res.area_cm2,
            )
            if poly_res
            else None
        ),
        fit=(
            FitResultOut(
                fits=fit_res.fits,
                rotated_used=fit_res.rotated_used,
                available_width_cm=fit_res.available_width_cm,
                available_height_cm=fit_res.available_height_cm,
                item_width_cm=fit_res.item_width_cm,
                item_height_cm=fit_res.item_height_cm,
                margin_width_cm=fit_res.margin_width_cm,
                margin_height_cm=fit_res.margin_height_cm,
                summary=fit_res.summary,
                projected_item_quad=[Point2D(x=p[0], y=p[1]) for p in fit_res.projected_item_quad_px],
            )
            if fit_res
            else None
        ),
    )


@app.post("/api/export-annotated")
async def export_annotated_endpoint(
    image: UploadFile = File(...),
    payload: str = Form(...),
) -> Response:
    raw = await image.read()
    img = _decode_image_bytes(raw)
    try:
        req = MeasureRequest.model_validate(json.loads(payload))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Geçersiz payload JSON: {exc}") from exc

    cal, segments_res, poly_res, fit_res = _run_measurement(req)
    ref_label = f"Ref: {cal.ref_world_size_cm[0]:.2f}x{cal.ref_world_size_cm[1]:.2f} cm"
    annotated = render_annotated_image(
        img,
        ref_quad_px=[(p.x, p.y) for p in req.ref_corners],
        ref_label=ref_label,
        segments=segments_res,
        polygon=poly_res,
        fit=fit_res,
    )
    ok, png_bytes = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Görsel kodlanamadı.")

    return Response(
        content=png_bytes.tobytes(),
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="olcum_sonucu.png"'},
    )


@app.post("/api/auto-floor", response_model=AutoFloorResponse)
async def auto_floor_endpoint(
    image: UploadFile = File(...),
    ref_type: str = Form("a4"),
    ref_orientation: str = Form("auto"),
    ref_corners_json: str = Form(...),
    custom_width_cm: Optional[float] = Form(None),
    custom_height_cm: Optional[float] = Form(None),
) -> AutoFloorResponse:
    """Referans kart/A4 etrafında boş oda zemin dörtgenini otomatik tahmin eder."""
    raw = await image.read()
    img = _decode_image_bytes(raw)
    try:
        long_cm, short_cm = get_reference_dimensions(ref_type, custom_width_cm, custom_height_cm)
        parsed = json.loads(ref_corners_json)
        corners = [(float(p["x"]), float(p["y"])) for p in parsed]
        if len(corners) != 4:
            raise ValueError("Tam 4 referans köşesi gereklidir.")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Geçersiz zemin bulma parametresi: {exc}") from exc

    res = detect_floor_region_quad(
        img,
        ref_corners_px=corners,
        ref_long_cm=long_cm,
        ref_short_cm=short_cm,
        orientation=ref_orientation,
    )
    return AutoFloorResponse(
        found=res.found,
        floor_points=[Point2D(x=p[0], y=p[1]) for p in res.floor_points],
        room_width_cm=res.room_width_cm,
        room_depth_cm=res.room_depth_cm,
        confidence=res.confidence,
        message=res.message,
    )


@app.get("/api/demo-scene")
def demo_scene_endpoint() -> dict:
    """Kamerasız hızlı test için 25° perspektifli sentetik sahne ve otomatik tespit sonucu döner."""
    img, meta = generate_demo_scene()
    long_cm, short_cm = get_reference_dimensions("credit_card")
    det = detect_reference_quad(img, long_cm, short_cm, ref_type="credit_card")
    ok, jpg_bytes = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Demo görsel üretilemedi.")

    h, w = img.shape[:2]
    b64 = base64.b64encode(jpg_bytes.tobytes()).decode("ascii")
    return {
        "image_data_url": f"data:image/jpeg;base64,{b64}",
        "image_width": w,
        "image_height": h,
        "detection": {
            "found": det.found,
            "confidence": det.confidence,
            "method": det.method,
            "message": det.message,
            "corners": [{"x": round(float(p[0]), 2), "y": round(float(p[1]), 2)} for p in det.corners],
            "ref_long_cm": long_cm,
            "ref_short_cm": short_cm,
        },
        "suggested_area": [{"x": pt[0], "y": pt[1]} for pt in meta["suggested_area_px"]],
        "hint": "Demo sahnede sol tarafta gerçek 8.56×5.40 cm kredi kartı, sağda 45×30 cm raf boşluğu var!",
    }


@app.post("/api/measure-3d", response_model=Measure3DResponse)
def measure_3d_endpoint(req: Measure3DRequest) -> Measure3DResponse:
    """Zemindeki A4/Kart referansından 3D kamera pozu çıkarıp 3D mobilya + oda yerleşim önerisi döner."""
    try:
        long_cm, short_cm = get_reference_dimensions(
            req.ref_type, req.custom_width_cm, req.custom_height_cm
        )
        pose3d = CameraPose3D(
            ref_quad_px=np.array([(p.x, p.y) for p in req.ref_corners], dtype=np.float32),
            ref_long_cm=long_cm,
            ref_short_cm=short_cm,
            image_width=req.image_width,
            image_height=req.image_height,
            orientation=req.ref_orientation,
            lens_mode=req.lens_mode,
            custom_focal_px=req.custom_focal_px,
        )
        res = plan_room_placement(
            pose3d=pose3d,
            floor_polygon_px=[(p.x, p.y) for p in req.floor_points],
            item_width_cm=req.item_width_cm,
            item_depth_cm=req.item_depth_cm,
            item_height_cm=req.item_height_cm,
            furniture_type=req.furniture_type,
            wall_index=req.wall_index,
            offset_uv_cm=(req.offset_u_cm, req.offset_v_cm),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return Measure3DResponse(
        fits=res.fits,
        wall_index=res.wall_index,
        wall_label=res.wall_label,
        rotated_90=res.rotated_90,
        available_width_cm=res.available_width_cm,
        available_depth_cm=res.available_depth_cm,
        item_width_cm=res.item_width_cm,
        item_depth_cm=res.item_depth_cm,
        item_height_cm=res.item_height_cm,
        front_clearance_cm=res.front_clearance_cm,
        side_clearance_cm=res.side_clearance_cm,
        camera_height_cm=res.camera_height_cm,
        camera_tilt_deg=res.camera_tilt_deg,
        recommendation=res.recommendation,
        footprint=[Point2D(x=p[0], y=p[1]) for p in res.footprint_px],
        faces=[
            Face3DOut(
                points=[Point2D(x=pt[0], y=pt[1]) for pt in f.points],
                depth=round(f.depth, 2),
                role=f.role,
                is_top=f.is_top,
            )
            for f in res.faces_px
        ],
        wireframe_edges=[
            Edge2DOut(p1=Point2D(x=e[0][0], y=e[0][1]), p2=Point2D(x=e[1][0], y=e[1][1]))
            for e in res.wireframe_edges_px
        ],
        height_marker=Edge2DOut(
            p1=Point2D(x=res.height_marker_px[0][0], y=res.height_marker_px[0][1]),
            p2=Point2D(x=res.height_marker_px[1][0], y=res.height_marker_px[1][1]),
        ),
    )


@app.post("/api/measure-scene-3d", response_model=MeasureScene3DResponse)
def measure_scene_3d_endpoint(req: MeasureScene3DRequest) -> MeasureScene3DResponse:
    """Birden fazla 3D mobilyayı oda içine yerleştirip çarpışma & yürüme geçidi analizi döner."""
    try:
        long_cm, short_cm = get_reference_dimensions(
            req.ref_type, req.custom_width_cm, req.custom_height_cm
        )
        pose3d = CameraPose3D(
            ref_quad_px=np.array([(p.x, p.y) for p in req.ref_corners], dtype=np.float32),
            ref_long_cm=long_cm,
            ref_short_cm=short_cm,
            image_width=req.image_width,
            image_height=req.image_height,
            orientation=req.ref_orientation,
            lens_mode=req.lens_mode,
            custom_focal_px=req.custom_focal_px,
        )
        specs = [
            SceneItemSpec(
                item_id=it.item_id,
                name=it.name,
                furniture_type=it.furniture_type,
                width_cm=it.width_cm,
                depth_cm=it.depth_cm,
                height_cm=it.height_cm,
                angle_deg=it.angle_deg,
                center_xy_cm=(float(it.center_xy_cm[0]), float(it.center_xy_cm[1]))
                if it.center_xy_cm and len(it.center_xy_cm) >= 2
                else None,
                wall_index=it.wall_index,
            )
            for it in req.items
        ]
        res = plan_multi_furniture_scene(
            pose3d=pose3d,
            floor_polygon_px=[(p.x, p.y) for p in req.floor_points],
            items=specs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return MeasureScene3DResponse(
        all_fits=res.all_fits,
        has_collisions=res.has_collisions,
        min_walkway_cm=res.min_walkway_cm,
        available_width_cm=res.available_width_cm,
        available_depth_cm=res.available_depth_cm,
        camera_height_cm=res.camera_height_cm,
        camera_tilt_deg=res.camera_tilt_deg,
        homography_img_to_world=res.homography_img_to_world,
        summary=res.summary,
        items=[
            SceneItem3DOut(
                item_id=it.item_id,
                name=it.name,
                furniture_type=it.furniture_type,
                width_cm=it.width_cm,
                depth_cm=it.depth_cm,
                height_cm=it.height_cm,
                center_xy_cm=[it.center_xy_cm[0], it.center_xy_cm[1]],
                angle_deg=it.angle_deg,
                fits_room=it.fits_room,
                collides=it.collides,
                narrow_walkway=it.narrow_walkway,
                min_clearance_cm=it.min_clearance_cm,
                footprint=[Point2D(x=p[0], y=p[1]) for p in it.footprint_px],
                height_marker=Edge2DOut(
                    p1=Point2D(x=it.height_marker_px[0][0], y=it.height_marker_px[0][1]),
                    p2=Point2D(x=it.height_marker_px[1][0], y=it.height_marker_px[1][1]),
                ),
                wireframe_edges=[
                    Edge2DOut(p1=Point2D(x=e[0][0], y=e[0][1]), p2=Point2D(x=e[1][0], y=e[1][1]))
                    for e in it.wireframe_edges_px
                ],
                status_note=it.status_note,
            )
            for it in res.items
        ],
        faces=[
            SceneFace3DOut(
                item_id=f.item_id,
                points=[Point2D(x=pt[0], y=pt[1]) for pt in f.points],
                depth=round(f.depth, 2),
                role=f.role,
                is_top=f.is_top,
                fits=f.fits,
            )
            for f in res.faces
        ],
        clearance_warnings=res.clearance_warnings,
    )


@app.get("/api/demo-room")
def demo_room_endpoint() -> dict:
    """3D kanepe/oda yerleşimini hemen test etmek için yerde A4 kağıtlı sentetik 3D salon sahnesi döner."""
    img, meta = generate_demo_room_scene()
    long_cm, short_cm = get_reference_dimensions("a4")
    det = detect_reference_quad(img, long_cm, short_cm, ref_type="a4")
    ok, jpg_bytes = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="3D Oda demosu üretilemedi.")

    h, w = img.shape[:2]
    b64 = base64.b64encode(jpg_bytes.tobytes()).decode("ascii")
    return {
        "image_data_url": f"data:image/jpeg;base64,{b64}",
        "image_width": w,
        "image_height": h,
        "ref_type": meta["ref_type"],
        "orientation": meta["orientation"],
        "lens_mode": meta["lens_mode"],
        "detection": {
            "found": det.found,
            "confidence": det.confidence,
            "method": det.method,
            "message": det.message,
            "corners": [{"x": round(float(p[0]), 2), "y": round(float(p[1]), 2)} for p in det.corners],
            "ref_long_cm": long_cm,
            "ref_short_cm": short_cm,
        },
        "suggested_area": [{"x": pt[0], "y": pt[1]} for pt in meta["suggested_area_px"]],
        "hint": "3D Oda Demosu: Yerde A4 kağıt (29.7×21 cm), karşıda 300×200 cm salon zemini. 3D Kanepe oluşturup duvar yönünü test edin!",
    }


# PWA root dosyaları ve statik içerik sunumu
@app.get("/manifest.json")
def pwa_manifest():
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def pwa_service_worker():
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/")
def root_page():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
