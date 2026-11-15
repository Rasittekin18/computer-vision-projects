(() => {
  "use strict";

  // PWA Service Worker kaydı
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js").catch(() => {});
  }

  // Uygulama Durumu
  const state = {
    image: null,           // HTMLImageElement
    imageFile: null,       // File / Blob (upload & export için)
    imgW: 0,
    imgH: 0,
    mode: "ref",           // 'ref' | 'line' | 'area'
    refCorners: [],        // [{x, y}, ...] 4 nokta (orijinal görüntü pikseli)
    segments: [],          // [{p1:{x,y}, p2:{x,y}}]
    pendingLineStart: null,
    areaPoints: [],        // [{x, y}, ...] maks 4 nokta
    lastMeasure: null,     // /api/measure yanıtı
    fitMode: "3d",         // '2d' | '3d'
    last3D: null,          // /api/measure-3d yanıtı
    sceneItems: [],        // Çoklu 3D sahne eşyaları [{item_id, name, furniture_type, width_cm, depth_cm, height_cm, angle_deg, center_xy_cm}]
    selectedItemId: null,  // Sahnede seçili eşya ID
    lastScene3D: null,     // /api/measure-scene-3d yanıtı
    wallIndex: null,       // null = otomatik en iyi duvar, 0..3 = manuel yön
    exifFocalPx: null,     // EXIF 35mm eşdeğer odak uzaklığı (varsa)
    dragTarget: null,      // {kind: 'ref'|'area'|'segP1'|'segP2'|'sceneItem', ...}
    liveStream: null,      // WebRTC kamera akışı
    pointerPos: null,      // Büyüteç (loupe) için aktif pozisyon
    toastTimer: null,
  };

  // DOM Elemanları
  const canvas = document.getElementById("sceneCanvas");
  const ctx = canvas.getContext("2d");
  const emptyState = document.getElementById("emptyState");
  const statusToast = document.getElementById("statusToast");
  const instructionText = document.getElementById("instructionText");

  const cameraInput = document.getElementById("cameraInput");
  const galleryInput = document.getElementById("galleryInput");
  const demoBtn = document.getElementById("demoBtn");
  const demoRoomBtn = document.getElementById("demoRoomBtn");
  const emptyDemoBtn = document.getElementById("emptyDemoBtn");
  const emptyDemoRoomBtn = document.getElementById("emptyDemoRoomBtn");
  const redetectBtn = document.getElementById("redetectBtn");
  const undoBtn = document.getElementById("undoBtn");
  const clearMeasureBtn = document.getElementById("clearMeasureBtn");
  const autoFloorBtn = document.getElementById("autoFloorBtn");
  const exportBtn = document.getElementById("exportBtn");
  const checkFitBtn = document.getElementById("checkFitBtn");

  const refTypeSelect = document.getElementById("refTypeSelect");
  const orientationSelect = document.getElementById("orientationSelect");
  const customDimsRow = document.getElementById("customDimsRow");
  const customWidthInput = document.getElementById("customWidthInput");
  const customHeightInput = document.getElementById("customHeightInput");
  const detBadge = document.getElementById("detBadge");
  const calibrationInfo = document.getElementById("calibrationInfo");
  const scaleBadge = document.getElementById("scaleBadge");
  const measurementsList = document.getElementById("measurementsList");

  const mode2DBtn = document.getElementById("mode2DBtn");
  const mode3DBtn = document.getElementById("mode3DBtn");
  const fit2DPanel = document.getElementById("fit2DPanel");
  const fit3DPanel = document.getElementById("fit3DPanel");

  const itemWidthInput = document.getElementById("itemWidthInput");
  const itemHeightInput = document.getElementById("itemHeightInput");
  const allowRotateCheckbox = document.getElementById("allowRotateCheckbox");
  const fitResultBox = document.getElementById("fitResultBox");

  const furnitureTypeSelect = document.getElementById("furnitureTypeSelect");
  const lensModeSelect = document.getElementById("lensModeSelect");
  const f3dWidthInput = document.getElementById("f3dWidthInput");
  const f3dDepthInput = document.getElementById("f3dDepthInput");
  const f3dHeightInput = document.getElementById("f3dHeightInput");
  const autoPlace3DBtn = document.getElementById("autoPlace3DBtn");
  const rotate3DBtn = document.getElementById("rotate3DBtn");
  const addSceneItemBtn = document.getElementById("addSceneItemBtn");
  const saveRoomBtn = document.getElementById("saveRoomBtn");
  const sceneItemsBox = document.getElementById("sceneItemsBox");
  const sceneItemsList = document.getElementById("sceneItemsList");
  const rotMinus15Btn = document.getElementById("rotMinus15Btn");
  const rotPlus15Btn = document.getElementById("rotPlus15Btn");
  const rotPlus90Btn = document.getElementById("rotPlus90Btn");
  const poseInfoRow = document.getElementById("poseInfoRow");

  const liveCamBtn = document.getElementById("liveCamBtn");
  const savedRoomsBtn = document.getElementById("savedRoomsBtn");
  const liveCamModal = document.getElementById("liveCamModal");
  const liveCamVideo = document.getElementById("liveCamVideo");
  const liveCamStatus = document.getElementById("liveCamStatus");
  const captureCamBtn = document.getElementById("captureCamBtn");
  const closeCamBtn = document.getElementById("closeCamBtn");
  const cancelCamBtn = document.getElementById("cancelCamBtn");
  const savedRoomsModal = document.getElementById("savedRoomsModal");
  const savedRoomsList = document.getElementById("savedRoomsList");
  const closeRoomsBtn = document.getElementById("closeRoomsBtn");

  const modeButtons = document.querySelectorAll(".mode-btn");
  const presetChips2D = document.querySelectorAll(".chip-2d");
  const presetChips3D = document.querySelectorAll(".chip-3d");

  function showToast(msg, ms = 3200) {
    statusToast.textContent = msg;
    statusToast.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      statusToast.classList.add("hidden");
    }, ms);
  }

  function updateInstructions() {
    const map = {
      ref: "Mod: Referans kartın 4 mavi köşesini kart kenarlarına sürükleyerek hizalayın.",
      line: "Mod: Mesafe & Açı ölçmek için fotoğrafta 2 noktaya dokunun (noktalar sürüklenebilir).",
      area: "Mod: Bagaj/niş/masa alanı ve 'Sığar mı?' için 4 köşeye dokunun.",
    };
    instructionText.textContent = map[state.mode];
  }

  function setMode(mode) {
    state.mode = mode;
    state.pendingLineStart = null;
    modeButtons.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    updateInstructions();
    drawScene();
  }

  function setFitMode(fitMode) {
    state.fitMode = fitMode;
    mode2DBtn.classList.toggle("active", fitMode === "2d");
    mode3DBtn.classList.toggle("active", fitMode === "3d");
    fit2DPanel.classList.toggle("hidden", fitMode !== "2d");
    fit3DPanel.classList.toggle("hidden", fitMode !== "3d");
    if (state.image) {
      runActiveMeasure();
    }
  }

  function updateActionButtons() {
    const hasImg = Boolean(state.image);
    redetectBtn.disabled = !hasImg;
    autoFloorBtn.disabled = !hasImg || state.refCorners.length !== 4;
    exportBtn.disabled = !hasImg || state.refCorners.length !== 4;
    const hasMeas = state.segments.length > 0 || state.areaPoints.length > 0 || Boolean(state.pendingLineStart);
    undoBtn.disabled = !hasMeas;
    clearMeasureBtn.disabled = !hasMeas;
    const canFit2D = state.refCorners.length === 4 && (state.areaPoints.length === 4 || state.segments.length > 0);
    const canFit3D = state.refCorners.length === 4 && state.areaPoints.length === 4;
    checkFitBtn.disabled = !canFit2D;
    autoPlace3DBtn.disabled = !canFit3D;
    rotate3DBtn.disabled = !canFit3D;
    addSceneItemBtn.disabled = !canFit3D;
    saveRoomBtn.disabled = !hasImg || state.refCorners.length !== 4;
  }

  function applyHomography2D(H, pt) {
    const x = pt.x;
    const y = pt.y;
    const w = H[2][0] * x + H[2][1] * y + H[2][2];
    if (Math.abs(w) < 1e-8) return { x: 0, y: 0 };
    return {
      x: (H[0][0] * x + H[0][1] * y + H[0][2]) / w,
      y: (H[1][0] * x + H[1][1] * y + H[1][2]) / w,
    };
  }

  function pointInQuad(pt, quad) {
    if (!quad || quad.length < 3) return false;
    let inside = false;
    for (let i = 0, j = quad.length - 1; i < quad.length; j = i++) {
      const xi = quad[i].x;
      const yi = quad[i].y;
      const xj = quad[j].x;
      const yj = quad[j].y;
      const intersect = yi > pt.y !== yj > pt.y && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  // Canvas <-> Görüntü koordinat dönüşümleri
  function getCanvasCoords(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / Math.max(rect.width, 1);
    const scaleY = canvas.height / Math.max(rect.height, 1);
    return {
      x: Math.max(0, Math.min(canvas.width, (clientX - rect.left) * scaleX)),
      y: Math.max(0, Math.min(canvas.height, (clientY - rect.top) * scaleY)),
    };
  }

  function hitRadius() {
    return Math.max(22, Math.min(48, Math.max(state.imgW, state.imgH) * 0.03));
  }

  function findHitTarget(pt) {
    const r = hitRadius();
    const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

    // Öncelik aktif moda göre verilir, ama diğer noktalar da yakındaysa yakalanabilir
    if (state.mode === "ref") {
      for (let i = 0; i < state.refCorners.length; i++) {
        if (dist(pt, state.refCorners[i]) <= r) return { kind: "ref", idx: i };
      }
    }
    if (state.mode === "area") {
      for (let i = 0; i < state.areaPoints.length; i++) {
        if (dist(pt, state.areaPoints[i]) <= r) return { kind: "area", idx: i };
      }
    }
    if (state.mode === "line") {
      for (let i = 0; i < state.segments.length; i++) {
        if (dist(pt, state.segments[i].p1) <= r) return { kind: "segP1", idx: i };
        if (dist(pt, state.segments[i].p2) <= r) return { kind: "segP2", idx: i };
      }
    }
    // Sahnede çoklu 3D mobilya ayak izinden sürükleme
    if (state.fitMode === "3d" && state.lastScene3D && state.lastScene3D.items && state.lastScene3D.items.length > 0) {
      const items = state.lastScene3D.items;
      const ordered = [];
      const sel = items.find((it) => it.item_id === state.selectedItemId);
      if (sel) ordered.push(sel);
      items.forEach((it) => {
        if (it.item_id !== state.selectedItemId) ordered.push(it);
      });
      for (const it of ordered) {
        if (pointInQuad(pt, it.footprint)) {
          state.selectedItemId = it.item_id;
          renderSceneItemsList();
          const H = state.lastScene3D.homography_img_to_world;
          return {
            kind: "sceneItem",
            itemId: it.item_id,
            startWorld: applyHomography2D(H, pt),
            origCenter: [it.center_xy_cm[0], it.center_xy_cm[1]],
          };
        }
      }
    }
    return null;
  }

  // Büyüteç (Loupe) çizimi: parmağın altını net görmek için 2.5x yakınlaştırılmış daire
  function drawLoupe(pt) {
    if (!state.image || !pt) return;
    const loupeR = Math.max(58, Math.min(95, Math.min(canvas.width, canvas.height) * 0.14));
    const zoom = 2.4;
    const srcHalf = loupeR / zoom;

    // Parmağın kapatmadığı üst köşeyi seç
    const lx = pt.x < canvas.width * 0.5 ? canvas.width - loupeR - 18 : loupeR + 18;
    const ly = loupeR + 18;

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
    ctx.clip();

    ctx.fillStyle = "#000";
    ctx.fillRect(lx - loupeR, ly - loupeR, loupeR * 2, loupeR * 2);

    ctx.drawImage(
      state.image,
      pt.x - srcHalf,
      pt.y - srcHalf,
      srcHalf * 2,
      srcHalf * 2,
      lx - loupeR,
      ly - loupeR,
      loupeR * 2,
      loupeR * 2
    );

    // Artı işareti (Crosshair)
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(lx - 18, ly);
    ctx.lineTo(lx + 18, ly);
    ctx.moveTo(lx, ly - 18);
    ctx.lineTo(lx, ly + 18);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, loupeR, 0, Math.PI * 2);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.restore();
  }

  function drawBadge(text, x, y, bgColor, textColor = "#ffffff") {
    const fontSize = Math.max(15, Math.min(26, Math.round(Math.max(canvas.width, canvas.height) / 48)));
    ctx.save();
    ctx.font = `700 ${fontSize}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    const m = ctx.measureText(text);
    const padX = 10;
    const padY = 6;
    const bw = m.width + padX * 2;
    const bh = fontSize + padY * 2;
    const rx = Math.max(6, Math.min(canvas.width - bw - 6, x - bw / 2));
    const ry = Math.max(6, Math.min(canvas.height - bh - 6, y - bh / 2));

    ctx.fillStyle = bgColor;
    ctx.beginPath();
    ctx.roundRect(rx, ry, bw, bh, 8);
    ctx.fill();

    ctx.fillStyle = textColor;
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + padX, ry + bh / 2 + 1);
    ctx.restore();
  }

  function drawHandle(pt, color, label = "") {
    const r = Math.max(8, Math.min(14, Math.max(canvas.width, canvas.height) * 0.011));
    ctx.save();
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r + 4, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(0,0,0,0.45)";
    ctx.fill();

    ctx.beginPath();
    ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();

    if (label) {
      ctx.font = `700 ${Math.max(11, r)}px sans-serif`;
      ctx.fillStyle = "#fff";
      ctx.fillText(label, pt.x + r + 5, pt.y - r);
    }
    ctx.restore();
  }

  function drawScene() {
    if (!state.image) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(state.image, 0, 0, canvas.width, canvas.height);

    const lw = Math.max(2.5, Math.max(canvas.width, canvas.height) * 0.003);

    // 1. Referans dörtgeni (Camgöbeği)
    if (state.refCorners.length === 4) {
      ctx.save();
      ctx.beginPath();
      state.refCorners.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.closePath();
      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fill();
      ctx.lineWidth = lw;
      ctx.strokeStyle = "#38bdf8";
      ctx.stroke();
      ctx.restore();

      state.refCorners.forEach((p, idx) => drawHandle(p, "#38bdf8", `${idx + 1}`));
    }

    // 2. Alan çokgeni (Sarı / Turuncu)
    if (state.areaPoints.length > 0) {
      ctx.save();
      ctx.beginPath();
      state.areaPoints.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      if (state.areaPoints.length >= 3) ctx.closePath();
      if (state.areaPoints.length >= 3) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.16)";
        ctx.fill();
      }
      ctx.lineWidth = lw;
      ctx.strokeStyle = "#f59e0b";
      ctx.stroke();
      ctx.restore();

      state.areaPoints.forEach((p) => drawHandle(p, "#f59e0b"));
      if (state.lastMeasure && state.lastMeasure.polygon) {
        const poly = state.lastMeasure.polygon;
        const cx = poly.points.reduce((s, p) => s + p.x, 0) / poly.points.length;
        const cy = poly.points.reduce((s, p) => s + p.y, 0) / poly.points.length;
        drawBadge(`${poly.width_cm.toFixed(1)} × ${poly.height_cm.toFixed(1)} cm`, cx, cy - 16, "rgba(180, 83, 9, 0.92)");
      }
    }

    // 3. Mesafe çizgileri
    state.segments.forEach((seg, i) => {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(seg.p1.x, seg.p1.y);
      ctx.lineTo(seg.p2.x, seg.p2.y);
      ctx.lineWidth = lw + 1;
      ctx.strokeStyle = "#fb923c";
      ctx.stroke();
      ctx.restore();

      drawHandle(seg.p1, "#fb923c");
      drawHandle(seg.p2, "#fb923c");

      const res = state.lastMeasure && state.lastMeasure.segments[i];
      if (res) {
        const mx = (seg.p1.x + seg.p2.x) * 0.5;
        const my = (seg.p1.y + seg.p2.y) * 0.5;
        drawBadge(`${res.length_cm.toFixed(1)} cm (${res.angle_deg > 0 ? "+" : ""}${res.angle_deg.toFixed(1)}°)`, mx, my, "rgba(194, 65, 12, 0.92)");
      }
    });

    if (state.pendingLineStart) {
      drawHandle(state.pendingLineStart, "#fb923c", "Başlangıç");
    }

    // 4. AR "Sığar mı?" Sanal Kutusu (2D Modu)
    if (state.fitMode === "2d" && state.lastMeasure && state.lastMeasure.fit && state.lastMeasure.fit.projected_item_quad.length === 4) {
      const fit = state.lastMeasure.fit;
      const q = fit.projected_item_quad;
      ctx.save();
      ctx.beginPath();
      q.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
      ctx.closePath();
      ctx.fillStyle = fit.fits ? "rgba(16, 185, 129, 0.30)" : "rgba(239, 68, 68, 0.30)";
      ctx.fill();
      ctx.lineWidth = lw + 1.5;
      ctx.strokeStyle = fit.fits ? "#10b981" : "#ef4444";
      ctx.stroke();
      ctx.restore();

      const bx = q.reduce((s, p) => s + p.x, 0) / 4;
      const by = q.reduce((s, p) => s + p.y, 0) / 4;
      drawBadge(
        `${fit.fits ? "SIĞAR" : "SIĞMIYOR"} (${fit.item_width_cm}×${fit.item_height_cm} cm)`,
        bx,
        by + 20,
        fit.fits ? "rgba(5, 150, 105, 0.94)" : "rgba(220, 38, 38, 0.94)"
      );
    }

    // 5. 3D Mobilya & Oda Yerleşim Çizimi (Ressam algoritması: uzaktan yakına gölgeli yüzeyler + tel kafes)
    if (state.fitMode === "3d" && state.last3D) {
      const d3 = state.last3D;

      // Taban ayak izi (kesik çizgi)
      if (d3.footprint && d3.footprint.length === 4) {
        ctx.save();
        ctx.setLineDash([8, 6]);
        ctx.beginPath();
        d3.footprint.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();
        ctx.lineWidth = lw;
        ctx.strokeStyle = d3.fits ? "rgba(16, 185, 129, 0.9)" : "rgba(239, 68, 68, 0.9)";
        ctx.stroke();
        ctx.restore();
      }

      // 3D yüzeyleri çiz
      d3.faces.forEach((face) => {
        if (!face.points || face.points.length < 3) return;
        ctx.save();
        ctx.beginPath();
        face.points.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();

        if (d3.fits) {
          if (face.is_top) ctx.fillStyle = "rgba(52, 211, 153, 0.56)";
          else if (face.role === "backrest") ctx.fillStyle = "rgba(5, 150, 105, 0.52)";
          else ctx.fillStyle = "rgba(16, 185, 129, 0.44)";
        } else {
          ctx.fillStyle = face.is_top ? "rgba(248, 113, 113, 0.55)" : "rgba(220, 38, 38, 0.44)";
        }
        ctx.fill();
        ctx.restore();
      });

      // Keskin 3D tel kafes kenarları
      ctx.save();
      ctx.lineWidth = Math.max(1.8, lw * 0.85);
      ctx.strokeStyle = d3.fits ? "#ecfdf5" : "#fef2f2";
      d3.wireframe_edges.forEach((e) => {
        ctx.beginPath();
        ctx.moveTo(e.p1.x, e.p1.y);
        ctx.lineTo(e.p2.x, e.p2.y);
        ctx.stroke();
      });
      ctx.restore();

      // Sağ ön köşe yükseklik ölçüm çizgisi + rozet
      if (d3.height_marker) {
        const hp1 = d3.height_marker.p1;
        const hp2 = d3.height_marker.p2;
        ctx.save();
        ctx.lineWidth = lw + 1;
        ctx.strokeStyle = "#facc15";
        ctx.beginPath();
        ctx.moveTo(hp1.x, hp1.y);
        ctx.lineTo(hp2.x, hp2.y);
        ctx.stroke();
        ctx.restore();

        drawBadge(
          `Yükseklik: ${d3.item_height_cm} cm`,
          (hp1.x + hp2.x) * 0.5 + 48,
          (hp1.y + hp2.y) * 0.5,
          "rgba(161, 98, 7, 0.94)"
        );
      }

      if (d3.footprint && d3.footprint.length === 4) {
        const fx = d3.footprint.reduce((s, p) => s + p.x, 0) / 4;
        const fy = d3.footprint.reduce((s, p) => s + p.y, 0) / 4;
        drawBadge(
          `${d3.fits ? "SIĞAR" : "SIĞMIYOR"} · ${d3.wall_label}`,
          fx,
          fy + 16,
          d3.fits ? "rgba(5, 150, 105, 0.94)" : "rgba(220, 38, 38, 0.94)"
        );
      }
    }

    // 5B. Çoklu 3D Mobilya Sahnesi (Global derinlik sıralı + seçili eşya vurgusu + çarpışma/dar geçit rengi)
    if (state.fitMode === "3d" && state.lastScene3D) {
      const s3 = state.lastScene3D;
      const itemMap = {};
      s3.items.forEach((it) => {
        itemMap[it.item_id] = it;
      });

      s3.items.forEach((it) => {
        if (!it.footprint || it.footprint.length !== 4) return;
        const isSel = it.item_id === state.selectedItemId;
        const bad = !it.fits_room || it.collides;
        ctx.save();
        ctx.setLineDash(isSel ? [] : [8, 6]);
        ctx.beginPath();
        it.footprint.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();
        ctx.lineWidth = isSel ? lw + 2.2 : lw;
        ctx.strokeStyle = bad
          ? "rgba(239, 68, 68, 0.95)"
          : isSel
          ? "rgba(56, 189, 248, 0.98)"
          : it.narrow_walkway
          ? "rgba(245, 158, 11, 0.95)"
          : "rgba(16, 185, 129, 0.92)";
        ctx.stroke();
        ctx.restore();
      });

      s3.faces.forEach((face) => {
        if (!face.points || face.points.length < 3) return;
        const it = itemMap[face.item_id];
        const isSel = face.item_id === state.selectedItemId;
        ctx.save();
        ctx.beginPath();
        face.points.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();

        if (!face.fits) {
          ctx.fillStyle = face.is_top ? "rgba(248, 113, 113, 0.56)" : "rgba(220, 38, 38, 0.44)";
        } else if (it && it.narrow_walkway) {
          ctx.fillStyle = face.is_top ? "rgba(251, 191, 36, 0.54)" : "rgba(217, 119, 6, 0.42)";
        } else if (isSel) {
          ctx.fillStyle = face.is_top
            ? "rgba(56, 189, 248, 0.58)"
            : face.role === "backrest"
            ? "rgba(2, 132, 199, 0.54)"
            : "rgba(14, 165, 233, 0.44)";
        } else {
          ctx.fillStyle = face.is_top
            ? "rgba(52, 211, 153, 0.54)"
            : face.role === "backrest"
            ? "rgba(5, 150, 105, 0.50)"
            : "rgba(16, 185, 129, 0.42)";
        }
        ctx.fill();
        ctx.restore();
      });

      s3.items.forEach((it) => {
        const isSel = it.item_id === state.selectedItemId;
        const bad = !it.fits_room || it.collides;
        ctx.save();
        ctx.lineWidth = Math.max(1.6, lw * (isSel ? 0.95 : 0.78));
        ctx.strokeStyle = bad ? "#fef2f2" : isSel ? "#e0f2fe" : "#ecfdf5";
        it.wireframe_edges.forEach((e) => {
          ctx.beginPath();
          ctx.moveTo(e.p1.x, e.p1.y);
          ctx.lineTo(e.p2.x, e.p2.y);
          ctx.stroke();
        });
        ctx.restore();

        if (isSel && it.height_marker) {
          const hp1 = it.height_marker.p1;
          const hp2 = it.height_marker.p2;
          ctx.save();
          ctx.lineWidth = lw + 1;
          ctx.strokeStyle = "#facc15";
          ctx.beginPath();
          ctx.moveTo(hp1.x, hp1.y);
          ctx.lineTo(hp2.x, hp2.y);
          ctx.stroke();
          ctx.restore();
          drawBadge(`Y: ${it.height_cm} cm`, (hp1.x + hp2.x) * 0.5 + 36, (hp1.y + hp2.y) * 0.5, "rgba(161, 98, 7, 0.94)");
        }

        if (it.footprint && it.footprint.length === 4) {
          const fx = it.footprint.reduce((s, p) => s + p.x, 0) / 4;
          const fy = it.footprint.reduce((s, p) => s + p.y, 0) / 4;
          drawBadge(
            bad ? `${it.name}: ÇAKIŞMA/TAŞMA` : it.narrow_walkway ? `${it.name} (${it.min_clearance_cm.toFixed(0)}cm)` : it.name,
            fx,
            fy,
            bad ? "rgba(220, 38, 38, 0.94)" : isSel ? "rgba(2, 132, 199, 0.94)" : "rgba(5, 150, 105, 0.92)"
          );
        }
      });
    }

    // Sürükleme sırasında büyüteç göster (bütün mobilya sürüklerken kapalı)
    if (state.dragTarget && state.dragTarget.kind !== "sceneItem" && state.pointerPos) {
      drawLoupe(state.pointerPos);
    }
  }

  // Backend Ölçüm Çağrıları (2D + 3D)
  let measureAbort = null;
  let measure3DAbort = null;

  async function runActiveMeasure() {
    if (state.fitMode === "3d") {
      await runMeasure(false);
      await runMeasure3D();
    } else {
      state.last3D = null;
      state.lastScene3D = null;
      poseInfoRow.classList.add("hidden");
      await runMeasure(true);
    }
  }

  function renderSceneItemsList() {
    if (!state.sceneItems.length) {
      sceneItemsBox.classList.add("hidden");
      sceneItemsList.innerHTML = "";
      return;
    }
    sceneItemsBox.classList.remove("hidden");
    sceneItemsList.innerHTML = "";

    const outMap = {};
    if (state.lastScene3D && state.lastScene3D.items) {
      state.lastScene3D.items.forEach((it) => {
        outMap[it.item_id] = it;
      });
    }

    state.sceneItems.forEach((it) => {
      const out = outMap[it.item_id];
      const row = document.createElement("div");
      row.className = "scene-item-row" + (it.item_id === state.selectedItemId ? " active" : "");
      row.addEventListener("click", () => {
        state.selectedItemId = it.item_id;
        renderSceneItemsList();
        drawScene();
      });

      const meta = document.createElement("div");
      meta.className = "scene-item-meta";
      const title = document.createElement("strong");
      title.textContent = it.name;
      const sub = document.createElement("span");
      sub.className = "scene-item-sub";
      const ang = out ? `${out.angle_deg.toFixed(0)}°` : "Oto";
      const status = out ? ` · ${out.status_note}` : "";
      sub.textContent = `${it.width_cm}×${it.depth_cm}×${it.height_cm} cm · ${ang}${status}`;
      meta.appendChild(title);
      meta.appendChild(sub);

      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-ghost btn-xs";
      delBtn.type = "button";
      delBtn.textContent = "✕";
      delBtn.title = "Eşyayı sahneden kaldır";
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.sceneItems = state.sceneItems.filter((x) => x.item_id !== it.item_id);
        if (state.selectedItemId === it.item_id) {
          state.selectedItemId = state.sceneItems[0] ? state.sceneItems[0].item_id : null;
        }
        renderSceneItemsList();
        runMeasure3D();
      });

      row.appendChild(meta);
      row.appendChild(delBtn);
      sceneItemsList.appendChild(row);
    });
  }

  async function runMeasure3D() {
    if (state.refCorners.length !== 4 || state.areaPoints.length !== 4 || !state.imgW || !state.imgH) {
      state.last3D = null;
      state.lastScene3D = null;
      poseInfoRow.classList.add("hidden");
      drawScene();
      return;
    }

    if (state.sceneItems.length > 0) {
      const bodyScene = {
        ref_type: refTypeSelect.value,
        custom_width_cm: refTypeSelect.value === "custom" ? parseFloat(customWidthInput.value) || 10 : null,
        custom_height_cm: refTypeSelect.value === "custom" ? parseFloat(customHeightInput.value) || 10 : null,
        ref_orientation: orientationSelect.value,
        ref_corners: state.refCorners,
        image_width: state.imgW,
        image_height: state.imgH,
        lens_mode: lensModeSelect.value,
        custom_focal_px: state.exifFocalPx,
        floor_points: state.areaPoints,
        items: state.sceneItems,
      };
      if (measure3DAbort) measure3DAbort.abort();
      measure3DAbort = new AbortController();
      try {
        const resp = await fetch("/api/measure-scene-3d", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(bodyScene),
          signal: measure3DAbort.signal,
        });
        if (!resp.ok) {
          const err = await resp.json().catch(() => ({}));
          showToast(err.detail || "Çoklu 3D sahne hesaplanamadı.");
          return;
        }
        const s3 = await resp.json();
        state.lastScene3D = s3;
        state.last3D = null;

        // Sunucunun yerleştirdiği merkez/açıyı eşyaya yaz ki sürükleme buradan başlasın
        s3.items.forEach((out) => {
          const target = state.sceneItems.find((x) => x.item_id === out.item_id);
          if (target) {
            target.center_xy_cm = out.center_xy_cm;
            target.angle_deg = out.angle_deg;
          }
        });

        poseInfoRow.textContent = `📐 Kamera: ~${s3.camera_height_cm.toFixed(0)} cm · Eğim: ${s3.camera_tilt_deg.toFixed(1)}° · En dar geçit: ${
          s3.min_walkway_cm < 900 ? s3.min_walkway_cm.toFixed(0) + " cm" : "-"
        }`;
        poseInfoRow.classList.remove("hidden");

        fitResultBox.classList.remove("hidden", "fits", "no-fit");
        fitResultBox.classList.add(s3.all_fits ? "fits" : "no-fit");
        fitResultBox.textContent = (s3.all_fits ? "✅ " : "❌ ") + s3.summary;
        renderSceneItemsList();
        drawScene();
      } catch (e) {
        if (e.name !== "AbortError") showToast("Çoklu 3D sunucu hatası.");
      }
      return;
    }

    state.lastScene3D = null;
    const body = {
      ref_type: refTypeSelect.value,
      custom_width_cm: refTypeSelect.value === "custom" ? parseFloat(customWidthInput.value) || 10 : null,
      custom_height_cm: refTypeSelect.value === "custom" ? parseFloat(customHeightInput.value) || 10 : null,
      ref_orientation: orientationSelect.value,
      ref_corners: state.refCorners,
      image_width: state.imgW,
      image_height: state.imgH,
      lens_mode: lensModeSelect.value,
      custom_focal_px: state.exifFocalPx,
      floor_points: state.areaPoints,
      furniture_type: furnitureTypeSelect.value,
      item_width_cm: Math.max(5, parseFloat(f3dWidthInput.value) || 220),
      item_depth_cm: Math.max(5, parseFloat(f3dDepthInput.value) || 95),
      item_height_cm: Math.max(5, parseFloat(f3dHeightInput.value) || 85),
      wall_index: state.wallIndex,
      offset_u_cm: 0,
      offset_v_cm: 0,
    };

    if (measure3DAbort) measure3DAbort.abort();
    measure3DAbort = new AbortController();

    try {
      const resp = await fetch("/api/measure-3d", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: measure3DAbort.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        showToast(err.detail || "3D yerleşim hesaplanamadı.");
        return;
      }
      const d3 = await resp.json();
      state.last3D = d3;
      state.wallIndex = d3.wall_index;

      poseInfoRow.textContent = `📐 Kamera yüksekliği: ~${d3.camera_height_cm.toFixed(0)} cm · Bakış eğimi: ${d3.camera_tilt_deg.toFixed(1)}°`;
      poseInfoRow.classList.remove("hidden");

      fitResultBox.classList.remove("hidden", "fits", "no-fit");
      fitResultBox.classList.add(d3.fits ? "fits" : "no-fit");
      fitResultBox.textContent = (d3.fits ? "✅ " : "❌ ") + d3.recommendation;
      drawScene();
    } catch (e) {
      if (e.name !== "AbortError") {
        showToast("3D sunucu bağlantısı hatası.");
      }
    }
  }

  async function runMeasure(includeFit = true) {
    if (state.refCorners.length !== 4) return;
    if (state.segments.length === 0 && state.areaPoints.length < 3) {
      state.lastMeasure = null;
      renderMeasurementCards();
      drawScene();
      return;
    }

    const canFit = includeFit && (state.areaPoints.length === 4 || state.segments.length > 0);
    const body = {
      ref_type: refTypeSelect.value,
      custom_width_cm: refTypeSelect.value === "custom" ? parseFloat(customWidthInput.value) || 10 : null,
      custom_height_cm: refTypeSelect.value === "custom" ? parseFloat(customHeightInput.value) || 10 : null,
      ref_orientation: orientationSelect.value,
      ref_corners: state.refCorners,
      segments: state.segments,
      area_points: state.areaPoints.length >= 3 ? state.areaPoints : null,
      fit_check: canFit
        ? {
            item_width_cm: Math.max(0.5, parseFloat(itemWidthInput.value) || 40),
            item_height_cm: Math.max(0.5, parseFloat(itemHeightInput.value) || 25),
            allow_rotation: allowRotateCheckbox.checked,
          }
        : null,
    };

    if (measureAbort) measureAbort.abort();
    measureAbort = new AbortController();

    try {
      const resp = await fetch("/api/measure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: measureAbort.signal,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        showToast(err.detail || "Ölçüm hesaplanamadı.");
        return;
      }
      state.lastMeasure = await resp.json();
      renderMeasurementCards();
      drawScene();
    } catch (e) {
      if (e.name !== "AbortError") {
        showToast("Sunucu bağlantısı hatası.");
      }
    }
  }

  function renderMeasurementCards() {
    const m = state.lastMeasure;
    if (!m) {
      scaleBadge.classList.add("hidden");
      measurementsList.innerHTML = `<p class="muted">Fotoğraf üzerinde <strong>Mesafe</strong> veya <strong>Alan</strong> modunda nokta işaretleyin.</p>`;
      fitResultBox.classList.add("hidden");
      return;
    }

    scaleBadge.textContent = `${m.pixels_per_cm.toFixed(1)} px/cm`;
    scaleBadge.classList.remove("hidden");

    const rows = [];
    m.segments.forEach((s, i) => {
      rows.push(`
        <div class="meas-item">
          <span>📏 Çizgi #${i + 1} (Eğim: ${s.angle_deg > 0 ? "+" : ""}${s.angle_deg.toFixed(1)}°)</span>
          <span class="meas-val">${s.length_cm.toFixed(1)} cm</span>
        </div>
      `);
    });

    if (m.polygon) {
      const p = m.polygon;
      rows.push(`
        <div class="meas-item area-item">
          <div>
            <div>⬛ Alan (En × Boy)</div>
            <div class="small-note muted">Köşegen: ${p.diagonal_cm.toFixed(1)} cm · Alan: ${p.area_cm2.toFixed(0)} cm²</div>
          </div>
          <span class="meas-val">${p.width_cm.toFixed(1)} × ${p.height_cm.toFixed(1)} cm</span>
        </div>
      `);
    }

    measurementsList.innerHTML = rows.length
      ? rows.join("")
      : `<p class="muted">Henüz ölçüm yok.</p>`;

    if (state.fitMode === "2d") {
      if (m.fit) {
        fitResultBox.classList.remove("hidden", "fits", "no-fit");
        fitResultBox.classList.add(m.fit.fits ? "fits" : "no-fit");
        fitResultBox.textContent = (m.fit.fits ? "✅ " : "❌ ") + m.fit.summary;
      } else {
        fitResultBox.classList.add("hidden");
      }
    }
  }

  // Fotoğraf Yükleme & Otomatik Referans Tespiti
  async function loadImageFile(file) {
    state.imageFile = file;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      state.image = img;
      state.imgW = img.naturalWidth;
      state.imgH = img.naturalHeight;
      canvas.width = state.imgW;
      canvas.height = state.imgH;
      emptyState.classList.add("hidden");

      state.segments = [];
      state.areaPoints = [];
      state.pendingLineStart = null;
      state.lastMeasure = null;
      state.last3D = null;
      state.sceneItems = [];
      state.selectedItemId = null;
      state.lastScene3D = null;
      state.wallIndex = null;
      state.exifFocalPx = null;
      renderSceneItemsList();

      await detectReferenceOnServer();
      updateActionButtons();
      renderMeasurementCards();
      drawScene();
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }

  async function detectReferenceOnServer() {
    if (!state.imageFile) return;
    detBadge.className = "badge badge-info";
    detBadge.textContent = "Taranıyor...";

    const fd = new FormData();
    fd.append("image", state.imageFile);
    fd.append("ref_type", refTypeSelect.value);
    if (refTypeSelect.value === "custom") {
      fd.append("custom_width_cm", customWidthInput.value || "10");
      fd.append("custom_height_cm", customHeightInput.value || "10");
    }

    try {
      const resp = await fetch("/api/detect-reference", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.detail || "Referans tespit hatası.");
        return;
      }

      state.refCorners = data.corners;
      state.exifFocalPx = data.exif_focal_px || null;
      if (data.exif_focal_px && data.exif_suggested_lens) {
        lensModeSelect.value = data.exif_suggested_lens;
      }
      if (data.found) {
        detBadge.className = "badge badge-ok";
        detBadge.textContent = `Bulundu (%${Math.round(data.confidence * 100)})`;
        setMode("line");
      } else {
        detBadge.className = "badge badge-warn";
        detBadge.textContent = "Manuel Ayar";
        setMode("ref");
      }
      calibrationInfo.textContent = data.message;
      showToast(
        data.exif_focal_px
          ? `EXIF lens algılandı (${data.exif_focal_35mm}mm eşd.)`
          : data.found
          ? "Referans kart otomatik bulundu! Ölçüm yapabilirsiniz."
          : "Köşeleri kartın üzerine sürükleyin."
      );
      updateActionButtons();
      drawScene();
      runMeasure(true);
    } catch {
      showToast("Referans tespiti başarısız.");
    }
  }

  async function loadDemoScene() {
    showToast("Demo sahne yükleniyor...");
    const resp = await fetch("/api/demo-scene");
    if (!resp.ok) {
      showToast("Demo sahne yüklenemedi.");
      return;
    }
    const data = await resp.json();

    // Base64 Data URL'den File blob üret (export çalışsın)
    const blobResp = await fetch(data.image_data_url);
    const blob = await blobResp.blob();
    state.imageFile = new File([blob], "demo_sahne.jpg", { type: "image/jpeg" });

    const img = new Image();
    img.onload = () => {
      state.image = img;
      state.imgW = data.image_width;
      state.imgH = data.image_height;
      canvas.width = state.imgW;
      canvas.height = state.imgH;
      emptyState.classList.add("hidden");

      refTypeSelect.value = "credit_card";
      orientationSelect.value = "auto";
      customDimsRow.classList.add("hidden");
      state.refCorners = data.detection.corners;
      state.areaPoints = data.suggested_area;
      state.segments = [];
      state.pendingLineStart = null;
      state.last3D = null;
      state.sceneItems = [];
      state.selectedItemId = null;
      state.lastScene3D = null;
      state.wallIndex = null;
      state.exifFocalPx = null;
      renderSceneItemsList();

      detBadge.className = data.detection.found ? "badge badge-ok" : "badge badge-warn";
      detBadge.textContent = data.detection.found
        ? `Bulundu (%${Math.round(data.detection.confidence * 100)})`
        : "Manuel Ayar";
      calibrationInfo.textContent = data.hint;

      setFitMode("2d");
      setMode("area");
      updateActionButtons();
      runMeasure(true);
      showToast("2D Demo hazır! Sağdaki 45×30 cm raf üzerinde 'Sığar mı?' kutusunu test edin.");
    };
    img.src = data.image_data_url;
  }

  async function loadDemoRoomScene() {
    showToast("3D Oda demosu yükleniyor...");
    const resp = await fetch("/api/demo-room");
    if (!resp.ok) {
      showToast("3D Oda demosu yüklenemedi.");
      return;
    }
    const data = await resp.json();

    const blobResp = await fetch(data.image_data_url);
    const blob = await blobResp.blob();
    state.imageFile = new File([blob], "demo_oda_3d.jpg", { type: "image/jpeg" });

    const img = new Image();
    img.onload = () => {
      state.image = img;
      state.imgW = data.image_width;
      state.imgH = data.image_height;
      canvas.width = state.imgW;
      canvas.height = state.imgH;
      emptyState.classList.add("hidden");

      refTypeSelect.value = data.ref_type || "a4";
      orientationSelect.value = data.orientation || "vertical";
      lensModeSelect.value = data.lens_mode || "standard";
      customDimsRow.classList.add("hidden");

      state.refCorners = data.detection.corners;
      state.areaPoints = data.suggested_area;
      state.segments = [];
      state.pendingLineStart = null;
      state.wallIndex = null;

      detBadge.className = data.detection.found ? "badge badge-ok" : "badge badge-warn";
      detBadge.textContent = data.detection.found
        ? `Bulundu (%${Math.round(data.detection.confidence * 100)})`
        : "Manuel Ayar";
      calibrationInfo.textContent = data.hint;

      setMode("area");
      updateActionButtons();
      setFitMode("3d");
      showToast("3D Oda hazır! Kanepe boyutunu değiştirin veya 'Duvar / Yön Değiştir' ile döndürün.");
    };
    img.src = data.image_data_url;
  }

  // Canvas Pointer Etkileşimi (Fare & Parmak Dokunmatiği)
  canvas.addEventListener("pointerdown", (ev) => {
    if (!state.image) return;
    canvas.setPointerCapture(ev.pointerId);
    const pt = getCanvasCoords(ev.clientX, ev.clientY);
    state.pointerPos = pt;

    const hit = findHitTarget(pt);
    if (hit) {
      state.dragTarget = hit;
      drawScene();
      return;
    }

    if (state.mode === "line") {
      if (!state.pendingLineStart) {
        state.pendingLineStart = pt;
      } else {
        state.segments.push({ p1: state.pendingLineStart, p2: pt });
        state.pendingLineStart = null;
        updateActionButtons();
        runActiveMeasure();
      }
      drawScene();
    } else if (state.mode === "area") {
      if (state.areaPoints.length >= 4) {
        state.areaPoints = [pt];
      } else {
        state.areaPoints.push(pt);
      }
      updateActionButtons();
      if (state.areaPoints.length >= 3) {
        runActiveMeasure();
      } else {
        drawScene();
      }
    }
  });

  let drag3DTimer = null;
  canvas.addEventListener("pointermove", (ev) => {
    if (!state.dragTarget) return;
    const pt = getCanvasCoords(ev.clientX, ev.clientY);
    state.pointerPos = pt;
    const { kind, idx } = state.dragTarget;

    if (kind === "ref") state.refCorners[idx] = pt;
    else if (kind === "area") state.areaPoints[idx] = pt;
    else if (kind === "segP1") state.segments[idx].p1 = pt;
    else if (kind === "segP2") state.segments[idx].p2 = pt;
    else if (kind === "sceneItem" && state.lastScene3D) {
      const curW = applyHomography2D(state.lastScene3D.homography_img_to_world, pt);
      const dx = curW.x - state.dragTarget.startWorld.x;
      const dy = curW.y - state.dragTarget.startWorld.y;
      const targetItem = state.sceneItems.find((x) => x.item_id === state.dragTarget.itemId);
      if (targetItem) {
        targetItem.center_xy_cm = [
          state.dragTarget.origCenter[0] + dx,
          state.dragTarget.origCenter[1] + dy,
        ];
        if (!drag3DTimer) {
          drag3DTimer = setTimeout(() => {
            drag3DTimer = null;
            runMeasure3D();
          }, 80);
        }
      }
      return;
    }

    drawScene();
  });

  function endDrag(ev) {
    if (!state.dragTarget) return;
    try {
      canvas.releasePointerCapture(ev.pointerId);
    } catch {}
    if (drag3DTimer) {
      clearTimeout(drag3DTimer);
      drag3DTimer = null;
    }
    state.dragTarget = null;
    state.pointerPos = null;
    drawScene();
    runActiveMeasure();
  }

  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  // Event Dinleyiciler
  cameraInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) loadImageFile(e.target.files[0]);
    e.target.value = "";
  });

  galleryInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) loadImageFile(e.target.files[0]);
    e.target.value = "";
  });

  demoBtn.addEventListener("click", loadDemoScene);
  emptyDemoBtn.addEventListener("click", loadDemoScene);
  demoRoomBtn.addEventListener("click", loadDemoRoomScene);
  emptyDemoRoomBtn.addEventListener("click", loadDemoRoomScene);
  redetectBtn.addEventListener("click", detectReferenceOnServer);

  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  mode2DBtn.addEventListener("click", () => setFitMode("2d"));
  mode3DBtn.addEventListener("click", () => setFitMode("3d"));

  refTypeSelect.addEventListener("change", () => {
    customDimsRow.classList.toggle("hidden", refTypeSelect.value !== "custom");
    if (state.image) runActiveMeasure();
  });

  [orientationSelect, customWidthInput, customHeightInput, allowRotateCheckbox].forEach((el) => {
    el.addEventListener("change", () => {
      if (state.image) runActiveMeasure();
    });
  });

  lensModeSelect.addEventListener("change", () => {
    // Kullanıcı lensi manuel değiştirdiğinde EXIF piksel odak kilidini temizle
    state.exifFocalPx = null;
  });

  [furnitureTypeSelect, lensModeSelect, f3dWidthInput, f3dDepthInput, f3dHeightInput].forEach((el) => {
    el.addEventListener("change", () => {
      if (state.image && state.fitMode === "3d" && state.areaPoints.length === 4) {
        runMeasure3D();
      }
    });
  });

  presetChips2D.forEach((chip) => {
    chip.addEventListener("click", () => {
      itemWidthInput.value = chip.dataset.w;
      itemHeightInput.value = chip.dataset.h;
      if (state.image && (state.areaPoints.length === 4 || state.segments.length > 0)) {
        runMeasure(true);
      }
    });
  });

  presetChips3D.forEach((chip) => {
    chip.addEventListener("click", () => {
      furnitureTypeSelect.value = chip.dataset.type;
      f3dWidthInput.value = chip.dataset.w;
      f3dDepthInput.value = chip.dataset.d;
      f3dHeightInput.value = chip.dataset.h;
      state.wallIndex = null;
      if (state.image && state.areaPoints.length === 4) {
        runMeasure3D();
      }
    });
  });

  checkFitBtn.addEventListener("click", () => runMeasure(true));
  autoPlace3DBtn.addEventListener("click", () => {
    state.wallIndex = null;
    if (state.sceneItems.length > 0 && state.selectedItemId) {
      const sel = state.sceneItems.find((x) => x.item_id === state.selectedItemId);
      if (sel) {
        sel.center_xy_cm = null;
        sel.angle_deg = null;
      }
    }
    runMeasure3D();
  });
  rotate3DBtn.addEventListener("click", () => {
    state.wallIndex = state.wallIndex === null ? 1 : (state.wallIndex + 1) % 4;
    if (state.sceneItems.length > 0 && state.selectedItemId) {
      const sel = state.sceneItems.find((x) => x.item_id === state.selectedItemId);
      if (sel) {
        sel.wall_index = state.wallIndex;
        sel.center_xy_cm = null;
        sel.angle_deg = null;
      }
    }
    runMeasure3D();
  });

  addSceneItemBtn.addEventListener("click", () => {
    if (state.refCorners.length !== 4 || state.areaPoints.length !== 4) return;
    const fType = furnitureTypeSelect.value;
    const labels = { sofa: "Kanepe", l_sofa: "L-Koltuk", bed: "Yatak", table: "Masa/Sehpa", box: "Dolap" };
    const count = state.sceneItems.filter((x) => x.furniture_type === fType).length + 1;
    const newItem = {
      item_id: "item_" + Date.now() + "_" + Math.random().toString(36).slice(2, 5),
      name: `${labels[fType] || "Eşya"} #${count}`,
      furniture_type: fType,
      width_cm: Math.max(5, parseFloat(f3dWidthInput.value) || 220),
      depth_cm: Math.max(5, parseFloat(f3dDepthInput.value) || 95),
      height_cm: Math.max(5, parseFloat(f3dHeightInput.value) || 85),
      angle_deg: null,
      center_xy_cm: null,
      wall_index: null,
    };
    state.sceneItems.push(newItem);
    state.selectedItemId = newItem.item_id;
    setFitMode("3d");
    renderSceneItemsList();
    runMeasure3D();
    showToast(`${newItem.name} odaya eklendi! Sahnede sürükleyerek konumlandırabilirsiniz.`);
  });

  function rotateSelectedItem(deltaDeg) {
    if (!state.selectedItemId) return;
    const sel = state.sceneItems.find((x) => x.item_id === state.selectedItemId);
    if (!sel) return;
    sel.angle_deg = (((sel.angle_deg || 0) + deltaDeg) % 360 + 360) % 360;
    runMeasure3D();
  }
  rotMinus15Btn.addEventListener("click", () => rotateSelectedItem(-15));
  rotPlus15Btn.addEventListener("click", () => rotateSelectedItem(15));
  rotPlus90Btn.addEventListener("click", () => rotateSelectedItem(90));

  undoBtn.addEventListener("click", () => {
    if (state.pendingLineStart) {
      state.pendingLineStart = null;
    } else if (state.mode === "area" && state.areaPoints.length > 0) {
      state.areaPoints.pop();
    } else if (state.segments.length > 0) {
      state.segments.pop();
    } else if (state.areaPoints.length > 0) {
      state.areaPoints.pop();
    }
    updateActionButtons();
    runActiveMeasure();
    drawScene();
  });

  autoFloorBtn.addEventListener("click", async () => {
    if (!state.imageFile || state.refCorners.length !== 4) return;
    showToast("Boş oda zemini taranıyor...");
    const fd = new FormData();
    fd.append("image", state.imageFile);
    fd.append("ref_type", refTypeSelect.value);
    fd.append("ref_orientation", orientationSelect.value);
    fd.append("ref_corners_json", JSON.stringify(state.refCorners));
    if (refTypeSelect.value === "custom") {
      fd.append("custom_width_cm", customWidthInput.value || "15");
      fd.append("custom_height_cm", customHeightInput.value || "10");
    }
    try {
      const resp = await fetch("/api/auto-floor", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        showToast(data.detail || "Otomatik zemin tahmini başarısız.");
        return;
      }
      state.areaPoints = data.floor_points || [];
      setMode("area");
      updateActionButtons();
      runActiveMeasure();
      drawScene();
      showToast(data.message);
    } catch {
      showToast("Otomatik zemin bulunamadı.");
    }
  });

  clearMeasureBtn.addEventListener("click", () => {
    state.segments = [];
    state.areaPoints = [];
    state.pendingLineStart = null;
    state.lastMeasure = null;
    state.last3D = null;
    state.sceneItems = [];
    state.selectedItemId = null;
    state.lastScene3D = null;
    state.wallIndex = null;
    renderSceneItemsList();
    poseInfoRow.classList.add("hidden");
    updateActionButtons();
    renderMeasurementCards();
    fitResultBox.classList.add("hidden");
    drawScene();
  });

  exportBtn.addEventListener("click", async () => {
    if (!state.image || state.refCorners.length !== 4) return;

    // 3D modda doğrudan canvas üzerindeki gölgeli 3D sahneyi yüksek çözünürlüklü PNG olarak indir
    if (state.fitMode === "3d" && (state.last3D || state.lastScene3D)) {
      canvas.toBlob((blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "3d_oda_yerlesimi.png";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast("3D oda yerleşim görseli indirildi!");
      }, "image/png");
      return;
    }

    if (!state.imageFile) return;
    const canFit = state.areaPoints.length === 4 || state.segments.length > 0;
    const payload = {
      ref_type: refTypeSelect.value,
      custom_width_cm: refTypeSelect.value === "custom" ? parseFloat(customWidthInput.value) || 10 : null,
      custom_height_cm: refTypeSelect.value === "custom" ? parseFloat(customHeightInput.value) || 10 : null,
      ref_orientation: orientationSelect.value,
      ref_corners: state.refCorners,
      segments: state.segments,
      area_points: state.areaPoints.length >= 3 ? state.areaPoints : null,
      fit_check: canFit
        ? {
            item_width_cm: Math.max(0.5, parseFloat(itemWidthInput.value) || 40),
            item_height_cm: Math.max(0.5, parseFloat(itemHeightInput.value) || 25),
            allow_rotation: allowRotateCheckbox.checked,
          }
        : null,
    };

    const fd = new FormData();
    fd.append("image", state.imageFile);
    fd.append("payload", JSON.stringify(payload));

    const resp = await fetch("/api/export-annotated", { method: "POST", body: fd });
    if (!resp.ok) {
      showToast("Görsel dışa aktarılamadı.");
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "olcum_sonucu.png";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("Ölçümlü görsel indirildi!");
  });

  // --- Faz 11: WebRTC Canlı Kamera & Çoklu Kare Stabilizasyon ---
  function stopLiveCamera() {
    if (state.liveStream) {
      state.liveStream.getTracks().forEach((t) => t.stop());
      state.liveStream = null;
    }
    liveCamVideo.srcObject = null;
    liveCamModal.classList.add("hidden");
  }

  async function openLiveCamera() {
    liveCamModal.classList.remove("hidden");
    captureCamBtn.disabled = true;
    liveCamStatus.textContent = "Kamera erişimi isteniyor...";
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      liveCamStatus.textContent =
        "Tarayıcınız WebRTC canlı kameraya yalnızca HTTPS veya localhost üzerinden izin verir. Alternatif olarak üstteki '📷 Kamera' tuşunu kullanabilirsiniz.";
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      state.liveStream = stream;
      liveCamVideo.srcObject = stream;
      await liveCamVideo.play();
      captureCamBtn.disabled = false;
      liveCamStatus.textContent =
        "Kamera hazır! Sabit tutup 'Stabilize Kare Yakala'ya basın (3 kare ortalaması + çoklu tespit uygulanır).";
    } catch (err) {
      liveCamStatus.textContent = `Kamera açılamadı (${err.message || err.name}). Üstteki '📷 Kamera' tuşundan fotoğraf çekebilirsiniz.`;
    }
  }

  async function captureStabilizedFrames() {
    if (!liveCamVideo.videoWidth || !liveCamVideo.videoHeight) return;
    captureCamBtn.disabled = true;
    liveCamStatus.textContent = "3 kare yakalanıyor ve gürültü azaltılıyor...";

    const w = liveCamVideo.videoWidth;
    const h = liveCamVideo.videoHeight;
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d", { willReadFrequently: true });

    let accum = null;
    const nFrames = 3;
    for (let f = 0; f < nFrames; f++) {
      octx.drawImage(liveCamVideo, 0, 0, w, h);
      const frameData = octx.getImageData(0, 0, w, h).data;
      if (!accum) {
        accum = new Uint32Array(frameData.length);
      }
      for (let i = 0; i < frameData.length; i++) {
        accum[i] += frameData[i];
      }
      if (f < nFrames - 1) {
        await new Promise((r) => setTimeout(r, 110));
      }
    }

    const outImgData = octx.createImageData(w, h);
    for (let i = 0; i < accum.length; i++) {
      outImgData.data[i] = Math.round(accum[i] / nFrames);
    }
    octx.putImageData(outImgData, 0, 0);

    off.toBlob(
      async (blob) => {
        stopLiveCamera();
        if (!blob) return;
        const file = new File([blob], "canli_kamera_stabilize.jpg", { type: "image/jpeg" });
        await loadImageFile(file);
        showToast("3× stabilize kare yakalandı ve referans tarandı!");
      },
      "image/jpeg",
      0.92
    );
  }

  liveCamBtn.addEventListener("click", openLiveCamera);
  closeCamBtn.addEventListener("click", stopLiveCamera);
  cancelCamBtn.addEventListener("click", stopLiveCamera);
  captureCamBtn.addEventListener("click", captureStabilizedFrames);

  // --- Faz 11: Kayıtlı Odalar (localStorage) ---
  const ROOMS_STORAGE_KEY = "olcu_sigar_mi_rooms_v1";

  function readSavedRooms() {
    try {
      const raw = localStorage.getItem(ROOMS_STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  }

  function writeSavedRooms(list) {
    localStorage.setItem(ROOMS_STORAGE_KEY, JSON.stringify(list.slice(0, 8)));
  }

  function saveCurrentRoom() {
    if (!state.image || state.refCorners.length !== 4) return;
    const defaultName = `Oda (${new Date().toLocaleDateString("tr-TR")} ${new Date().toLocaleTimeString("tr-TR", {
      hour: "2-digit",
      minute: "2-digit",
    })})`;
    const name = window.prompt("Bu oda düzeni için bir ad girin:", defaultName);
    if (name === null) return;

    // localStorage kotasını korumak için görüntüyü makul boyutta JPEG olarak sıkıştır
    const maxW = 1024;
    const scale = Math.min(1, maxW / Math.max(state.imgW, 1));
    const sw = Math.round(state.imgW * scale);
    const sh = Math.round(state.imgH * scale);
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    tmp.getContext("2d").drawImage(state.image, 0, 0, sw, sh);
    const dataUrl = tmp.toDataURL("image/jpeg", 0.78);

    const scalePts = (arr) => arr.map((p) => ({ x: Math.round(p.x * scale * 10) / 10, y: Math.round(p.y * scale * 10) / 10 }));
    const entry = {
      id: "room_" + Date.now(),
      name: name.trim() || defaultName,
      savedAt: new Date().toLocaleString("tr-TR"),
      imgW: sw,
      imgH: sh,
      dataUrl,
      refType: refTypeSelect.value,
      orientation: orientationSelect.value,
      lensMode: lensModeSelect.value,
      exifFocalPx: state.exifFocalPx,
      refCorners: scalePts(state.refCorners),
      areaPoints: scalePts(state.areaPoints),
      segments: state.segments.map((s) => ({
        p1: { x: Math.round(s.p1.x * scale * 10) / 10, y: Math.round(s.p1.y * scale * 10) / 10 },
        p2: { x: Math.round(s.p2.x * scale * 10) / 10, y: Math.round(s.p2.y * scale * 10) / 10 },
      })),
      fitMode: state.fitMode,
      wallIndex: state.wallIndex,
      sceneItems: state.sceneItems,
    };

    try {
      const list = readSavedRooms();
      list.unshift(entry);
      writeSavedRooms(list);
      showToast(`"${entry.name}" tarayıcıya kaydedildi!`);
    } catch {
      showToast("Tarayıcı depolama kotası doldu; eski bir odayı silin.");
    }
  }

  async function restoreSavedRoom(entry) {
    savedRoomsModal.classList.add("hidden");
    const blobResp = await fetch(entry.dataUrl);
    const blob = await blobResp.blob();
    state.imageFile = new File([blob], `${entry.id}.jpg`, { type: "image/jpeg" });

    const img = new Image();
    img.onload = async () => {
      state.image = img;
      state.imgW = entry.imgW;
      state.imgH = entry.imgH;
      canvas.width = state.imgW;
      canvas.height = state.imgH;
      emptyState.classList.add("hidden");

      refTypeSelect.value = entry.refType || "a4";
      orientationSelect.value = entry.orientation || "auto";
      lensModeSelect.value = entry.lensMode || "standard";
      customDimsRow.classList.toggle("hidden", refTypeSelect.value !== "custom");

      state.exifFocalPx = entry.exifFocalPx || null;
      state.refCorners = entry.refCorners || [];
      state.areaPoints = entry.areaPoints || [];
      state.segments = entry.segments || [];
      state.pendingLineStart = null;
      state.wallIndex = entry.wallIndex ?? null;
      state.sceneItems = entry.sceneItems || [];
      state.selectedItemId = state.sceneItems[0] ? state.sceneItems[0].item_id : null;
      state.last3D = null;
      state.lastScene3D = null;

      detBadge.className = "badge badge-ok";
      detBadge.textContent = "Kayıtlı Oda";
      calibrationInfo.textContent = `"${entry.name}" yüklendi (${entry.savedAt}).`;

      renderSceneItemsList();
      setFitMode(entry.fitMode || "3d");
      setMode("area");
      updateActionButtons();
      await runActiveMeasure();
      drawScene();
      showToast(`"${entry.name}" geri yüklendi!`);
    };
    img.src = entry.dataUrl;
  }

  function openSavedRoomsModal() {
    savedRoomsModal.classList.remove("hidden");
    const list = readSavedRooms();
    savedRoomsList.innerHTML = "";
    if (!list.length) {
      savedRoomsList.innerHTML = `<p class="small-note muted">Henüz kayıtlı oda yok. Bir sahne açtıktan sonra "💾 Odayı Kaydet" butonunu kullanın.</p>`;
      return;
    }
    list.forEach((entry) => {
      const row = document.createElement("div");
      row.className = "saved-room-row";

      const img = document.createElement("img");
      img.className = "saved-room-thumb";
      img.src = entry.dataUrl;
      img.alt = entry.name;

      const meta = document.createElement("div");
      meta.className = "scene-item-meta";
      meta.style.flex = "1";
      const nItems = (entry.sceneItems && entry.sceneItems.length) || 0;
      meta.innerHTML = `<strong>${entry.name}</strong><span class="scene-item-sub">${entry.savedAt} · ${
        nItems > 0 ? nItems + " 3D eşya" : "Tek eşya/ölçüm"
      }</span>`;

      const loadBtn = document.createElement("button");
      loadBtn.className = "btn btn-primary btn-xs";
      loadBtn.type = "button";
      loadBtn.textContent = "Aç";
      loadBtn.addEventListener("click", () => restoreSavedRoom(entry));

      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-ghost btn-xs";
      delBtn.type = "button";
      delBtn.textContent = "Sil";
      delBtn.addEventListener("click", () => {
        writeSavedRooms(readSavedRooms().filter((x) => x.id !== entry.id));
        openSavedRoomsModal();
      });

      row.appendChild(img);
      row.appendChild(meta);
      row.appendChild(loadBtn);
      row.appendChild(delBtn);
      savedRoomsList.appendChild(row);
    });
  }

  saveRoomBtn.addEventListener("click", saveCurrentRoom);
  savedRoomsBtn.addEventListener("click", openSavedRoomsModal);
  closeRoomsBtn.addEventListener("click", () => savedRoomsModal.classList.add("hidden"));

  setFitMode("3d");
  updateInstructions();
  updateActionButtons();
})();
