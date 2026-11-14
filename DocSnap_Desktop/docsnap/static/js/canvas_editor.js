/**
 * DocSnap Canvas Editor v2
 * 8 noktalı (4 köşe + 4 paralel kenar ortası) editör, 3x büyüteç lupu,
 * 3x3 hizalama ızgarası, imleç odaklı zoom ve Önce/Sonra bölünmüş perde.
 */
class DocSnapCanvasEditor {
  constructor(canvas, wrapEl, callbacks = {}) {
    this.canvas = canvas;
    this.wrapEl = wrapEl;
    this.ctx = canvas.getContext("2d");
    this.callbacks = callbacks;

    this.viewMode = "corners"; // "corners" | "split" | "preview"
    this.showGrid = false;
    this.imageWidth = 0;
    this.imageHeight = 0;
    this.corners = [];

    this.sourceImg = null;
    this.rawWarpedImg = null;
    this.filteredWarpedImg = null;

    this.userZoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.splitRatio = 0.5;

    this.activeCornerIdx = null;
    this.activeEdgeIdx = null; // 0: 0-1, 1: 1-2, 2: 2-3, 3: 3-0
    this.edgeDragStartCorners = null;
    this.edgeDragStartPtr = null;
    this.hoverHandle = null; // { type: 'corner'|'edge', idx: number }

    this.draggingSplit = false;
    this.panning = false;
    this.lastPointer = { x: 0, y: 0 };
    this.cursorPos = { x: 0, y: 0 };

    this._rafPending = false;
    this._setupEvents();
  }

  _setupEvents() {
    window.addEventListener("resize", () => this.requestRender());
    this.canvas.addEventListener("mousedown", (e) => this._onMouseDown(e));
    window.addEventListener("mousemove", (e) => this._onMouseMove(e));
    window.addEventListener("mouseup", () => this._onMouseUp());
    this.canvas.addEventListener("wheel", (e) => this._onWheel(e), { passive: false });
    this.canvas.addEventListener("dblclick", () => this.resetView());
  }

  clear() {
    this.sourceImg = null;
    this.rawWarpedImg = null;
    this.filteredWarpedImg = null;
    this.corners = [];
    this.imageWidth = 0;
    this.imageHeight = 0;
    this.resetView();
    this.requestRender();
  }

  setGridEnabled(enabled) {
    this.showGrid = Boolean(enabled);
    this.requestRender();
  }

  setViewMode(mode) {
    this.viewMode = mode;
    this.activeCornerIdx = null;
    this.activeEdgeIdx = null;
    this.draggingSplit = false;
    this.panning = false;
    this.resetView();
    this.requestRender();
  }

  setPageGeometry(width, height, corners) {
    this.imageWidth = width;
    this.imageHeight = height;
    this.corners = (corners || []).map((c) => ({ x: Number(c.x), y: Number(c.y) }));
    this.requestRender();
  }

  setCornersOnly(corners) {
    this.corners = (corners || []).map((c) => ({ x: Number(c.x), y: Number(c.y) }));
    this.requestRender();
  }

  loadSourceImage(url) {
    return this._loadImage(url).then((img) => {
      this.sourceImg = img;
      this.requestRender();
    });
  }

  loadPreviews(rawUrl, filteredUrl) {
    return Promise.all([
      this._loadImage(rawUrl),
      this._loadImage(filteredUrl),
    ]).then(([rawImg, filtImg]) => {
      this.rawWarpedImg = rawImg;
      this.filteredWarpedImg = filtImg;
      this.requestRender();
    });
  }

  _loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = (err) => reject(err);
      img.src = url;
    });
  }

  zoomBy(factor, anchorCss = null) {
    const prevZoom = this.userZoom;
    const nextZoom = Math.max(0.4, Math.min(6.0, prevZoom * factor));
    if (anchorCss && Math.abs(nextZoom - prevZoom) > 1e-4) {
      const { cssW, cssH } = this._getCanvasMetrics();
      const relX = anchorCss.x - (cssW / 2 + this.panX);
      const relY = anchorCss.y - (cssH / 2 + this.panY);
      const ratio = nextZoom / prevZoom;
      this.panX += relX * (1 - ratio);
      this.panY += relY * (1 - ratio);
    }
    this.userZoom = nextZoom;
    this._notifyZoom();
    this.requestRender();
  }

  resetView() {
    this.userZoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this._notifyZoom();
    this.requestRender();
  }

  _notifyZoom() {
    if (this.callbacks.onZoomChanged) {
      this.callbacks.onZoomChanged(this.userZoom);
    }
  }

  _getCanvasMetrics() {
    const rect = this.wrapEl.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cssW = Math.max(100, Math.floor(rect.width));
    const cssH = Math.max(100, Math.floor(rect.height));
    if (this.canvas.width !== Math.floor(cssW * dpr) || this.canvas.height !== Math.floor(cssH * dpr)) {
      this.canvas.width = Math.floor(cssW * dpr);
      this.canvas.height = Math.floor(cssH * dpr);
    }
    return { cssW, cssH, dpr };
  }

  _activeImage() {
    if (this.viewMode === "corners") return this.sourceImg;
    if (this.viewMode === "split") return this.filteredWarpedImg || this.rawWarpedImg;
    return this.filteredWarpedImg || this.sourceImg;
  }

  _getDrawBox(img, cssW, cssH) {
    if (!img) return { x: 0, y: 0, w: cssW, h: cssH, scale: 1 };
    const pad = 28;
    const availW = Math.max(40, cssW - pad * 2);
    const availH = Math.max(40, cssH - pad * 2);
    const fitScale = Math.min(availW / img.width, availH / img.height);
    const totalScale = fitScale * this.userZoom;
    const drawW = img.width * totalScale;
    const drawH = img.height * totalScale;
    const x = (cssW - drawW) / 2 + this.panX;
    const y = (cssH - drawH) / 2 + this.panY;
    return { x, y, w: drawW, h: drawH, scale: totalScale };
  }

  _cornerToScreen(pt, box) {
    const nx = this.imageWidth > 0 ? pt.x / this.imageWidth : 0;
    const ny = this.imageHeight > 0 ? pt.y / this.imageHeight : 0;
    return {
      x: box.x + nx * box.w,
      y: box.y + ny * box.h,
    };
  }

  _screenToCanvas(e) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  _findHitHandle(pointer, box) {
    let bestCornerIdx = null;
    let bestCornerDist = 19;
    this.corners.forEach((pt, idx) => {
      const sp = this._cornerToScreen(pt, box);
      const d = Math.hypot(pointer.x - sp.x, pointer.y - sp.y);
      if (d <= bestCornerDist) {
        bestCornerDist = d;
        bestCornerIdx = idx;
      }
    });
    if (bestCornerIdx !== null) return { type: "corner", idx: bestCornerIdx };

    let bestEdgeIdx = null;
    let bestEdgeDist = 16;
    for (let i = 0; i < 4; i++) {
      const p1 = this._cornerToScreen(this.corners[i], box);
      const p2 = this._cornerToScreen(this.corners[(i + 1) % 4], box);
      const mx = (p1.x + p2.x) / 2;
      const my = (p1.y + p2.y) / 2;
      const d = Math.hypot(pointer.x - mx, pointer.y - my);
      if (d <= bestEdgeDist) {
        bestEdgeDist = d;
        bestEdgeIdx = i;
      }
    }
    if (bestEdgeIdx !== null) return { type: "edge", idx: bestEdgeIdx };
    return null;
  }

  _clampCorner(pt) {
    pt.x = Math.max(0, Math.min(this.imageWidth - 1, pt.x));
    pt.y = Math.max(0, Math.min(this.imageHeight - 1, pt.y));
  }

  _onMouseDown(e) {
    const img = this._activeImage();
    if (!img) return;
    const { cssW, cssH } = this._getCanvasMetrics();
    const box = this._getDrawBox(img, cssW, cssH);
    const ptr = this._screenToCanvas(e);
    this.lastPointer = ptr;
    this.cursorPos = ptr;

    if (this.viewMode === "corners" && this.corners.length === 4) {
      const hit = this._findHitHandle(ptr, box);
      if (hit && hit.type === "corner") {
        this.activeCornerIdx = hit.idx;
        this.canvas.style.cursor = "crosshair";
        this.requestRender();
        return;
      }
      if (hit && hit.type === "edge") {
        this.activeEdgeIdx = hit.idx;
        this.edgeDragStartCorners = this.corners.map((c) => ({ x: c.x, y: c.y }));
        this.edgeDragStartPtr = ptr;
        this.canvas.style.cursor = "move";
        this.requestRender();
        return;
      }
    }

    if (this.viewMode === "split") {
      const splitX = box.x + box.w * this.splitRatio;
      if (Math.abs(ptr.x - splitX) <= 22) {
        this.draggingSplit = true;
        this.canvas.style.cursor = "ew-resize";
        return;
      }
    }

    this.panning = true;
    this.canvas.style.cursor = "grabbing";
  }

  _onMouseMove(e) {
    const img = this._activeImage();
    if (!img) return;
    const { cssW, cssH } = this._getCanvasMetrics();
    const box = this._getDrawBox(img, cssW, cssH);
    const ptr = this._screenToCanvas(e);
    const dx = ptr.x - this.lastPointer.x;
    const dy = ptr.y - this.lastPointer.y;
    this.lastPointer = ptr;
    this.cursorPos = ptr;

    if (this.activeCornerIdx !== null) {
      const sensitivity = e.shiftKey ? 0.35 : 1.0;
      const target = this.corners[this.activeCornerIdx];
      if (e.shiftKey) {
        target.x += (dx * sensitivity / Math.max(1, box.w)) * this.imageWidth;
        target.y += (dy * sensitivity / Math.max(1, box.h)) * this.imageHeight;
      } else {
        target.x = ((ptr.x - box.x) / Math.max(1, box.w)) * this.imageWidth;
        target.y = ((ptr.y - box.y) / Math.max(1, box.h)) * this.imageHeight;
      }
      this._clampCorner(target);
      this.requestRender();
      return;
    }

    if (this.activeEdgeIdx !== null && this.edgeDragStartCorners) {
      const sens = e.shiftKey ? 0.35 : 1.0;
      const totalDxImg = (((ptr.x - this.edgeDragStartPtr.x) * sens) / Math.max(1, box.w)) * this.imageWidth;
      const totalDyImg = (((ptr.y - this.edgeDragStartPtr.y) * sens) / Math.max(1, box.h)) * this.imageHeight;
      const i1 = this.activeEdgeIdx;
      const i2 = (this.activeEdgeIdx + 1) % 4;
      this.corners[i1] = {
        x: this.edgeDragStartCorners[i1].x + totalDxImg,
        y: this.edgeDragStartCorners[i1].y + totalDyImg,
      };
      this.corners[i2] = {
        x: this.edgeDragStartCorners[i2].x + totalDxImg,
        y: this.edgeDragStartCorners[i2].y + totalDyImg,
      };
      this._clampCorner(this.corners[i1]);
      this._clampCorner(this.corners[i2]);
      this.requestRender();
      return;
    }

    if (this.draggingSplit) {
      const rel = (ptr.x - box.x) / Math.max(1, box.w);
      this.splitRatio = Math.max(0.03, Math.min(0.97, rel));
      this.requestRender();
      return;
    }

    if (this.panning) {
      this.panX += dx;
      this.panY += dy;
      this.requestRender();
      return;
    }

    if (this.viewMode === "corners" && this.corners.length === 4) {
      const hit = this._findHitHandle(ptr, box);
      const changed =
        (hit?.type !== this.hoverHandle?.type) || (hit?.idx !== this.hoverHandle?.idx);
      if (changed) {
        this.hoverHandle = hit;
        this.requestRender();
      }
      this.canvas.style.cursor = hit
        ? hit.type === "corner"
          ? "grab"
          : "move"
        : this.userZoom > 1.01
        ? "move"
        : "default";
    } else if (this.viewMode === "split") {
      const splitX = box.x + box.w * this.splitRatio;
      this.canvas.style.cursor = Math.abs(ptr.x - splitX) <= 22 ? "ew-resize" : "default";
    } else {
      this.canvas.style.cursor = this.userZoom > 1.01 ? "grab" : "default";
    }
  }

  _onMouseUp() {
    if (this.activeCornerIdx !== null || this.activeEdgeIdx !== null) {
      this.activeCornerIdx = null;
      this.activeEdgeIdx = null;
      this.edgeDragStartCorners = null;
      this.edgeDragStartPtr = null;
      this.canvas.style.cursor = "default";
      this.requestRender();
      if (this.callbacks.onCornersCommitted) {
        this.callbacks.onCornersCommitted(this.corners.map((c) => ({ x: c.x, y: c.y })));
      }
    }
    if (this.draggingSplit || this.panning) {
      this.draggingSplit = false;
      this.panning = false;
      this.canvas.style.cursor = "default";
    }
  }

  _onWheel(e) {
    if (!this._activeImage()) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    this.zoomBy(factor, this._screenToCanvas(e));
  }

  requestRender() {
    if (this._rafPending) return;
    this._rafPending = true;
    requestAnimationFrame(() => {
      this._rafPending = false;
      this.render();
    });
  }

  render() {
    const { cssW, cssH, dpr } = this._getCanvasMetrics();
    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    if (this.viewMode === "corners") {
      this._renderCornersMode(ctx, cssW, cssH);
    } else if (this.viewMode === "split") {
      this._renderSplitMode(ctx, cssW, cssH);
    } else {
      this._renderPreviewMode(ctx, cssW, cssH);
    }
  }

  _drawAlignmentGrid(ctx, box) {
    if (!this.showGrid) return;
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.30)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (const frac of [1 / 3, 2 / 3]) {
      const gx = box.x + box.w * frac;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.stroke();

      const gy = box.y + box.h * frac;
      ctx.beginPath();
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }
    ctx.restore();
  }

  _renderCornersMode(ctx, cssW, cssH) {
    const img = this.sourceImg;
    if (!img) return;
    const box = this._getDrawBox(img, cssW, cssH);
    ctx.drawImage(img, box.x, box.y, box.w, box.h);
    this._drawAlignmentGrid(ctx, box);

    if (this.corners.length !== 4) return;
    const screenPts = this.corners.map((pt) => this._cornerToScreen(pt, box));

    // Seçili belge dışını karartma (evenodd)
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.x, box.y, box.w, box.h);
    ctx.moveTo(screenPts[0].x, screenPts[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(screenPts[i].x, screenPts[i].y);
    ctx.closePath();
    ctx.fillStyle = "rgba(2, 6, 23, 0.52)";
    ctx.fill("evenodd");
    ctx.restore();

    // Kenar çizgileri
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(screenPts[0].x, screenPts[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(screenPts[i].x, screenPts[i].y);
    ctx.closePath();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#38BDF8";
    ctx.stroke();

    // Kenar orta noktası (paralel kenar kaydırma tutamacı)
    for (let i = 0; i < 4; i++) {
      const p1 = screenPts[i];
      const p2 = screenPts[(i + 1) % 4];
      const mx = (p1.x + p2.x) / 2;
      const my = (p1.y + p2.y) / 2;
      const isEdgeActive =
        this.activeEdgeIdx === i ||
        (this.hoverHandle && this.hoverHandle.type === "edge" && this.hoverHandle.idx === i);
      const angle = Math.atan2(p2.y - p1.y, p2.x - p1.x);

      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(angle);
      ctx.fillStyle = isEdgeActive ? "#22C55E" : "#38BDF8";
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(-10, -4, 20, 8, 4);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 4 Köşe tutamacı
    const labels = ["1", "2", "3", "4"];
    screenPts.forEach((sp, idx) => {
      const isActive =
        idx === this.activeCornerIdx ||
        (this.hoverHandle && this.hoverHandle.type === "corner" && this.hoverHandle.idx === idx);
      const radius = isActive ? 11 : 8.5;

      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius + 3, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
      ctx.fill();

      ctx.beginPath();
      ctx.arc(sp.x, sp.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = isActive ? "#22C55E" : "#38BDF8";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#FFFFFF";
      ctx.stroke();

      ctx.fillStyle = "#082F49";
      ctx.font = "bold 10px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(labels[idx], sp.x, sp.y + 0.5);
    });
    ctx.restore();

    if (this.activeCornerIdx !== null) {
      this._renderLoupe(ctx, cssW, img, this.corners[this.activeCornerIdx]);
    }
  }

  _renderLoupe(ctx, cssW, img, cornerPx) {
    const loupeR = 68;
    const placeRight = this.cursorPos.x < cssW / 2;
    const cx = placeRight ? cssW - loupeR - 22 : loupeR + 22;
    const cy = loupeR + 22;

    const srcX = (cornerPx.x / Math.max(1, this.imageWidth)) * img.width;
    const srcY = (cornerPx.y / Math.max(1, this.imageHeight)) * img.height;
    const sampleRadius = 26;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, loupeR, 0, Math.PI * 2);
    ctx.closePath();
    ctx.fillStyle = "#0B1120";
    ctx.fill();
    ctx.clip();

    ctx.drawImage(
      img,
      srcX - sampleRadius,
      srcY - sampleRadius,
      sampleRadius * 2,
      sampleRadius * 2,
      cx - loupeR,
      cy - loupeR,
      loupeR * 2,
      loupeR * 2
    );

    ctx.strokeStyle = "rgba(56, 189, 248, 0.92)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - 18, cy);
    ctx.lineTo(cx + 18, cy);
    ctx.moveTo(cx, cy - 18);
    ctx.lineTo(cx, cy + 18);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, loupeR, 0, Math.PI * 2);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#38BDF8";
    ctx.stroke();
    ctx.restore();
  }

  _renderSplitMode(ctx, cssW, cssH) {
    const rawImg = this.rawWarpedImg;
    const filtImg = this.filteredWarpedImg;
    const refImg = filtImg || rawImg;
    if (!refImg) return;

    const box = this._getDrawBox(refImg, cssW, cssH);
    const splitX = box.x + box.w * this.splitRatio;

    if (rawImg) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(box.x, box.y, Math.max(0, splitX - box.x), box.h);
      ctx.clip();
      ctx.drawImage(rawImg, box.x, box.y, box.w, box.h);
      ctx.restore();
    }

    if (filtImg) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(splitX, box.y, Math.max(0, box.x + box.w - splitX), box.h);
      ctx.clip();
      ctx.drawImage(filtImg, box.x, box.y, box.w, box.h);
      ctx.restore();
    }

    this._drawAlignmentGrid(ctx, box);

    ctx.save();
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(splitX, box.y);
    ctx.lineTo(splitX, box.y + box.h);
    ctx.stroke();

    const midY = box.y + box.h / 2;
    ctx.beginPath();
    ctx.arc(splitX, midY, 15, 0, Math.PI * 2);
    ctx.fillStyle = "#0F172A";
    ctx.fill();
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#F1F5F9";
    ctx.font = "bold 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("◀ ▶", splitX, midY);

    this._drawBadge(ctx, box.x + 12, box.y + 12, "ÖNCE (Ham Perspektif)");
    this._drawBadge(ctx, box.x + box.w - 155, box.y + 12, "SONRA (Temizlenmiş)");
    ctx.restore();
  }

  _drawBadge(ctx, x, y, label) {
    ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
    ctx.fillRect(x, y, 142, 24);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, 142, 24);
    ctx.fillStyle = "#F1F5F9";
    ctx.font = "600 11px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x + 71, y + 12);
  }

  _renderPreviewMode(ctx, cssW, cssH) {
    const img = this.filteredWarpedImg || this.sourceImg;
    if (!img) return;
    const box = this._getDrawBox(img, cssW, cssH);
    ctx.save();
    ctx.shadowColor = "rgba(0, 0, 0, 0.45)";
    ctx.shadowBlur = 20;
    ctx.drawImage(img, box.x, box.y, box.w, box.h);
    ctx.restore();
    this._drawAlignmentGrid(ctx, box);
  }
}
