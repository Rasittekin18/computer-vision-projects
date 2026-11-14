/**
 * DocSnap Desktop v2 Ana İstemci Kontrolcüsü
 */
(() => {
  const state = {
    pages: [],
    activePageId: null,
    presets: {},
    presetLabels: {},
    ocrAvailable: false,
    batchPollTimer: null,
    filterDebounceTimer: null,
    draggedPageId: null,
    currentBatchOutput: null,
    browserStream: null,
  };

  const els = {
    versionBadge: document.getElementById("versionBadge"),
    ocrBadge: document.getElementById("ocrBadge"),
    pageCountLabel: document.getElementById("pageCountLabel"),
    pageList: document.getElementById("pageList"),
    dropzone: document.getElementById("dropzone"),
    canvasWrap: document.getElementById("canvasWrap"),
    editorCanvas: document.getElementById("editorCanvas"),
    emptyState: document.getElementById("emptyState"),
    canvasLoading: document.getElementById("canvasLoading"),
    statusFileInfo: document.getElementById("statusFileInfo"),
    zoomLabel: document.getElementById("zoomLabel"),
    fileInput: document.getElementById("fileInput"),
    folderInput: document.getElementById("folderInput"),

    // Toolbar
    btnAddFiles: document.getElementById("btnAddFiles"),
    btnImportFolder: document.getElementById("btnImportFolder"),
    btnWebcam: document.getElementById("btnWebcam"),
    btnBatchModal: document.getElementById("btnBatchModal"),
    btnExportZip: document.getElementById("btnExportZip"),
    btnExportPdf: document.getElementById("btnExportPdf"),
    btnClearAll: document.getElementById("btnClearAll"),
    btnEmptyAdd: document.getElementById("btnEmptyAdd"),
    btnEmptyCam: document.getElementById("btnEmptyCam"),

    // Canvas controls
    viewModeBtns: Array.from(document.querySelectorAll(".seg-btn[data-view-mode]")),
    btnAutoCorners: document.getElementById("btnAutoCorners"),
    btnFullPage: document.getElementById("btnFullPage"),
    btnDeskew: document.getElementById("btnDeskew"),
    btnRotateCCW: document.getElementById("btnRotateCCW"),
    btnRotateCW: document.getElementById("btnRotateCW"),
    btnUndoCorners: document.getElementById("btnUndoCorners"),
    btnToggleGrid: document.getElementById("btnToggleGrid"),
    btnZoomOut: document.getElementById("btnZoomOut"),
    btnZoomIn: document.getElementById("btnZoomIn"),
    btnZoomReset: document.getElementById("btnZoomReset"),

    // Inspector Tabs
    inspectorTabBtns: Array.from(document.querySelectorAll(".tab-btn[data-inspector-tab]")),
    tabPaneFilter: document.getElementById("tabPaneFilter"),
    tabPaneOcr: document.getElementById("tabPaneOcr"),
    tabPaneExport: document.getElementById("tabPaneExport"),

    // Filter Inspector
    presetCards: Array.from(document.querySelectorAll(".preset-card[data-mode]")),
    activeModeBadge: document.getElementById("activeModeBadge"),
    btnResetParams: document.getElementById("btnResetParams"),
    sliderShadow: document.getElementById("sliderShadow"),
    sliderWhiten: document.getElementById("sliderWhiten"),
    sliderContrast: document.getElementById("sliderContrast"),
    sliderBrightness: document.getElementById("sliderBrightness"),
    sliderSharpness: document.getElementById("sliderSharpness"),
    sliderDenoise: document.getElementById("sliderDenoise"),
    sliderBlockSize: document.getElementById("sliderBlockSize"),
    sliderCConst: document.getElementById("sliderCConst"),
    chkMorphClean: document.getElementById("chkMorphClean"),
    bwExtraControls: document.getElementById("bwExtraControls"),
    valShadow: document.getElementById("valShadow"),
    valWhiten: document.getElementById("valWhiten"),
    valContrast: document.getElementById("valContrast"),
    valBrightness: document.getElementById("valBrightness"),
    valSharpness: document.getElementById("valSharpness"),
    valDenoise: document.getElementById("valDenoise"),
    valBlockSize: document.getElementById("valBlockSize"),
    valCConst: document.getElementById("valCConst"),
    btnApplyAllPages: document.getElementById("btnApplyAllPages"),
    histogramCanvas: document.getElementById("histogramCanvas"),

    // OCR
    btnRunOcr: document.getElementById("btnRunOcr"),
    btnOcrAll: document.getElementById("btnOcrAll"),
    btnExportReceiptsCsv: document.getElementById("btnExportReceiptsCsv"),
    receiptBox: document.getElementById("receiptBox"),
    rcptMerchant: document.getElementById("rcptMerchant"),
    rcptDate: document.getElementById("rcptDate"),
    rcptTax: document.getElementById("rcptTax"),
    rcptTotal: document.getElementById("rcptTotal"),
    ocrTextBox: document.getElementById("ocrTextBox"),
    ocrTextarea: document.getElementById("ocrTextarea"),
    btnCopyOcr: document.getElementById("btnCopyOcr"),
    btnSaveOcrTxt: document.getElementById("btnSaveOcrTxt"),

    // PDF & Export
    pdfFilename: document.getElementById("pdfFilename"),
    pdfPageSize: document.getElementById("pdfPageSize"),
    pdfMargin: document.getElementById("pdfMargin"),
    pdfQuality: document.getElementById("pdfQuality"),
    valPdfQuality: document.getElementById("valPdfQuality"),
    chkSearchablePdf: document.getElementById("chkSearchablePdf"),
    btnSaveSettings: document.getElementById("btnSaveSettings"),
    btnDownloadSinglePng: document.getElementById("btnDownloadSinglePng"),
    btnDownloadSingleJpg: document.getElementById("btnDownloadSingleJpg"),

    // Webcam Modal
    webcamModal: document.getElementById("webcamModal"),
    webcamPreview: document.getElementById("webcamPreview"),
    browserWebcamVideo: document.getElementById("browserWebcamVideo"),
    webcamIndexSelect: document.getElementById("webcamIndexSelect"),
    chkWebcamMirror: document.getElementById("chkWebcamMirror"),
    webcamHintText: document.getElementById("webcamHintText"),
    btnCloseWebcam: document.getElementById("btnCloseWebcam"),
    btnCloseWebcamFooter: document.getElementById("btnCloseWebcamFooter"),
    btnCaptureWebcam: document.getElementById("btnCaptureWebcam"),

    // Batch Modal
    batchModal: document.getElementById("batchModal"),
    batchSourceDir: document.getElementById("batchSourceDir"),
    batchOutputPdf: document.getElementById("batchOutputPdf"),
    batchMode: document.getElementById("batchMode"),
    batchPageSize: document.getElementById("batchPageSize"),
    batchSaveImages: document.getElementById("batchSaveImages"),
    batchSearchableOcr: document.getElementById("batchSearchableOcr"),
    btnPickBatchSource: document.getElementById("btnPickBatchSource"),
    btnStartBatch: document.getElementById("btnStartBatch"),
    btnCloseBatch: document.getElementById("btnCloseBatch"),
    btnCancelBatchFooter: document.getElementById("btnCancelBatchFooter"),
    batchProgressBox: document.getElementById("batchProgressBox"),
    batchProgressFill: document.getElementById("batchProgressFill"),
    batchProgressText: document.getElementById("batchProgressText"),
    btnRevealBatchOutput: document.getElementById("btnRevealBatchOutput"),

    toastContainer: document.getElementById("toastContainer"),
  };

  const editor = new DocSnapCanvasEditor(els.editorCanvas, els.canvasWrap, {
    onCornersCommitted: (corners) => handleCornersCommitted(corners),
    onZoomChanged: (zoom) => {
      els.zoomLabel.textContent = Math.abs(zoom - 1.0) < 0.03 ? "Sığdır" : `${Math.round(zoom * 100)}%`;
    },
  });

  function showToast(message, type = "info") {
    const div = document.createElement("div");
    div.className = `toast ${type}`;
    div.textContent = message;
    els.toastContainer.appendChild(div);
    setTimeout(() => div.remove(), 3600);
  }

  function setCanvasBusy(busy) {
    els.canvasLoading.classList.toggle("hidden", !busy);
  }

  async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    if (!res.ok) {
      let detail = `İstek başarısız (${res.status})`;
      try {
        const body = await res.json();
        if (body && body.detail) detail = body.detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return res;
  }

  function getActivePage() {
    return state.pages.find((p) => p.page_id === state.activePageId) || null;
  }

  function activeDefaultMode() {
    const page = getActivePage();
    return page ? page.filter_params.mode : "magic_white";
  }

  function switchInspectorTab(tabName) {
    els.inspectorTabBtns.forEach((b) =>
      b.classList.toggle("active", b.dataset.inspectorTab === tabName)
    );
    els.tabPaneFilter.classList.toggle("hidden", tabName !== "filter");
    els.tabPaneOcr.classList.toggle("hidden", tabName !== "ocr");
    els.tabPaneExport.classList.toggle("hidden", tabName !== "export");
  }

  async function init() {
    try {
      const res = await apiFetch("/api/health");
      const info = await res.json();
      els.versionBadge.textContent = `v${info.version}`;
      state.presets = info.presets || {};
      state.presetLabels = info.preset_labels || {};
      state.ocrAvailable = Boolean(info.ocr_available);
      if (state.ocrAvailable) {
        const langs = (info.ocr_languages || []).filter((l) => l !== "osd").join(", ");
        els.ocrBadge.textContent = `Hazır (${langs || "eng"})`;
        els.ocrBadge.classList.remove("pill-muted");
        els.ocrBadge.classList.add("pill-ok");
      } else {
        els.ocrBadge.textContent = "Tesseract Yok";
      }

      if (info.settings) {
        applySavedSettingsToUI(info.settings);
      }

      const pagesRes = await apiFetch("/api/pages");
      state.pages = await pagesRes.json();
      if (state.pages.length > 0) {
        await selectPage(state.pages[0].page_id);
      } else {
        refreshControlsState();
      }
    } catch (err) {
      showToast(`Başlatma hatası: ${err.message}`, "error");
    }
  }

  function applySavedSettingsToUI(s) {
    if (s.pdf_page_size) {
      els.pdfPageSize.value = s.pdf_page_size;
      els.batchPageSize.value = s.pdf_page_size;
    }
    if (s.pdf_margin_mm !== undefined) els.pdfMargin.value = s.pdf_margin_mm;
    if (s.pdf_jpeg_quality !== undefined) {
      els.pdfQuality.value = s.pdf_jpeg_quality;
      els.valPdfQuality.textContent = `${s.pdf_jpeg_quality}%`;
    }
    if (s.pdf_searchable_ocr !== undefined) els.chkSearchablePdf.checked = Boolean(s.pdf_searchable_ocr);
    if (s.default_mode) els.batchMode.value = s.default_mode;
    if (s.last_batch_source_dir) els.batchSourceDir.value = s.last_batch_source_dir;
  }

  function refreshControlsState() {
    const hasPages = state.pages.length > 0;
    const active = getActivePage();
    const hasActive = active !== null;

    els.emptyState.classList.toggle("hidden", hasActive);
    els.pageCountLabel.textContent = `${state.pages.length} sayfa`;

    els.btnExportPdf.disabled = !hasPages;
    els.btnExportZip.disabled = !hasPages;
    els.btnClearAll.disabled = !hasPages;
    els.btnOcrAll.disabled = !hasPages;
    els.btnExportReceiptsCsv.disabled = !hasPages;

    els.btnAutoCorners.disabled = !hasActive;
    els.btnFullPage.disabled = !hasActive;
    els.btnDeskew.disabled = !hasActive;
    els.btnRotateCCW.disabled = !hasActive;
    els.btnRotateCW.disabled = !hasActive;
    els.btnUndoCorners.disabled = !(hasActive && active.can_undo);
    els.btnToggleGrid.disabled = !hasActive;
    els.btnZoomIn.disabled = !hasActive;
    els.btnZoomOut.disabled = !hasActive;
    els.btnZoomReset.disabled = !hasActive;

    els.btnResetParams.disabled = !hasActive;
    els.btnApplyAllPages.disabled = !hasActive || state.pages.length < 2;
    els.btnRunOcr.disabled = !hasActive;
    els.btnDownloadSinglePng.disabled = !hasActive;
    els.btnDownloadSingleJpg.disabled = !hasActive;

    const sliderEls = [
      els.sliderShadow,
      els.sliderWhiten,
      els.sliderContrast,
      els.sliderBrightness,
      els.sliderSharpness,
      els.sliderDenoise,
      els.sliderBlockSize,
      els.sliderCConst,
      els.chkMorphClean,
    ];
    sliderEls.forEach((el) => (el.disabled = !hasActive));

    if (!hasActive) {
      els.statusFileInfo.textContent = "Hazır — Bir belge ekleyerek başlayın";
      els.receiptBox.classList.add("hidden");
      els.ocrTextBox.classList.add("hidden");
      clearHistogramCanvas();
      editor.clear();
      return;
    }

    const confText = active.auto_detected
      ? `Oto Sınır %${Math.round(active.detection_confidence * 100)}`
      : "Manuel Çerçeve";
    els.statusFileInfo.textContent = `${active.filename} · ${active.width}×${active.height} px · ${confText}`;
    syncInspectorFromPage(active);
  }

  function syncInspectorFromPage(page) {
    const p = page.filter_params;
    const whiten = p.paper_whiten !== undefined ? p.paper_whiten : 0.42;
    els.activeModeBadge.textContent = state.presetLabels[p.mode] || p.mode;

    els.presetCards.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.mode === p.mode);
    });

    els.sliderShadow.value = Math.round(p.shadow_strength * 100);
    els.valShadow.textContent = p.shadow_strength.toFixed(2);

    els.sliderWhiten.value = Math.round(whiten * 100);
    els.valWhiten.textContent = whiten.toFixed(2);

    els.sliderContrast.value = Math.round(p.contrast * 100);
    els.valContrast.textContent = p.contrast.toFixed(2);

    els.sliderBrightness.value = p.brightness;
    els.valBrightness.textContent = String(p.brightness);

    els.sliderSharpness.value = Math.round(p.sharpness * 100);
    els.valSharpness.textContent = p.sharpness.toFixed(2);

    els.sliderDenoise.value = p.denoise;
    els.valDenoise.textContent = String(p.denoise);

    els.sliderBlockSize.value = p.block_size;
    els.valBlockSize.textContent = String(p.block_size);

    els.sliderCConst.value = p.c_constant;
    els.valCConst.textContent = String(p.c_constant);

    els.chkMorphClean.checked = Boolean(p.morph_clean);
    els.bwExtraControls.classList.toggle("hidden", p.mode !== "bw_print");

    if (page.ocr_text !== null && page.ocr_text !== undefined) {
      renderOcrResult({
        available: true,
        text: page.ocr_text,
        receipt: page.receipt || {},
      });
    } else {
      els.receiptBox.classList.add("hidden");
      els.ocrTextBox.classList.add("hidden");
    }
  }

  function clearHistogramCanvas() {
    const c = els.histogramCanvas;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
  }

  async function refreshHistogram(pageId) {
    try {
      const res = await apiFetch(`/api/pages/${pageId}/histogram`);
      const data = await res.json();
      drawHistogram(data);
    } catch (_) {}
  }

  function drawHistogram(data) {
    const c = els.histogramCanvas;
    const ctx = c.getContext("2d");
    const w = c.width;
    const h = c.height;
    ctx.clearRect(0, 0, w, h);

    const bins = data.bins || data.luma.length;
    if (!bins) return;

    const maxPeak = Math.max(
      1,
      ...data.luma,
      ...data.red,
      ...data.green,
      ...data.blue
    );

    const drawSeries = (arr, strokeStyle, fillStyle = null) => {
      ctx.beginPath();
      ctx.moveTo(0, h);
      for (let i = 0; i < bins; i++) {
        const x = (i / Math.max(1, bins - 1)) * w;
        const y = h - (arr[i] / maxPeak) * (h - 6);
        ctx.lineTo(x, y);
      }
      if (fillStyle) {
        ctx.lineTo(w, h);
        ctx.closePath();
        ctx.fillStyle = fillStyle;
        ctx.fill();
      }
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    };

    drawSeries(data.blue, "rgba(56, 189, 248, 0.55)");
    drawSeries(data.green, "rgba(34, 197, 94, 0.55)");
    drawSeries(data.red, "rgba(248, 113, 113, 0.55)");
    drawSeries(data.luma, "rgba(241, 245, 249, 0.85)", "rgba(241, 245, 249, 0.14)");
  }

  function renderPageList() {
    els.pageList.replaceChildren();
    const stamp = Date.now();

    state.pages.forEach((page, idx) => {
      const card = document.createElement("div");
      card.className = "page-card";
      if (page.page_id === state.activePageId) card.classList.add("active");
      card.draggable = true;
      card.dataset.pageId = page.page_id;

      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        selectPage(page.page_id);
      });

      card.addEventListener("dragstart", () => {
        state.draggedPageId = page.page_id;
      });
      card.addEventListener("dragover", (e) => {
        e.preventDefault();
        card.classList.add("drag-target");
      });
      card.addEventListener("dragleave", () => card.classList.remove("drag-target"));
      card.addEventListener("drop", async (e) => {
        e.preventDefault();
        card.classList.remove("drag-target");
        if (!state.draggedPageId || state.draggedPageId === page.page_id) return;
        await movePageRelative(state.draggedPageId, page.page_id);
        state.draggedPageId = null;
      });

      const thumb = document.createElement("img");
      thumb.className = "page-thumb";
      thumb.src = `/api/pages/${page.page_id}/thumbnail?v=${stamp}`;
      thumb.alt = page.filename;

      const meta = document.createElement("div");
      meta.className = "page-meta";

      const nameRow = document.createElement("div");
      nameRow.className = "page-name-row";

      const badge = document.createElement("span");
      badge.className = "page-index";
      badge.textContent = `#${idx + 1}`;

      const nameEl = document.createElement("span");
      nameEl.className = "page-name";
      nameEl.textContent = page.filename;
      nameEl.title = page.filename;

      nameRow.append(badge, nameEl);

      const badges = document.createElement("div");
      badges.className = "page-badges";
      const dot = document.createElement("span");
      dot.className = `conf-dot ${page.auto_detected ? "conf-ok" : "conf-warn"}`;
      const confLabel = document.createElement("span");
      confLabel.textContent = page.auto_detected
        ? `Oto %${Math.round(page.detection_confidence * 100)}`
        : "Tam/Manuel";
      badges.append(dot, confLabel);

      const actions = document.createElement("div");
      actions.className = "page-card-actions";

      const btnUp = document.createElement("button");
      btnUp.className = "mini-btn";
      btnUp.textContent = "↑";
      btnUp.title = "Yukarı taşı";
      btnUp.disabled = idx === 0;
      btnUp.addEventListener("click", () => shiftPage(idx, -1));

      const btnDown = document.createElement("button");
      btnDown.className = "mini-btn";
      btnDown.textContent = "↓";
      btnDown.title = "Aşağı taşı";
      btnDown.disabled = idx === state.pages.length - 1;
      btnDown.addEventListener("click", () => shiftPage(idx, 1));

      const btnDup = document.createElement("button");
      btnDup.className = "mini-btn";
      btnDup.textContent = "Çoğalt";
      btnDup.title = "Sayfayı kopyala";
      btnDup.addEventListener("click", () => duplicatePage(page.page_id));

      const btnDel = document.createElement("button");
      btnDel.className = "mini-btn danger";
      btnDel.textContent = "Sil";
      btnDel.addEventListener("click", () => deletePage(page.page_id));

      actions.append(btnUp, btnDown, btnDup, btnDel);
      meta.append(nameRow, badges, actions);
      card.append(thumb, meta);
      els.pageList.appendChild(card);
    });
  }

  async function selectPage(pageId, reloadSource = true) {
    state.activePageId = pageId;
    renderPageList();
    refreshControlsState();
    const page = getActivePage();
    if (!page) return;

    editor.resetView();
    editor.setPageGeometry(page.width, page.height, page.corners);
    await refreshCanvasImages(page, reloadSource);
  }

  async function refreshCanvasImages(page, reloadSource = false) {
    const bust = Date.now();
    setCanvasBusy(true);
    try {
      const jobs = [
        editor.loadPreviews(
          `/api/pages/${page.page_id}/preview?filtered=0&v=${bust}`,
          `/api/pages/${page.page_id}/preview?filtered=1&v=${bust}`
        ),
        refreshHistogram(page.page_id),
      ];
      if (reloadSource || !editor.sourceImg) {
        jobs.push(editor.loadSourceImage(`/api/pages/${page.page_id}/source?v=${bust}`));
      }
      await Promise.all(jobs);
    } catch (err) {
      showToast(`Önizleme yüklenemedi: ${err.message}`, "error");
    } finally {
      setCanvasBusy(false);
    }
  }

  function refreshActiveThumbnail(pageId) {
    const card = els.pageList.querySelector(`.page-card[data-page-id="${pageId}"] img.page-thumb`);
    if (card) {
      card.src = `/api/pages/${pageId}/thumbnail?v=${Date.now()}`;
    }
  }

  async function uploadFileList(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f, f.name || "pano_gorsel.png"));
    formData.append("default_mode", activeDefaultMode());

    setCanvasBusy(true);
    try {
      const res = await apiFetch("/api/pages/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (data.added && data.added.length > 0) {
        data.added.forEach((p) => state.pages.push(p));
        await selectPage(data.added[data.added.length - 1].page_id, true);
        showToast(`${data.added.length} sayfa başarıyla eklendi.`, "success");
      }
      if (data.skipped && data.skipped.length > 0) {
        showToast(`${data.skipped.length} dosya atlandı (${data.skipped[0]})`, "warn");
      }
    } catch (err) {
      showToast(`Yükleme hatası: ${err.message}`, "error");
    } finally {
      setCanvasBusy(false);
    }
  }

  function replacePageInState(updated) {
    const idx = state.pages.findIndex((p) => p.page_id === updated.page_id);
    if (idx !== -1) state.pages[idx] = updated;
    refreshControlsState();
    renderPageList();
  }

  async function handleCornersCommitted(corners) {
    const page = getActivePage();
    if (!page) return;
    setCanvasBusy(true);
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ corners, record_undo: true }),
      });
      const updated = await res.json();
      replacePageInState(updated);
      editor.setCornersOnly(updated.corners);
      await refreshCanvasImages(updated, false);
      refreshActiveThumbnail(updated.page_id);
    } catch (err) {
      showToast(`Köşe kaydı hatası: ${err.message}`, "error");
    } finally {
      setCanvasBusy(false);
    }
  }

  function readParamsFromUI(modeOverride = null) {
    const page = getActivePage();
    const mode = modeOverride || (page ? page.filter_params.mode : "magic_white");
    return {
      mode,
      shadow_strength: Number(els.sliderShadow.value) / 100,
      paper_whiten: Number(els.sliderWhiten.value) / 100,
      contrast: Number(els.sliderContrast.value) / 100,
      brightness: Number(els.sliderBrightness.value),
      sharpness: Number(els.sliderSharpness.value) / 100,
      denoise: Number(els.sliderDenoise.value),
      block_size: Number(els.sliderBlockSize.value),
      c_constant: Number(els.sliderCConst.value),
      morph_clean: els.chkMorphClean.checked,
    };
  }

  async function pushFilterParams(params) {
    const page = getActivePage();
    if (!page) return;
    setCanvasBusy(true);
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filter_params: params, record_undo: false }),
      });
      const updated = await res.json();
      replacePageInState(updated);
      await refreshCanvasImages(updated, false);
      refreshActiveThumbnail(updated.page_id);
    } catch (err) {
      showToast(`Filtre güncelleme hatası: ${err.message}`, "error");
    } finally {
      setCanvasBusy(false);
    }
  }

  function scheduleSliderFilterUpdate() {
    clearTimeout(state.filterDebounceTimer);
    if (editor.viewMode === "corners") {
      switchViewMode("preview");
    }
    state.filterDebounceTimer = setTimeout(() => {
      pushFilterParams(readParamsFromUI());
    }, 150);
  }

  function switchViewMode(mode) {
    els.viewModeBtns.forEach((b) => b.classList.toggle("active", b.dataset.viewMode === mode));
    editor.setViewMode(mode);
  }

  async function shiftPage(idx, delta) {
    const targetIdx = idx + delta;
    if (targetIdx < 0 || targetIdx >= state.pages.length) return;
    const ids = state.pages.map((p) => p.page_id);
    const [moved] = ids.splice(idx, 1);
    ids.splice(targetIdx, 0, moved);
    const res = await apiFetch("/api/pages/reorder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_ids: ids }),
    });
    state.pages = await res.json();
    renderPageList();
  }

  async function movePageRelative(sourceId, targetId) {
    const ids = state.pages.map((p) => p.page_id);
    const fromIdx = ids.indexOf(sourceId);
    const toIdx = ids.indexOf(targetId);
    if (fromIdx < 0 || toIdx < 0) return;
    ids.splice(fromIdx, 1);
    ids.splice(toIdx, 0, sourceId);
    const res = await apiFetch("/api/pages/reorder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page_ids: ids }),
    });
    state.pages = await res.json();
    renderPageList();
  }

  async function duplicatePage(pageId) {
    const res = await apiFetch(`/api/pages/${pageId}/duplicate`, { method: "POST" });
    const cloned = await res.json();
    const listRes = await apiFetch("/api/pages");
    state.pages = await listRes.json();
    await selectPage(cloned.page_id, true);
    showToast("Sayfa çoğaltıldı.");
  }

  async function deletePage(pageId) {
    const res = await apiFetch(`/api/pages/${pageId}`, { method: "DELETE" });
    state.pages = await res.json();
    if (state.activePageId === pageId) {
      state.activePageId = state.pages.length ? state.pages[0].page_id : null;
    }
    if (state.activePageId) {
      await selectPage(state.activePageId, true);
    } else {
      renderPageList();
      refreshControlsState();
    }
  }

  function renderOcrResult(result) {
    const r = result.receipt || {};
    const hasReceiptInfo = Boolean(r.merchant_guess || r.date || r.total_amount || r.tax_amount);
    els.receiptBox.classList.toggle("hidden", !hasReceiptInfo);
    if (hasReceiptInfo) {
      els.rcptMerchant.textContent = r.merchant_guess || "—";
      els.rcptDate.textContent = r.date || "—";
      els.rcptTax.textContent = r.tax_amount ? `${r.tax_amount} ${r.currency || ""}`.trim() : "—";
      els.rcptTotal.textContent = r.total_amount ? `${r.total_amount} ${r.currency || ""}`.trim() : "—";
    }
    els.ocrTextBox.classList.remove("hidden");
    els.ocrTextarea.value = result.text || "(Sayfada okunabilir metin bulunamadı)";
  }

  async function triggerDownload(url, method = "GET", jsonBody = null, fallbackName = "cikti") {
    const opts = { method };
    if (jsonBody !== null) {
      opts.headers = { "Content-Type": "application/json" };
      opts.body = JSON.stringify(jsonBody);
    }
    const res = await apiFetch(url, opts);
    const blob = await res.blob();
    const disp = res.headers.get("Content-Disposition") || "";
    let filename = fallbackName;
    const utfMatch = disp.match(/filename\*=UTF-8''([^;]+)/i);
    if (utfMatch) {
      filename = decodeURIComponent(utfMatch[1]);
    } else {
      const asciiMatch = disp.match(/filename="([^"]+)"/i);
      if (asciiMatch) filename = asciiMatch[1];
    }

    const blobUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = blobUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
  }

  // Event Bağlantıları
  els.inspectorTabBtns.forEach((btn) => {
    btn.addEventListener("click", () => switchInspectorTab(btn.dataset.inspectorTab));
  });

  els.btnAddFiles.addEventListener("click", () => els.fileInput.click());
  els.btnEmptyAdd.addEventListener("click", () => els.fileInput.click());
  els.dropzone.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", (e) => {
    uploadFileList(e.target.files);
    e.target.value = "";
  });

  els.btnImportFolder.addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/system/pick-folder");
      const data = await res.json();
      if (data.path) {
        setCanvasBusy(true);
        const impRes = await apiFetch("/api/pages/import-local-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_dir: data.path, default_mode: activeDefaultMode() }),
        });
        const impData = await impRes.json();
        if (impData.added && impData.added.length) {
          impData.added.forEach((p) => state.pages.push(p));
          await selectPage(impData.added[0].page_id, true);
          showToast(`Klasörden ${impData.added.length} sayfa içe aktarıldı.`, "success");
        } else {
          showToast("Seçilen klasörde desteklenen görsel veya PDF bulunamadı.", "warn");
        }
        setCanvasBusy(false);
        return;
      }
    } catch (_) {
      els.folderInput.click();
    }
  });

  els.folderInput.addEventListener("change", (e) => {
    uploadFileList(e.target.files);
    e.target.value = "";
  });

  async function _collectDroppedFiles(dataTransfer) {
    const collected = [];
    async function walkEntry(entry) {
      if (entry.isFile) {
        const file = await new Promise((resolve) => entry.file(resolve, () => resolve(null)));
        if (file) collected.push(file);
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        const readAll = async () => {
          const batch = await new Promise((resolve) => reader.readEntries(resolve, () => resolve([])));
          if (!batch || !batch.length) return;
          for (const child of batch) await walkEntry(child);
          await readAll();
        };
        await readAll();
      }
    }

    if (dataTransfer && dataTransfer.items && dataTransfer.items.length > 0) {
      const entries = [];
      for (const item of Array.from(dataTransfer.items)) {
        if (typeof item.webkitGetAsEntry === "function") {
          const entry = item.webkitGetAsEntry();
          if (entry) entries.push(entry);
        }
      }
      if (entries.length > 0) {
        for (const entry of entries) await walkEntry(entry);
        return collected;
      }
    }
    return dataTransfer && dataTransfer.files ? Array.from(dataTransfer.files) : [];
  }

  [els.dropzone, els.canvasWrap].forEach((zone) => {
    zone.addEventListener("dragover", (e) => {
      if (state.draggedPageId) return;
      e.preventDefault();
      els.dropzone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => els.dropzone.classList.remove("drag-over"));
    zone.addEventListener("drop", async (e) => {
      if (state.draggedPageId) return;
      e.preventDefault();
      els.dropzone.classList.remove("drag-over");
      const files = await _collectDroppedFiles(e.dataTransfer);
      if (files.length > 0) {
        await uploadFileList(files);
      }
    });
  });

  // Ctrl+V Panodan Anında Görsel Yapıştırma
  window.addEventListener("paste", async (e) => {
    const items = (e.clipboardData && e.clipboardData.items) || [];
    const pastedImages = [];
    for (const item of Array.from(items)) {
      if (item.type && item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const ext = item.type.includes("png") ? "png" : "jpg";
          pastedImages.push(new File([blob], `pano_${Date.now()}.${ext}`, { type: item.type }));
        }
      }
    }
    if (pastedImages.length > 0) {
      e.preventDefault();
      await uploadFileList(pastedImages);
    }
  });

  els.btnClearAll.addEventListener("click", async () => {
    await apiFetch("/api/pages/clear", { method: "POST" });
    state.pages = [];
    state.activePageId = null;
    renderPageList();
    refreshControlsState();
    showToast("Çalışma alanı temizlendi.");
  });

  els.viewModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => switchViewMode(btn.dataset.viewMode));
  });

  els.btnToggleGrid.addEventListener("click", () => {
    const next = !editor.showGrid;
    els.btnToggleGrid.classList.toggle("active", next);
    editor.setGridEnabled(next);
  });

  els.btnAutoCorners.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page) return;
    switchViewMode("corners");
    setCanvasBusy(true);
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}/redetect?full_page=false`, { method: "POST" });
      const updated = await res.json();
      replacePageInState(updated);
      editor.setPageGeometry(updated.width, updated.height, updated.corners);
      await refreshCanvasImages(updated, false);
      refreshActiveThumbnail(updated.page_id);
      showToast(updated.auto_detected ? "Belge sınırları yeniden bulundu." : "Otomatik sınır bulunamadı; çerçeve ayarlandı.");
    } finally {
      setCanvasBusy(false);
    }
  });

  els.btnFullPage.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page) return;
    switchViewMode("corners");
    const res = await apiFetch(`/api/pages/${page.page_id}/redetect?full_page=true`, { method: "POST" });
    const updated = await res.json();
    replacePageInState(updated);
    editor.setPageGeometry(updated.width, updated.height, updated.corners);
    await refreshCanvasImages(updated, false);
    refreshActiveThumbnail(updated.page_id);
  });

  els.btnDeskew.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page) return;
    if (editor.viewMode === "corners") switchViewMode("preview");
    setCanvasBusy(true);
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}/deskew`, { method: "POST" });
      const data = await res.json();
      replacePageInState(data.page);
      await refreshCanvasImages(data.page, false);
      refreshActiveThumbnail(data.page.page_id);
      showToast(
        data.applied
          ? `Metin eğikliği ${Math.abs(data.angle_deg).toFixed(1)}° düzeltildi.`
          : "Belge zaten yatay hizalı.",
        data.applied ? "success" : "info"
      );
    } catch (err) {
      showToast(`Hizalama hatası: ${err.message}`, "error");
    } finally {
      setCanvasBusy(false);
    }
  });

  async function rotateActive(direction) {
    const page = getActivePage();
    if (!page) return;
    setCanvasBusy(true);
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}/rotate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ direction }),
      });
      const updated = await res.json();
      replacePageInState(updated);
      editor.setPageGeometry(updated.width, updated.height, updated.corners);
      await refreshCanvasImages(updated, true);
      refreshActiveThumbnail(updated.page_id);
    } finally {
      setCanvasBusy(false);
    }
  }

  els.btnRotateCCW.addEventListener("click", () => rotateActive("ccw"));
  els.btnRotateCW.addEventListener("click", () => rotateActive("cw"));

  els.btnUndoCorners.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page || !page.can_undo) return;
    const res = await apiFetch(`/api/pages/${page.page_id}/undo`, { method: "POST" });
    const updated = await res.json();
    replacePageInState(updated);
    editor.setPageGeometry(updated.width, updated.height, updated.corners);
    await refreshCanvasImages(updated, false);
    refreshActiveThumbnail(updated.page_id);
  });

  els.btnZoomIn.addEventListener("click", () => editor.zoomBy(1.2));
  els.btnZoomOut.addEventListener("click", () => editor.zoomBy(0.83));
  els.btnZoomReset.addEventListener("click", () => editor.resetView());

  // Filtre kartları & sürgüler
  els.presetCards.forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode;
      const preset = state.presets[mode];
      if (!preset) return;
      if (editor.viewMode === "corners") {
        switchViewMode("preview");
      }
      pushFilterParams({ ...preset });
    });
  });

  els.btnResetParams.addEventListener("click", () => {
    const page = getActivePage();
    if (!page) return;
    const preset = state.presets[page.filter_params.mode];
    if (preset) pushFilterParams({ ...preset });
  });

  [
    [els.sliderShadow, els.valShadow, (v) => (Number(v) / 100).toFixed(2)],
    [els.sliderWhiten, els.valWhiten, (v) => (Number(v) / 100).toFixed(2)],
    [els.sliderContrast, els.valContrast, (v) => (Number(v) / 100).toFixed(2)],
    [els.sliderBrightness, els.valBrightness, (v) => String(v)],
    [els.sliderSharpness, els.valSharpness, (v) => (Number(v) / 100).toFixed(2)],
    [els.sliderDenoise, els.valDenoise, (v) => String(v)],
    [els.sliderBlockSize, els.valBlockSize, (v) => String(v)],
    [els.sliderCConst, els.valCConst, (v) => String(v)],
  ].forEach(([slider, outEl, fmt]) => {
    slider.addEventListener("input", () => {
      outEl.textContent = fmt(slider.value);
      scheduleSliderFilterUpdate();
    });
  });

  els.chkMorphClean.addEventListener("change", () => scheduleSliderFilterUpdate());

  els.btnApplyAllPages.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page) return;
    setCanvasBusy(true);
    try {
      const res = await apiFetch("/api/pages/apply-filter-all", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(page.filter_params),
      });
      state.pages = await res.json();
      renderPageList();
      showToast("Aktif filtre ayarları tüm sayfalara uygulandı.", "success");
    } finally {
      setCanvasBusy(false);
    }
  });

  // OCR & Toplu Fiş Raporu
  els.btnRunOcr.addEventListener("click", async () => {
    const page = getActivePage();
    if (!page) return;
    els.btnRunOcr.disabled = true;
    els.btnRunOcr.textContent = "Okunuyor...";
    try {
      const res = await apiFetch(`/api/pages/${page.page_id}/ocr`, { method: "POST" });
      const data = await res.json();
      if (!data.available || data.error) {
        showToast(data.error || "Tesseract-OCR kullanılamıyor.", "warn");
      } else {
        page.ocr_text = data.text;
        page.receipt = data.receipt;
        renderOcrResult(data);
        showToast("Metin & fiş analizi tamamlandı.", "success");
      }
    } catch (err) {
      showToast(`OCR hatası: ${err.message}`, "error");
    } finally {
      els.btnRunOcr.disabled = false;
      els.btnRunOcr.textContent = "Bu Sayfayı Oku";
    }
  });

  els.btnOcrAll.addEventListener("click", async () => {
    if (!state.pages.length) return;
    els.btnOcrAll.disabled = true;
    els.btnOcrAll.textContent = "Tüm Sayfalar Okunuyor...";
    try {
      const res = await apiFetch("/api/pages/ocr-all", { method: "POST" });
      state.pages = await res.json();
      refreshControlsState();
      showToast(`${state.pages.length} sayfa için OCR tamamlandı.`, "success");
    } catch (err) {
      showToast(`Toplu OCR hatası: ${err.message}`, "error");
    } finally {
      els.btnOcrAll.disabled = state.pages.length === 0;
      els.btnOcrAll.textContent = "Tümünü Oku";
    }
  });

  els.btnExportReceiptsCsv.addEventListener("click", async () => {
    if (!state.pages.length) return;
    els.btnExportReceiptsCsv.disabled = true;
    try {
      await triggerDownload("/api/export/receipts-csv", "POST", null, "DocSnap_Fis_Raporu.csv");
      showToast("Fiş/harcama CSV raporu indirildi.", "success");
    } catch (err) {
      showToast(`CSV hatası: ${err.message}`, "error");
    } finally {
      els.btnExportReceiptsCsv.disabled = state.pages.length === 0;
    }
  });

  els.btnCopyOcr.addEventListener("click", async () => {
    if (!els.ocrTextarea.value) return;
    await navigator.clipboard.writeText(els.ocrTextarea.value);
    showToast("Metin panoya kopyalandı.", "success");
  });

  els.btnSaveOcrTxt.addEventListener("click", () => {
    const page = getActivePage();
    if (!page || !els.ocrTextarea.value) return;
    const blob = new Blob([els.ocrTextarea.value], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${page.filename.replace(/\.[^.]+$/, "")}_metin.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  els.btnDownloadSinglePng.addEventListener("click", () => {
    const page = getActivePage();
    if (!page) return;
    triggerDownload(`/api/pages/${page.page_id}/download?fmt=png`, "GET", null, "sayfa.png");
  });

  els.btnDownloadSingleJpg.addEventListener("click", () => {
    const page = getActivePage();
    if (!page) return;
    triggerDownload(`/api/pages/${page.page_id}/download?fmt=jpg`, "GET", null, "sayfa.jpg");
  });

  // Kalıcı ayarlar & PDF Dışa Aktarım
  els.pdfQuality.addEventListener("input", () => {
    els.valPdfQuality.textContent = `${els.pdfQuality.value}%`;
  });

  els.btnSaveSettings.addEventListener("click", async () => {
    try {
      await apiFetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          default_mode: activeDefaultMode(),
          pdf_page_size: els.pdfPageSize.value,
          pdf_margin_mm: Number(els.pdfMargin.value) || 6,
          pdf_jpeg_quality: Number(els.pdfQuality.value) || 90,
          pdf_searchable_ocr: els.chkSearchablePdf.checked,
          last_batch_source_dir: els.batchSourceDir.value.trim(),
        }),
      });
      showToast("Tercihler kalıcı olarak kaydedildi.", "success");
    } catch (err) {
      showToast(`Ayar kaydı hatası: ${err.message}`, "error");
    }
  });

  async function handleExportPdf() {
    if (!state.pages.length) return;
    els.btnExportPdf.disabled = true;
    const origLabel = els.btnExportPdf.textContent;
    els.btnExportPdf.textContent = els.chkSearchablePdf.checked ? "OCR + PDF Hazırlanıyor..." : "PDF Hazırlanıyor...";
    try {
      await triggerDownload(
        "/api/export/pdf",
        "POST",
        {
          page_ids: state.pages.map((p) => p.page_id),
          page_size: els.pdfPageSize.value,
          margin_mm: Number(els.pdfMargin.value) || 0,
          jpeg_quality: Number(els.pdfQuality.value) || 90,
          searchable_ocr: els.chkSearchablePdf.checked,
          filename: els.pdfFilename.value.trim() || "DocSnap_Tarama.pdf",
        },
        "DocSnap_Tarama.pdf"
      );
      showToast("PDF başarıyla oluşturuldu.", "success");
    } catch (err) {
      showToast(`PDF hatası: ${err.message}`, "error");
    } finally {
      els.btnExportPdf.disabled = state.pages.length === 0;
      els.btnExportPdf.textContent = origLabel;
    }
  }

  els.btnExportPdf.addEventListener("click", handleExportPdf);
  els.btnExportZip.addEventListener("click", () => {
    if (!state.pages.length) return;
    triggerDownload(
      "/api/export/zip",
      "POST",
      { page_ids: state.pages.map((p) => p.page_id) },
      "DocSnap_Sayfalar.zip"
    );
  });

  // Webcam Modal (OpenCV MJPEG + Tarayıcı getUserMedia Yedek)
  function startBackendWebcamStream() {
    stopBrowserWebcamStream();
    els.browserWebcamVideo.classList.add("hidden");
    els.webcamPreview.classList.remove("hidden");
    els.webcamHintText.textContent = "OpenCV canlı belge sınırını yeşil çerçeveyle vurgular.";
    const camIdx = els.webcamIndexSelect.value;
    const mirror = els.chkWebcamMirror.checked;
    els.webcamPreview.src = `/api/webcam/stream?camera=${camIdx}&mirror=${mirror}&v=${Date.now()}`;
  }

  async function startBrowserWebcamFallback() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Kameraya erişilemedi veya sistemde webcam bulunamadı.", "warn");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      state.browserStream = stream;
      els.webcamPreview.classList.add("hidden");
      els.browserWebcamVideo.classList.remove("hidden");
      els.browserWebcamVideo.srcObject = stream;
      els.webcamHintText.textContent = "Tarayıcı kamerası aktif (yakalanınca otomatik köşe bulunur).";
    } catch (_) {
      showToast("Kameraya erişilemedi veya izin verilmedi.", "warn");
    }
  }

  function stopBrowserWebcamStream() {
    if (state.browserStream) {
      state.browserStream.getTracks().forEach((t) => t.stop());
      state.browserStream = null;
      els.browserWebcamVideo.srcObject = null;
    }
  }

  function openWebcamModal() {
    els.webcamModal.classList.remove("hidden");
    startBackendWebcamStream();
  }

  async function closeWebcamModal() {
    els.webcamPreview.src = "";
    stopBrowserWebcamStream();
    els.webcamModal.classList.add("hidden");
    await apiFetch("/api/webcam/stop", { method: "POST" }).catch(() => {});
  }

  els.btnWebcam.addEventListener("click", openWebcamModal);
  els.btnEmptyCam.addEventListener("click", openWebcamModal);
  els.btnCloseWebcam.addEventListener("click", closeWebcamModal);
  els.btnCloseWebcamFooter.addEventListener("click", closeWebcamModal);
  els.webcamIndexSelect.addEventListener("change", startBackendWebcamStream);
  els.chkWebcamMirror.addEventListener("change", () => {
    if (!els.webcamPreview.classList.contains("hidden")) {
      startBackendWebcamStream();
    } else {
      els.browserWebcamVideo.style.transform = els.chkWebcamMirror.checked ? "scaleX(-1)" : "";
    }
  });

  els.webcamPreview.addEventListener("error", () => {
    if (!els.webcamModal.classList.contains("hidden")) {
      startBrowserWebcamFallback();
    }
  });

  els.btnCaptureWebcam.addEventListener("click", async () => {
    els.btnCaptureWebcam.disabled = true;
    try {
      if (state.browserStream && !els.browserWebcamVideo.classList.contains("hidden")) {
        const v = els.browserWebcamVideo;
        const off = document.createElement("canvas");
        off.width = v.videoWidth || 1280;
        off.height = v.videoHeight || 720;
        const octx = off.getContext("2d");
        if (els.chkWebcamMirror.checked) {
          octx.translate(off.width, 0);
          octx.scale(-1, 1);
        }
        octx.drawImage(v, 0, 0, off.width, off.height);
        const blob = await new Promise((resolve) => off.toBlob(resolve, "image/png"));
        if (blob) {
          await closeWebcamModal();
          await uploadFileList([new File([blob], `Kamera_${Date.now()}.png`, { type: "image/png" })]);
        }
        return;
      }

      const camIdx = els.webcamIndexSelect.value;
      const mirror = els.chkWebcamMirror.checked;
      const res = await apiFetch(
        `/api/webcam/capture?camera=${camIdx}&mirror=${mirror}&default_mode=${encodeURIComponent(activeDefaultMode())}`,
        { method: "POST" }
      );
      const added = await res.json();
      state.pages.push(added);
      await closeWebcamModal();
      await selectPage(added.page_id, true);
      showToast("Kameradan belge yakalandı.", "success");
    } catch (err) {
      showToast(err.message, "warn");
    } finally {
      els.btnCaptureWebcam.disabled = false;
    }
  });

  // Toplu Klasör İşleme Modal
  els.btnBatchModal.addEventListener("click", () => {
    els.batchModal.classList.remove("hidden");
  });

  function closeBatchModal() {
    clearInterval(state.batchPollTimer);
    els.batchModal.classList.add("hidden");
  }

  els.btnCloseBatch.addEventListener("click", closeBatchModal);
  els.btnCancelBatchFooter.addEventListener("click", closeBatchModal);

  els.btnPickBatchSource.addEventListener("click", async () => {
    try {
      const res = await apiFetch("/api/system/pick-folder");
      const data = await res.json();
      if (data.path) els.batchSourceDir.value = data.path;
    } catch (err) {
      showToast(err.message, "warn");
    }
  });

  els.btnStartBatch.addEventListener("click", async () => {
    const sourceDir = els.batchSourceDir.value.trim();
    if (!sourceDir) {
      showToast("Lütfen kaynak klasör yolunu girin.", "warn");
      return;
    }
    const mode = els.batchMode.value;
    const preset = state.presets[mode] || state.presets.magic_white;

    els.btnStartBatch.disabled = true;
    els.batchProgressBox.classList.remove("hidden");
    els.btnRevealBatchOutput.classList.add("hidden");
    els.batchProgressFill.style.width = "5%";
    els.batchProgressText.textContent = "Başlatılıyor...";

    try {
      const res = await apiFetch("/api/batch/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          source_dir: sourceDir,
          output_pdf_path: els.batchOutputPdf.value.trim() || null,
          filter_params: { ...preset },
          page_size: els.batchPageSize.value,
          margin_mm: Number(els.pdfMargin.value) || 6,
          searchable_ocr: els.batchSearchableOcr.checked,
          save_processed_images: els.batchSaveImages.checked,
        }),
      });
      const job = await res.json();
      pollBatchJob(job.job_id);
    } catch (err) {
      showToast(`Toplu iş başlatılamadı: ${err.message}`, "error");
      els.btnStartBatch.disabled = false;
    }
  });

  function pollBatchJob(jobId) {
    clearInterval(state.batchPollTimer);
    state.batchPollTimer = setInterval(async () => {
      try {
        const res = await apiFetch(`/api/batch/${jobId}`);
        const job = await res.json();
        const pct = job.total > 0 ? Math.round((job.processed / job.total) * 100) : 0;
        els.batchProgressFill.style.width = `${Math.max(5, pct)}%`;
        els.batchProgressText.textContent =
          job.status === "completed"
            ? `Tamamlandı: ${job.succeeded}/${job.total} sayfa PDF'e dönüştürüldü.`
            : job.status === "failed"
            ? `Başarısız: ${(job.errors && job.errors[0]) || "Hata"}`
            : `İşleniyor (${job.processed}/${job.total}): ${job.current_file || ""}`;

        if (job.status === "completed" || job.status === "failed") {
          clearInterval(state.batchPollTimer);
          els.btnStartBatch.disabled = false;
          if (job.status === "completed" && job.output_pdf_path) {
            state.currentBatchOutput = job.output_pdf_path;
            els.btnRevealBatchOutput.classList.remove("hidden");
            showToast("Toplu klasör PDF'i hazır!", "success");
          }
        }
      } catch (_) {
        clearInterval(state.batchPollTimer);
        els.btnStartBatch.disabled = false;
      }
    }, 350);
  }

  els.btnRevealBatchOutput.addEventListener("click", async () => {
    if (!state.currentBatchOutput) return;
    await apiFetch("/api/system/reveal-path", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: state.currentBatchOutput }),
    }).catch(() => {});
  });

  // Klavye Kısayolları
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const inInput = ["INPUT", "TEXTAREA", "SELECT"].includes(tag);

    if (e.ctrlKey && e.key.toLowerCase() === "o") {
      e.preventDefault();
      els.fileInput.click();
      return;
    }
    if (e.ctrlKey && e.key.toLowerCase() === "s") {
      e.preventDefault();
      handleExportPdf();
      return;
    }
    if (e.ctrlKey && e.key.toLowerCase() === "z" && !inInput) {
      e.preventDefault();
      els.btnUndoCorners.click();
      return;
    }
    if (inInput) return;

    if (e.code === "Space" && !els.btnAutoCorners.disabled) {
      e.preventDefault();
      els.btnAutoCorners.click();
    } else if (e.key.toLowerCase() === "r" && !els.btnRotateCW.disabled) {
      els.btnRotateCW.click();
    } else if (e.key === "ArrowUp" && state.pages.length > 1) {
      e.preventDefault();
      const idx = state.pages.findIndex((p) => p.page_id === state.activePageId);
      if (idx > 0) selectPage(state.pages[idx - 1].page_id);
    } else if (e.key === "ArrowDown" && state.pages.length > 1) {
      e.preventDefault();
      const idx = state.pages.findIndex((p) => p.page_id === state.activePageId);
      if (idx >= 0 && idx < state.pages.length - 1) selectPage(state.pages[idx + 1].page_id);
    }
  });

  init();
})();
