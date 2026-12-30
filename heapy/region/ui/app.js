import { apiFetch, decodeGzipFloat32, startHeartbeat, stopHeartbeat } from './api.js';
import {
  renderImageOffscreen,
  renderMainCanvas,
  updateStatusBarCursor,
} from './canvas.js';
import {
  configureCharts,
  drawLightCurveChart,
  drawPISpectrumChart,
  drawRadialChart,
  findNearestIndex,
  redrawAllCharts,
  renderDiagnostics,
  renderWarnings,
  wireChartHover,
} from './charts.js';
import {
  configureEditor,
  deleteShape,
  finishPolygonDraft,
  flushPendingSkyEdits,
  hasActiveSkyEdit,
  jumpToShape,
  openBrowseDialog,
  openCanonicalizeDialog,
  renderLayersAndEditor,
  syncToolButtons,
  uploadRegionFile,
} from './editor.js';
import {
  canvasToPhys,
  createShapeFromDrag,
  findSelectedShape,
  fitViewBox,
  getLayerShapes,
  hitTestHandle,
  hitTestShape,
  isLayerLocked,
  physToCanvas,
  rotateWorldToLocal,
  serializeRegionSet,
  shapeRadiusHint,
  translateShape,
  wrapShape,
} from './geometry.js';
import {
  IMAGE_DEBOUNCE_MS,
  PREVIEW_DEBOUNCE_MS,
  RAD_TO_DEG,
  clamp,
  dom,
  fmtNum,
  isSessionBusy,
  isStaleRequest,
  loadThemeColors,
  markDirty,
  safeColor,
  showToast,
  state,
  theme,
  updateSavePill,
} from './state.js';

function scheduleImageFetch() {
  if (!state.meta) return;
  window.clearTimeout(state.requests.imageTimer);
  state.requests.imageTimer = window.setTimeout(() => {
    fetchViewportImage();
  }, IMAGE_DEBOUNCE_MS);
}

function schedulePreviewFetch() {
  if (!state.meta) return;
  window.clearTimeout(state.requests.previewTimer);
  state.requests.previewTimer = window.setTimeout(() => {
    fetchPreviewDiagnostics();
  }, PREVIEW_DEBOUNCE_MS);
}

async function fetchViewportImage() {
  const reqId = ++state.requests.imageId;
  const binRaw = state.display.binFactor;
  const payload = {
    request_id: reqId,
    x_range: [state.view.x0, state.view.x1],
    y_range: [state.view.y0, state.view.y1],
    time_range: state.filters.timeRange,
    pi_range: state.filters.piRange,
    max_grid: 512,
    bin_factor: binRaw === 'auto' ? 'auto' : Number(binRaw),
  };
  try {
    const data = await apiFetch('/api/image', { method: 'POST', body: payload });
    if (
      isStaleRequest(
        data.request_id,
        reqId,
        state.requests.latestImageAppliedId,
        state.requests.imageId
      )
    ) {
      return;
    }
    const counts = await decodeGzipFloat32(data.counts_b64, data.nx * data.ny);
    if (
      data.request_id !== undefined &&
      data.request_id < state.requests.latestImageAppliedId
    ) {
      return;
    }
    state.requests.latestImageAppliedId = Math.max(
      state.requests.latestImageAppliedId,
      data.request_id || reqId
    );
    state.image = {
      counts,
      nx: data.nx,
      ny: data.ny,
      x0: data.x_edges[0],
      x1: data.x_edges[1],
      y0: data.y_edges[0],
      y1: data.y_edges[1],
      binSize: data.bin_size,
      clamped: Boolean(data.clamped),
      nInView: data.n_in_view,
      nFiltered: data.n_filtered,
    };
    dom.binClampedBadge.classList.toggle('hidden', !state.image.clamped);
    const clampSuffix = data.clamped ? ' (clamped)' : '';
    dom.statusGrid.textContent =
      `Grid: ${data.nx}x${data.ny}  bin=${Number(data.bin_size).toFixed(2)}${clampSuffix}`;
    renderImageOffscreen();
    renderMainCanvas();
  } catch (err) {
    showToast(`Image update failed: ${err.message}`, 'error');
  }
}

async function fetchPreviewDiagnostics() {
  const reqId = ++state.requests.previewId;
  const lcBinRaw = dom.lcBinsize.value.trim();
  const lcBinsize = lcBinRaw === '' ? null : Number(lcBinRaw);
  const payload = {
    request_id: reqId,
    src_regions: serializeRegionSet(
      state.regions.srcShapes,
      state.regions.srcInterleavedLocked
    ),
    bkg_regions: serializeRegionSet(
      state.regions.bkgShapes,
      state.regions.bkgInterleavedLocked
    ),
    time_range: state.filters.timeRange,
    pi_range: state.filters.piRange,
    apply_arm: state.arm.apply && state.arm.available,
    lc_binsize: Number.isFinite(lcBinsize) && lcBinsize > 0 ? lcBinsize : null,
    pi_nbins: Number(dom.piNbins.value) || 48,
    show_psf: !state.meta.is_wt && Boolean(dom.radialShowPsf.checked),
  };
  try {
    const data = await apiFetch('/api/preview', { method: 'POST', body: payload });
    if (
      isStaleRequest(
        data.request_id,
        reqId,
        state.requests.latestPreviewAppliedId,
        state.requests.previewId
      )
    ) {
      return;
    }
    state.requests.latestPreviewAppliedId = Math.max(
      state.requests.latestPreviewAppliedId,
      data.request_id || reqId
    );
    state.preview = data;
    renderDiagnostics();
  } catch (err) {
    showToast(`Preview failed: ${err.message}`, 'error');
  }
}

function startPanDrag(evt, cx, cy) {
  dom.mainCanvas.setPointerCapture(evt.pointerId);
  state.interaction.drag = {
    mode: 'pan',
    startCx: cx,
    startCy: cy,
    origView: { ...state.view },
  };
}

function handleCanvasPointerDown(evt) {
  if (!state.meta) return;
  const rect = dom.mainCanvas.getBoundingClientRect();
  const cx = evt.clientX - rect.left;
  const cy = evt.clientY - rect.top;
  const [px, py] = canvasToPhys(cx, cy);

  if (evt.button === 1 || (evt.button === 0 && state.tool.spaceDown)) {
    evt.preventDefault();
    startPanDrag(evt, cx, cy);
    return;
  }
  if (evt.button !== 0 || isSessionBusy()) return;

  if (state.tool.active === 'polygon') {
    if (isLayerLocked(state.tool.targetLayer)) {
      openCanonicalizeDialog('unlock');
      return;
    }
    const draft = state.interaction.polyDraft;
    const last = draft[draft.length - 1];
    if (last) {
      const [lx, ly] = physToCanvas(last[0], last[1]);
      if (Math.hypot(cx - lx, cy - ly) < 3) return;
    }
    draft.push([px, py]);
    renderMainCanvas();
    return;
  }

  if (state.tool.active !== 'select') {
    if (isLayerLocked(state.tool.targetLayer)) {
      openCanonicalizeDialog('unlock');
      return;
    }
    const raw = createShapeFromDrag(state.tool.active, px, py, px, py);
    if (!raw) return;
    const shape = wrapShape({ ...raw, include: state.tool.drawInclude });
    getLayerShapes(state.tool.targetLayer).push(shape);
    state.interaction.selected = { layer: state.tool.targetLayer, uid: shape._uid };
    markDirty();
    dom.mainCanvas.setPointerCapture(evt.pointerId);
    state.interaction.drag = {
      mode: 'create',
      kind: state.tool.active,
      layer: state.tool.targetLayer,
      shape,
      startX: px,
      startY: py,
    };
    renderLayersAndEditor();
    renderMainCanvas();
    return;
  }

  const handleHit = hitTestHandle(cx, cy);
  if (handleHit) {
    const { sel, handle } = handleHit;
    if (handle.type === 'edge_mid') {
      const insertAt = (handle.idx + 1) * 2;
      sel.shape.params.splice(insertAt, 0, handle.x, handle.y);
      dom.mainCanvas.setPointerCapture(evt.pointerId);
      state.interaction.drag = {
        mode: 'handle',
        sel,
        handle: { type: 'vertex', idx: handle.idx + 1 },
      };
      markDirty();
      renderLayersAndEditor();
      renderMainCanvas();
      return;
    }
    if (handle.type === 'vertex' && evt.shiftKey && sel.shape.params.length > 6) {
      sel.shape.params.splice(handle.idx * 2, 2);
      markDirty();
      renderLayersAndEditor();
      renderMainCanvas();
      schedulePreviewFetch();
      return;
    }
    dom.mainCanvas.setPointerCapture(evt.pointerId);
    state.interaction.drag = { mode: 'handle', sel, handle };
    return;
  }

  // Hit-test shapes top-down (source first, then background)
  for (const layer of ['src', 'bkg']) {
    const list = getLayerShapes(layer);
    for (let i = list.length - 1; i >= 0; i -= 1) {
      if (hitTestShape(list[i], px, py)) {
        state.interaction.selected = { layer, uid: list[i]._uid };
        state.tool.targetLayer = layer;
        syncToolButtons();
        renderLayersAndEditor();
        renderMainCanvas();
        if (!isLayerLocked(layer)) {
          dom.mainCanvas.setPointerCapture(evt.pointerId);
          state.interaction.drag = {
            mode: 'move',
            layer,
            shape: list[i],
            lastX: px,
            lastY: py,
          };
        }
        return;
      }
    }
  }

  // Clicking empty background pans smoothly
  startPanDrag(evt, cx, cy);
}

function applyHandleDrag(drag, px, py) {
  const shape = drag.sel.shape;
  const handle = drag.handle;
  const params = shape.params;
  if (handle.type === 'radius') {
    params[2] = Math.max(0.5, Math.hypot(px - params[0], py - params[1]));
  } else if (handle.type === 'r_in') {
    params[2] = clamp(
      Math.hypot(px - params[0], py - params[1]),
      0.5,
      Math.max(0.6, params[3] - 0.5)
    );
  } else if (handle.type === 'r_out') {
    params[3] = Math.max(params[2] + 0.5, Math.hypot(px - params[0], py - params[1]));
  } else if (handle.type === 'rx') {
    const [lx] = rotateWorldToLocal(px - params[0], py - params[1], params[4]);
    params[2] = Math.max(0.5, Math.abs(lx));
  } else if (handle.type === 'ry') {
    const [, ly] = rotateWorldToLocal(px - params[0], py - params[1], params[4]);
    params[3] = Math.max(0.5, Math.abs(ly));
  } else if (handle.type === 'rotate') {
    let ang = Math.atan2(py - params[1], px - params[0]) * RAD_TO_DEG;
    if (shape.kind === 'box') ang -= 90;
    params[4] = ((ang % 360) + 360) % 360;
  } else if (handle.type === 'box_corner') {
    const [lx, ly] = rotateWorldToLocal(px - params[0], py - params[1], params[4]);
    params[2] = Math.max(1, Math.abs(lx) * 2);
    params[3] = Math.max(1, Math.abs(ly) * 2);
  } else if (handle.type === 'vertex') {
    params[handle.idx * 2] = px;
    params[handle.idx * 2 + 1] = py;
  }
}

function handleCanvasPointerMove(evt) {
  if (!state.meta) return;
  const rect = dom.mainCanvas.getBoundingClientRect();
  const cx = evt.clientX - rect.left;
  const cy = evt.clientY - rect.top;
  const [px, py] = canvasToPhys(cx, cy);
  state.interaction.hoverCursor = { cx, cy, px, py };
  updateStatusBarCursor(px, py);

  const drag = state.interaction.drag;
  if (!drag) {
    if (state.tool.active === 'polygon' && state.interaction.polyDraft.length > 0) {
      renderMainCanvas();
    }
    return;
  }

  if (drag.mode === 'pan') {
    const ov = drag.origView;
    const dxPhys = ((cx - drag.startCx) / ov.w) * (ov.x1 - ov.x0);
    const dyPhys = ((cy - drag.startCy) / ov.h) * (ov.y1 - ov.y0);
    state.view.x0 = ov.x0 - dxPhys;
    state.view.x1 = ov.x1 - dxPhys;
    state.view.y0 = ov.y0 + dyPhys;
    state.view.y1 = ov.y1 + dyPhys;
    renderMainCanvas();
    scheduleImageFetch();
    return;
  }

  if (drag.mode === 'create') {
    const next = createShapeFromDrag(drag.kind, drag.startX, drag.startY, px, py);
    if (next) {
      drag.shape.params = next.params;
      markDirty();
      renderMainCanvas();
      schedulePreviewFetch();
    }
    return;
  }

  if (drag.mode === 'move') {
    translateShape(drag.shape, px - drag.lastX, py - drag.lastY);
    drag.lastX = px;
    drag.lastY = py;
    markDirty();
    renderMainCanvas();
    schedulePreviewFetch();
    return;
  }

  if (drag.mode === 'handle') {
    applyHandleDrag(drag, px, py);
    markDirty();
    renderMainCanvas();
    schedulePreviewFetch();
  }
}

function handleCanvasPointerUp(evt) {
  if (!state.interaction.drag) return;
  const finishedMode = state.interaction.drag.mode;
  state.interaction.drag = null;
  if (dom.mainCanvas.hasPointerCapture && dom.mainCanvas.hasPointerCapture(evt.pointerId)) {
    dom.mainCanvas.releasePointerCapture(evt.pointerId);
  }
  if (finishedMode === 'create') {
    state.tool.active = 'select';
    syncToolButtons();
    renderLayersAndEditor();
    schedulePreviewFetch();
  } else if (finishedMode === 'move' || finishedMode === 'handle') {
    renderLayersAndEditor();
    schedulePreviewFetch();
  }
}

function handleCanvasWheel(evt) {
  if (!state.meta) return;
  evt.preventDefault();
  const rect = dom.mainCanvas.getBoundingClientRect();
  const cx = evt.clientX - rect.left;
  const cy = evt.clientY - rect.top;
  const [px, py] = canvasToPhys(cx, cy);
  const factor = evt.deltaY < 0 ? 0.8 : 1.25;
  const fx = cx / Math.max(1, state.view.w);
  const fy = 1 - cy / Math.max(1, state.view.h);
  const newW = clamp((state.view.x1 - state.view.x0) * factor, 6, 40000);
  const aspect = state.view.w / Math.max(1, state.view.h);
  const newH = newW / aspect;
  state.view.x0 = px - fx * newW;
  state.view.x1 = state.view.x0 + newW;
  state.view.y0 = py - fy * newH;
  state.view.y1 = state.view.y0 + newH;
  renderMainCanvas();
  scheduleImageFetch();
}

function handleResize() {
  const rect = dom.canvasWrap.getBoundingClientRect();
  const w = Math.max(100, Math.round(rect.width));
  const h = Math.max(100, Math.round(rect.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const hadSize = state.view.w > 0 && state.view.h > 0;
  const cx = 0.5 * (state.view.x0 + state.view.x1);
  const cy = 0.5 * (state.view.y0 + state.view.y1);
  const scale = hadSize ? (state.view.x1 - state.view.x0) / state.view.w : 1;

  state.view.w = w;
  state.view.h = h;
  state.view.dpr = dpr;
  if (state.meta) {
    const newSpanX = Math.max(6, scale * w);
    const newSpanY = newSpanX * (h / w);
    state.view.x0 = cx - 0.5 * newSpanX;
    state.view.x1 = cx + 0.5 * newSpanX;
    state.view.y0 = cy - 0.5 * newSpanY;
    state.view.y1 = cy + 0.5 * newSpanY;
    renderMainCanvas();
    scheduleImageFetch();
  }
  if (state.preview) {
    redrawAllCharts();
  }
}

function applyFilters() {
  const tMinRaw = dom.filterTMin.value.trim();
  const tMaxRaw = dom.filterTMax.value.trim();
  if (tMinRaw !== '' || tMaxRaw !== '') {
    const t0 = Number(tMinRaw);
    const t1 = Number(tMaxRaw);
    if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 <= t0) {
      showToast('Time filter requires finite min < max.', 'error');
      return;
    }
    state.filters.timeRange = [t0, t1];
  } else {
    state.filters.timeRange = null;
  }

  const pMinRaw = dom.filterPiMin.value.trim();
  const pMaxRaw = dom.filterPiMax.value.trim();
  if (pMinRaw !== '' || pMaxRaw !== '') {
    const p0 = Number(pMinRaw);
    const p1 = Number(pMaxRaw);
    if (!Number.isFinite(p0) || !Number.isFinite(p1) || p1 <= p0) {
      showToast('PI filter requires finite min < max.', 'error');
      return;
    }
    state.filters.piRange = [p0, p1];
  } else {
    state.filters.piRange = null;
  }
  fetchViewportImage();
  fetchPreviewDiagnostics();
}

function resetFilters() {
  dom.filterTMin.value = '';
  dom.filterTMax.value = '';
  dom.filterPiMin.value = '';
  dom.filterPiMax.value = '';
  state.filters.timeRange = null;
  state.filters.piRange = null;
  fetchViewportImage();
  fetchPreviewDiagnostics();
}

function centerOnSource() {
  if (state.regions.srcShapes.length > 0) {
    jumpToShape(state.regions.srcShapes[0]);
  } else if (state.meta) {
    resetView();
  }
}

function resetView() {
  if (!state.meta) return;
  const [x0, x1] = state.meta.x_bounds;
  const [y0, y1] = state.meta.y_bounds;
  fitViewBox(x0, x1, y0, y1);
  renderMainCanvas();
  scheduleImageFetch();
}

function toggleDiagnosticsPanel(forceOpen) {
  const isOpen =
    typeof forceOpen === 'boolean'
      ? forceOpen
      : !dom.workspace.classList.contains('diag-open');
  dom.workspace.classList.toggle('diag-open', isOpen);
  dom.btnToggleDiag.setAttribute('aria-expanded', String(isOpen));
  if (isOpen && state.preview) {
    window.requestAnimationFrame(() => redrawAllCharts());
  }
}

async function runCentroidSnap() {
  if (isLayerLocked('src')) {
    openCanonicalizeDialog('unlock');
    return;
  }
  const sel = findSelectedShape();
  const target = sel && sel.layer === 'src' ? sel.shape : state.regions.srcShapes[0];
  if (!target || target.kind === 'polygon') {
    showToast('Select a circle, annulus, ellipse, or box source shape to snap.', 'warn');
    return;
  }
  const reqId = ++state.requests.centroidId;
  const radius = Math.max(5, shapeRadiusHint(target));
  try {
    const data = await apiFetch('/api/centroid', {
      method: 'POST',
      body: {
        request_id: reqId,
        x: target.params[0],
        y: target.params[1],
        radius,
        time_range: state.filters.timeRange,
        pi_range: state.filters.piRange,
      },
    });
    if (
      data.request_id !== undefined &&
      data.request_id < state.requests.latestCentroidAppliedId
    ) {
      return;
    }
    state.requests.latestCentroidAppliedId = Math.max(
      state.requests.latestCentroidAppliedId,
      data.request_id || reqId
    );
    if (data.n_events === 0) {
      showToast('Centroid found 0 events inside aperture.', 'warn');
      return;
    }
    target.params[0] = data.x;
    target.params[1] = data.y;
    markDirty();
    renderLayersAndEditor();
    renderMainCanvas();
    schedulePreviewFetch();
    showToast(
      `Snapped (${data.x.toFixed(2)}, ${data.y.toFixed(2)}) shift=${data.shift_px.toFixed(2)} px`,
      'success'
    );
  } catch (err) {
    showToast(`Centroid failed: ${err.message}`, 'error');
  }
}

function setSessionControlsDisabled(disabled) {
  dom.btnSave.disabled = disabled;
  dom.btnComplete.disabled = disabled;
  dom.btnCancel.disabled = disabled;
}

async function waitForPendingSkyEdits() {
  if (!hasActiveSkyEdit()) return true;
  state.session.saveWaiting = true;
  setSessionControlsDisabled(true);
  let skyOk = true;
  try {
    skyOk = await flushPendingSkyEdits();
  } finally {
    state.session.saveWaiting = false;
    if (!state.session.finished && !state.session.completing) {
      setSessionControlsDisabled(false);
    }
  }
  if (!skyOk) {
    showToast('Save aborted: pending sky conversion failed.', 'error', 5000);
  }
  return skyOk && !state.session.finished;
}

function applySavedSnapshot(data, complete) {
  state.session.dirty = false;
  if (data.snapshot && data.snapshot.src_regions) {
    state.regions.srcShapes = data.snapshot.src_regions.shapes.map(wrapShape);
  }
  if (data.snapshot && data.snapshot.bkg_regions) {
    state.regions.bkgShapes = data.snapshot.bkg_regions.shapes.map(wrapShape);
  }
  state.interaction.selected = null;
  updateSavePill();
  renderLayersAndEditor();
  renderWarnings((state.preview && state.preview.warnings) || []);
  renderMainCanvas();
  if (!complete) {
    schedulePreviewFetch();
  }
}

async function performSave({ complete = false, confirmCanonicalize = false } = {}) {
  if (isSessionBusy()) return;
  const isLocked = state.regions.srcInterleavedLocked || state.regions.bkgInterleavedLocked;
  if (isLocked && !state.regions.canonicalizeConfirmed && !confirmCanonicalize) {
    openCanonicalizeDialog(complete ? 'complete' : 'save');
    return;
  }

  const skyReady = await waitForPendingSkyEdits();
  if (!skyReady) return;

  const submittedVersion = state.session.editVersion;
  const payload = {
    src_regions: serializeRegionSet(
      state.regions.srcShapes,
      state.regions.srcInterleavedLocked
    ),
    bkg_regions: serializeRegionSet(
      state.regions.bkgShapes,
      state.regions.bkgInterleavedLocked
    ),
    regfile: dom.exportRegfile.value.trim(),
    bkregfile: dom.exportBkregfile.value.trim(),
    coord_sys: dom.exportCoordSys.value,
    arm: Boolean(state.arm.available && state.arm.apply),
    confirm_canonicalize: Boolean(confirmCanonicalize || state.regions.canonicalizeConfirmed),
  };

  if (complete) {
    state.session.completing = true;
    setSessionControlsDisabled(true);
  }

  try {
    const endpoint = complete ? '/api/complete' : '/api/save';
    const data = await apiFetch(endpoint, { method: 'POST', body: payload });
    state.session.savedOnce = true;
    state.regions.srcInterleavedLocked = false;
    state.regions.bkgInterleavedLocked = false;
    state.regions.canonicalizeConfirmed = false;

    const unchangedDuringSave =
      state.session.editVersion === submittedVersion && !hasActiveSkyEdit();
    if (unchangedDuringSave || complete) {
      applySavedSnapshot(data, complete);
    } else {
      state.session.dirty = true;
      updateSavePill();
      showToast(
        'Earlier snapshot saved; newer edits remain unsaved — click Save again.',
        'warn',
        5500
      );
      return;
    }

    const warns = (data.snapshot && data.snapshot.warnings) || [];
    if (warns.length > 0) {
      showToast(`Saved with warning: ${warns[0]}`, 'warn', 6000);
    } else {
      showToast(
        complete ? 'Saved and finished. You may close this tab.' : 'Regions saved.',
        'success'
      );
    }
    if (complete) {
      state.session.finished = true;
      state.session.completing = false;
      stopHeartbeat();
      setSessionControlsDisabled(true);
      dom.canvasBanner.textContent =
        'Session complete — regions saved. Return to Python or terminal.';
      dom.canvasBanner.classList.remove('hidden');
    }
  } catch (err) {
    if (complete) {
      state.session.completing = false;
      if (!state.session.finished) setSessionControlsDisabled(false);
    }
    if (
      err.status === 409 &&
      !confirmCanonicalize &&
      /interleaved|canonical/i.test(err.message || '')
    ) {
      openCanonicalizeDialog(complete ? 'complete' : 'save');
      return;
    }
    showToast(`Save failed: ${err.message}`, 'error', 5500);
  }
}

async function performCancel() {
  if (isSessionBusy()) return;
  try {
    const data = await apiFetch('/api/cancel', { method: 'POST', body: {} });
    state.session.finished = true;
    stopHeartbeat();
    setSessionControlsDisabled(true);
    const msg = data.saved
      ? 'Exited. Previously saved snapshot is preserved.'
      : 'Cancelled without saving. Return to Python or terminal.';
    dom.canvasBanner.textContent = msg;
    dom.canvasBanner.classList.remove('hidden');
    showToast(msg, 'info', 6000);
  } catch (err) {
    showToast(`Cancel failed: ${err.message}`, 'error');
  }
}

function wireDropTarget(element, scrim = null) {
  let depth = 0;
  element.addEventListener('dragenter', (evt) => {
    evt.preventDefault();
    depth += 1;
    element.classList.add('dragover');
    if (scrim) scrim.classList.remove('hidden');
  });
  element.addEventListener('dragover', (evt) => {
    evt.preventDefault();
  });
  element.addEventListener('dragleave', (evt) => {
    evt.preventDefault();
    depth = Math.max(0, depth - 1);
    if (depth === 0) {
      element.classList.remove('dragover');
      if (scrim) scrim.classList.add('hidden');
    }
  });
  element.addEventListener('drop', (evt) => {
    evt.preventDefault();
    depth = 0;
    element.classList.remove('dragover');
    if (scrim) scrim.classList.add('hidden');
    const files = Array.from(evt.dataTransfer.files || []);
    files.forEach((f) => uploadRegionFile(f, 'overlay'));
  });
}

function bindDom() {
  const ids = [
    'workspace', 'panel-right', 'btn-toggle-diag',
    'meta-filename', 'meta-tags', 'filter-t-min', 'filter-t-max', 'filter-pi-min', 'filter-pi-max',
    'btn-apply-filters', 'btn-reset-filters', 'disp-stretch', 'disp-clip', 'disp-cmap', 'disp-bin',
    'bin-clamped-badge', 'disp-smooth', 'btn-center-src', 'btn-reset-view', 'btn-centroid-snap',
    'target-src', 'target-bkg', 'mode-include', 'mode-exclude', 'draw-hint-inline',
    'src-count', 'bkg-count', 'src-lock-pill', 'bkg-lock-pill', 'btn-unlock-src', 'btn-unlock-bkg',
    'src-shape-list', 'bkg-shape-list', 'editor-kind-badge', 'shape-editor-empty',
    'shape-editor-body', 'arm-count', 'toggle-arm-apply', 'toggle-arm-visible', 'btn-upload-arm',
    'input-arm-file', 'overlay-count', 'btn-browse-reg', 'btn-upload-overlay',
    'input-overlay-file', 'overlay-dropzone', 'overlay-list', 'canvas-wrap', 'main-canvas',
    'canvas-banner', 'drop-scrim', 'status-xy', 'status-wcs', 'status-counts', 'status-grid',
    'status-mode', 'warnings-container', 'summary-alpha-mode', 'stat-nsrc', 'stat-nbkg',
    'stat-alpha', 'stat-nnet', 'stat-sig', 'stat-exp', 'stat-sig-note', 'lc-binsize', 'lc-readout',
    'chart-lc', 'pi-nbins', 'pi-logy', 'pi-readout', 'chart-pi', 'radial-title', 'radial-show-psf',
    'radial-psf-label', 'radial-readout', 'chart-radial', 'export-regfile', 'export-bkregfile',
    'export-coord-sys', 'save-state-pill', 'btn-save', 'btn-complete', 'btn-cancel',
    'browse-dialog', 'browse-close-x', 'browse-up-btn', 'browse-current-dir', 'browse-error',
    'browse-entries', 'confirm-canonicalize-dialog', 'toast-container',
  ];
  for (const id of ids) {
    const camel = id.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
    dom[camel] = document.getElementById(id);
  }
  dom.canonDialog = dom.confirmCanonicalizeDialog;
}

function bindToolbarEvents() {
  dom.btnApplyFilters.addEventListener('click', applyFilters);
  dom.btnResetFilters.addEventListener('click', resetFilters);
  dom.btnCenterSrc.addEventListener('click', centerOnSource);
  dom.btnResetView.addEventListener('click', resetView);
  dom.btnCentroidSnap.addEventListener('click', runCentroidSnap);
  dom.btnToggleDiag.addEventListener('click', () => toggleDiagnosticsPanel());

  for (const [node, key] of [
    [dom.dispStretch, 'stretch'],
    [dom.dispClip, 'clip'],
    [dom.dispCmap, 'cmap'],
  ]) {
    node.addEventListener('change', () => {
      state.display[key] = node.value;
      renderImageOffscreen();
      renderMainCanvas();
    });
  }
  dom.dispSmooth.addEventListener('change', () => {
    state.display.smooth = Number(dom.dispSmooth.value) || 0;
    renderImageOffscreen();
    renderMainCanvas();
  });
  dom.dispBin.addEventListener('change', () => {
    state.display.binFactor = dom.dispBin.value;
    fetchViewportImage();
  });
}

function bindLayerAndOverlayEvents() {
  document.querySelectorAll('.tool-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tool.active = btn.dataset.tool;
      state.interaction.polyDraft = [];
      syncToolButtons();
      renderMainCanvas();
    });
  });
  [dom.targetSrc, dom.targetBkg].forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tool.targetLayer = btn.dataset.target;
      syncToolButtons();
    });
  });
  [dom.modeInclude, dom.modeExclude].forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tool.drawInclude = btn.dataset.include === 'true';
      syncToolButtons();
    });
  });

  dom.btnUnlockSrc.addEventListener('click', () => openCanonicalizeDialog('unlock'));
  dom.btnUnlockBkg.addEventListener('click', () => openCanonicalizeDialog('unlock'));

  dom.toggleArmApply.addEventListener('change', () => {
    state.arm.apply = dom.toggleArmApply.checked;
    markDirty();
    schedulePreviewFetch();
  });
  dom.toggleArmVisible.addEventListener('change', () => {
    state.arm.visible = dom.toggleArmVisible.checked;
    state.overlays.staticVersion += 1;
    renderMainCanvas();
  });
  dom.btnUploadArm.addEventListener('click', () => dom.inputArmFile.click());
  dom.inputArmFile.addEventListener('change', () => {
    if (dom.inputArmFile.files[0]) uploadRegionFile(dom.inputArmFile.files[0], 'arm');
    dom.inputArmFile.value = '';
  });

  dom.btnBrowseReg.addEventListener('click', () => openBrowseDialog(state.browse.dir));
  dom.browseCloseX.addEventListener('click', () => dom.browseDialog.close('close'));
  dom.browseUpBtn.addEventListener('click', () => {
    if (state.browse.parent) openBrowseDialog(state.browse.parent);
  });
  dom.browseDialog.addEventListener('close', () => {
    dom.browseDialog.returnValue = '';
  });

  dom.btnUploadOverlay.addEventListener('click', () => dom.inputOverlayFile.click());
  dom.inputOverlayFile.addEventListener('change', () => {
    Array.from(dom.inputOverlayFile.files || []).forEach((f) => uploadRegionFile(f, 'overlay'));
    dom.inputOverlayFile.value = '';
  });
  wireDropTarget(dom.overlayDropzone);
  wireDropTarget(dom.canvasWrap, dom.dropScrim);
}

function bindCanvasEvents() {
  dom.mainCanvas.addEventListener('pointerdown', handleCanvasPointerDown);
  dom.mainCanvas.addEventListener('pointermove', handleCanvasPointerMove);
  dom.mainCanvas.addEventListener('pointerup', handleCanvasPointerUp);
  dom.mainCanvas.addEventListener('pointercancel', handleCanvasPointerUp);
  dom.mainCanvas.addEventListener('wheel', handleCanvasWheel, { passive: false });
  dom.mainCanvas.addEventListener('dblclick', () => {
    if (state.tool.active === 'polygon') finishPolygonDraft();
  });
}

function bindChartEvents() {
  dom.lcBinsize.addEventListener('change', () => schedulePreviewFetch());
  dom.piNbins.addEventListener('change', () => schedulePreviewFetch());
  dom.piLogy.addEventListener('change', () => drawPISpectrumChart());
  dom.radialShowPsf.addEventListener('change', () => schedulePreviewFetch());

  wireChartHover(dom.chartLc, {
    metaKey: 'lc',
    hoverField: 'lcHoverIdx',
    readoutEl: dom.lcReadout,
    defaultText: 'GTI-overlap exposure corrected',
    draw: drawLightCurveChart,
    format: (meta, xVal) => {
      const idx = findNearestIndex(meta.lc.t_centers, xVal);
      const rate = meta.useNet ? meta.lc.net_rate[idx] : meta.lc.src_rate[idx];
      const rateErr = meta.useNet ? meta.lc.net_rate_err[idx] : meta.lc.src_rate_err[idx];
      const exp = meta.lc.exposure[idx];
      const rateStr = rate === null ? 'gap' : `${fmtNum(rate, 3)}±${fmtNum(rateErr, 3)}`;
      return {
        idx,
        text: `t=${fmtNum(meta.lc.t_centers[idx], 1)}s  rate=${rateStr}  exp=${fmtNum(exp, 1)}s`,
      };
    },
  });

  wireChartHover(dom.chartPi, {
    metaKey: 'pi',
    hoverField: 'piHoverIdx',
    readoutEl: dom.piReadout,
    defaultText: 'Source and scaled background counts',
    draw: drawPISpectrumChart,
    format: (meta, xVal) => {
      const idx = findNearestIndex(meta.spec.pi_centers, xVal);
      const bkgScaled = meta.spec.bkg_scaled[idx];
      return {
        idx,
        text:
          `PI=${fmtNum(meta.spec.pi_centers[idx], 0)}  ` +
          `src=${meta.spec.src_counts[idx]}  ` +
          `bkg=${bkgScaled === null ? 'n/a' : fmtNum(bkgScaled, 2)}`,
      };
    },
  });

  wireChartHover(dom.chartRadial, {
    metaKey: 'radial',
    hoverField: 'radialHoverIdx',
    readoutEl: dom.radialReadout,
    defaultText: 'Computed from raw filtered events',
    draw: drawRadialChart,
    format: (meta, xVal) => {
      const idx = findNearestIndex(meta.rad.r_centers, xVal);
      const density = meta.rad.density[idx];
      return {
        idx,
        text:
          `r=${fmtNum(meta.rad.r_centers[idx], 1)}${meta.rad.r_unit}  ` +
          `SB=${density === null ? 'n/a' : density.toExponential(2)}  ` +
          `cts=${meta.rad.counts[idx]}`,
      };
    },
  });
}

function bindSessionEvents() {
  dom.btnSave.addEventListener('click', () => performSave({ complete: false }));
  dom.btnComplete.addEventListener('click', () => performSave({ complete: true }));
  dom.btnCancel.addEventListener('click', performCancel);
  [dom.exportRegfile, dom.exportBkregfile, dom.exportCoordSys].forEach((ctrl) => {
    ctrl.addEventListener('change', () => markDirty());
  });

  dom.canonDialog.addEventListener('close', () => {
    const decision = dom.canonDialog.returnValue;
    dom.canonDialog.returnValue = '';
    const action = state.editor.pendingAction;
    state.editor.pendingAction = null;
    if (decision !== 'confirm') return;
    state.regions.canonicalizeConfirmed = true;
    state.regions.srcInterleavedLocked = false;
    state.regions.bkgInterleavedLocked = false;
    state.regions.srcShapes = [
      ...state.regions.srcShapes.filter((s) => s.include),
      ...state.regions.srcShapes.filter((s) => !s.include),
    ];
    state.regions.bkgShapes = [
      ...state.regions.bkgShapes.filter((s) => s.include),
      ...state.regions.bkgShapes.filter((s) => !s.include),
    ];
    markDirty();
    renderLayersAndEditor();
    renderWarnings((state.preview && state.preview.warnings) || []);
    renderMainCanvas();
    schedulePreviewFetch();
    if (action === 'save') performSave({ complete: false, confirmCanonicalize: true });
    else if (action === 'complete') performSave({ complete: true, confirmCanonicalize: true });
    else showToast('Interleaved order converted to canonical order for editing.', 'warn');
  });
}

function bindKeyboardAndWindowEvents() {
  window.addEventListener('keydown', (evt) => {
    if ((dom.browseDialog && dom.browseDialog.open) || (dom.canonDialog && dom.canonDialog.open)) {
      return;
    }
    const tag = (evt.target && evt.target.tagName) || '';
    const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
    if (evt.code === 'Space' && !inInput && tag !== 'BUTTON') {
      evt.preventDefault();
      state.tool.spaceDown = true;
      syncToolButtons();
    } else if (evt.key === 'Escape') {
      if (state.tool.active === 'polygon' && state.interaction.polyDraft.length > 0) {
        state.interaction.polyDraft = [];
      } else if (dom.workspace.classList.contains('diag-open')) {
        toggleDiagnosticsPanel(false);
      } else {
        state.tool.active = 'select';
      }
      syncToolButtons();
      renderMainCanvas();
    } else if (evt.key === 'Enter' && state.tool.active === 'polygon' && !inInput) {
      finishPolygonDraft();
    } else if ((evt.key === 'Delete' || evt.key === 'Backspace') && !inInput) {
      const sel = findSelectedShape();
      if (sel && !isLayerLocked(sel.layer)) {
        deleteShape(sel.layer, sel.idx);
      }
    }
  });

  window.addEventListener('keyup', (evt) => {
    if (evt.code === 'Space') {
      state.tool.spaceDown = false;
      syncToolButtons();
    }
  });

  window.addEventListener('blur', () => {
    state.tool.spaceDown = false;
    if (state.interaction.drag && state.interaction.drag.mode === 'pan') {
      state.interaction.drag = null;
    }
    syncToolButtons();
  });

  if (typeof ResizeObserver === 'function') {
    const ro = new ResizeObserver(() => handleResize());
    ro.observe(dom.canvasWrap);
  }
  window.addEventListener('resize', handleResize);
}

async function init() {
  bindDom();
  loadThemeColors();
  configureCharts({ onOpenCanonicalize: openCanonicalizeDialog });
  configureEditor({ scheduleImageFetch, schedulePreviewFetch, renderWarnings });
  bindToolbarEvents();
  bindLayerAndOverlayEvents();
  bindCanvasEvents();
  bindChartEvents();
  bindSessionEvents();
  bindKeyboardAndWindowEvents();
  handleResize();

  try {
    const meta = await apiFetch('/api/meta');
    state.meta = meta;
    startHeartbeat(meta.idle_timeout);
    dom.metaFilename.textContent = meta.filename;
    dom.metaFilename.title = meta.file;
    dom.metaTags.textContent = [meta.instrument, meta.datamode, `${meta.n_events} evts`]
      .filter(Boolean)
      .join(' · ');

    state.regions.srcShapes = ((meta.src_regions && meta.src_regions.shapes) || []).map(wrapShape);
    state.regions.bkgShapes = ((meta.bkg_regions && meta.bkg_regions.shapes) || []).map(wrapShape);
    state.regions.srcInterleavedLocked = Boolean(meta.src_interleaved_locked);
    state.regions.bkgInterleavedLocked = Boolean(meta.bkg_interleaved_locked);
    state.arm.available = Boolean(meta.arm_available);
    state.arm.apply = Boolean(meta.arm);
    state.arm.regions = meta.arm_regions;
    state.session.savedOnce = Boolean(meta.last_saved && meta.last_saved.saved);

    const palette = theme.overlayPalette;
    state.overlays.items = (meta.overlays || []).map((ov, idx) => ({
      ...ov,
      visible: true,
      defaultColor: safeColor(ov.color, palette[idx % palette.length]),
    }));

    dom.exportRegfile.value = meta.regfile || '';
    dom.exportBkregfile.value = meta.bkregfile || '';
    dom.exportCoordSys.value = meta.coord_sys || 'physical';
    if (!meta.has_wcs) {
      Array.from(dom.exportCoordSys.options).forEach((opt) => {
        if (opt.value !== 'physical') opt.disabled = true;
      });
      dom.exportCoordSys.value = 'physical';
    }

    dom.statusMode.textContent = meta.is_wt ? 'WT 1-D' : '2-D Imaging';
    dom.filterTMin.placeholder = meta.time_bounds ? meta.time_bounds[0].toFixed(0) : 'min';
    dom.filterTMax.placeholder = meta.time_bounds ? meta.time_bounds[1].toFixed(0) : 'max';
    dom.filterPiMin.placeholder = meta.pi_bounds ? String(meta.pi_bounds[0]) : 'min';
    dom.filterPiMax.placeholder = meta.pi_bounds ? String(meta.pi_bounds[1]) : 'max';

    const [x0, x1] = meta.x_bounds;
    const [y0, y1] = meta.y_bounds;
    fitViewBox(x0, x1, y0, y1);
    updateSavePill();
    syncToolButtons();
    renderLayersAndEditor();
    renderWarnings([]);
    await Promise.all([fetchViewportImage(), fetchPreviewDiagnostics()]);
  } catch (err) {
    dom.metaFilename.textContent = 'Initialization failed';
    showToast(err.message, 'error', 10000);
    dom.canvasBanner.textContent = err.message;
    dom.canvasBanner.classList.remove('hidden');
  }
}

document.addEventListener('DOMContentLoaded', init);
