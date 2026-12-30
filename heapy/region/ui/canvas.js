import {
  boxWorldCorners,
  formatDMS,
  formatHMS,
  getShapeHandles,
  isLayerLocked,
  physToCanvas,
  physicalToWCS,
  pixelsPerPhys,
  shapeCenter,
  shapeRadiusHint,
} from './geometry.js';
import {
  DEG_TO_RAD,
  clamp,
  dom,
  safeColor,
  state,
  theme,
} from './state.js';

let imageCanvas = null;
let overlayCanvas = null;

function getImageCanvas() {
  if (!imageCanvas) imageCanvas = document.createElement('canvas');
  return imageCanvas;
}

function getOverlayCanvas() {
  if (!overlayCanvas) overlayCanvas = document.createElement('canvas');
  return overlayCanvas;
}

function buildColormapLUT(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i += 1) {
    const norm = i / 255;
    let seg = 0;
    while (seg < stops.length - 2 && norm > stops[seg + 1][0]) seg += 1;
    const [t0, r0, g0, b0] = stops[seg];
    const [t1, r1, g1, b1] = stops[seg + 1];
    const frac = t1 > t0 ? (norm - t0) / (t1 - t0) : 0;
    lut[i * 3] = Math.round(r0 + (r1 - r0) * frac);
    lut[i * 3 + 1] = Math.round(g0 + (g1 - g0) * frac);
    lut[i * 3 + 2] = Math.round(b0 + (b1 - b0) * frac);
  }
  return lut;
}

const COLORMAPS = {
  inferno: buildColormapLUT([
    [0.0, 0, 0, 4],
    [0.2, 40, 11, 84],
    [0.4, 101, 21, 110],
    [0.58, 159, 42, 99],
    [0.75, 212, 72, 66],
    [0.9, 245, 125, 21],
    [1.0, 252, 255, 164],
  ]),
  viridis: buildColormapLUT([
    [0.0, 68, 1, 84],
    [0.25, 59, 82, 139],
    [0.5, 33, 145, 140],
    [0.75, 94, 201, 98],
    [1.0, 253, 231, 37],
  ]),
  gray: buildColormapLUT([
    [0.0, 0, 0, 0],
    [1.0, 255, 255, 255],
  ]),
  jet: buildColormapLUT([
    [0.0, 0, 0, 131],
    [0.125, 0, 60, 170],
    [0.375, 5, 255, 255],
    [0.625, 255, 255, 0],
    [0.875, 250, 0, 0],
    [1.0, 128, 0, 0],
  ]),
};

export function gaussianSmooth2D(src, nx, ny, sigma) {
  if (sigma <= 0) return src;
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kernel = new Float32Array(radius * 2 + 1);
  let ksum = 0;
  for (let i = -radius; i <= radius; i += 1) {
    const w = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = w;
    ksum += w;
  }
  for (let i = 0; i < kernel.length; i += 1) kernel[i] /= ksum;

  const horizPass = new Float32Array(nx * ny);
  for (let y = 0; y < ny; y += 1) {
    const rowOff = y * nx;
    for (let x = 0; x < nx; x += 1) {
      let acc = 0;
      for (let offset = -radius; offset <= radius; offset += 1) {
        const sx = clamp(x + offset, 0, nx - 1);
        acc += src[rowOff + sx] * kernel[offset + radius];
      }
      horizPass[rowOff + x] = acc;
    }
  }
  const dst = new Float32Array(nx * ny);
  for (let y = 0; y < ny; y += 1) {
    for (let x = 0; x < nx; x += 1) {
      let acc = 0;
      for (let offset = -radius; offset <= radius; offset += 1) {
        const sy = clamp(y + offset, 0, ny - 1);
        acc += horizPass[sy * nx + x] * kernel[offset + radius];
      }
      dst[y * nx + x] = acc;
    }
  }
  return dst;
}

export function computeClipBounds(data, clipMode) {
  const count = data.length;
  if (count === 0) return [0, 1];
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < count; i += 1) {
    const sampleVal = data[i];
    if (sampleVal < minVal) minVal = sampleVal;
    if (sampleVal > maxVal) maxVal = sampleVal;
  }
  if (!Number.isFinite(maxVal) || maxVal <= minVal) {
    return [0, Math.max(1, minVal + 1)];
  }
  if (clipMode === 'minmax') return [minVal, maxVal];

  const step = Math.max(1, Math.floor(count / 20000));
  const samples = [];
  const positive = [];
  for (let i = 0; i < count; i += step) {
    const sampleVal = data[i];
    if (Number.isFinite(sampleVal)) {
      samples.push(sampleVal);
      if (sampleVal > 0) positive.push(sampleVal);
    }
  }
  samples.sort((a, b) => a - b);

  // Adaptive sparse-image clipping avoids collapsing to [0, 0] on X-ray event maps
  if (clipMode === 'adaptive' || clipMode === 'zscale') {
    const pool =
      samples.length > 0 && samples[Math.floor(samples.length * 0.9)] === 0 && positive.length > 10
        ? positive.sort((a, b) => a - b)
        : samples;
    const poolLen = pool.length;
    if (poolLen < 4) return [minVal, maxVal];
    const loIdx = Math.floor(0.1 * poolLen);
    const hiIdx = Math.floor(0.9 * poolLen);
    const median = pool[Math.floor(0.5 * poolLen)];
    const x0 = 0.5 * poolLen;
    const slope = (pool[hiIdx] - pool[loIdx]) / Math.max(1, hiIdx - loIdx);
    const contrast = 0.25;
    let z1 = median + (slope / contrast) * (0 - x0);
    let z2 = median + (slope / contrast) * (poolLen - 1 - x0);
    z1 = Math.max(minVal, z1);
    z2 = Math.min(maxVal, z2);
    if (z2 <= z1) {
      const pHi = pool[Math.min(poolLen - 1, Math.floor(0.99 * poolLen))];
      return [minVal, pHi > minVal ? pHi : maxVal];
    }
    return [z1, z2];
  }

  const pct = Number(clipMode) / 100;
  let hi = samples[Math.min(samples.length - 1, Math.floor(pct * (samples.length - 1)))];
  if (hi <= minVal && positive.length > 0) {
    positive.sort((a, b) => a - b);
    hi = positive[Math.min(positive.length - 1, Math.floor(pct * (positive.length - 1)))];
  }
  return [minVal, hi > minVal ? hi : maxVal];
}

export function applyStretch(normVal, stretch) {
  const clamped = clamp(normVal, 0, 1);
  if (stretch === 'sqrt') return Math.sqrt(clamped);
  if (stretch === 'log') return Math.log10(1 + 1000 * clamped) / Math.log10(1001);
  if (stretch === 'asinh') return Math.asinh(10 * clamped) / Math.asinh(10);
  return clamped;
}

export function renderImageOffscreen() {
  const img = state.image;
  if (!img) return;
  const { nx, ny, counts } = img;
  const smoothed = gaussianSmooth2D(counts, nx, ny, state.display.smooth);
  const [vmin, vmax] = computeClipBounds(smoothed, state.display.clip);
  const span = vmax > vmin ? vmax - vmin : 1;
  const lut = COLORMAPS[state.display.cmap] || COLORMAPS.inferno;

  const canvas = getImageCanvas();
  canvas.width = nx;
  canvas.height = ny;
  const ctx = canvas.getContext('2d');
  const imageData = ctx.createImageData(nx, ny);
  const rgba = imageData.data;

  for (let rowImg = 0; rowImg < ny; rowImg += 1) {
    const srcRow = ny - 1 - rowImg;
    const srcOff = srcRow * nx;
    const dstOff = rowImg * nx * 4;
    for (let col = 0; col < nx; col += 1) {
      const rawNorm = (smoothed[srcOff + col] - vmin) / span;
      const stretched = applyStretch(rawNorm, state.display.stretch);
      const lutIdx = clamp(Math.round(stretched * 255), 0, 255) * 3;
      const rgbaOff = dstOff + col * 4;
      rgba[rgbaOff] = lut[lutIdx];
      rgba[rgbaOff + 1] = lut[lutIdx + 1];
      rgba[rgbaOff + 2] = lut[lutIdx + 2];
      rgba[rgbaOff + 3] = 255;
    }
  }
  ctx.putImageData(imageData, 0, 0);
}

function traceShapePath(ctx, shape) {
  const params = shape.params;
  if (shape.kind === 'circle') {
    const [cx, cy] = physToCanvas(params[0], params[1]);
    const radius = params[2] * pixelsPerPhys();
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(0.5, radius), 0, Math.PI * 2);
  } else if (shape.kind === 'annulus') {
    const [cx, cy] = physToCanvas(params[0], params[1]);
    const pxScale = pixelsPerPhys();
    ctx.beginPath();
    ctx.arc(cx, cy, Math.max(0.5, params[3] * pxScale), 0, Math.PI * 2);
    ctx.moveTo(cx + Math.max(0.5, params[2] * pxScale), cy);
    ctx.arc(cx, cy, Math.max(0.5, params[2] * pxScale), 0, Math.PI * 2, true);
  } else if (shape.kind === 'ellipse') {
    const [cx, cy] = physToCanvas(params[0], params[1]);
    const pxScale = pixelsPerPhys();
    ctx.beginPath();
    ctx.ellipse(
      cx,
      cy,
      Math.max(0.5, params[2] * pxScale),
      Math.max(0.5, params[3] * pxScale),
      -params[4] * DEG_TO_RAD,
      0,
      Math.PI * 2
    );
  } else if (shape.kind === 'box') {
    const corners = boxWorldCorners(params);
    ctx.beginPath();
    corners.forEach(([wx, wy], idx) => {
      const [rx, ry] = physToCanvas(wx, wy);
      if (idx === 0) ctx.moveTo(rx, ry);
      else ctx.lineTo(rx, ry);
    });
    ctx.closePath();
  } else if (shape.kind === 'polygon' && params.length >= 6) {
    ctx.beginPath();
    for (let i = 0; i < params.length; i += 2) {
      const [vx, vy] = physToCanvas(params[i], params[i + 1]);
      if (i === 0) ctx.moveTo(vx, vy);
      else ctx.lineTo(vx, vy);
    }
    ctx.closePath();
  }
}

function getStaticOverlayCacheKey() {
  const view = state.view;
  return [
    view.w,
    view.h,
    view.dpr,
    view.x0.toFixed(4),
    view.y0.toFixed(4),
    view.x1.toFixed(4),
    view.y1.toFixed(4),
    state.overlays.staticVersion,
    state.arm.visible ? 1 : 0,
  ].join('|');
}

function renderStaticOverlaysOffscreen() {
  const key = getStaticOverlayCacheKey();
  if (key === state.overlays.cacheKey) return;
  state.overlays.cacheKey = key;

  const { w, h, dpr } = state.view;
  const canvas = getOverlayCanvas();
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (state.arm.visible && state.arm.regions && state.arm.regions.shapes) {
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
    ctx.fillStyle = 'rgba(245, 158, 11, 0.08)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    for (const shape of state.arm.regions.shapes) {
      traceShapePath(ctx, shape);
      ctx.fill('evenodd');
      ctx.stroke();
    }
    ctx.restore();
  }

  const fallbackColor = theme.overlayPalette[0];
  for (const ov of state.overlays.items) {
    if (!ov.visible || !ov.regions || !ov.regions.shapes) continue;
    const baseColor = safeColor(ov.color, ov.defaultColor || fallbackColor);
    for (const shape of ov.regions.shapes) {
      const stroke = safeColor(shape.color, baseColor);
      ctx.save();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.4;
      ctx.setLineDash(shape.include === false ? [5, 4] : [6, 3]);
      traceShapePath(ctx, shape);
      ctx.stroke();
      if (shape.label) {
        const [cx, cy] = shapeCenter(shape);
        const [sx, sy] = physToCanvas(cx, cy);
        const rPx = shapeRadiusHint(shape) * pixelsPerPhys();
        ctx.setLineDash([]);
        ctx.font = `11px ${theme.fontMono}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = 'rgba(10, 12, 16, 0.78)';
        const metrics = ctx.measureText(shape.label);
        const lx = sx + Math.min(rPx * 0.7, 26) + 3;
        const ly = sy - Math.min(rPx * 0.35, 12);
        ctx.fillRect(lx - 2, ly - 13, metrics.width + 4, 14);
        ctx.fillStyle = stroke;
        ctx.fillText(shape.label, lx, ly);
      }
      ctx.restore();
    }
  }
}

function drawActiveShape(ctx, shape, layer, isSelected) {
  const layerColor = layer === 'src' ? theme.srcColor : theme.bkgColor;
  const stroke = shape.include ? safeColor(shape.color, layerColor) : theme.exclColor;
  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = isSelected ? 2.2 : 1.7;
  ctx.setLineDash(shape.include ? [] : [6, 4]);
  traceShapePath(ctx, shape);
  ctx.fillStyle = shape.include
    ? layer === 'src'
      ? 'rgba(54, 211, 153, 0.08)'
      : 'rgba(56, 189, 248, 0.08)'
    : 'rgba(248, 113, 113, 0.14)';
  ctx.fill(shape.kind === 'annulus' ? 'evenodd' : 'nonzero');
  ctx.stroke();

  if (shape.label) {
    const [cx, cy] = shapeCenter(shape);
    const [sx, sy] = physToCanvas(cx, cy);
    ctx.setLineDash([]);
    ctx.font = `bold 11px ${theme.fontMono}`;
    ctx.fillStyle = stroke;
    ctx.fillText(shape.label, sx + 6, sy - 6);
  }

  if (isSelected && !isLayerLocked(layer)) {
    drawSelectionHandles(ctx, shape, stroke);
  }
  ctx.restore();
}

function drawSelectionHandles(ctx, shape, stroke) {
  ctx.setLineDash([]);
  const handles = getShapeHandles(shape);
  const rotHandle = handles.find((h) => h.type === 'rotate');
  if (rotHandle) {
    const [cx, cy] = physToCanvas(shape.params[0], shape.params[1]);
    const [rx, ry] = physToCanvas(rotHandle.x, rotHandle.y);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(rx, ry);
    ctx.stroke();
  }
  for (const h of handles) {
    const [hx, hy] = physToCanvas(h.x, h.y);
    ctx.beginPath();
    if (h.type === 'edge_mid') {
      ctx.arc(hx, hy, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = theme.bgApp;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    } else if (h.type === 'rotate') {
      ctx.arc(hx, hy, 4.8, 0, Math.PI * 2);
      ctx.fillStyle = theme.warnText;
      ctx.fill();
      ctx.strokeStyle = theme.bgApp;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    } else {
      ctx.rect(hx - 4, hy - 4, 8, 8);
      ctx.fillStyle = theme.textOnPrimary;
      ctx.fill();
      ctx.strokeStyle = theme.bgApp;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }
}

function drawPolygonDraft(ctx) {
  const { polyDraft, hoverCursor } = state.interaction;
  if (state.tool.active !== 'polygon' || polyDraft.length === 0) return;

  ctx.save();
  ctx.strokeStyle = state.tool.drawInclude
    ? state.tool.targetLayer === 'src'
      ? theme.srcColor
      : theme.bkgColor
    : theme.exclColor;
  ctx.lineWidth = 1.6;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  polyDraft.forEach(([px, py], idx) => {
    const [cx, cy] = physToCanvas(px, py);
    if (idx === 0) ctx.moveTo(cx, cy);
    else ctx.lineTo(cx, cy);
  });
  if (hoverCursor) {
    ctx.lineTo(hoverCursor.cx, hoverCursor.cy);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  for (const [px, py] of polyDraft) {
    const [cx, cy] = physToCanvas(px, py);
    ctx.beginPath();
    ctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = theme.textOnPrimary;
    ctx.fill();
  }
  ctx.restore();
}

export function renderMainCanvas() {
  const canvas = dom.mainCanvas;
  const { w, h, dpr } = state.view;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = theme.bgCanvas;
  ctx.fillRect(0, 0, w, h);

  if (state.image) {
    const [left, top] = physToCanvas(state.image.x0, state.image.y1);
    const [right, bottom] = physToCanvas(state.image.x1, state.image.y0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(
      getImageCanvas(),
      0,
      0,
      state.image.nx,
      state.image.ny,
      left,
      top,
      right - left,
      bottom - top
    );
  }

  renderStaticOverlaysOffscreen();
  const ovCanvas = getOverlayCanvas();
  ctx.drawImage(ovCanvas, 0, 0, ovCanvas.width, ovCanvas.height, 0, 0, w, h);

  const selected = state.interaction.selected;
  for (const shape of state.regions.bkgShapes) {
    const isSel = Boolean(selected && selected.layer === 'bkg' && selected.uid === shape._uid);
    drawActiveShape(ctx, shape, 'bkg', isSel);
  }
  for (const shape of state.regions.srcShapes) {
    const isSel = Boolean(selected && selected.layer === 'src' && selected.uid === shape._uid);
    drawActiveShape(ctx, shape, 'src', isSel);
  }

  drawPolygonDraft(ctx);
}

export function updateStatusBarCursor(px, py) {
  dom.statusXy.textContent = `X: ${px.toFixed(2)}  Y: ${py.toFixed(2)}`;
  const sky = physicalToWCS(px, py);
  if (sky) {
    const decSign = sky.dec >= 0 ? '+' : '';
    dom.statusWcs.textContent =
      `RA: ${sky.ra.toFixed(5)}° (${formatHMS(sky.ra)})  ` +
      `Dec: ${decSign}${sky.dec.toFixed(5)}° (${formatDMS(sky.dec)})`;
  } else {
    dom.statusWcs.textContent = 'RA/Dec: n/a (no WCS)';
  }
  const img = state.image;
  if (img) {
    const col = Math.floor(((px - img.x0) / (img.x1 - img.x0)) * img.nx);
    const row = Math.floor(((py - img.y0) / (img.y1 - img.y0)) * img.ny);
    if (col >= 0 && col < img.nx && row >= 0 && row < img.ny) {
      dom.statusCounts.textContent = `Counts: ${img.counts[row * img.nx + col].toFixed(0)}`;
    } else {
      dom.statusCounts.textContent = 'Counts: —';
    }
  }
}
