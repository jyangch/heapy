import {
  DEG_TO_RAD,
  HANDLE_HIT_PX,
  RAD_TO_ARCSEC,
  RAD_TO_DEG,
  clamp,
  state,
} from './state.js';

export function physToCanvas(px, py) {
  const { x0, x1, y0, y1, w, h } = state.view;
  const cx = ((px - x0) / (x1 - x0)) * w;
  const cy = ((y1 - py) / (y1 - y0)) * h;
  return [cx, cy];
}

export function canvasToPhys(cx, cy) {
  const { x0, x1, y0, y1, w, h } = state.view;
  const px = x0 + (cx / w) * (x1 - x0);
  const py = y1 - (cy / h) * (y1 - y0);
  return [px, py];
}

export function pixelsPerPhys() {
  return state.view.w / (state.view.x1 - state.view.x0);
}

export function fitViewBox(x0, x1, y0, y1) {
  const w = Math.max(1, state.view.w);
  const h = Math.max(1, state.view.h);
  const cx = 0.5 * (x0 + x1);
  const cy = 0.5 * (y0 + y1);
  let spanX = Math.max(1, x1 - x0);
  let spanY = Math.max(1, y1 - y0);
  const aspect = w / h;
  if (spanX / spanY > aspect) {
    spanY = spanX / aspect;
  } else {
    spanX = spanY * aspect;
  }
  state.view.x0 = cx - 0.5 * spanX;
  state.view.x1 = cx + 0.5 * spanX;
  state.view.y0 = cy - 0.5 * spanY;
  state.view.y1 = cy + 0.5 * spanY;
}

export function rotateLocalToWorld(lx, ly, angleDeg) {
  const rad = angleDeg * DEG_TO_RAD;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return [lx * cos - ly * sin, lx * sin + ly * cos];
}

export function rotateWorldToLocal(dx, dy, angleDeg) {
  const rad = angleDeg * DEG_TO_RAD;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return [dx * cos + dy * sin, -dx * sin + dy * cos];
}

export function physicalToWCS(px, py) {
  const wcs = state.meta && state.meta.wcs;
  if (!wcs || !wcs.is_celestial || !wcs.jacobian || !wcs.crpix || !wcs.crval) return null;
  const dx = px - wcs.crpix[0];
  const dy = py - wcs.crpix[1];
  const jac = wcs.jacobian;
  const eastRad = (jac[0][0] * dx + jac[0][1] * dy) / RAD_TO_ARCSEC;
  const northRad = (jac[1][0] * dx + jac[1][1] * dy) / RAD_TO_ARCSEC;
  const rho = Math.hypot(eastRad, northRad);
  const ra0 = wcs.crval[0] * DEG_TO_RAD;
  const dec0 = wcs.crval[1] * DEG_TO_RAD;
  if (rho < 1e-12) {
    return { ra: ((wcs.crval[0] % 360) + 360) % 360, dec: wcs.crval[1] };
  }
  const angDist = Math.atan(rho);
  const sinC = Math.sin(angDist);
  const cosC = Math.cos(angDist);
  const sinDec0 = Math.sin(dec0);
  const cosDec0 = Math.cos(dec0);
  const decRad = Math.asin(clamp(cosC * sinDec0 + (northRad * sinC * cosDec0) / rho, -1, 1));
  const raRad = ra0 + Math.atan2(eastRad * sinC, rho * cosDec0 * cosC - northRad * sinDec0 * sinC);
  const raDeg = ((raRad * RAD_TO_DEG) % 360 + 360) % 360;
  return { ra: raDeg, dec: decRad * RAD_TO_DEG };
}

export function formatHMS(raDeg) {
  const wrappedDeg = ((raDeg % 360) + 360) % 360;
  const totalCentiSec = Math.round(wrappedDeg * 240 * 100) % (24 * 3600 * 100);
  const hours = Math.floor(totalCentiSec / 360000);
  const minutes = Math.floor((totalCentiSec % 360000) / 6000);
  const seconds = (totalCentiSec % 6000) / 100;
  return (
    `${String(hours).padStart(2, '0')}:` +
    `${String(minutes).padStart(2, '0')}:` +
    `${seconds.toFixed(2).padStart(5, '0')}`
  );
}

export function formatDMS(decDeg) {
  const clamped = clamp(decDeg, -90, 90);
  const totalDeciSec = Math.round(Math.abs(clamped) * 3600 * 10);
  const sign = clamped < 0 && totalDeciSec > 0 ? '-' : '+';
  const degrees = Math.floor(totalDeciSec / 36000);
  const arcmin = Math.floor((totalDeciSec % 36000) / 600);
  const arcsec = (totalDeciSec % 600) / 10;
  return (
    `${sign}${String(degrees).padStart(2, '0')}:` +
    `${String(arcmin).padStart(2, '0')}:` +
    `${arcsec.toFixed(1).padStart(4, '0')}`
  );
}

export function pixelScaleArcsec() {
  const wcs = state.meta && state.meta.wcs;
  return wcs && wcs.is_celestial && wcs.pixel_scale_arcsec > 0 ? wcs.pixel_scale_arcsec : null;
}

export function wrapShape(raw) {
  return {
    _uid: state.regions.nextUid++,
    kind: raw.kind,
    params: raw.params.map(Number),
    include: raw.include !== false,
    label: raw.label || '',
    color: raw.color || '',
  };
}

export function serializeRegionSet(shapes, hasInterleavedOrder = false) {
  return {
    coord_sys: 'physical',
    has_interleaved_order: Boolean(hasInterleavedOrder),
    shapes: shapes.map((s) => ({
      kind: s.kind,
      params: s.params.map((v) => Number(v)),
      include: Boolean(s.include),
      label: s.label || '',
      color: s.color || '',
    })),
  };
}

export function getLayerShapes(layer) {
  return layer === 'src' ? state.regions.srcShapes : state.regions.bkgShapes;
}

export function isLayerLocked(layer) {
  return layer === 'src'
    ? state.regions.srcInterleavedLocked
    : state.regions.bkgInterleavedLocked;
}

export function findSelectedShape() {
  const selected = state.interaction.selected;
  if (!selected) return null;
  const list = getLayerShapes(selected.layer);
  const idx = list.findIndex((s) => s._uid === selected.uid);
  if (idx < 0) return null;
  return { layer: selected.layer, list, idx, shape: list[idx] };
}

export function summarizeShape(shape) {
  const params = shape.params;
  if (shape.kind === 'circle') {
    return `circle(${params[0].toFixed(1)}, ${params[1].toFixed(1)}, ${params[2].toFixed(1)})`;
  }
  if (shape.kind === 'annulus') {
    return (
      `annulus(${params[0].toFixed(1)}, ${params[1].toFixed(1)}, ` +
      `${params[2].toFixed(1)}, ${params[3].toFixed(1)})`
    );
  }
  if (shape.kind === 'ellipse') {
    return (
      `ellipse(${params[0].toFixed(1)}, ${params[1].toFixed(1)}, ` +
      `${params[2].toFixed(1)}, ${params[3].toFixed(1)}, ${params[4].toFixed(0)}°)`
    );
  }
  if (shape.kind === 'box') {
    return (
      `box(${params[0].toFixed(1)}, ${params[1].toFixed(1)}, ` +
      `${params[2].toFixed(1)}, ${params[3].toFixed(1)}, ${params[4].toFixed(0)}°)`
    );
  }
  return `polygon(${params.length / 2} pts)`;
}

export function shapeCenter(shape) {
  const params = shape.params;
  if (shape.kind === 'polygon' && params.length >= 2) {
    let sx = 0;
    let sy = 0;
    const nVerts = params.length / 2;
    for (let i = 0; i < params.length; i += 2) {
      sx += params[i];
      sy += params[i + 1];
    }
    return [sx / nVerts, sy / nVerts];
  }
  return [params[0], params[1]];
}

export function shapeRadiusHint(shape) {
  const params = shape.params;
  if (shape.kind === 'circle') return params[2];
  if (shape.kind === 'annulus') return params[3];
  if (shape.kind === 'ellipse') return Math.max(params[2], params[3]);
  if (shape.kind === 'box') return 0.5 * Math.hypot(params[2], params[3]);
  if (shape.kind === 'polygon' && params.length >= 6) {
    const [cx, cy] = shapeCenter(shape);
    let maxR = 10;
    for (let i = 0; i < params.length; i += 2) {
      maxR = Math.max(maxR, Math.hypot(params[i] - cx, params[i + 1] - cy));
    }
    return maxR;
  }
  return 20;
}

export function translateShape(shape, dx, dy) {
  const params = shape.params;
  if (shape.kind === 'polygon') {
    for (let i = 0; i < params.length; i += 2) {
      params[i] += dx;
      params[i + 1] += dy;
    }
  } else {
    params[0] += dx;
    params[1] += dy;
  }
}

export function boxWorldCorners(params) {
  const hw = 0.5 * params[2];
  const hh = 0.5 * params[3];
  const localCorners = [
    [-hw, -hh],
    [hw, -hh],
    [hw, hh],
    [-hw, hh],
  ];
  return localCorners.map(([lx, ly]) => {
    const [wx, wy] = rotateLocalToWorld(lx, ly, params[4]);
    return [params[0] + wx, params[1] + wy];
  });
}

export function createShapeFromDrag(kind, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  const minDim = Math.max(1, 2 / Math.max(0.05, pixelsPerPhys()));
  if (kind === 'circle') {
    return { kind: 'circle', params: [x0, y0, Math.max(dist, minDim)] };
  }
  if (kind === 'annulus') {
    const rOut = Math.max(dist, minDim * 2);
    return { kind: 'annulus', params: [x0, y0, Math.max(0.5, rOut * 0.5), rOut] };
  }
  if (kind === 'ellipse') {
    return {
      kind: 'ellipse',
      params: [
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        Math.max(Math.abs(dx) * 0.5, minDim),
        Math.max(Math.abs(dy) * 0.5, minDim),
        0,
      ],
    };
  }
  if (kind === 'box') {
    return {
      kind: 'box',
      params: [
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        Math.max(Math.abs(dx), minDim),
        Math.max(Math.abs(dy), minDim),
        0,
      ],
    };
  }
  return null;
}

export function getShapeHandles(shape) {
  const params = shape.params;
  const handles = [];
  if (shape.kind === 'circle') {
    handles.push({ type: 'radius', x: params[0] + params[2], y: params[1] });
  } else if (shape.kind === 'annulus') {
    handles.push({ type: 'r_in', x: params[0] + params[2], y: params[1] });
    handles.push({ type: 'r_out', x: params[0] - params[3], y: params[1] });
  } else if (shape.kind === 'ellipse') {
    const [rxX, rxY] = rotateLocalToWorld(params[2], 0, params[4]);
    const [ryX, ryY] = rotateLocalToWorld(0, params[3], params[4]);
    const knobDist = params[2] + 18 / Math.max(0.05, pixelsPerPhys());
    const [rotX, rotY] = rotateLocalToWorld(knobDist, 0, params[4]);
    handles.push({ type: 'rx', x: params[0] + rxX, y: params[1] + rxY });
    handles.push({ type: 'ry', x: params[0] + ryX, y: params[1] + ryY });
    handles.push({ type: 'rotate', x: params[0] + rotX, y: params[1] + rotY });
  } else if (shape.kind === 'box') {
    boxWorldCorners(params).forEach(([wx, wy], idx) => {
      handles.push({ type: 'box_corner', idx, x: wx, y: wy });
    });
    const knobDist = 0.5 * params[3] + 18 / Math.max(0.05, pixelsPerPhys());
    const [rotX, rotY] = rotateLocalToWorld(0, knobDist, params[4]);
    handles.push({ type: 'rotate', x: params[0] + rotX, y: params[1] + rotY });
  } else if (shape.kind === 'polygon' && params.length >= 6) {
    const nVerts = params.length / 2;
    for (let i = 0; i < nVerts; i += 1) {
      handles.push({ type: 'vertex', idx: i, x: params[i * 2], y: params[i * 2 + 1] });
    }
    for (let i = 0; i < nVerts; i += 1) {
      const j = (i + 1) % nVerts;
      handles.push({
        type: 'edge_mid',
        idx: i,
        x: 0.5 * (params[i * 2] + params[j * 2]),
        y: 0.5 * (params[i * 2 + 1] + params[j * 2 + 1]),
      });
    }
  }
  return handles;
}

export function pointInPolygon(px, py, params) {
  let inside = false;
  const nVerts = params.length / 2;
  for (let i = 0, j = nVerts - 1; i < nVerts; j = i, i += 1) {
    const xi = params[i * 2];
    const yi = params[i * 2 + 1];
    const xj = params[j * 2];
    const yj = params[j * 2 + 1];
    const intersect =
      (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-18) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function hitTestShape(shape, px, py) {
  const params = shape.params;
  const tolPhys = 6 / Math.max(0.05, pixelsPerPhys());
  if (shape.kind === 'circle') {
    return Math.hypot(px - params[0], py - params[1]) <= params[2] + tolPhys;
  }
  if (shape.kind === 'annulus') {
    const dist = Math.hypot(px - params[0], py - params[1]);
    return dist >= Math.max(0, params[2] - tolPhys) && dist <= params[3] + tolPhys;
  }
  if (shape.kind === 'ellipse') {
    const [lx, ly] = rotateWorldToLocal(px - params[0], py - params[1], params[4]);
    const rx = params[2] + tolPhys;
    const ry = params[3] + tolPhys;
    return (lx * lx) / (rx * rx) + (ly * ly) / (ry * ry) <= 1;
  }
  if (shape.kind === 'box') {
    const [lx, ly] = rotateWorldToLocal(px - params[0], py - params[1], params[4]);
    return Math.abs(lx) <= 0.5 * params[2] + tolPhys && Math.abs(ly) <= 0.5 * params[3] + tolPhys;
  }
  if (shape.kind === 'polygon' && params.length >= 6) {
    return pointInPolygon(px, py, params);
  }
  return false;
}

export function hitTestHandle(cx, cy) {
  const sel = findSelectedShape();
  if (!sel || isLayerLocked(sel.layer)) return null;
  const handles = getShapeHandles(sel.shape);
  for (const handle of handles) {
    const [hx, hy] = physToCanvas(handle.x, handle.y);
    if (Math.hypot(cx - hx, cy - hy) <= HANDLE_HIT_PX) {
      return { sel, handle };
    }
  }
  return null;
}
