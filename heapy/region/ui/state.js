export const RAD_TO_ARCSEC = 206264.80624709636;
export const DEG_TO_RAD = Math.PI / 180;
export const RAD_TO_DEG = 180 / Math.PI;
export const IMAGE_DEBOUNCE_MS = 120;
export const PREVIEW_DEBOUNCE_MS = 100;
export const HANDLE_HIT_PX = 8;
export const SAFE_COLOR_RE = /^(?:#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20})$/;

export const theme = {
  bgApp: '#0f1217',
  bgCanvas: '#090b0f',
  bgChart: '#10141b',
  textMain: '#e6ebf2',
  textMuted: '#9aa6b8',
  textDim: '#7f8ca0',
  textOnPrimary: '#ffffff',
  warnText: '#fde68a',
  srcColor: '#36d399',
  bkgColor: '#38bdf8',
  exclColor: '#f87171',
  armColor: '#f59e0b',
  chartAxis: '#262e3d',
  chartMarker: '#fbbf24',
  overlayPalette: ['#c084fc', '#fbbf24', '#60a5fa', '#fb7185', '#a3e635', '#2dd4bf'],
  fontMono: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
};

export const dom = {};

export const state = {
  meta: null,
  image: null,
  preview: null,
  view: { x0: 0.5, x1: 600.5, y0: 0.5, y1: 600.5, w: 600, h: 600, dpr: 1 },
  filters: { timeRange: null, piRange: null },
  display: { stretch: 'log', clip: 'adaptive', cmap: 'inferno', smooth: 0, binFactor: 'auto' },
  tool: { active: 'select', targetLayer: 'src', drawInclude: true, spaceDown: false },
  regions: {
    srcShapes: [],
    bkgShapes: [],
    srcInterleavedLocked: false,
    bkgInterleavedLocked: false,
    canonicalizeConfirmed: false,
    nextUid: 1,
  },
  arm: { available: false, apply: false, visible: true, regions: null, warnings: [] },
  overlays: { items: [], staticVersion: 1, cacheKey: '' },
  interaction: { selected: null, drag: null, polyDraft: [], hoverCursor: null },
  requests: {
    imageId: 0,
    latestImageAppliedId: 0,
    previewId: 0,
    latestPreviewAppliedId: 0,
    centroidId: 0,
    latestCentroidAppliedId: 0,
    convertId: 0,
    imageTimer: null,
    previewTimer: null,
    heartbeatTimer: null,
  },
  browse: { dir: null, parent: null, rootDir: null },
  editor: { units: 'physical', pendingAction: null },
  session: {
    savedOnce: false,
    dirty: false,
    editVersion: 0,
    completing: false,
    saveWaiting: false,
    finished: false,
  },
  charts: {
    lcHoverIdx: null,
    piHoverIdx: null,
    radialHoverIdx: null,
    meta: { lc: null, pi: null, radial: null },
  },
};

export function loadThemeColors() {
  const styles = window.getComputedStyle(document.documentElement);
  const readVar = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
  theme.bgApp = readVar('--bg-app', theme.bgApp);
  theme.bgCanvas = readVar('--bg-canvas', theme.bgCanvas);
  theme.bgChart = readVar('--bg-input', theme.bgChart);
  theme.textMain = readVar('--text-main', theme.textMain);
  theme.textMuted = readVar('--text-muted', theme.textMuted);
  theme.textDim = readVar('--text-dim', theme.textDim);
  theme.textOnPrimary = readVar('--text-on-primary', theme.textOnPrimary);
  theme.warnText = readVar('--warn-text', theme.warnText);
  theme.srcColor = readVar('--accent-src', theme.srcColor);
  theme.bkgColor = readVar('--accent-bkg', theme.bkgColor);
  theme.exclColor = readVar('--accent-excl', theme.exclColor);
  theme.armColor = readVar('--accent-arm', theme.armColor);
  theme.chartAxis = readVar('--chart-axis', theme.chartAxis);
  theme.chartMarker = readVar('--chart-marker', theme.chartMarker);
  theme.fontMono = readVar('--font-mono', theme.fontMono);
  theme.overlayPalette = [0, 1, 2, 3, 4, 5].map((idx) =>
    readVar(`--overlay-${idx}`, theme.overlayPalette[idx])
  );
}

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function clamp(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

export function fmtNum(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return Number(val).toFixed(digits);
}

export function safeColor(candidate, fallback) {
  if (typeof candidate === 'string' && SAFE_COLOR_RE.test(candidate.trim())) {
    return candidate.trim();
  }
  return fallback;
}

export function showToast(message, level = 'info', durationMs = 3800) {
  const toast = el('div', `toast ${level === 'info' ? '' : level}`.trim(), message);
  dom.toastContainer.appendChild(toast);
  window.setTimeout(() => {
    toast.remove();
  }, durationMs);
}

export function isSessionBusy() {
  return Boolean(state.session.finished || state.session.completing || state.session.saveWaiting);
}

export function updateSavePill() {
  if (state.session.dirty) {
    dom.saveStatePill.textContent = 'Unsaved edits';
    dom.saveStatePill.className = 'badge badge-warn';
  } else if (state.session.savedOnce) {
    dom.saveStatePill.textContent = 'Saved';
    dom.saveStatePill.className = 'badge badge-saved';
  } else {
    dom.saveStatePill.textContent = 'Unsaved';
    dom.saveStatePill.className = 'badge badge-neutral';
  }
}

export function markDirty() {
  state.session.editVersion += 1;
  state.session.dirty = true;
  updateSavePill();
}

export function isStaleRequest(responseId, sentId, latestAppliedId, currentLatestId) {
  if (responseId === undefined) return false;
  if (responseId < latestAppliedId) return true;
  return responseId !== sentId && responseId < currentLatestId;
}
