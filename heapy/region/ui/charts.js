import { clamp, dom, el, fmtNum, state, theme } from './state.js';

const callbacks = {
  onOpenCanonicalize: () => {},
};

export function configureCharts(handlers) {
  if (handlers && typeof handlers.onOpenCanonicalize === 'function') {
    callbacks.onOpenCanonicalize = handlers.onOpenCanonicalize;
  }
}

export function renderWarnings(diagWarnings) {
  dom.warningsContainer.replaceChildren();
  const metaWarnings = (state.meta && state.meta.warnings) || [];
  const srcLocked = state.regions.srcInterleavedLocked;
  const bkgLocked = state.regions.bkgInterleavedLocked;
  if (srcLocked || bkgLocked) {
    const banner = el('div', 'warn-banner');
    const which = [srcLocked ? 'source' : null, bkgLocked ? 'background' : null]
      .filter(Boolean)
      .join(' and ');
    banner.appendChild(
      el(
        'div',
        '',
        `Loaded ${which} region uses interleaved include/exclude order (+ / - / +). ` +
          'It is read-only until canonicalized.'
      )
    );
    const btn = el('button', 'btn btn-xs btn-warn', 'Convert to canonical order');
    btn.type = 'button';
    btn.addEventListener('click', () => callbacks.onOpenCanonicalize('unlock'));
    banner.appendChild(btn);
    dom.warningsContainer.appendChild(banner);
  }

  const allWarnings = [
    ...new Set([...(diagWarnings || []), ...state.arm.warnings, ...metaWarnings]),
  ];
  for (const msg of allWarnings) {
    const isDanger = /overlap|zero|disabled/i.test(msg) && /overlap/i.test(msg);
    const banner = el('div', isDanger ? 'warn-banner danger' : 'warn-banner', msg);
    dom.warningsContainer.appendChild(banner);
  }
}

export function renderDiagnostics() {
  const diag = state.preview;
  if (!diag) return;
  const summary = diag.summary;
  const isWT = diag.mode === 'wt_1d';
  dom.summaryAlphaMode.textContent = isWT ? 'WT 1-D' : '2-D';
  dom.statusMode.textContent = isWT ? 'WT 1-D' : '2-D Imaging';
  dom.statNsrc.textContent = String(summary.n_src);
  dom.statNbkg.textContent = String(summary.n_bkg);
  dom.statAlpha.textContent = summary.alpha === null ? 'N/A' : fmtNum(summary.alpha, 4);
  dom.statNnet.textContent =
    summary.n_net === null
      ? 'N/A'
      : `${fmtNum(summary.n_net, 1)} ± ${fmtNum(summary.n_net_err, 1)}`;
  dom.statSig.textContent =
    summary.significance === null ? 'N/A' : `${fmtNum(summary.significance, 2)} σ`;
  dom.statExp.textContent = `${fmtNum(summary.exposure, 1)} s`;
  dom.statSigNote.textContent = summary.significance_note || 'Local quick-look significance';

  if (isWT) {
    dom.radialTitle.textContent = '1-D Strip Profile';
    dom.radialShowPsf.checked = false;
    dom.radialShowPsf.disabled = true;
    dom.radialPsfLabel.textContent = 'WT 1-D (PSF off)';
  } else {
    dom.radialTitle.textContent = 'Radial Profile';
    const hasPsf = Boolean(state.meta && state.meta.has_default_psf);
    dom.radialShowPsf.disabled = !hasPsf;
    dom.radialPsfLabel.textContent = hasPsf ? 'PSF' : 'PSF (n/a)';
  }

  renderWarnings(diag.warnings);
  redrawAllCharts();
}

export function redrawAllCharts() {
  drawLightCurveChart();
  drawPISpectrumChart();
  drawRadialChart();
}

function prepareChartCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(120, Math.round(rect.width || 300));
  const h = Math.max(100, Math.round(rect.height || 152));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = theme.bgChart;
  ctx.fillRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, yFmt) {
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  ctx.strokeStyle = theme.chartAxis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, pad.t + ph);
  ctx.lineTo(pad.l + pw, pad.t + ph);
  ctx.stroke();

  ctx.fillStyle = theme.textDim;
  ctx.font = `10px ${theme.fontMono}`;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 3; i += 1) {
    const frac = i / 3;
    const yVal = yMin + frac * (yMax - yMin);
    const py = pad.t + ph - frac * ph;
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(pad.l + pw, py);
    ctx.stroke();
    ctx.fillText(yFmt ? yFmt(yVal) : yVal.toPrecision(2), pad.l - 4, py);
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 3; i += 1) {
    const frac = i / 3;
    const xVal = xMin + frac * (xMax - xMin);
    const px = pad.l + frac * pw;
    ctx.fillText(Math.abs(xVal) >= 100 ? xVal.toFixed(0) : xVal.toFixed(1), px, pad.t + ph + 3);
  }
  ctx.fillStyle = theme.textMuted;
  ctx.textAlign = 'right';
  ctx.fillText(xLabel, pad.l + pw, h - 11);
  ctx.textAlign = 'left';
  ctx.fillText(yLabel, pad.l + 2, 2);
}

function drawPolylineWithGaps(ctx, xVals, yVals, tx, ty, strokeStyle, lineWidth, dash = null) {
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  let penDown = false;
  for (let i = 0; i < yVals.length; i += 1) {
    const yVal = yVals[i];
    if (yVal === null || !Number.isFinite(yVal)) {
      penDown = false;
      continue;
    }
    const px = tx(xVals[i]);
    const py = ty(yVal);
    if (!penDown) {
      ctx.moveTo(px, py);
      penDown = true;
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function drawStepSeries(ctx, edges, values, tx, ty, strokeStyle) {
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < values.length; i += 1) {
    const binVal = values[i];
    if (binVal === null || !Number.isFinite(binVal)) {
      started = false;
      continue;
    }
    const x0 = tx(edges[i]);
    const x1 = tx(edges[i + 1]);
    const y = ty(binVal);
    if (!started) {
      ctx.moveTo(x0, y);
      started = true;
    } else {
      ctx.lineTo(x0, y);
    }
    ctx.lineTo(x1, y);
  }
  ctx.stroke();
}

export function findNearestIndex(values, target) {
  let nearestIdx = 0;
  for (let i = 1; i < values.length; i += 1) {
    if (Math.abs(values[i] - target) < Math.abs(values[nearestIdx] - target)) {
      nearestIdx = i;
    }
  }
  return nearestIdx;
}

export function drawLightCurveChart() {
  const { ctx, w, h } = prepareChartCanvas(dom.chartLc);
  const lc = state.preview && state.preview.light_curve;
  if (!lc || !lc.t_centers || lc.t_centers.length === 0) {
    ctx.fillStyle = theme.textDim;
    ctx.fillText('No light-curve data', 14, h / 2);
    state.charts.meta.lc = null;
    return;
  }
  const pad = { l: 42, r: 8, t: 16, b: 24 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xMin = lc.t_edges[0];
  const xMax = lc.t_edges[lc.t_edges.length - 1];
  const xSpan = xMax > xMin ? xMax - xMin : 1;

  const useNet = lc.net_rate.some((v) => v !== null && Number.isFinite(v));
  const series = useNet ? lc.net_rate : lc.src_rate;
  const errs = useNet ? lc.net_rate_err : lc.src_rate_err;
  let yMin = 0;
  let yMax = 0.01;
  for (let i = 0; i < series.length; i += 1) {
    const rateVal = series[i];
    const rateErr = errs[i] || 0;
    if (rateVal !== null && Number.isFinite(rateVal)) {
      yMin = Math.min(yMin, rateVal - rateErr);
      yMax = Math.max(yMax, rateVal + rateErr);
    }
    const bkgVal = lc.bkg_rate[i];
    if (bkgVal !== null && Number.isFinite(bkgVal)) yMax = Math.max(yMax, bkgVal);
  }
  const yPad = (yMax - yMin) * 0.12 || 0.1;
  yMax += yPad;
  if (yMin < 0) yMin -= yPad * 0.5;
  const ySpan = yMax > yMin ? yMax - yMin : 1;

  const tx = (x) => pad.l + ((x - xMin) / xSpan) * pw;
  const ty = (y) => pad.t + ph - ((y - yMin) / ySpan) * ph;
  drawAxes(
    ctx,
    w,
    h,
    pad,
    xMin,
    xMax,
    yMin,
    yMax,
    't - T0 (s)',
    useNet ? 'net cts/s' : 'src cts/s'
  );

  if (yMin < 0 && yMax > 0) {
    ctx.strokeStyle = 'rgba(154, 166, 184, 0.3)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, ty(0));
    ctx.lineTo(pad.l + pw, ty(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawPolylineWithGaps(ctx, lc.t_centers, lc.bkg_rate, tx, ty, 'rgba(56, 189, 248, 0.65)', 1.2);
  drawPolylineWithGaps(ctx, lc.t_centers, series, tx, ty, theme.srcColor, 1.4);

  for (let i = 0; i < series.length; i += 1) {
    const rateVal = series[i];
    if (rateVal === null || !Number.isFinite(rateVal)) continue;
    const rateErr = errs[i] || 0;
    const px = tx(lc.t_centers[i]);
    const isHover = i === state.charts.lcHoverIdx;
    ctx.strokeStyle = isHover ? theme.textOnPrimary : 'rgba(54, 211, 153, 0.8)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, ty(rateVal - rateErr));
    ctx.lineTo(px, ty(rateVal + rateErr));
    ctx.stroke();
    ctx.fillStyle = isHover ? theme.warnText : theme.srcColor;
    ctx.beginPath();
    ctx.arc(px, ty(rateVal), isHover ? 3 : 1.8, 0, Math.PI * 2);
    ctx.fill();
  }

  state.charts.meta.lc = { pad, pw, ph, xMin, xMax, lc, useNet };
}

export function drawPISpectrumChart() {
  const { ctx, w, h } = prepareChartCanvas(dom.chartPi);
  const spec = state.preview && state.preview.pi_spectrum;
  if (!spec || !spec.pi_centers || spec.pi_centers.length === 0) {
    ctx.fillStyle = theme.textDim;
    ctx.fillText('No PI spectrum data', 14, h / 2);
    state.charts.meta.pi = null;
    return;
  }
  const logY = Boolean(dom.piLogy.checked);
  const pad = { l: 42, r: 8, t: 16, b: 24 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xMin = spec.pi_edges[0];
  const xMax = spec.pi_edges[spec.pi_edges.length - 1];
  const xSpan = xMax > xMin ? xMax - xMin : 1;

  const mapY = (v) => (logY ? Math.log10(Math.max(0.5, v)) : Math.max(0, v));
  let yMaxRaw = 1;
  for (let i = 0; i < spec.src_counts.length; i += 1) {
    yMaxRaw = Math.max(yMaxRaw, spec.src_counts[i]);
    if (spec.bkg_scaled[i] !== null) yMaxRaw = Math.max(yMaxRaw, spec.bkg_scaled[i]);
  }
  const yMin = logY ? Math.log10(0.5) : 0;
  const yMax = logY ? Math.log10(yMaxRaw * 1.35) : yMaxRaw * 1.15;
  const ySpan = yMax > yMin ? yMax - yMin : 1;
  const tx = (x) => pad.l + ((x - xMin) / xSpan) * pw;
  const ty = (val) => pad.t + ph - ((mapY(val) - yMin) / ySpan) * ph;

  drawAxes(
    ctx,
    w,
    h,
    pad,
    xMin,
    xMax,
    yMin,
    yMax,
    'PI channel',
    logY ? 'log cts' : 'counts',
    (v) => (logY ? Math.pow(10, v).toPrecision(2) : v.toFixed(0))
  );

  drawStepSeries(ctx, spec.pi_edges, spec.bkg_scaled, tx, ty, 'rgba(56, 189, 248, 0.78)');
  drawStepSeries(ctx, spec.pi_edges, spec.src_counts, tx, ty, theme.srcColor);

  if (state.charts.piHoverIdx !== null && state.charts.piHoverIdx < spec.pi_centers.length) {
    const hx = tx(spec.pi_centers[state.charts.piHoverIdx]);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    ctx.beginPath();
    ctx.moveTo(hx, pad.t);
    ctx.lineTo(hx, pad.t + ph);
    ctx.stroke();
  }

  state.charts.meta.pi = { pad, pw, ph, xMin, xMax, spec };
}

export function drawRadialChart() {
  const { ctx, w, h } = prepareChartCanvas(dom.chartRadial);
  const rad = state.preview && state.preview.radial;
  if (!rad || !rad.r_centers || rad.r_centers.length === 0) {
    ctx.fillStyle = theme.textDim;
    ctx.fillText('No radial profile data', 14, h / 2);
    state.charts.meta.radial = null;
    return;
  }
  const pad = { l: 44, r: 8, t: 16, b: 24 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xMin = 0;
  const xMax = rad.r_edges[rad.r_edges.length - 1] || 1;

  let yMax = 1e-4;
  for (let i = 0; i < rad.density.length; i += 1) {
    const density = rad.density[i];
    const densityErr = rad.density_err[i] || 0;
    if (density !== null && Number.isFinite(density)) yMax = Math.max(yMax, density + densityErr);
    if (rad.psf_model && rad.psf_model[i] !== null) yMax = Math.max(yMax, rad.psf_model[i]);
  }
  yMax *= 1.15;
  const tx = (r) => pad.l + ((r - xMin) / xMax) * pw;
  const ty = (y) => pad.t + ph - (clamp(y, 0, yMax) / yMax) * ph;

  drawAxes(ctx, w, h, pad, xMin, xMax, 0, yMax, `r (${rad.r_unit})`, rad.unit);

  for (const [radiusVal, label, color] of [
    [rad.src_r_in, 'r_in', theme.chartMarker],
    [rad.src_r_out, 'r_out', theme.srcColor],
  ]) {
    if (radiusVal === null || radiusVal === undefined || !Number.isFinite(radiusVal)) continue;
    const vx = tx(radiusVal);
    if (vx < pad.l || vx > pad.l + pw) continue;
    ctx.strokeStyle = color;
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(vx, pad.t);
    ctx.lineTo(vx, pad.t + ph);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.font = `9px ${theme.fontMono}`;
    ctx.textAlign = 'left';
    ctx.fillText(label, vx + 2, pad.t + 10);
  }

  if (rad.psf_model && rad.psf_model.length === rad.r_centers.length) {
    drawPolylineWithGaps(ctx, rad.r_centers, rad.psf_model, tx, ty, theme.armColor, 1.4, [5, 3]);
  }

  for (let i = 0; i < rad.density.length; i += 1) {
    const density = rad.density[i];
    if (density === null || !Number.isFinite(density)) continue;
    const densityErr = rad.density_err[i] || 0;
    const px = tx(rad.r_centers[i]);
    const isHover = i === state.charts.radialHoverIdx;
    ctx.strokeStyle = isHover ? theme.textOnPrimary : 'rgba(56, 189, 248, 0.85)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, ty(Math.max(0, density - densityErr)));
    ctx.lineTo(px, ty(density + densityErr));
    ctx.stroke();
    ctx.fillStyle = isHover ? theme.warnText : theme.bkgColor;
    ctx.beginPath();
    ctx.arc(px, ty(density), isHover ? 3 : 2, 0, Math.PI * 2);
    ctx.fill();
  }

  state.charts.meta.radial = { pad, pw, ph, xMin, xMax, rad };
}

export function wireChartHover(canvas, config) {
  const { metaKey, hoverField, readoutEl, defaultText, draw, format } = config;
  canvas.addEventListener('pointermove', (evt) => {
    const meta = state.charts.meta[metaKey];
    if (!meta) return;
    const rect = canvas.getBoundingClientRect();
    const x = evt.clientX - rect.left;
    const frac = clamp((x - meta.pad.l) / meta.pw, 0, 1);
    const xVal = meta.xMin + frac * (meta.xMax - meta.xMin);
    const { idx, text } = format(meta, xVal);
    state.charts[hoverField] = idx;
    draw();
    readoutEl.textContent = text;
  });
  canvas.addEventListener('pointerleave', () => {
    state.charts[hoverField] = null;
    readoutEl.textContent = defaultText;
    draw();
  });
}
