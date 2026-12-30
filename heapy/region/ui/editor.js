import { apiFetch } from './api.js';
import { renderMainCanvas } from './canvas.js';
import {
  findSelectedShape,
  fitViewBox,
  getLayerShapes,
  isLayerLocked,
  pixelScaleArcsec,
  shapeCenter,
  shapeRadiusHint,
  summarizeShape,
  translateShape,
  wrapShape,
} from './geometry.js';
import {
  dom,
  el,
  isSessionBusy,
  markDirty,
  safeColor,
  showToast,
  state,
  theme,
} from './state.js';

const callbacks = {
  scheduleImageFetch: () => {},
  schedulePreviewFetch: () => {},
  renderWarnings: () => {},
};

const skyEditState = {
  pending: null,
  dirty: false,
  submitDraft: null,
};

export function configureEditor(handlers) {
  if (!handlers) return;
  if (typeof handlers.scheduleImageFetch === 'function') {
    callbacks.scheduleImageFetch = handlers.scheduleImageFetch;
  }
  if (typeof handlers.schedulePreviewFetch === 'function') {
    callbacks.schedulePreviewFetch = handlers.schedulePreviewFetch;
  }
  if (typeof handlers.renderWarnings === 'function') {
    callbacks.renderWarnings = handlers.renderWarnings;
  }
}

export function hasActiveSkyEdit() {
  return Boolean(skyEditState.pending || skyEditState.dirty);
}

export async function flushPendingSkyEdits() {
  while (skyEditState.pending) {
    const pending = skyEditState.pending;
    const ok = await pending.promise;
    if (!ok) return false;
  }
  if (skyEditState.dirty && typeof skyEditState.submitDraft === 'function') {
    const ok = await skyEditState.submitDraft();
    if (!ok) return false;
  }
  return true;
}

export function renderShapeList(layer) {
  const container = layer === 'src' ? dom.srcShapeList : dom.bkgShapeList;
  const countBadge = layer === 'src' ? dom.srcCount : dom.bkgCount;
  const lockPill = layer === 'src' ? dom.srcLockPill : dom.bkgLockPill;
  const list = getLayerShapes(layer);
  const locked = isLayerLocked(layer);

  countBadge.textContent = String(list.length);
  lockPill.classList.toggle('hidden', !locked);
  container.replaceChildren();

  if (list.length === 0) {
    container.appendChild(el('li', 'empty-note', 'No shapes yet.'));
    return;
  }

  list.forEach((shape, idx) => {
    const sel = state.interaction.selected;
    const isSel = Boolean(sel && sel.layer === layer && sel.uid === shape._uid);
    const item = el('li', `shape-item${isSel ? ' selected' : ''}`);
    item.addEventListener('click', () => {
      if (isSessionBusy()) return;
      state.interaction.selected = { layer, uid: shape._uid };
      state.tool.targetLayer = layer;
      syncToolButtons();
      renderLayersAndEditor();
      renderMainCanvas();
    });

    const main = el('div', 'shape-item-main');
    const sign = el(
      'span',
      `sign-tag ${shape.include ? 'sign-inc' : 'sign-exc'}`,
      shape.include ? '+' : '-'
    );
    const descText = shape.label
      ? `${shape.label} · ${summarizeShape(shape)}`
      : summarizeShape(shape);
    main.append(sign, el('span', 'shape-desc', descText));

    const actions = el('div', 'shape-item-actions');
    const btnToggle = el('button', 'icon-btn', shape.include ? '−' : '+');
    btnToggle.type = 'button';
    btnToggle.title = shape.include ? 'Switch to exclude' : 'Switch to include';
    btnToggle.disabled = locked;
    btnToggle.addEventListener('click', (evt) => {
      evt.stopPropagation();
      shape.include = !shape.include;
      markDirty();
      renderLayersAndEditor();
      renderMainCanvas();
      callbacks.schedulePreviewFetch();
    });

    const btnDup = el('button', 'icon-btn', '⧉');
    btnDup.type = 'button';
    btnDup.title = 'Duplicate shape';
    btnDup.disabled = locked;
    btnDup.addEventListener('click', (evt) => {
      evt.stopPropagation();
      duplicateShape(layer, idx);
    });

    const btnDel = el('button', 'icon-btn danger', '×');
    btnDel.type = 'button';
    btnDel.title = 'Delete shape';
    btnDel.disabled = locked;
    btnDel.addEventListener('click', (evt) => {
      evt.stopPropagation();
      deleteShape(layer, idx);
    });

    actions.append(btnToggle, btnDup, btnDel);
    item.append(main, actions);
    container.appendChild(item);
  });
}

export function duplicateShape(layer, idx) {
  if (isSessionBusy()) return;
  if (isLayerLocked(layer)) {
    openCanonicalizeDialog('unlock');
    return;
  }
  const list = getLayerShapes(layer);
  const copy = wrapShape(list[idx]);
  translateShape(copy, 10, 10);
  list.splice(idx + 1, 0, copy);
  state.interaction.selected = { layer, uid: copy._uid };
  markDirty();
  renderLayersAndEditor();
  renderMainCanvas();
  callbacks.schedulePreviewFetch();
}

export function deleteShape(layer, idx) {
  if (isSessionBusy()) return;
  if (isLayerLocked(layer)) {
    openCanonicalizeDialog('unlock');
    return;
  }
  const list = getLayerShapes(layer);
  const removed = list.splice(idx, 1)[0];
  if (state.interaction.selected && state.interaction.selected.uid === removed._uid) {
    state.interaction.selected = null;
  }
  markDirty();
  renderLayersAndEditor();
  renderMainCanvas();
  callbacks.schedulePreviewFetch();
}

function makeNumericField(label, value, scaleArcsec, onChange, disabled) {
  const wrap = el('label', 'field-col');
  wrap.appendChild(el('span', '', label));
  const input = el('input');
  input.type = 'number';
  input.step = 'any';
  let lastValid = Number(value);
  input.value = lastValid.toFixed(2);
  input.disabled = disabled;
  const sub = scaleArcsec ? el('span', 'field-sub', `${(lastValid * scaleArcsec).toFixed(2)}"`) : null;
  input.addEventListener('change', () => {
    const numVal = Number(input.value);
    if (!Number.isFinite(numVal)) {
      input.value = lastValid.toFixed(2);
      showToast(`${label} must be a finite number.`, 'warn');
      return;
    }
    if (onChange(numVal)) {
      lastValid = numVal;
      if (sub && scaleArcsec) sub.textContent = `${(numVal * scaleArcsec).toFixed(2)}"`;
      markDirty();
      renderMainCanvas();
      if (state.interaction.selected) renderShapeList(state.interaction.selected.layer);
      callbacks.schedulePreviewFetch();
    } else {
      input.value = lastValid.toFixed(2);
      showToast(`Invalid value for ${label}.`, 'warn');
    }
  });
  wrap.appendChild(input);
  if (sub) wrap.appendChild(sub);
  return wrap;
}

function makeTextField(label, initialVal, disabled, placeholder) {
  const wrap = el('label', 'field-col');
  wrap.appendChild(el('span', '', label));
  const input = el('input');
  input.type = 'text';
  input.value = String(initialVal);
  if (placeholder) input.placeholder = placeholder;
  input.disabled = disabled;
  wrap.appendChild(input);
  return { wrap, input };
}

function buildPixelShapeFields(shape, scale, locked) {
  const params = shape.params;
  const specs = {
    circle: [
      ['X (px)', 0, null, () => true],
      ['Y (px)', 1, null, () => true],
      ['r (px)', 2, scale, (v) => v > 0],
    ],
    annulus: [
      ['X (px)', 0, null, () => true],
      ['Y (px)', 1, null, () => true],
      ['r_in (px)', 2, scale, (v) => v > 0 && v < params[3]],
      ['r_out (px)', 3, scale, (v) => v > params[2]],
    ],
    ellipse: [
      ['X (px)', 0, null, () => true],
      ['Y (px)', 1, null, () => true],
      ['rx (px)', 2, scale, (v) => v > 0],
      ['ry (px)', 3, scale, (v) => v > 0],
      ['Angle (deg)', 4, null, () => true],
    ],
    box: [
      ['X (px)', 0, null, () => true],
      ['Y (px)', 1, null, () => true],
      ['W (px)', 2, scale, (v) => v > 0],
      ['H (px)', 3, scale, (v) => v > 0],
      ['Angle (deg)', 4, null, () => true],
    ],
  }[shape.kind];

  if (!specs) return null;
  const grid = el('div', 'editor-grid');
  for (const [label, idx, fieldScale, isValid] of specs) {
    grid.appendChild(
      makeNumericField(
        label,
        params[idx],
        fieldScale,
        (v) => {
          if (!isValid(v)) return false;
          params[idx] = v;
          return true;
        },
        locked
      )
    );
  }
  return grid;
}

function buildPolygonPixelEditor(shape, locked) {
  const frag = document.createDocumentFragment();
  const vList = el('div', 'vertex-list');
  const nVerts = shape.params.length / 2;

  const makeVertexInput = (axisLabel, coordIdx) => {
    const input = el('input');
    input.type = 'number';
    input.step = 'any';
    let lastValid = Number(shape.params[coordIdx]);
    input.value = lastValid.toFixed(2);
    input.disabled = locked;
    input.addEventListener('change', () => {
      const coordVal = Number(input.value);
      if (!Number.isFinite(coordVal)) {
        input.value = lastValid.toFixed(2);
        showToast(`${axisLabel} must be a finite number.`, 'warn');
        return;
      }
      lastValid = coordVal;
      shape.params[coordIdx] = coordVal;
      markDirty();
      renderMainCanvas();
      callbacks.schedulePreviewFetch();
    });
    return input;
  };

  for (let i = 0; i < nVerts; i += 1) {
    const row = el('div', 'vertex-row');
    row.appendChild(el('span', 'vertex-idx', String(i + 1)));
    const inX = makeVertexInput(`Vertex ${i + 1} X`, i * 2);
    const inY = makeVertexInput(`Vertex ${i + 1} Y`, i * 2 + 1);
    const delV = el('button', 'icon-btn danger', '×');
    delV.type = 'button';
    delV.disabled = locked || nVerts <= 3;
    delV.title = 'Remove vertex';
    delV.addEventListener('click', () => {
      if (shape.params.length <= 6) return;
      shape.params.splice(i * 2, 2);
      markDirty();
      renderLayersAndEditor();
      renderMainCanvas();
      callbacks.schedulePreviewFetch();
    });
    row.append(inX, inY, delV);
    vList.appendChild(row);
  }
  frag.appendChild(vList);

  const addV = el('button', 'btn btn-xs', 'Add Vertex');
  addV.type = 'button';
  addV.disabled = locked;
  addV.addEventListener('click', () => {
    const paramLen = shape.params.length;
    const ax = (shape.params[paramLen - 2] + shape.params[0]) * 0.5;
    const ay = (shape.params[paramLen - 1] + shape.params[1]) * 0.5;
    shape.params.push(ax, ay);
    markDirty();
    renderLayersAndEditor();
    renderMainCanvas();
    callbacks.schedulePreviewFetch();
  });
  frag.appendChild(addV);
  return frag;
}

function buildSkyShapeForm(shape, sky, locked) {
  const triggerInputs = [];
  if (shape.kind === 'polygon') {
    const vList = el('div', 'vertex-list');
    const rows = [];
    sky.vertices.forEach(([raVal, decVal], vIdx) => {
      const row = el('div', 'vertex-row');
      row.appendChild(el('span', 'vertex-idx', String(vIdx + 1)));
      const inRa = el('input');
      inRa.type = 'text';
      inRa.value = Number(raVal).toFixed(6);
      inRa.disabled = locked;
      inRa.title = 'RA (deg or HH:MM:SS)';
      const inDec = el('input');
      inDec.type = 'text';
      inDec.value = Number(decVal).toFixed(6);
      inDec.disabled = locked;
      inDec.title = 'Dec (deg or DD:MM:SS)';
      rows.push([inRa, inDec]);
      triggerInputs.push(inRa, inDec);
      row.append(inRa, inDec);
      vList.appendChild(row);
    });
    return {
      node: vList,
      triggerInputs,
      collectPayload: () => ({
        vertices: rows.map(([inRa, inDec]) => [inRa.value.trim(), inDec.value.trim()]),
      }),
    };
  }

  const grid = el('div', 'editor-grid');
  const fRa = makeTextField('RA (deg/HMS)', Number(sky.ra_deg).toFixed(6), locked, 'deg or HH:MM:SS');
  const fDec = makeTextField('Dec (deg/DMS)', Number(sky.dec_deg).toFixed(6), locked, 'deg or DD:MM:SS');
  grid.append(fRa.wrap, fDec.wrap);
  triggerInputs.push(fRa.input, fDec.input);

  const extraFieldDefs = {
    circle: [['r (arcsec)', 'r_arcsec', false]],
    annulus: [
      ['r_in (arcsec)', 'r_in_arcsec', false],
      ['r_out (arcsec)', 'r_out_arcsec', false],
    ],
    ellipse: [
      ['rx (arcsec)', 'rx_arcsec', false],
      ['ry (arcsec)', 'ry_arcsec', false],
      ['Angle (deg)', 'angle_deg', true],
    ],
    box: [
      ['W (arcsec)', 'w_arcsec', false],
      ['H (arcsec)', 'h_arcsec', false],
      ['Angle (deg)', 'angle_deg', true],
    ],
  }[shape.kind] || [];

  const fieldEntries = extraFieldDefs.map(([label, key, asNum]) => {
    const field = makeTextField(label, Number(sky[key]).toFixed(2), locked);
    grid.appendChild(field.wrap);
    triggerInputs.push(field.input);
    return { key, asNum, input: field.input };
  });

  return {
    node: grid,
    triggerInputs,
    collectPayload: () => {
      const payload = { ra: fRa.input.value.trim(), dec: fDec.input.value.trim() };
      for (const entry of fieldEntries) {
        const raw = entry.input.value.trim();
        payload[entry.key] = entry.asNum ? Number(raw) : raw;
      }
      return payload;
    },
  };
}

function renderSkyShapeEditor(shape, layer, locked) {
  const frame = state.editor.units;
  const container = el('div', 'sky-editor-wrap');
  container.appendChild(
    el('div', 'editor-sky-note', `Loading ${frame.toUpperCase()} coordinates from WCS...`)
  );
  dom.shapeEditorBody.appendChild(container);

  const reqId = ++state.requests.convertId;
  const shapeUid = shape._uid;
  const startVer = state.session.editVersion;

  apiFetch('/api/convert_shape', {
    method: 'POST',
    body: {
      request_id: reqId,
      mode: 'to_sky',
      coord_sys: frame,
      shape: {
        kind: shape.kind,
        params: shape.params.map(Number),
        include: Boolean(shape.include),
        label: shape.label || '',
        color: shape.color || '',
      },
    },
  })
    .then((data) => {
      if (reqId !== state.requests.convertId) return;
      const curSel = findSelectedShape();
      if (!curSel || curSel.shape._uid !== shapeUid || state.editor.units !== frame) return;
      if (state.session.editVersion !== startVer) return;

      container.replaceChildren();
      const warnBox = el('div', 'editor-sky-warn hidden');
      const setSkyWarnings = (warns) => {
        if (warns && warns.length > 0) {
          warnBox.textContent = warns.join(' | ');
          warnBox.classList.remove('hidden');
        } else {
          warnBox.textContent = '';
          warnBox.classList.add('hidden');
        }
      };
      setSkyWarnings(data.warnings || []);

      const form = buildSkyShapeForm(shape, data.sky, locked);
      container.appendChild(form.node);

      const applyBtn = el('button', 'btn btn-xs btn-accent', `Apply ${frame.toUpperCase()}`);
      applyBtn.type = 'button';
      applyBtn.disabled = locked;

      form.triggerInputs.forEach((inp) => {
        inp.addEventListener('input', () => {
          skyEditState.dirty = true;
          markDirty();
        });
      });

      const submitSkyEdit = () => {
        if (locked || state.session.finished || state.session.completing) {
          return Promise.resolve(false);
        }
        skyEditState.dirty = false;
        markDirty();
        const submitReqId = ++state.requests.convertId;
        const submitVer = state.session.editVersion;
        applyBtn.disabled = true;
        applyBtn.textContent = 'Applying...';

        const task = (async () => {
          try {
            const converted = await apiFetch('/api/convert_shape', {
              method: 'POST',
              body: {
                request_id: submitReqId,
                mode: 'to_physical',
                kind: shape.kind,
                coord_sys: frame,
                sky: form.collectPayload(),
                include: Boolean(shape.include),
                label: shape.label || '',
                color: shape.color || '',
              },
            });
            if (state.session.finished || state.session.completing) return false;
            if (
              submitReqId !== state.requests.convertId ||
              state.session.editVersion !== submitVer
            ) {
              return false;
            }
            const liveSel = findSelectedShape();
            if (!liveSel || liveSel.shape._uid !== shapeUid) return false;
            liveSel.shape.params = converted.shape.params.map(Number);
            setSkyWarnings(converted.warnings || []);
            markDirty();
            renderMainCanvas();
            renderShapeList(layer);
            callbacks.schedulePreviewFetch();
            if (converted.warnings && converted.warnings.length > 0) {
              showToast(converted.warnings[0], 'warn', 5500);
            }
            return true;
          } catch (err) {
            skyEditState.dirty = true;
            showToast(`Sky conversion failed: ${err.message}`, 'error', 4500);
            return false;
          } finally {
            if (skyEditState.pending && skyEditState.pending.reqId === submitReqId) {
              skyEditState.pending = null;
            }
            if (!state.session.finished && !state.session.completing) {
              applyBtn.disabled = locked;
              applyBtn.textContent = `Apply ${frame.toUpperCase()}`;
            }
          }
        })();

        skyEditState.pending = { reqId: submitReqId, promise: task, uid: shapeUid };
        return task;
      };

      skyEditState.dirty = false;
      skyEditState.submitDraft = submitSkyEdit;

      applyBtn.addEventListener('click', () => {
        if (!state.session.saveWaiting) submitSkyEdit();
      });
      form.triggerInputs.forEach((inp) => {
        inp.addEventListener('keydown', (evt) => {
          if (evt.key === 'Enter' && !isSessionBusy()) {
            evt.preventDefault();
            submitSkyEdit();
          }
        });
      });

      const applyRow = el('div', 'btn-row');
      applyRow.appendChild(applyBtn);
      container.append(applyRow, warnBox);
    })
    .catch((err) => {
      if (reqId !== state.requests.convertId) return;
      container.replaceChildren(
        el('div', 'editor-sky-warn', `WCS conversion failed: ${err.message}`)
      );
    });
}

function buildEditorMetadataRow(shape, layer, locked) {
  const metaRow = el('div', 'editor-grid');

  const labelWrap = el('label', 'field-col');
  labelWrap.appendChild(el('span', '', 'Label'));
  const labelInput = el('input');
  labelInput.type = 'text';
  labelInput.value = shape.label || '';
  labelInput.disabled = locked;
  labelInput.addEventListener('change', () => {
    shape.label = labelInput.value.trim();
    markDirty();
    renderShapeList(layer);
    renderMainCanvas();
  });
  labelWrap.appendChild(labelInput);

  const signWrap = el('label', 'field-col');
  signWrap.appendChild(el('span', '', 'Boolean'));
  const signSelect = el('select');
  signSelect.disabled = locked;
  const optInc = el('option', '', '+ Include');
  optInc.value = 'true';
  const optExc = el('option', '', '- Exclude');
  optExc.value = 'false';
  signSelect.append(optInc, optExc);
  signSelect.value = String(shape.include);
  signSelect.addEventListener('change', () => {
    shape.include = signSelect.value === 'true';
    markDirty();
    renderShapeList(layer);
    renderMainCanvas();
    callbacks.schedulePreviewFetch();
  });
  signWrap.appendChild(signSelect);

  metaRow.append(labelWrap, signWrap);
  return metaRow;
}

export function renderShapeEditor() {
  skyEditState.dirty = false;
  skyEditState.submitDraft = null;

  const sel = findSelectedShape();
  if (!sel) {
    dom.editorKindBadge.textContent = 'None';
    dom.shapeEditorEmpty.classList.remove('hidden');
    dom.shapeEditorBody.classList.add('hidden');
    dom.shapeEditorBody.replaceChildren();
    return;
  }

  const { shape, layer, idx } = sel;
  const locked = isLayerLocked(layer);
  const scale = pixelScaleArcsec();
  const hasCelestialWcs = Boolean(state.meta && state.meta.wcs && state.meta.wcs.is_celestial);
  if (!hasCelestialWcs && state.editor.units !== 'physical') {
    state.editor.units = 'physical';
  }

  dom.editorKindBadge.textContent = `${layer.toUpperCase()} · ${shape.kind}`;
  dom.shapeEditorEmpty.classList.add('hidden');
  dom.shapeEditorBody.classList.remove('hidden');
  dom.shapeEditorBody.replaceChildren();

  if (hasCelestialWcs) {
    const unitsRow = el('div', 'editor-units-row');
    unitsRow.appendChild(el('span', 'group-label', 'Edit Units'));
    const seg = el('div', 'segmented');
    [
      ['physical', 'Pixel'],
      ['icrs', 'ICRS (")'],
      ['fk5', 'FK5 (")'],
    ].forEach(([modeKey, modeLabel]) => {
      const btn = el(
        'button',
        `seg-btn${state.editor.units === modeKey ? ' active' : ''}`,
        modeLabel
      );
      btn.type = 'button';
      btn.dataset.editorUnits = modeKey;
      btn.addEventListener('click', () => {
        if (isSessionBusy() || state.editor.units === modeKey) return;
        state.editor.units = modeKey;
        renderShapeEditor();
      });
      seg.appendChild(btn);
    });
    unitsRow.appendChild(seg);
    dom.shapeEditorBody.appendChild(unitsRow);
  }

  dom.shapeEditorBody.appendChild(buildEditorMetadataRow(shape, layer, locked));

  if (state.editor.units !== 'physical') {
    renderSkyShapeEditor(shape, layer, locked);
  } else if (shape.kind === 'polygon') {
    dom.shapeEditorBody.appendChild(buildPolygonPixelEditor(shape, locked));
  } else {
    const grid = buildPixelShapeFields(shape, scale, locked);
    if (grid) dom.shapeEditorBody.appendChild(grid);
  }

  const actions = el('div', 'btn-row');
  const dupBtn = el('button', 'btn btn-xs', 'Duplicate');
  dupBtn.type = 'button';
  dupBtn.disabled = locked;
  dupBtn.addEventListener('click', () => duplicateShape(layer, idx));
  const delBtn = el('button', 'btn btn-xs btn-danger', 'Delete');
  delBtn.type = 'button';
  delBtn.disabled = locked;
  delBtn.addEventListener('click', () => deleteShape(layer, idx));
  actions.append(dupBtn, delBtn);
  dom.shapeEditorBody.appendChild(actions);
}

export function renderOverlaysList() {
  const overlays = state.overlays.items;
  dom.overlayCount.textContent = String(overlays.length);
  dom.overlayList.replaceChildren();
  if (overlays.length === 0) {
    dom.overlayList.appendChild(el('div', 'empty-note', 'No reference overlays loaded.'));
    return;
  }

  overlays.forEach((ov, ovIdx) => {
    const card = el('div', 'overlay-card');
    const head = el('div', 'overlay-head');
    const chk = el('input');
    chk.type = 'checkbox';
    chk.checked = ov.visible !== false;
    chk.addEventListener('change', () => {
      ov.visible = chk.checked;
      state.overlays.staticVersion += 1;
      renderMainCanvas();
    });
    const swatch = el('span', 'overlay-swatch');
    swatch.style.backgroundColor = safeColor(ov.color, ov.defaultColor);
    const nameEl = el('span', 'overlay-name', ov.name || `Overlay ${ovIdx + 1}`);
    nameEl.title = ov.path || ov.name || '';
    const shapeCount = (ov.regions && ov.regions.shapes && ov.regions.shapes.length) || 0;
    const count = el('span', 'count-pill', String(shapeCount));
    const rmBtn = el('button', 'icon-btn danger', '×');
    rmBtn.type = 'button';
    rmBtn.title = 'Hide/remove from view';
    rmBtn.addEventListener('click', () => {
      state.overlays.items.splice(ovIdx, 1);
      state.overlays.staticVersion += 1;
      renderOverlaysList();
      renderMainCanvas();
    });
    head.append(chk, swatch, nameEl, count, rmBtn);
    card.appendChild(head);

    const warns = ov.warnings || (ov.regions && ov.regions.warnings) || [];
    if (warns.length > 0) {
      card.appendChild(el('div', 'overlay-warn', `${warns.length} warning(s): ${warns[0]}`));
    }

    const shapes = (ov.regions && ov.regions.shapes) || [];
    if (shapes.length > 0) {
      const ul = el('ul', 'overlay-shapes');
      const maxShown = Math.min(shapes.length, 40);
      for (let i = 0; i < maxShown; i += 1) {
        const shape = shapes[i];
        const row = el('li', 'overlay-shape-row');
        row.appendChild(el('span', 'overlay-shape-label', shape.label || summarizeShape(shape)));

        const act = el('div', 'overlay-shape-actions');
        const jumpBtn = el('button', 'btn btn-xs btn-ghost', '↗ Jump');
        jumpBtn.type = 'button';
        jumpBtn.addEventListener('click', () => jumpToShape(shape));
        const useBtn = el('button', 'btn btn-xs', 'Use as Source');
        useBtn.type = 'button';
        useBtn.addEventListener('click', () => adoptShapeAsSource(shape));
        act.append(jumpBtn, useBtn);
        row.appendChild(act);
        ul.appendChild(row);
      }
      if (shapes.length > maxShown) {
        ul.appendChild(el('li', 'empty-note', `... and ${shapes.length - maxShown} more shapes`));
      }
      card.appendChild(ul);
    }
    dom.overlayList.appendChild(card);
  });
}

export function renderArmPanel() {
  const nArm = state.arm.regions && state.arm.regions.shapes ? state.arm.regions.shapes.length : 0;
  dom.armCount.textContent = String(nArm);
  dom.toggleArmApply.disabled = !state.arm.available;
  dom.toggleArmVisible.disabled = !state.arm.available;
  dom.toggleArmApply.checked = Boolean(state.arm.available && state.arm.apply);
  dom.toggleArmVisible.checked = Boolean(state.arm.available && state.arm.visible);
}

export function renderLayersAndEditor() {
  renderShapeList('src');
  renderShapeList('bkg');
  renderShapeEditor();
  renderArmPanel();
  renderOverlaysList();
}

export function jumpToShape(shape) {
  const [cx, cy] = shapeCenter(shape);
  const halfSpan = Math.max(40, shapeRadiusHint(shape) * 4);
  fitViewBox(cx - halfSpan, cx + halfSpan, cy - halfSpan, cy + halfSpan);
  renderMainCanvas();
  callbacks.scheduleImageFetch();
}

export function adoptShapeAsSource(shape) {
  if (isLayerLocked('src')) {
    openCanonicalizeDialog('unlock');
    return;
  }
  const cloned = wrapShape({ ...shape, include: true });
  state.regions.srcShapes = [cloned];
  state.interaction.selected = { layer: 'src', uid: cloned._uid };
  state.tool.targetLayer = 'src';
  syncToolButtons();
  markDirty();
  renderLayersAndEditor();
  jumpToShape(cloned);
  callbacks.schedulePreviewFetch();
  showToast('Adopted overlay shape as source region.', 'success');
}

export function syncToolButtons() {
  document.querySelectorAll('.tool-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tool === state.tool.active);
  });
  dom.targetSrc.classList.toggle('active', state.tool.targetLayer === 'src');
  dom.targetBkg.classList.toggle('active', state.tool.targetLayer === 'bkg');
  dom.modeInclude.classList.toggle('active', state.tool.drawInclude);
  dom.modeExclude.classList.toggle('active', !state.tool.drawInclude);

  if (state.tool.active === 'polygon') {
    dom.drawHintInline.textContent = 'Click pts, dbl-click/Enter';
    dom.canvasBanner.textContent =
      'Polygon mode: click vertices, double-click or Enter to finish, Esc to cancel.';
    dom.canvasBanner.classList.remove('hidden');
  } else if (state.tool.active !== 'select') {
    dom.drawHintInline.textContent = 'Drag on canvas';
    dom.canvasBanner.textContent =
      `Draw ${state.tool.active} on ${state.tool.targetLayer} ` +
      `(${state.tool.drawInclude ? '+' : '-'}). Esc for Select.`;
    dom.canvasBanner.classList.remove('hidden');
  } else if (state.tool.spaceDown) {
    dom.drawHintInline.textContent = '';
    dom.canvasBanner.textContent = 'Pan mode (Space)';
    dom.canvasBanner.classList.remove('hidden');
  } else {
    dom.drawHintInline.textContent = '';
    dom.canvasBanner.classList.add('hidden');
  }
}

export function finishPolygonDraft() {
  if (state.interaction.polyDraft.length < 3) {
    state.interaction.polyDraft = [];
    renderMainCanvas();
    return;
  }
  if (isLayerLocked(state.tool.targetLayer)) {
    state.interaction.polyDraft = [];
    openCanonicalizeDialog('unlock');
    return;
  }
  const flat = [];
  for (const [px, py] of state.interaction.polyDraft) flat.push(px, py);
  const shape = wrapShape({
    kind: 'polygon',
    params: flat,
    include: state.tool.drawInclude,
    label: '',
    color: '',
  });
  getLayerShapes(state.tool.targetLayer).push(shape);
  state.interaction.selected = { layer: state.tool.targetLayer, uid: shape._uid };
  state.interaction.polyDraft = [];
  state.tool.active = 'select';
  syncToolButtons();
  markDirty();
  renderLayersAndEditor();
  renderMainCanvas();
  callbacks.schedulePreviewFetch();
}

export function addOverlayEntry(raw) {
  const palette = theme.overlayPalette;
  const overlays = state.overlays.items;
  const existingIdx = raw.id ? overlays.findIndex((item) => item.id === raw.id) : -1;
  if (existingIdx >= 0) {
    const existing = overlays[existingIdx];
    const defaultColor = safeColor(
      raw.color,
      existing.defaultColor || palette[existingIdx % palette.length]
    );
    overlays[existingIdx] = {
      ...raw,
      visible: existing.visible !== false,
      defaultColor,
    };
  } else {
    const color = safeColor(raw.color, palette[overlays.length % palette.length]);
    overlays.push({ ...raw, visible: true, defaultColor: color });
  }
  state.overlays.staticVersion += 1;
  renderOverlaysList();
  renderMainCanvas();
}

export async function uploadRegionFile(file, role = 'overlay') {
  if (!file) return;
  const limit =
    (state.meta && state.meta.upload_limits && state.meta.upload_limits.max_bytes) ||
    5 * 1024 * 1024;
  if (file.size > limit) {
    showToast(`${file.name} exceeds ${Math.round(limit / (1024 * 1024))} MB upload limit.`, 'error');
    return;
  }
  try {
    const text = await file.text();
    const data = await apiFetch('/api/overlay/upload', {
      method: 'POST',
      body: { name: file.name, text, role },
    });
    if (role === 'arm' && data.role === 'arm') {
      const armWarns = Array.isArray(data.warnings) ? data.warnings : [];
      state.arm.available = true;
      state.arm.apply = true;
      state.arm.visible = true;
      state.arm.regions = data.regions;
      state.arm.warnings = armWarns;
      state.overlays.staticVersion += 1;
      markDirty();
      renderArmPanel();
      callbacks.renderWarnings((state.preview && state.preview.warnings) || []);
      renderMainCanvas();
      callbacks.schedulePreviewFetch();
      showToast(
        armWarns.length > 0
          ? `Loaded ARM exclusion (${data.regions.shapes.length} shapes) with ` +
            `${armWarns.length} warning(s): ${armWarns[0]}`
          : `Loaded ARM exclusion (${data.regions.shapes.length} shapes).`,
        armWarns.length > 0 ? 'warn' : 'success',
        armWarns.length > 0 ? 6000 : 3800
      );
    } else if (data.overlay) {
      addOverlayEntry(data.overlay);
      const warns = data.overlay.warnings || [];
      showToast(
        warns.length > 0
          ? `Overlay ${data.overlay.name} loaded with ${warns.length} warning(s).`
          : `Overlay ${data.overlay.name} loaded.`,
        warns.length > 0 ? 'warn' : 'success'
      );
    }
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, 'error');
  }
}

export async function openBrowseDialog(dir = null) {
  dom.browseError.classList.add('hidden');
  if (!dom.browseDialog.open) dom.browseDialog.showModal();
  const qs = dir ? `?dir=${encodeURIComponent(dir)}` : '';
  try {
    const data = await apiFetch(`/api/browse${qs}`);
    state.browse = { dir: data.dir, parent: data.parent, rootDir: data.root_dir };
    dom.browseCurrentDir.textContent = data.dir;
    dom.browseUpBtn.disabled = !data.parent;
    dom.browseEntries.replaceChildren();

    if (data.dirs.length === 0 && data.files.length === 0) {
      dom.browseEntries.appendChild(el('li', 'empty-note', 'No subdirectories or .reg files here.'));
      return;
    }

    for (const dirEntry of data.dirs) {
      const li = el('li', 'browse-item');
      li.append(el('span', '', `${dirEntry.name}/`), el('span', 'browse-item-kind', 'DIR'));
      li.addEventListener('click', () => openBrowseDialog(dirEntry.path));
      dom.browseEntries.appendChild(li);
    }
    for (const fileEntry of data.files) {
      const li = el('li', 'browse-item');
      li.append(el('span', '', fileEntry.name), el('span', 'browse-item-kind', `${fileEntry.size} B`));
      li.addEventListener('click', async () => {
        try {
          const loaded = await apiFetch('/api/overlay/load', {
            method: 'POST',
            body: { path: fileEntry.path },
          });
          if (loaded.overlay) addOverlayEntry(loaded.overlay);
          dom.browseDialog.close('loaded');
          showToast(`Loaded overlay ${fileEntry.name}.`, 'success');
        } catch (err) {
          dom.browseError.textContent = err.message;
          dom.browseError.classList.remove('hidden');
        }
      });
      dom.browseEntries.appendChild(li);
    }
  } catch (err) {
    dom.browseError.textContent = err.message;
    dom.browseError.classList.remove('hidden');
  }
}

export function openCanonicalizeDialog(pendingAction) {
  state.editor.pendingAction = pendingAction;
  dom.canonDialog.showModal();
}
