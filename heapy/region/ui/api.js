import { state } from './state.js';

function extractAndClearToken() {
  const rawHash = window.location.hash || '';
  const queryPart = rawHash.startsWith('#') ? rawHash.slice(1) : rawHash;
  const params = new URLSearchParams(queryPart);
  const tok = params.get('token') || '';
  if (rawHash) {
    window.history.replaceState(null, '', window.location.pathname);
  }
  return tok;
}

const TOKEN = extractAndClearToken();

export async function apiFetch(path, options = {}) {
  if (!TOKEN) {
    throw new Error(
      'Missing session token. Open the full URL including #token=... from the terminal.'
    );
  }
  const headers = { ...(options.headers || {}), 'X-Heapy-Token': TOKEN };
  let body = options.body;
  if (body !== undefined && typeof body !== 'string') {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  const resp = await fetch(path, {
    method: options.method || 'GET',
    headers,
    body,
    cache: 'no-store',
  });
  let data = null;
  const contentType = resp.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    data = await resp.json();
  } else {
    const txt = await resp.text();
    data = txt ? { message: txt } : {};
  }
  if (!resp.ok) {
    const err = new Error((data && data.error) || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function decodeGzipFloat32(b64, expectedCount) {
  if (typeof DecompressionStream !== 'function') {
    throw new Error(
      'Browser does not support DecompressionStream("gzip") required for image decoding.'
    );
  }
  const binary = window.atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buffer = await new Response(stream).arrayBuffer();
  const view = new DataView(buffer);
  const count = buffer.byteLength / 4;
  if (count !== expectedCount) {
    throw new Error(`Decoded image length ${count} does not match expected ${expectedCount}.`);
  }
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 1) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

export function stopHeartbeat() {
  if (state.requests.heartbeatTimer !== null) {
    clearInterval(state.requests.heartbeatTimer);
    state.requests.heartbeatTimer = null;
  }
}

export function startHeartbeat(idleTimeoutSec) {
  stopHeartbeat();
  const timeoutSec = Number(idleTimeoutSec);
  if (!Number.isFinite(timeoutSec) || timeoutSec <= 0) return;
  const intervalMs = Math.max(1000, Math.min(30000, Math.floor((timeoutSec * 1000) / 3)));
  state.requests.heartbeatTimer = setInterval(() => {
    if (state.session.finished) {
      stopHeartbeat();
      return;
    }
    apiFetch('/api/heartbeat', { method: 'POST', body: {} }).catch(() => {});
  }, intervalMs);
}
