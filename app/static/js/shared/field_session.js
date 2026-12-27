/* The company overview consumes live observations via SSE push with automatic HTTP fallback. */
(() => {
  if (document.documentElement.dataset.fieldLive !== 'true') return;
  const listeners = new Set();
  let snapshot = null, config = null, configRequest = null, error = '', busy = false, playing = false, timer = null, revision = 0;
  let source = null, sseBlockedUntil = 0, transport = 'sse';
  let modelId = sessionStorage.getItem('phase2FieldModel') || 'active';
  const state = () => ({ snapshot, config, error, busy, playing, controlBusy: false, modelId, sessionId: null, transport, updatedAt: snapshot?.receivedAt });
  const emit = () => listeners.forEach(fn => fn(state()));
  const stamp = value => new Date(Date.parse(value) + 8 * 3600000).toISOString().slice(0, 19) + '+08:00';

  function applySnapshot(data, requestedModel) {
    if (requestedModel !== modelId) return false;
    if (!data.connected) {
      error = document.documentElement.lang.startsWith('en') ? 'Collector unavailable' : '采集连接暂不可用';
      emit();
      return false;
    }
    const inputs = Object.fromEntries(data.values.map(f => [f.key, f.quality === 'good' && Number.isFinite(f.value) ? f.value : null]));
    const timestamp = stamp(data.window?.timestamp || data.generated_at);
    const rows = (data.window?.rows || []).map(row => ({ ...row, timestamp: stamp(row.timestamp) }));
    const inference = data.inference || {}, seq = ++revision;
    snapshot = {
      ...inference, seq, model_id: modelId, model_kind: 'real28', data_source: 'kepware_live', timestamp, receivedAt: Date.now(),
      outputs: inference.status === 'ok' && inference.outputs ? { ...inference.outputs, seq } : null,
      instrument: { seq, timestamp, inputs, fields: data.values, source: data.source, data_source: 'kepware_live', window: { rows } },
    };
    error = '';
    emit();
    return true;
  }

  function closeStream() {
    if (source) {
      source.close();
      source = null;
    }
  }

  function openStream() {
    if (!playing || document.hidden || typeof EventSource === 'undefined' || Date.now() < sseBlockedUntil) return false;
    closeStream();
    clearTimeout(timer);
    timer = null;
    modelId = sessionStorage.getItem('phase2FieldModel') || modelId;
    const requestedModel = modelId;
    const url = '/api/real/stream?model=' + encodeURIComponent(requestedModel) + '&interval=1';
    try {
      const es = new EventSource(url);
      source = es;
      transport = 'sse';
      es.addEventListener('snapshot', event => {
        if (source !== es) return;
        try {
          applySnapshot(JSON.parse(event.data), requestedModel);
        } catch {}
      });
      es.onerror = () => {
        if (source !== es) return;
        closeStream();
        sseBlockedUntil = Date.now() + 10000;
        transport = 'poll';
        if (playing) poll();
      };
      return true;
    } catch {
      sseBlockedUntil = Date.now() + 10000;
      transport = 'poll';
      return false;
    }
  }

  async function poll() {
    if (busy) return;
    busy = true;
    transport = 'poll';
    const started = Date.now(), requestedModel = modelId;
    try {
      modelId = sessionStorage.getItem('phase2FieldModel') || modelId;
      const reply = await fetch('/api/real/field-snapshot?model=' + encodeURIComponent(modelId), { signal: AbortSignal.timeout(15000) });
      if (!reply.ok) throw Error('HTTP ' + reply.status);
      const data = await reply.json();
      applySnapshot(data, requestedModel);
    } catch (cause) {
      error = cause.message;
      emit();
    } finally {
      busy = false;
      clearTimeout(timer);
      if (playing && !source) {
        if (Date.now() >= sseBlockedUntil && !document.hidden) openStream();
        else timer = setTimeout(tick, Math.max(100, 1000 - (Date.now() - started)));
      }
    }
  }

  function tick() {
    if (!playing) return;
    if (document.hidden || document.body.dataset.view !== 'overview') {
      closeStream();
      timer = setTimeout(tick, 1000);
      return;
    }
    if (!source && !openStream()) poll();
  }

  async function loadConfig() {
    if (config) return config;
    if (!configRequest) {
      configRequest = fetch('/api/simulation/config', { signal: AbortSignal.timeout(15000) })
        .then(async r => {
          if (!r.ok) throw Error('HTTP ' + r.status);
          config = await r.json();
          return config;
        })
        .finally(() => { configRequest = null; });
    }
    return configRequest;
  }

  async function start() {
    playing = true;
    if (!config) try { await loadConfig(); } catch {}
    if (!snapshot || error) {
      await poll();
    }
    if (playing && !source && !openStream() && !timer) {
      timer = setTimeout(tick, 1000);
    }
    return state();
  }

  function pause() {
    playing = false;
    closeStream();
    clearTimeout(timer);
    timer = null;
    emit();
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) closeStream();
    else if (playing && !source) openStream() || poll();
  });

  window.P2LiveSession = {
    getState: state,
    start,
    resume: start,
    reset: poll,
    loadConfig,
    configure(next) { config = next; },
    pause,
    subscribe(fn) { listeners.add(fn); fn(state()); return () => listeners.delete(fn); },
    selectModel(id) {
      modelId = id;
      sessionStorage.setItem('phase2FieldModel', id);
      closeStream();
      return playing && openStream() ? Promise.resolve(state()) : poll();
    },
  };
  addEventListener('pagehide', () => { playing = false; closeStream(); clearTimeout(timer); listeners.clear(); });
})();
