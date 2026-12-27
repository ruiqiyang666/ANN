/* One sampling clock and atomic prediction snapshot per workspace. */
(() => {
  "use strict";
  try {
    if (window.parent !== window && window.parent.location.origin === location.origin && window.parent.P2LiveSession) {
      window.P2LiveSession = window.parent.P2LiveSession;
      return;
    }
  } catch {}
  let snapshot = null, sessionId = null, modelId = "active", playing = false;
  let busy = false, controlBusy = false, revision = 0, timer, error = "", updatedAt = null;
  let pending = Promise.resolve(), starting = null, disposed = false, config = null, inFlight = null, pendingModelId = null;
  const listeners = new Set();
  const state = () => ({ snapshot, sessionId, seq: snapshot?.seq, modelId, playing, busy, controlBusy, error, updatedAt, config, pendingModelId });
  function emit() { for (const listener of listeners) listener(state()); }
  async function api(path, options = {}) {
    const timeout = typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(30000) : undefined;
    const signals = [options.signal, timeout].filter(Boolean);
    const signal = signals.length > 1 && AbortSignal.any ? AbortSignal.any(signals) : signals[0];
    const response = await fetch(path, { ...options, signal });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw Error(body.detail || `HTTP ${response.status}`);
    }
    return response.json();
  }
  const post = (path, body, signal) => api(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" }, body: JSON.stringify(body), signal });
  const close = (id) => fetch(`/api/simulation/sessions/${id}`, { method: "DELETE", keepalive: true, headers: { "X-Phase2-Request": "1" } }).catch(() => {});
  function schedule(delay = 1000) {
    clearTimeout(timer);
    if (playing && !controlBusy && !disposed) timer = setTimeout(tick, delay);
  }
  function load({ reset = false, refresh = false, model = modelId } = {}) {
    if (busy) return pending;
    const token = revision, previous = sessionId;
    const operation = { controller: new AbortController(), creates: reset || !sessionId };
    inFlight = operation;
    busy = true;
    emit();
    pending = (async () => {
      try {
        const result = operation.creates
          ? await post("/api/simulation/sessions", { model_id: model }, operation.controller.signal)
          : refresh
            ? await api(`/api/simulation/sessions/${sessionId}?model_id=${model}`, { signal: operation.controller.signal })
            : await post(`/api/simulation/sessions/${sessionId}/advance`, { expected_seq: snapshot.seq, model_id: model }, operation.controller.signal);
        if (token !== revision || disposed) {
          if (result.session_id !== previous) close(result.session_id);
          return;
        }
        if (result.instrument.seq !== result.seq || (result.outputs && result.outputs.seq !== result.seq)) {
          if (result.session_id !== previous) close(result.session_id);
          throw Error("Input and prediction sample IDs differ");
        }
        snapshot = result;
        modelId = model;
        sessionId = result.session_id;
        updatedAt = Date.now();
        error = "";
        if (previous && previous !== sessionId) close(previous);
      } catch (cause) {
        if (token !== revision || disposed) return;
        error = cause.message;
        playing = false;
        clearTimeout(timer);
        throw cause;
      } finally { if (inFlight === operation) inFlight = null; busy = false; emit(); }
    })();
    return pending;
  }
  async function control(action, { interrupt = false, model = null } = {}) {
    if (controlBusy || disposed) return;
    controlBusy = true;
    pendingModelId = model;
    revision++;
    clearTimeout(timer);
    // Advances/reads belong to the previous selection. Do not wait for their network
    // roundtrip; a refresh reads the server's latest sequence if an advance already ran.
    // Creation is never aborted: its returned session must be closed explicitly.
    if (interrupt && inFlight && !inFlight.creates) inFlight.controller.abort();
    emit();
    try { await pending.catch(() => {}); await action(); }
    finally { pendingModelId = null; controlBusy = false; emit(); schedule(); }
  }
  async function tick() {
    if (!playing || controlBusy || disposed) return;
    const token = revision, began = performance.now();
    try { if (!document.hidden) await load(); } catch {}
    if (token === revision) schedule(Math.max(0, 1000 - (performance.now() - began)));
  }
  async function start(preferredModel) {
    if (snapshot) return state();
    if (starting) return starting;
    starting = (async () => {
      try {
        if (!config) config = await api("/api/simulation/config");
        modelId = preferredModel || (config.neural ? "active" : "baseline");
        if (disposed) return;
        playing = true;
        await control(() => load({ reset: true }));
        return state();
      } catch (cause) { error = cause.message; playing = false; emit(); throw cause; }
      finally { starting = null; }
    })();
    return starting;
  }
  function pause() {
    if (controlBusy) return;
    revision++;
    playing = false;
    clearTimeout(timer);
    emit();
  }
  window.P2LiveSession = {
    getState: state, start, pause,
    configure(next) { config = next; },
    subscribe(listener) { listeners.add(listener); listener(state()); return () => listeners.delete(listener); },
    resume: () => control(async () => { playing = true; await load({ refresh: true }); }),
    reset: () => control(async () => { playing = true; await load({ reset: true }); }),
    selectModel: async (id) => {
      if (!/^[a-z][a-z0-9_]{0,31}$/.test(id) || id === modelId) return;
      return control(async () => {
      const previous = modelId;
      // The electrode models replay their own recorded mornings, so entering or leaving that group
      // starts a new session. Inside a group the models are readings of the same recorded second:
      // the replay keeps its place, which is what makes two models comparable.
      const shared = ["active", "baseline"];
      const replay = shared.includes(id) !== shared.includes(previous);
      await load({ ...(replay ? { reset: true } : { refresh: true }), model: id });
      }, { interrupt: true, model: id });
    },
  };
  addEventListener("pagehide", () => {
    disposed = true;
    revision++;
    playing = false;
    clearTimeout(timer);
    if (sessionId) close(sessionId);
    listeners.clear();
  });
})();
