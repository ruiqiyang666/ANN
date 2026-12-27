/* Program-computed briefing shared by John and the maintenance calendar.
   Gun-change candidates stay proposals: confirming one opens the normal plan
   dialog, and only the person's saved plan becomes a calendar record. */
(() => {
  "use strict";
  const KEY = "phase2-gun-suggestions-v1" + (window.P2Auth?.state ? ':' + window.P2Auth.state.user.id : '');
  let request = null;
  const read = () => {
    try {
      const value = JSON.parse(localStorage.getItem(KEY));
      return value && typeof value === "object" && !Array.isArray(value) ? value : {};
    } catch {
      return {};
    }
  };
  const id = (candidate) => candidate.after_start;
  function load(force = false) {
    if (!request || force)
      request = fetch("/api/agent/briefing")
        .then((r) => (r.ok ? r.json() : Promise.reject(Error(String(r.status)))))
        .catch((error) => {
          request = null;
          throw error;
        });
    return request;
  }
  function decision(candidate) {
    return read()[id(candidate)] || "pending";
  }
  function decide(candidate, value) {
    if (window.P2Auth?.state && (!window.P2Auth.scoped || !window.P2Auth.can('records.write'))) return;
    const state = read();
    if (value === "pending") delete state[id(candidate)];
    else state[id(candidate)] = value;
    try {
      localStorage.setItem(KEY, JSON.stringify(state));
    } catch {}
    dispatchEvent(new CustomEvent("phase2:suggestions"));
  }
  const pending = (data) => (data?.gun_changes || []).filter((c) => decision(c) === "pending");
  addEventListener("storage", (event) => {
    if (event.key === KEY) dispatchEvent(new CustomEvent("phase2:suggestions"));
  });
  window.P2Briefing = { load, decision, decide, pending };
})();
