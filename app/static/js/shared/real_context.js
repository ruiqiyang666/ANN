/* Shared, confirmed instrument sample across the portal and its same-origin frames. */
(() => {
  const KEY = "phase2RealContext";
  const read = () => {
    try {
      const value = JSON.parse(sessionStorage.getItem(KEY));
      if (typeof value?.source === "string" && typeof value?.time === "string")
        return { data_source: "real", source: value.source, time: value.time };
    } catch {}
    return { data_source: "real" };
  };
  const write = (source, time) => {
    const value = { data_source: "real", source, time: time.slice(0, 19) };
    sessionStorage.setItem(KEY, JSON.stringify(value));
    const root = parent !== window ? parent : window;
    root.dispatchEvent(new CustomEvent("phase2:real-context", { detail: value }));
    return value;
  };
  const query = (value = read()) => {
    const params = new URLSearchParams();
    if (value.source != null) params.set("source", value.source);
    if (value.time != null) params.set("time", value.time);
    return params.toString();
  };
  const sourceOf = (file) => (file.includes("/") ? file.slice(0, file.lastIndexOf("/")) : ".");
  window.P2RealContext = { read, write, query, sourceOf };
})();
