/* Shared Gemini-style inline visual renderer for both /chat/ and the Vega slide-over drawer. */
(() => {
  "use strict";
  const say = (zh, en) => (document.documentElement.lang?.startsWith("en") ? en : zh);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const fmt = (v, d = 1) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "—");

  function renderDual(v) {
    const e = v.electrode || {};
    const f = v.feed || {};
    const card = (label, item) => `
      <div class="vv-dual-card" data-alert="${Boolean(item.alert)}">
        <div class="vv-dual-label"><span>${esc(label)}</span><i class="vv-dot" aria-hidden="true"></i></div>
        <div class="vv-dual-val"><strong>${esc(fmt(item.hours, 1))}</strong><span>${esc(say("小时", "h"))}</span></div>
        <div class="vv-dual-sub">${item.minutes != null ? esc(say(`${fmt(item.minutes, 0)} 分钟`, `${fmt(item.minutes, 0)} min`)) : "—"}</div>
      </div>`;
    return `<div class="vv-dual">${card(say("电极剩余带电时间", "Electrode life"), e)}${card(say("距送粉异常时间", "Time to feed anomaly"), f)}</div>`;
  }

  function buildSparkSvg(points) {
    const valid = points.filter((p) => typeof p === "number" && Number.isFinite(p));
    if (valid.length < 2) return "";
    const min = Math.min(...valid);
    const max = Math.max(...valid);
    const span = max - min || 1;
    const W = 280, H = 54, pad = 5;
    const n = points.length;
    const coords = [];
    for (let i = 0; i < n; i++) {
      const yv = points[i];
      if (typeof yv !== "number" || !Number.isFinite(yv)) continue;
      const x = n > 1 ? (i / (n - 1)) * (W - pad * 2) + pad : W / 2;
      const y = H - pad - ((yv - min) / span) * (H - pad * 2);
      coords.push([+x.toFixed(1), +y.toFixed(1)]);
    }
    if (coords.length < 2) return "";
    const lineD = coords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x} ${y}`).join(" ");
    const areaD = `${lineD} L${coords.at(-1)[0]} ${H - pad} L${coords[0][0]} ${H - pad} Z`;
    return `<svg class="vv-spark-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true"><path class="vv-spark-area" d="${areaD}"/><path class="vv-spark-line" d="${lineD}"/></svg>`;
  }

  function renderTrend(v, idx) {
    const rows = (v.series || [])
      .map((s) => {
        const range = s.min != null && s.max != null ? `${fmt(s.min, 2)}–${fmt(s.max, 2)}` : "";
        const meta = [s.mean != null ? `${say("均值", "avg")} ${fmt(s.mean, 2)}` : "", range]
          .filter(Boolean)
          .join(" · ");
        return `<div class="vv-spark-row"><div class="vv-spark-meta"><strong>${esc(s.label)} (${esc(s.unit)})</strong><span>${esc(meta)}</span></div>${buildSparkSvg(s.points || [])}</div>`;
      })
      .join("");
    const openBtn = v.link
      ? `<button type="button" class="vv-trend-open" data-vv-open="${idx}">${esc(say("在数据中心查看 →", "Open in Data center →"))}</button>`
      : "";
    return `<div class="vv-trend"><div class="vv-trend-head"><span>${esc(v.start)} ~ ${esc(v.end)}</span>${openBtn}</div>${rows}</div>`;
  }

  function renderCompare(v) {
    const trs = (v.rows || [])
      .map((r) => {
        const diff = r.diff != null ? `${r.diff > 0 ? "+" : ""}${fmt(r.diff, 2)}` : "—";
        const pct = r.pct != null ? ` (${r.pct > 0 ? "+" : ""}${fmt(r.pct, 1)}%)` : "";
        const sign = r.diff > 0 ? "pos" : r.diff < 0 ? "neg" : "flat";
        return `<tr><td>${esc(r.label)}</td><td>${esc(fmt(r.baseline, 2))}</td><td>${esc(fmt(r.current, 2))} ${esc(r.unit)}</td><td class="vv-delta" data-sign="${sign}">${esc(diff + pct)}</td></tr>`;
      })
      .join("");
    return `<div class="vv-compare"><table class="vv-compare-table"><thead><tr><th>${esc(say("参数", "Signal"))}</th><th>${esc(say("基准", "Baseline"))}</th><th>${esc(say("当前", "Current"))}</th><th>${esc(say("变化", "Delta"))}</th></tr></thead><tbody>${trs}</tbody></table></div>`;
  }

  function renderHtml(visuals) {
    if (!Array.isArray(visuals) || !visuals.length) return "";
    // Deduplicate by kind so only the freshest dual_forecast card shows
    const dedup = [];
    let seenDual = false;
    for (let i = visuals.length - 1; i >= 0; i--) {
      const v = visuals[i];
      if (!v?.kind) continue;
      if (v.kind === "dual_forecast") {
        if (seenDual) continue;
        seenDual = true;
      }
      dedup.unshift(v);
    }
    const parts = dedup
      .slice(0, 3)
      .map((v, idx) => {
        if (v.kind === "dual_forecast") return renderDual(v);
        if (v.kind === "trend_spark") return renderTrend(v, idx);
        if (v.kind === "period_compare") return renderCompare(v);
        return "";
      })
      .filter(Boolean);
    return parts.length ? `<div class="vega-visuals">${parts.join("")}</div>` : "";
  }

  function bindLinks(container, visuals, onExplore) {
    if (!container || !Array.isArray(visuals)) return;
    container.querySelectorAll("[data-vv-open]").forEach((btn) => {
      const v = visuals[Number(btn.dataset.vvOpen)];
      if (!v?.link) return;
      btn.onclick = () => {
        if (typeof onExplore === "function") return onExplore(v.link);
        const portal = window.top?.HAportal;
        if (portal?.exploreData) return portal.exploreData(v.link.start, v.link.end, v.link.fields || []);
        window.location.href = "/data/?view=trends";
      };
    });
  }

  window.P2VegaVisuals = { renderHtml, bindLinks };
})();
