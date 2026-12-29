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
  const shortTime = (t) => {
    const s = String(t || "");
    if (s.length >= 16) return s.slice(11, 16);
    if (s.length >= 10) return s.slice(5, 10);
    return s;
  };
  let gradSeq = 0;

  function renderDual(v) {
    const e = v.electrode || {};
    const f = v.feed || {};
    const subLine = (item) => {
      const parts = [];
      if (item.minutes != null) parts.push(say(`${fmt(item.minutes, 0)} 分钟`, `${fmt(item.minutes, 0)} min`));
      if (Array.isArray(item.interval_hours) && item.interval_hours.length === 2) {
        parts.push(say(`区间 ${fmt(item.interval_hours[0], 1)}–${fmt(item.interval_hours[1], 1)} h`, `IQR ${fmt(item.interval_hours[0], 1)}–${fmt(item.interval_hours[1], 1)} h`));
      }
      if (typeof item.risk_pct === "number" && Number.isFinite(item.risk_pct)) {
        parts.push(say(`150m 风险 ${fmt(item.risk_pct, 0)}%`, `150m risk ${fmt(item.risk_pct, 0)}%`));
      }
      return parts.length ? esc(parts.join(" · ")) : "—";
    };
    const card = (label, item) => `
      <div class="vv-dual-card" data-alert="${Boolean(item.alert)}">
        <div class="vv-dual-label"><span>${esc(label)}</span><i class="vv-dot" aria-hidden="true"></i></div>
        <div class="vv-dual-val"><strong>${esc(fmt(item.hours, 1))}</strong><span>${esc(say("小时", "h"))}</span></div>
        <div class="vv-dual-sub">${subLine(item)}</div>
      </div>`;
    return `<div class="vv-dual">${card(say("电极剩余带电时间", "Electrode life"), e)}${card(say("距送粉异常时间", "Time to feed anomaly"), f)}</div>`;
  }

  function smoothPath(coords) {
    if (coords.length < 2) return "";
    if (coords.length === 2) return `M${coords[0][0]} ${coords[0][1]} L${coords[1][0]} ${coords[1][1]}`;
    let d = `M${coords[0][0]} ${coords[0][1]}`;
    for (let i = 0; i < coords.length - 1; i++) {
      const p0 = coords[Math.max(0, i - 1)];
      const p1 = coords[i];
      const p2 = coords[i + 1];
      const p3 = coords[Math.min(coords.length - 1, i + 2)];
      const cp1x = +(p1[0] + (p2[0] - p0[0]) / 6).toFixed(1);
      const cp1y = +(p1[1] + (p2[1] - p0[1]) / 6).toFixed(1);
      const cp2x = +(p2[0] - (p3[0] - p1[0]) / 6).toFixed(1);
      const cp2y = +(p2[1] - (p3[1] - p1[1]) / 6).toFixed(1);
      d += ` C${cp1x} ${cp1y} ${cp2x} ${cp2y} ${p2[0]} ${p2[1]}`;
    }
    return d;
  }

  function buildSparkSvg(series, colorIndex) {
    const rawPts = series.points || [];
    const rawTimes = series.times || [];
    // Trim leading & trailing nulls so the curve always spans the full chart width cleanly
    let first = -1, last = -1;
    for (let i = 0; i < rawPts.length; i++) {
      if (typeof rawPts[i] === "number" && Number.isFinite(rawPts[i])) {
        if (first === -1) first = i;
        last = i;
      }
    }
    if (first === -1 || last <= first) return "";
    const pts = rawPts.slice(first, last + 1);
    const times = rawTimes.slice(first, last + 1);
    const valid = pts.filter((p) => typeof p === "number" && Number.isFinite(p));
    if (valid.length < 2) return "";

    const minV = Math.min(...valid);
    const maxV = Math.max(...valid);
    const padV = (maxV - minV) * 0.12 || Math.max(Math.abs(maxV) * 0.05, 1);
    const lo = minV - padV;
    const hi = maxV + padV;
    const span = hi - lo || 1;

    const W = 360, H = 96;
    const left = 6, right = 354, top = 10, bottom = 84;
    const plotW = right - left, plotH = bottom - top;

    // Split into contiguous segments across internal gaps
    const segments = [];
    let cur = [];
    for (let i = 0; i < pts.length; i++) {
      const yv = pts[i];
      if (typeof yv !== "number" || !Number.isFinite(yv)) {
        if (cur.length) { segments.push(cur); cur = []; }
        continue;
      }
      const x = +(left + (i / (pts.length - 1)) * plotW).toFixed(1);
      const y = +(bottom - ((yv - lo) / span) * plotH).toFixed(1);
      cur.push([x, y, yv]);
    }
    if (cur.length) segments.push(cur);

    const gid = `vvg_${++gradSeq}`;
    const lineClass = colorIndex === 1 ? "vv-spark-line vv-spark-line--alt" : "vv-spark-line";
    const stopClass = colorIndex === 1 ? "vv-stop vv-stop--alt" : "vv-stop";
    const dotClass = colorIndex === 1 ? "vv-dot-end vv-dot-end--alt" : "vv-dot-end";

    const areas = [];
    const lines = [];
    const dots = [];
    for (const seg of segments) {
      if (seg.length === 1) {
        dots.push(`<circle class="${dotClass}" cx="${seg[0][0]}" cy="${seg[0][1]}" r="3"/>`);
        continue;
      }
      const lineD = smoothPath(seg);
      lines.push(`<path class="${lineClass}" d="${lineD}" fill="none" vector-effect="non-scaling-stroke"/>`);
      const areaD = `${lineD} L${seg.at(-1)[0]} ${bottom} L${seg[0][0]} ${bottom} Z`;
      areas.push(`<path d="${areaD}" fill="url(#${gid})" stroke="none"/>`);
      if (seg.length <= 16) {
        for (const [x, y] of seg) {
          dots.push(`<circle class="${dotClass}" cx="${x}" cy="${y}" r="2.6"/>`);
        }
      } else {
        const end = seg.at(-1);
        dots.push(`<circle class="${dotClass}" cx="${end[0]}" cy="${end[1]}" r="3.2"/>`);
      }
    }

    const midY = +((top + bottom) / 2).toFixed(1);
    const startLbl = shortTime(times[0]);
    const endLbl = shortTime(times.at(-1));
    const axisFoot =
      startLbl || endLbl
        ? `<div class="vv-axis-foot"><span>${esc(startLbl)}</span><span>${esc(fmt(minV, 1))} – ${esc(fmt(maxV, 1))} ${esc(series.unit)}</span><span>${esc(endLbl)}</span></div>`
        : "";

    return `
      <svg class="vv-spark-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
        <defs>
          <linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1">
            <stop class="${stopClass}" offset="0%" stop-opacity="0.22"/>
            <stop class="${stopClass}" offset="100%" stop-opacity="0"/>
          </linearGradient>
        </defs>
        <line class="vv-grid" x1="${left}" y1="${top}" x2="${right}" y2="${top}"/>
        <line class="vv-grid" x1="${left}" y1="${midY}" x2="${right}" y2="${midY}"/>
        <line class="vv-grid" x1="${left}" y1="${bottom}" x2="${right}" y2="${bottom}"/>
        ${areas.join("")}
        ${lines.join("")}
        ${dots.join("")}
      </svg>${axisFoot}`;
  }

  function renderTrend(v, idx) {
    const cards = (v.series || [])
      .map((s, si) => {
        const meanStr = s.mean != null ? fmt(s.mean, 2) : "—";
        return `
          <div class="vv-chart-card">
            <div class="vv-chart-top">
              <span class="vv-chart-title">${esc(s.label)}</span>
              <span class="vv-chart-stat"><strong>${esc(meanStr)}</strong><small>${esc(s.unit)}</small></span>
            </div>
            ${buildSparkSvg(s, si)}
          </div>`;
      })
      .join("");
    const openBtn = v.link
      ? `<button type="button" class="vv-trend-open" data-vv-open="${idx}">${esc(say("在数据中心打开 →", "Open in Data center →"))}</button>`
      : "";
    const gridClass = (v.series || []).length > 1 ? "vv-chart-grid vv-chart-grid--two" : "vv-chart-grid";
    return `<div class="vv-trend"><div class="vv-trend-head"><span>${esc(v.start)} ~ ${esc(v.end)}</span>${openBtn}</div><div class="${gridClass}">${cards}</div></div>`;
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
