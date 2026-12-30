/* Gun-cycle (Gun_ID) full-lifecycle degradation explorer for Data Center. */
(() => {
  "use strict";
  const { $, api, escape: esc } = P2;
  const say = (zh, en) => (P2.lang() === "en" ? en : zh);
  const fmt = (v, d = 1) => (Number.isFinite(v) ? P2Display.number(v, d) : "—");
  const cssVar = (name, fallback) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

  let catalog = null;
  let selectedId = null;
  let clockMode = "energized";
  let filterText = "";
  let activeSeries = null;
  let loadingCatalog = false;
  let loadingSeries = false;
  let hoverIdx = -1;
  let chartObserver = null;

  function root() {
    return $("cyclesView");
  }

  function filteredCycles() {
    const list = catalog?.cycles || [];
    const q = filterText.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (c) =>
        String(c.gun_id || "").toLowerCase().includes(q) ||
        String(c.id || "").toLowerCase().includes(q) ||
        String(c.start || "").includes(q) ||
        String(c.end || "").includes(q),
    );
  }

  function cycleBadges(c) {
    const chips = [];
    if (c.low_voltage_lt51_sec > 0) {
      chips.push(`<span class="cycle-chip cycle-chip--alarm">${say(`低压 ${c.low_voltage_lt51_sec}s`, `Low V ${c.low_voltage_lt51_sec}s`)}</span>`);
    }
    if (c.feed_outside_sec > 0) {
      chips.push(`<span class="cycle-chip cycle-chip--warn">${say(`送粉 ${c.feed_outside_sec}s`, `Feed ${c.feed_outside_sec}s`)}</span>`);
    }
    if (c.gun_hours_start != null && c.gun_hours_start <= 0.5) {
      chips.push(`<span class="cycle-chip cycle-chip--ok">${say("完整新枪", "Fresh gun")}</span>`);
    }
    if (!chips.length) {
      chips.push(`<span class="cycle-chip">${say("无越界", "Normal")}</span>`);
    }
    return chips.join("");
  }

  function renderSvgChart(kind, rows, thresholds, width, height) {
    const W = Math.max(300, Math.round(width || 720));
    const H = Math.max(116, Math.round(height || 175));
    const pad = { l: 44, r: 14, t: 12, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const isVolt = kind === "voltage";
    const vals = rows.map((r) => (isVolt ? r.v_med : r.fr_med)).filter(Number.isFinite);
    if (!vals.length) {
      return `<svg class="cycle-chart-svg" viewBox="0 0 ${W} ${H}"><text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${cssVar("--ds-on-surface-muted", "#8a8599")}" font-size="12">${esc(say("该周期无有效加工段数据", "No processing data in this cycle"))}</text></svg>`;
    }

    const xs = rows.map((r) => (clockMode === "calendar" ? r.epoch_s : r.x));
    const xMin = xs[0], xMax = xs[xs.length - 1] > xMin ? xs[xs.length - 1] : xMin + 1;
    const sx = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * pw;

    let yMin, yMax;
    if (isVolt) {
      const mins = rows.map((r) => r.v_min).filter(Number.isFinite);
      yMin = Math.min(48.5, Math.floor(Math.min(...mins, ...vals) - 0.8));
      yMax = Math.max(58.0, Math.ceil(Math.max(...vals) + 0.8));
    } else {
      const fMins = rows.map((r) => r.fr_min).filter(Number.isFinite);
      const fMaxs = rows.map((r) => r.fr_max).filter(Number.isFinite);
      yMin = Math.max(0, Math.min(8.0, Math.floor(Math.min(...fMins, ...vals) - 0.5)));
      yMax = Math.min(20, Math.max(12.2, Math.ceil(Math.max(...fMaxs, ...vals) + 0.5)));
    }
    const sy = (v) => pad.t + ph - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin || 1)) * ph;

    const lineClr = cssVar("--ds-outline-variant", "rgba(140,136,160,.25)");
    const mutedClr = cssVar("--ds-on-surface-muted", "#8a8599");
    const mainClr = isVolt ? cssVar("--chart-1", "#6d5dfc") : cssVar("--chart-2", "#10b981");
    const alarmClr = cssVar("--ds-error", "#ef4444");
    const warnClr = cssVar("--ds-warning", "#f59e0b");

    // Y gridlines (3–4 ticks depending on height so labels never crowd)
    const yTicks = H < 155 ? 3 : 4;
    let grid = "";
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + ((yMax - yMin) * i) / yTicks;
      const y = sy(val).toFixed(1);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${lineClr}" stroke-width="1" opacity="0.5"/>`;
      grid += `<text x="${pad.l - 6}" y="${Number(y) + 3.5}" text-anchor="end" fill="${mutedClr}" font-size="10.5">${val.toFixed(1)}</text>`;
    }

    // X ticks (4–5 ticks with edge clamping so labels never clip)
    const xTicks = W < 520 ? 3 : 4;
    for (let i = 0; i <= xTicks; i++) {
      const frac = i / xTicks;
      const xv = xMin + (xMax - xMin) * frac;
      const x = sx(xv).toFixed(1);
      const anchor = i === 0 ? "start" : i === xTicks ? "end" : "middle";
      let lbl;
      if (clockMode === "calendar") {
        const nearest = rows[Math.min(rows.length - 1, Math.round(frac * (rows.length - 1)))];
        lbl = nearest ? nearest.ts.slice(5, 16) : "";
      } else {
        lbl = `${xv.toFixed(1)}h`;
      }
      grid += `<text x="${x}" y="${H - 5}" text-anchor="${anchor}" fill="${mutedClr}" font-size="10.5">${esc(lbl)}</text>`;
    }

    // Threshold bands & lines
    let thresh = "";
    if (isVolt) {
      const y51 = sy(thresholds?.voltage_low ?? 51.0).toFixed(1);
      thresh += `<rect x="${pad.l}" y="${y51}" width="${pw}" height="${Math.max(0, pad.t + ph - Number(y51)).toFixed(1)}" fill="${alarmClr}" opacity="0.07"/>`;
      thresh += `<line x1="${pad.l}" y1="${y51}" x2="${W - pad.r}" y2="${y51}" stroke="${alarmClr}" stroke-width="1.2" stroke-dasharray="5 4"/>`;
      thresh += `<text x="${W - pad.r - 4}" y="${Math.max(pad.t + 10, Number(y51) - 4)}" text-anchor="end" fill="${alarmClr}" font-size="10" font-weight="600">51.0 V</text>`;
    } else {
      const yLo = sy(thresholds?.feed_low ?? 9.1).toFixed(1);
      const yHi = sy(thresholds?.feed_high ?? 11.1).toFixed(1);
      thresh += `<rect x="${pad.l}" y="${yHi}" width="${pw}" height="${Math.max(0, Number(yLo) - Number(yHi)).toFixed(1)}" fill="${mainClr}" opacity="0.07"/>`;
      thresh += `<line x1="${pad.l}" y1="${yLo}" x2="${W - pad.r}" y2="${yLo}" stroke="${warnClr}" stroke-width="1.1" stroke-dasharray="5 4"/>`;
      thresh += `<line x1="${pad.l}" y1="${yHi}" x2="${W - pad.r}" y2="${yHi}" stroke="${warnClr}" stroke-width="1.1" stroke-dasharray="5 4"/>`;
      thresh += `<text x="${W - pad.r - 4}" y="${Math.max(pad.t + 10, Number(yHi) - 4)}" text-anchor="end" fill="${warnClr}" font-size="10" font-weight="600">9.1–11.1 g/min</text>`;
    }

    let envPath = "";
    const upperPts = [];
    const lowerPts = [];
    let mainPath = "";
    let anomDots = "";

    rows.forEach((r, idx) => {
      const xv = sx(xs[idx]);
      const med = isVolt ? r.v_med : r.fr_med;
      if (!Number.isFinite(med)) return;
      const ym = sy(med);
      mainPath += (mainPath ? "L" : "M") + `${xv.toFixed(1)},${ym.toFixed(1)}`;

      const hi = isVolt ? r.v_med : r.fr_max;
      const lo = isVolt ? r.v_min : r.fr_min;
      if (Number.isFinite(hi) && Number.isFinite(lo)) {
        upperPts.push(`${xv.toFixed(1)},${sy(hi).toFixed(1)}`);
        lowerPts.push(`${xv.toFixed(1)},${sy(lo).toFixed(1)}`);
      }
      if (isVolt && r.low_v_sec > 0 && Number.isFinite(r.v_min)) {
        anomDots += `<circle cx="${xv.toFixed(1)}" cy="${sy(r.v_min).toFixed(1)}" r="2.6" fill="${alarmClr}" opacity="0.9"/>`;
      } else if (!isVolt && r.bad_fr_sec > 0) {
        const yBad = Number.isFinite(r.fr_min) && r.fr_min < 9.1 ? sy(r.fr_min) : sy(r.fr_max ?? med);
        anomDots += `<circle cx="${xv.toFixed(1)}" cy="${yBad.toFixed(1)}" r="2.4" fill="${warnClr}" opacity="0.88"/>`;
      }
    });

    if (upperPts.length > 1) {
      envPath = `<path d="M${upperPts.join("L")}L${lowerPts.reverse().join("L")}Z" fill="${mainClr}" opacity="0.14"/>`;
    }

    let cross = "";
    if (hoverIdx >= 0 && hoverIdx < rows.length) {
      const r = rows[hoverIdx];
      const hx = sx(xs[hoverIdx]).toFixed(1);
      const val = isVolt ? r.v_med : r.fr_med;
      cross += `<line x1="${hx}" y1="${pad.t}" x2="${hx}" y2="${pad.t + ph}" stroke="${mutedClr}" stroke-width="1" stroke-dasharray="3 3"/>`;
      if (Number.isFinite(val)) {
        cross += `<circle cx="${hx}" cy="${sy(val).toFixed(1)}" r="3.8" fill="${mainClr}" stroke="${cssVar("--ds-card", "#161320")}" stroke-width="2"/>`;
      }
    }

    return `<svg class="cycle-chart-svg" data-cycle-chart="${kind}" data-pad-l="${pad.l}" data-pad-r="${pad.r}" data-w="${W}" viewBox="0 0 ${W} ${H}">${grid}${thresh}${envPath}<path d="${mainPath}" fill="none" stroke="${mainClr}" stroke-width="1.9" stroke-linejoin="round"/>${anomDots}${cross}</svg>`;
  }

  function updateReadouts() {
    const rows = activeSeries?.rows || [];
    const r = hoverIdx >= 0 && hoverIdx < rows.length ? rows[hoverIdx] : null;
    const vEl = root()?.querySelector("[data-readout='voltage']");
    const fEl = root()?.querySelector("[data-readout='feed']");
    if (vEl) {
      vEl.textContent = r
        ? `${r.ts.slice(5, 19)} · ${say("带电", "En")} ${r.x.toFixed(2)}h · P50 ${fmt(r.v_med, 2)} V (${say("最低", "Min")} ${fmt(r.v_min, 2)} V)`
        : say("悬停查看该时刻电压", "Hover to inspect voltage");
    }
    if (fEl) {
      fEl.textContent = r
        ? `${r.ts.slice(5, 19)} · P50 ${fmt(r.fr_med, 2)} g/min (${fmt(r.fr_min, 2)}–${fmt(r.fr_max, 2)}) · ${fmt(r.current, 0)} A`
        : say("悬停查看该时刻送粉速率", "Hover to inspect feed rate");
    }
  }

  function paintChartsOnly() {
    const host = root()?.querySelector("#cycleChartsHost");
    if (!host || !activeSeries) return;
    const rows = activeSeries.rows || [];
    const th = activeSeries.thresholds || {};
    host.querySelectorAll("[data-chart-slot]").forEach((slot) => {
      const kind = slot.dataset.chartSlot;
      const rect = slot.getBoundingClientRect();
      slot.innerHTML = renderSvgChart(kind, rows, th, rect.width, rect.height);
    });
    updateReadouts();
  }

  function renderMain() {
    const main = root()?.querySelector("#cyclesMain");
    if (!main) return;
    if (chartObserver) { chartObserver.disconnect(); chartObserver = null; }
    const cycle = (catalog?.cycles || []).find((c) => c.id === selectedId);
    if (!cycle) {
      main.innerHTML = `<div class="cycles-empty"><strong>${esc(say("请选择左侧喷枪周期", "Select a gun cycle on the left"))}</strong></div>`;
      return;
    }

    const s = activeSeries?.summary || {};
    const vStartEnd =
      s.voltage_start_v != null && s.voltage_end_v != null
        ? `${fmt(s.voltage_start_v, 1)} → ${fmt(s.voltage_end_v, 1)} V`
        : cycle.voltage_p50 != null
          ? `${fmt(cycle.voltage_p50, 1)} V`
          : "—";
    const ghText =
      cycle.gun_hours_start != null && cycle.gun_hours_end != null
        ? `${fmt(cycle.gun_hours_start, 1)} → ${fmt(cycle.gun_hours_end, 1)}`
        : "—";

    const openBtn = cycle.in_real_range
      ? `<button type="button" class="cycles-open-btn" id="openCycleInTrends">${esc(say("参数对照", "Signals"))}</button>`
      : "";

    main.innerHTML = `
      <header class="cycles-head">
        <div class="cycles-head-title">
          <h3>${esc(cycle.id)} · ${esc(cycle.gun_id)}</h3>
          <p>${esc(cycle.start.slice(0, 16))} ~ ${esc(cycle.end.slice(5, 16))}</p>
        </div>
        <div class="cycles-controls">
          <div class="cycles-clock-group" role="group" aria-label="${esc(say("横轴模式", "X-axis clock"))}">
            <button type="button" data-cycle-clock="energized" aria-pressed="${clockMode === "energized"}">${esc(say("累计带电", "Energized"))}</button>
            <button type="button" data-cycle-clock="calendar" aria-pressed="${clockMode === "calendar"}">${esc(say("自然时间", "Calendar"))}</button>
          </div>
          ${openBtn}
        </div>
      </header>
      <section class="cycles-kpis">
        <div class="cycle-kpi"><span>${esc(say("带电 / 加工", "Energized / Proc"))}</span><strong>${fmt(cycle.energized_hours, 1)}h / ${fmt(cycle.processing_hours, 1)}h</strong></div>
        <div class="cycle-kpi"><span>${esc(say("电压起→止", "Voltage"))}</span><strong>${esc(vStartEnd)}</strong></div>
        <div class="cycle-kpi"><span>${esc(say("低压 <51V", "Low V <51V"))}</span><strong class="${cycle.low_voltage_lt51_sec > 0 ? "is-alarm" : ""}">${fmt(cycle.low_voltage_lt51_sec, 0)} s</strong></div>
        <div class="cycle-kpi"><span>${esc(say("送粉越界", "Feed anomaly"))}</span><strong class="${cycle.feed_outside_sec > 0 ? "is-warn" : ""}">${fmt(cycle.feed_outside_sec, 0)} s</strong></div>
        <div class="cycle-kpi"><span>Gun_Hours</span><strong>${esc(ghText)}</strong></div>
      </section>
      <section class="cycle-charts" id="cycleChartsHost">
        ${
          loadingSeries
            ? `<div class="cycles-empty"><span>${esc(say("正在加载退化曲线…", "Loading degradation curves…"))}</span></div>`
            : `
            <article class="cycle-chart-card">
              <div class="cycle-chart-head">
                <h4>${esc(say("喷枪电压退化（P50 + 最低包络）", "Gun Voltage (P50 + min)"))}</h4>
                <span class="cycle-chart-readout" data-readout="voltage"></span>
              </div>
              <div class="cycle-chart-slot" data-chart-slot="voltage"></div>
            </article>
            <article class="cycle-chart-card">
              <div class="cycle-chart-head">
                <h4>${esc(say("活动料斗送粉速率（9.1–11.1 g/min）", "Active Feed Rate (9.1–11.1 g/min)"))}</h4>
                <span class="cycle-chart-readout" data-readout="feed"></span>
              </div>
              <div class="cycle-chart-slot" data-chart-slot="feed"></div>
            </article>
          `
        }
      </section>
    `;

    main.querySelectorAll("[data-cycle-clock]").forEach((btn) => {
      btn.onclick = () => {
        if (clockMode === btn.dataset.cycleClock) return;
        clockMode = btn.dataset.cycleClock;
        loadSeries(selectedId);
      };
    });

    const openTrends = main.querySelector("#openCycleInTrends");
    if (openTrends) {
      openTrends.onclick = () => {
        const sIso = cycle.start.replace(" ", "T");
        const eIso = cycle.end.replace(" ", "T");
        window.P2RealData?.explore(sIso, eIso, ["Voltage", "Feedrate_1", "Feedrate_2", "Current"]);
      };
    }

    const chartsHost = main.querySelector("#cycleChartsHost");
    if (chartsHost && !loadingSeries) {
      requestAnimationFrame(() => paintChartsOnly());
      chartObserver = new ResizeObserver(() => paintChartsOnly());
      chartObserver.observe(chartsHost);

      if (activeSeries?.rows?.length) {
        const onMove = (ev) => {
          const svg = ev.target.closest("svg[data-cycle-chart]");
          if (!svg) return;
          const rect = svg.getBoundingClientRect();
          const padL = Number(svg.dataset.padL || 44);
          const padR = Number(svg.dataset.padR || 14);
          const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left - padL) / Math.max(1, rect.width - padL - padR)));
          const rows = activeSeries.rows;
          const xs = rows.map((r) => (clockMode === "calendar" ? r.epoch_s : r.x));
          const targetX = xs[0] + frac * (xs[xs.length - 1] - xs[0]);
          let best = 0, bestDist = Infinity;
          for (let i = 0; i < xs.length; i++) {
            const d = Math.abs(xs[i] - targetX);
            if (d < bestDist) { bestDist = d; best = i; }
          }
          if (best !== hoverIdx) {
            hoverIdx = best;
            paintChartsOnly();
          }
        };
        chartsHost.addEventListener("pointermove", onMove);
        chartsHost.addEventListener("pointerleave", () => {
          if (hoverIdx !== -1) {
            hoverIdx = -1;
            paintChartsOnly();
          }
        });
      }
    }
  }

  function renderList() {
    const host = root();
    if (!host) return;
    if (loadingCatalog) {
      host.innerHTML = `<div class="cycles-empty"><span>${esc(say("正在读取喷枪周期清单…", "Loading gun cycles…"))}</span></div>`;
      return;
    }
    if (!catalog?.available || !catalog.cycles?.length) {
      host.innerHTML = `<div class="cycles-empty"><strong>${esc(say("当前数据源暂无喷枪周期（Gun_ID）记录", "No Gun_ID cycle records in this data source"))}</strong><p>${esc(say("接入公司现场历史库或包含 Gun_ID 的 Parquet 导出后即可按周期浏览。", "Connect the plant history index or a Parquet export with Gun_ID to inspect cycles."))}</p></div>`;
      return;
    }
    const items = filteredCycles();
    const srcLabel =
      catalog.source === "site_history"
        ? say("公司历史库", "Plant DB")
        : say("本地导出", "Local export");

    if (!host.querySelector(".cycles-rail")) {
      host.innerHTML = `
        <aside class="cycles-rail">
          <div class="cycles-rail-head">
            <h2>${esc(say("喷枪周期", "Gun cycles"))}</h2>
            <span id="cyclesCount"></span>
          </div>
          <input class="cycles-filter" id="cyclesFilter" type="search" placeholder="${esc(say("筛选枪号或日期…", "Filter gun ID or date…"))}" value="${esc(filterText)}" />
          <div class="cycles-list" id="cyclesList"></div>
        </aside>
        <section class="cycles-main" id="cyclesMain"></section>
      `;
      host.querySelector("#cyclesFilter").addEventListener("input", (ev) => {
        filterText = ev.target.value;
        renderList();
      });
    }

    host.querySelector("#cyclesCount").textContent = `${items.length}/${catalog.count} · ${srcLabel}`;
    const listEl = host.querySelector("#cyclesList");
    listEl.innerHTML = items
      .map(
        (c) => `
        <button type="button" class="cycle-card${c.id === selectedId ? " is-active" : ""}" data-cycle-id="${esc(c.id)}">
          <div class="cycle-card-top">
            <span class="cycle-card-id">${esc(c.id)} · ${esc(c.gun_id)}</span>
            <span class="cycle-card-badge">${fmt(c.energized_hours, 1)}h</span>
          </div>
          <div class="cycle-card-dates">${esc(c.start.slice(5, 16))} ~ ${esc(c.end.slice(5, 16))}</div>
          <div class="cycle-card-chips">${cycleBadges(c)}</div>
        </button>
      `,
      )
      .join("");

    listEl.querySelectorAll("[data-cycle-id]").forEach((btn) => {
      btn.onclick = () => {
        const id = btn.dataset.cycleId;
        if (id === selectedId && activeSeries) return;
        selectedId = id;
        hoverIdx = -1;
        listEl.querySelectorAll(".cycle-card").forEach((b) => b.classList.toggle("is-active", b.dataset.cycleId === selectedId));
        loadSeries(id);
      };
    });
    renderMain();
  }

  async function loadSeries(cycleId) {
    if (!cycleId) return;
    loadingSeries = true;
    hoverIdx = -1;
    renderMain();
    try {
      activeSeries = await api(
        `/api/real/gun-cycles/${encodeURIComponent(cycleId)}/series?clock=${encodeURIComponent(clockMode)}&points=420`,
      );
    } catch {
      activeSeries = { rows: [], summary: {}, thresholds: {} };
    } finally {
      loadingSeries = false;
      renderMain();
    }
  }

  async function open() {
    if (!catalog && !loadingCatalog) {
      loadingCatalog = true;
      renderList();
      try {
        catalog = await api("/api/real/gun-cycles");
        if (catalog?.cycles?.length && !selectedId) {
          selectedId = catalog.cycles[0].id;
        }
      } catch {
        catalog = { available: false, cycles: [] };
      } finally {
        loadingCatalog = false;
      }
      renderList();
      if (selectedId) await loadSeries(selectedId);
      return;
    }
    renderList();
    if (selectedId && !activeSeries && !loadingSeries) {
      await loadSeries(selectedId);
    }
  }

  function refreshThemeOrLang() {
    if (root()?.hidden) return;
    renderList();
  }

  window.P2GunCycles = { open, refreshThemeOrLang };
})();
