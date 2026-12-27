/* Current-data bindings shared by the migrated ANN-Zhang pages. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    escape = (x) =>
      String(x ?? "—").replace(
        /[&<>"']/g,
        (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
      );
  const requestedTheme = new URLSearchParams(location.search).get("theme");
  let lang = localStorage.getItem("haLang") || "zh",
    theme = ["light", "dark"].includes(requestedTheme) ? requestedTheme : localStorage.getItem("haTheme") || "light",
    redraw = () => {};
  const page = document.documentElement.dataset.page,
    dict = window.P2Translations?.[page] || { zh: {}, en: {} };
  Object.assign(dict.zh, {
    additionalOutputs: "更多预测指标",
    lifecycleSelectLead: "按喷枪安装顺序排列，覆盖完整更换周期与截尾周期。",
    lifecycleEventsLead: "完整事件索引；点击事件定位到对应秒的实时预测。",
    reportListHint: "选择一个输出查看独立测试结果。",
    modelSearchPlaceholder: "搜索输出",
    brandTitle: "HA 产线实时预测 · Phase2",
    pipelineNote: "实际输入 · 实际模型 · 多项输出",
    riskCalibSub: "阈值24 / 12 / 4h",
    modalTitle: "模型计算细览",
    labelModel: "当前模型",
    windowSize: "60样本 × 21项输入",
    legendNode: "实际模型计算路径",
    nearFailureLabel: "剩余件数",
    anomalyLabel: "未来5分钟异常风险",
    confidenceLabel: "剩余寿命范围（小时）",
    overviewLead: "当前21参数多输出基线与独立模拟测试。",
    recommendedModel: "当前输出测试基线",
    modelLeaderboard: "各输出测试结果",
    csvParquetFile: "CSV小样本",
    scTrainingSub: "训练报告 · 多项输出 · 模型误差",
  });
  Object.assign(dict.en, {
    additionalOutputs: "Risk details",
    lifecycleSelectLead: "Guns in installation order, including complete and censored lives.",
    lifecycleEventsLead: "Complete event index; open a timestamp in realtime prediction.",
    reportListHint: "Select an output to view its holdout report.",
    modelSearchPlaceholder: "Search outputs",
    brandTitle: "HA Realtime Prediction · Phase2",
    pipelineNote: "Actual input · actual model · complete outputs",
    riskCalibSub: "24 / 12 / 4 h thresholds",
    modalTitle: "Model computation detail",
    nearFailureLabel: "Remaining pieces",
    anomalyLabel: "Next 5 min risk",
    recommendedModel: "Current output-test baseline",
    modelLeaderboard: "Output test results",
    csvParquetFile: "CSV sample",
  });
  function translate() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-i18n]").forEach((e) => {
      const t = dict[lang]?.[e.dataset.i18n];
      if (typeof t === "string") e.textContent = t;
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((e) => {
      const t = dict[lang]?.[e.dataset.i18nPlaceholder];
      if (typeof t === "string") e.placeholder = t;
    });
    if ($("themeToggle"))
      $("themeToggle").textContent =
        lang === "zh" ? (theme === "dark" ? "浅色" : "深色") : theme === "dark" ? "Light" : "Dark";
    if ($("languageToggle")) $("languageToggle").textContent = lang === "zh" ? "English" : "中文";
  }
  window.HAtheme = {
    get: () => theme,
    set: (t, { persist = true } = {}) => {
      theme = t === "light" ? "light" : "dark";
      document.documentElement.dataset.theme = theme;
      if (persist) localStorage.setItem("haTheme", theme);
      translate();
      redraw();
      return HAtheme;
    },
  };
  window.HAi18n = {
    get: () => lang,
    set: (l, { persist = true } = {}) => {
      lang = l === "en" ? "en" : "zh";
      if (persist) localStorage.setItem("haLang", lang);
      return HAi18n;
    },
    applyDom: () => {
      translate();
      redraw();
      return HAi18n;
    },
  };
  document.documentElement.dataset.theme = theme;
  const states = {
    startup_purge: ["启动吹扫", "Startup purge"],
    ignition_settle: ["点火稳定", "Ignition"],
    feed_prepare: ["送粉准备", "Feed prepare"],
    spraying: ["喷涂", "Spraying"],
    powder_clear: ["清粉", "Powder clear"],
    exchange: ["更换工件", "Piece exchange"],
    shutdown_purge: ["停机吹扫", "Shutdown purge"],
    cooling: ["冷却", "Cooling"],
    standby: ["待机", "Standby"],
    maintenance: ["整枪更换", "Gun replacement"],
  };
  const enFields = [
    "Current",
    "Supply voltage",
    "Gun voltage",
    "Net power",
    "Primary gas flow",
    "Secondary gas flow",
    "Shroud gas flow",
    "Cooling gas flow",
    "Cooling water flow",
    "Water conductivity",
    "Kerosene back pressure",
    "Air jet",
    "Silvent air knife",
    "Feeder carrier gas",
    "Powder tank pressure",
    "Vibrator pressure",
    "Feeder disk speed",
    "Feeder stirrer speed",
    "Powder feed rate",
    "Operation state",
    "Machine message",
  ];
  const api = async (url, options = {}) => {
    // A page may start its first requests from an inline script in <head>, before the scripts
    // arrive (window.__p2Early = { url: fetch(url) }); the first matching call picks that up.
    const early = !options.method && !options.signal && window.__p2Early?.[url];
    if (early) delete window.__p2Early[url];
    const r = (early && (await early.catch(() => null))) || (await fetch(url, options));
    if (!r.ok) {
      let t = await r.text();
      try {
        t = JSON.parse(t).detail || t;
      } catch {}
      const error = Error(t);
      error.status = r.status;
      throw error;
    }
    return r.json();
  };
  let data, promise;
  const fmt = (x, n = 2) => P2Display.number(x, n);
  const color = (k) => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  function chartTime(v) {
    return typeof v === "string" && /^\d{4}-\d{2}-\d{2}T/.test(v)
      ? new Date(v.endsWith("Z") || /[+-]\d{2}:\d{2}$/.test(v) ? v : v + "Z")
          .toLocaleString("sv-SE", { timeZone: "Asia/Shanghai" })
          .replace(" ", "T")
      : v;
  }
  function plot(id, traces, layout = {}) {
    if (window.P2Locale) {
      traces = P2Locale.object(traces);
      layout = P2Locale.object(layout);
    }
    traces = traces.map((t) => ({ ...t, x: t.x?.map(chartTime) }));
    if (layout.shapes)
      layout = {
        ...layout,
        shapes: layout.shapes.map((s) => ({ ...s, x0: chartTime(s.x0), x1: chartTime(s.x1) })),
      };
    const el = $(id);
    if (!el || !el.getClientRects().length) return;
    const axis = {
      gridcolor: color("--line"),
      zerolinecolor: color("--line"),
      automargin: true,
      tickfont: { size: ["training", "realtime"].includes(page) ? 12 : 10 },
    };
    const originalWindow = page === "realtime" && id === "windowChart";
    const task = Plotly.react(
      el,
      traces,
      {
        width: el.clientWidth,
        autosize: true,
        paper_bgcolor: "transparent",
        plot_bgcolor: "transparent",
        font: {
          family: "Segoe UI, Microsoft YaHei, sans-serif",
          color: color("--muted"),
          size: 11,
        },
        colorway: ["--chart-1", "--chart-2", "--chart-3", "--chart-4", "--red"].map(color),
        margin: { l: 55, r: 25, t: 40, b: 45 },
        xaxis: axis,
        yaxis: axis,
        legend: { orientation: "h", y: 1.15, font: { size: ["training", "realtime"].includes(page) ? 12 : 10 } },
        hovermode: "x unified",
        ...(!originalWindow ? {hoverlabel: { bgcolor: color("--ds-inverse-surface"), bordercolor: "transparent", font: { color: color("--ds-inverse-on-surface"), size: 12 } }} : {}),
        ...layout,
        xaxis: { ...axis, ...(!originalWindow && traces.some(t => typeof t.x?.[0] === "string" && /^\d{4}-/.test(t.x[0])) ? { hoverformat: "%Y-%m-%d %H:%M:%S", tickformatstops: [{dtickrange:[null,60000],value:"%H:%M:%S"},{dtickrange:[60000,86400000],value:"%H:%M"},{dtickrange:[86400000,null],value:"%m-%d"}] } : {}), ...layout.xaxis },
        yaxis: { ...axis, ...layout.yaxis },
      },
      {
        responsive: true,
        ...((page === "training" && id === "heroTrendChart") || (page === "realtime" && id === "windowChart") ? { displayModeBar: false } : {}),
        displaylogo: false,
        modeBarButtonsToRemove: ["lasso2d", "select2d"],
        toImageButtonOptions: { format: "png", scale: 2 },
      },
    );
    return Promise.resolve(task).then(() => { if (!originalWindow) P2Charts.probe(el); return el; });
  }
  const line = (x, y, name, extra = {}) => ({
    x,
    y,
    name,
    type: "scatter",
    mode: "lines",
    line: { width: 1.5 },
    ...extra,
  });
  const table = (heads, rows) =>
    '<table class="p2-table"><thead><tr>' +
    heads.map((x) => "<th>" + escape(x) + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows.map((row) => "<tr>" + row.map((x) => "<td>" + x + "</td>").join("") + "</tr>").join("") +
    "</tbody></table>";
  const kv = (name, value, css = "") =>
    `<div class="p2-kv"><span>${escape(name)}</span><strong class="${css}">${escape(value)}</strong></div>`;
  const metric = (label, value, sub = "") =>
    `<article class="p2-metric"><span>${escape(label)}</span><strong>${escape(value)}</strong><small>${escape(sub)}</small></article>`;
  function fail(e) {
    if (e.status !== 503) console.error(e);
    const el = $("phase2Error");
    if (el) {
      el.hidden = false;
      el.textContent = e.message || e;
    }
  }
  function guard(fn) {
    return (...args) =>
      Promise.resolve()
        .then(() => {
          const err = $("phase2Error");
          if (err) err.hidden = true;
          return fn(...args);
        })
        .catch(fail);
  }
  function gunSelect(id = "gunSelect", value = 9) {
    $(id).innerHTML = data.manifest.guns
      .map(
        (g) =>
          `<option value="${g.gun_id}">G${String(g.gun_id).padStart(3, "0")} · ${g.censored ? "截尾" : fmt(g.life_hours, 1) + "h"} · ${g.split}</option>`,
      )
      .join("");
    $(id).value = value;
  }
  function openRealtime(gun = 9, index = 1000) {
    sessionStorage.setItem("phase2Replay", JSON.stringify({ gun, index }));
    try {
      if (parent !== window && parent.HAportal) {
        parent.HAportal.openRealtime(data.manifest.version);
        const f = [...parent.document.querySelectorAll("iframe")].find((x) =>
          x.src.includes("/workbench/realtime-ann"),
        );
        f?.contentWindow.P2Replay?.jump(gun, index);
        return;
      }
    } catch {}
    location.href = "/workbench/realtime-ann";
  }
  // Pages that draw only after their data arrives load Plotly (1.3 MB) beside the page, not in front of it.
  let plotlyLoading = null;
  const plotly = () =>
    (plotlyLoading ||= window.Plotly
      ? Promise.resolve()
      : new Promise((ok, bad) => {
          const s = document.createElement("script");
          s.src = "/static/vendor/plotly.min.js";
          s.onload = ok;
          s.onerror = () => bad(Error("图表组件未能加载"));
          document.head.append(s);
        }));
  window.P2 = {
    plotly,
    $,
    escape,
    fmt,
    percent: (x) => P2Display.percent(x),
    color,
    plot,
    line,
    table,
    kv,
    metric,
    api,
    fail,
    guard,
    gunSelect,
    openRealtime,
    say: (zh, en) => (lang === "zh" ? zh : en || zh),
    lang: () => lang,
    state: (s) => states[s]?.[lang === "zh" ? 0 : 1] || s,
    field: (k) => {
      const i = data.fields.findIndex((f) => f.key === k);
      return i < 0 ? k : lang === "zh" ? data.fields[i].name : enFields[i];
    },
    unit: (k) => data.fields.find((f) => f.key === k)?.unit || "",
    active: () => !document.hidden && !window.__haPortalHidden,
    init: ({ simulation = false } = {}) =>
      promise ||
      (promise = api(simulation ? "/api/simulation/config" : "/api/overview").then((d) => {
        data = d;
        P2.data = d;
        translate();
        return d;
      })),
    bindPrefs: (fn) => {
      redraw = guard(fn);
      $("themeToggle")?.addEventListener("click", () =>
        HAtheme.set(theme === "dark" ? "light" : "dark"),
      );
      $("languageToggle")?.addEventListener("click", () =>
        HAi18n.set(lang === "zh" ? "en" : "zh").applyDom(),
      );
      translate();
    },
    download: (value, name) => {
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
      );
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    importCSV: async (file) => {
      if (!file) throw Error("请选择CSV");
      if (file.size > 20000000) throw Error("文件上限20MB");
      return api("/api/import", {
        method: "POST",
        headers: { "X-Phase2-Request": "1", "Content-Type": "text/csv" },
        body: file,
      });
    },
  };
  window.addEventListener("storage", (e) => {
    if (e.key === "haTheme") {
      const next = localStorage.getItem("haTheme") === "dark" ? "dark" : "light";
      if (next !== theme) HAtheme.set(next, { persist: false });
    }
    if (e.key === "haLang") {
      const next = localStorage.getItem("haLang") === "en" ? "en" : "zh";
      if (next !== lang) HAi18n.set(next, { persist: false }).applyDom();
    }
  });
  // A request can finish while its iframe is hidden, so there may be no Plotly
  // element for resize to recover. Redraw cached page data when the view returns.
  window.addEventListener("phase2:visible", () => redraw());
  if (page === "data") {
    const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    // Adapted from training_workbench/frontend/shared/motion.js: attachRipples.
    document.addEventListener("pointerdown", (event) => {
      const host = event.target.closest?.("button,a.button,.sidebar-link");
      if (
        !host ||
        host.disabled ||
        host.getAttribute("aria-disabled") === "true" ||
        event.button !== 0 ||
        reducedMotion.matches
      )
        return;
      const rect = host.getBoundingClientRect(),
        size = Math.max(rect.width, rect.height) * 2;
      const span = document.createElement("span");
      span.className = "motion-ripple";
      span.setAttribute("aria-hidden", "true");
      span.style.width = span.style.height = `${size}px`;
      span.style.left = `${event.clientX - rect.left - size / 2}px`;
      span.style.top = `${event.clientY - rect.top - size / 2}px`;
      host.classList.add("motion-ripple-host");
      host.appendChild(span);
      span.addEventListener("animationend", () => span.remove(), { once: true });
      setTimeout(() => span.remove(), 600);
    });
  }
  window.addEventListener("resize", () => {
    document.querySelectorAll(".js-plotly-plot").forEach((e) => {
      if (window.Plotly && e.getClientRects().length)
        Plotly.relayout(e, { width: e.clientWidth, height: e.clientHeight });
    });
  });
})();
