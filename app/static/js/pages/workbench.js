/* Training workbench: PlasmaSurvNet model family benchmark & 90°-rotated horizontal capability panorama.
   Read-only. Data source: /static/research/plasmasurvnet-workbench.json (strict zero-leakage protocol). */
(() => {
  "use strict";
  const { $, fmt, escape: e } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const sheet = () => $("wbSheet");
  const icon = (name) => window.DS?.icon(name) || "";
  const draw = (...args) => P2.plotly().then(() => P2.plot(...args)).catch(P2.fail);

  let data = null;
  let list = [];
  let order = [];
  let hot = null;
  let spots = new Map();
  const axes = new Map();
  const ui = { filter: "all", dir: 0, model: null, cycle: "L014" };

  // Distinct harmonious stroke palette per model (adapts cleanly to dark & light surfaces).
  const MODEL_COLOR = {
    psn_v2: "var(--ds-series-1)",
    v2_ensemble: "#38bdf8",
    v2a_liquid: "#a78bfa",
    v2b_waveconf: "#34d399",
    v2c_hier: "#f472b6",
    psn_v1: "#f59e0b",
    ruiqi_v72: "#fb7185",
    histgbdt: "var(--ds-on-surface-muted)",
    ridge: "var(--ds-outline)",
  };

  const GLOSS = {
    e_h_f60: ["电极末 1h MAE：真实寿命最后 60 工作分钟内的平均绝对误差（分钟，越低越好）", "Electrode final-60 min MAE in working minutes (lower is better)"],
    e_h_end120: ["电极末 2h MAE：距离低压异常开工最后 120 工作分钟的平均绝对误差（分钟，越低越好）", "Electrode final-2 h MAE in working minutes (lower is better)"],
    e_h_full: ["电极全程 MAE：全生命周期无上限带电倒计时的平均绝对误差（分钟，越低越好）", "Electrode full-cycle uncapped MAE in working minutes (lower is better)"],
    e_h_c: ["电极留出 C-Index：衡量预测倒计时排序与真实剩余寿命的一致性，1 为满分", "Electrode holdout concordance index (higher is better)"],
    e_l_end120: ["电极跨周期末 2h MAE：留一跨周期评估下临近终点 2 小时的平均绝对误差（分钟，越低越好）", "Electrode leave-one-cycle-out final-2 h MAE (lower is better)"],
    e_l_full: ["电极跨周期全程 MAE：留一跨周期泛化评估的全程无上限平均绝对误差（分钟，越低越好）", "Electrode leave-one-cycle-out full-cycle MAE (lower is better)"],
    e_l_c: ["电极跨周期 C-Index：留一跨周期泛化评估的整体寿命排序一致性（越高越好）", "Electrode leave-one-cycle-out concordance index (higher is better)"],
    f_h_f60: ["送粉末 1h MAE：送粉速率越界前最后 60 工作分钟的平均绝对误差（分钟，越低越好）", "Feed final-60 min MAE in working minutes (lower is better)"],
    f_h_end120: ["送粉末 2h MAE：送粉异常前最后 120 工作分钟的平均绝对误差（分钟，越低越好）", "Feed final-2 h MAE in working minutes (lower is better)"],
    f_h_full: ["送粉全程 MAE：时间留出测试全段送粉异常倒计时的平均绝对误差（分钟，越低越好）", "Feed holdout full-cycle MAE in working minutes (lower is better)"],
    f_h_auc: ["送粉留出 AUC：150 工作分钟预警窗口内发生送粉异常的 ROC-AUC 区分度（越高越好）", "Feed holdout 150-min ROC-AUC (higher is better)"],
    f_h_rec: ["送粉预警召回率：在 150 工作分钟预警窗口内提前捕获异常的比例（越高越好）", "Feed holdout 150-min recall (higher is better)"],
    f_l_full: ["送粉跨周期 MAE：留一跨周期泛化评估的送粉异常倒计时全程 MAE（分钟，越低越好）", "Feed leave-one-cycle-out full-cycle MAE (lower is better)"],
    f_l_auc: ["送粉跨周期 AUC：留一跨周期评估下 150 工作分钟预警区分度 ROC-AUC（越高越好）", "Feed leave-one-cycle-out 150-min ROC-AUC (higher is better)"],
    refmark: ["同协议传统对照基线（HistGBDT / Ridge），虚线绘制、菱形节点，不参与最优榜", "Same-protocol classical baselines (HistGBDT / Ridge), dashed lines with diamond nodes"],
    protocol: ["零泄露严格评估：特征 100% 因果、时间留出测试 + 留一跨周期泛化评估", "Zero-leakage protocol: 100% causal features, temporal holdout + leave-one-cycle-out CV"],
  };

  const tip = (key) => (GLOSS[key] ? say(GLOSS[key][0], GLOSS[key][1]) : "");
  const term = (label, key) => `<span class="wb-term" tabindex="0" data-ds-tip="${e(tip(key))}">${e(label)}</span>`;
  const numStr = (v, d = 1) => (v == null ? "—" : fmt(v, d));
  const pctStr = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

  // Every capability dimension across filters. All 8 models have exact non-null values on every panorama axis!
  const METRICS = {
    e_h_f60: { key: "e_h_f60", zh: "电极末 1h MAE", en: "Elec F60 MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_end120: { key: "e_h_end120", zh: "电极末 2h MAE", en: "Elec End2h MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_full: { key: "e_h_full", zh: "电极全程 MAE", en: "Elec Full MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_c: { key: "e_h_c", zh: "电极留出 C-Index", en: "Elec Holdout C", dirZh: "越高越好", dirEn: "Higher is better", unit: "", unitEn: "", better: "high", d: 3 },
    e_l_end120: { key: "e_l_end120", zh: "跨周期末 2h MAE", en: "CV End2h MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_full: { key: "e_l_full", zh: "跨周期全程 MAE", en: "CV Full MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_c: { key: "e_l_c", zh: "电极跨周期 C-Index", en: "Elec CV C-Index", dirZh: "越高越好", dirEn: "Higher is better", unit: "", unitEn: "", better: "high", d: 3 },
    f_h_f60: { key: "f_h_f60", zh: "送粉末 1h MAE", en: "Feed F60 MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_end120: { key: "f_h_end120", zh: "送粉末 2h MAE", en: "Feed End2h MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_full: { key: "f_h_full", zh: "送粉全程 MAE", en: "Feed Full MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_auc: { key: "f_h_auc", zh: "送粉留出 AUC", en: "Feed Holdout AUC", dirZh: "越高越好", dirEn: "Higher is better", unit: "", unitEn: "", better: "high", d: 3 },
    f_h_rec: { key: "f_h_rec", zh: "送粉预警召回率", en: "Feed Recall", dirZh: "越高越好", dirEn: "Higher is better", unit: "", unitEn: "", better: "high", share: true, d: 1 },
    f_l_full: { key: "f_l_full", zh: "送粉跨周期 MAE", en: "Feed CV MAE", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_l_auc: { key: "f_l_auc", zh: "送粉跨周期 AUC", en: "Feed CV AUC", dirZh: "越高越好", dirEn: "Higher is better", unit: "", unitEn: "", better: "high", d: 3 },
  };

  const AXIS_GROUPS = {
    all: ["e_h_end120", "e_h_full", "e_l_end120", "e_l_c", "f_h_full", "f_l_auc"],
    electrode: ["e_h_end120", "e_h_full", "e_h_c", "e_l_end120", "e_l_full", "e_l_c"],
    feed: ["f_h_end120", "f_h_full", "f_h_auc", "f_h_rec", "f_l_full", "f_l_auc"],
  };

  const FILTERS = [
    ["all", "全部", "All"],
    ["electrode", "电极寿命", "Electrode"],
    ["feed", "送粉异常", "Feed"],
  ];

  const getVal = (m, key) => m?.metrics?.[key] ?? null;
  const formatVal = (mt, v) => {
    if (v == null) return "—";
    if (mt.share) return pctStr(v);
    const u = say(mt.unit, mt.unitEn);
    return u ? `${numStr(v, mt.d)} ${u}` : numStr(v, mt.d);
  };
  const formatShort = (mt, v) => {
    if (v == null) return "—";
    if (mt.share) return `${Math.round(v * 100)}%`;
    return numStr(v, mt.d === 3 ? 2 : 0);
  };
  const merit = (mt, v) => (mt.better === "low" ? v : -v);

  // Normalized 0..1 capability position where 1 = TOP (best) and 0 = BOTTOM (worst) on each vertical axis.
  function axisOf(key) {
    if (axes.has(key)) return axes.get(key);
    const mt = METRICS[key];
    const vs = list.map((m) => getVal(m, key)).filter((v) => v != null);
    let minV = Math.min(...vs);
    let maxV = Math.max(...vs);
    const span = Math.max(1e-6, maxV - minV);
    const pad = span * 0.14;
    let lo = minV - pad;
    let hi = maxV + pad;
    if (mt.better === "low") {
      lo = Math.max(0, lo);
    } else if (mt.share || maxV <= 1.01) {
      lo = Math.max(0, Math.floor(lo * 20) / 20);
      hi = Math.min(1.0, Math.ceil(hi * 20) / 20);
    }
    // norm(v): 0 = bottom (worst), 1 = top (best)
    const norm = (v) => {
      const r = (v - lo) / Math.max(1e-6, hi - lo);
      const t = mt.better === "low" ? 1 - r : r;
      return Math.max(0.02, Math.min(0.98, t));
    };
    const ax = { mt, lo, hi, norm };
    axes.set(key, ax);
    return ax;
  }

  const seg = (id, items, current, attr, cls = "") => {
    const isFilter = id === "wbFilter";
    return `<div class="wb-seg${isFilter ? " studio-nav" : ""}${cls}" id="${id}" role="group" ${isFilter ? 'data-studio-nav data-studio-defer data-studio-stage="#wbMain"' : 'data-ds-slide data-ds-accent data-ds-stage="#wbMain"'}>${items.map(([k, label, small]) =>
      `<button class="${isFilter ? "studio-tab " : ""}${k === current ? "is-active" : ""}" aria-pressed="${k === current}" data-${attr}="${e(k)}" type="button">${e(label)}${small ? `<small>${e(small)}</small>` : ""}</button>`).join("")}</div>`;
  };
  const count = (v, d) => `<span data-count="${v}" data-d="${d}">${numStr(v, d)}</span>`;

  function build() {
    return (data?.models || []).map((m) => ({
      ...m,
      label: say(m.zh, m.en),
      kind: say(m.kind_zh, m.kind_en),
      color: MODEL_COLOR[m.id] || "var(--ds-series-1)",
    }));
  }

  const listedMetric = () => METRICS[ui.filter === "feed" ? "f_h_full" : "e_h_full"];

  // ---- Left Rail --------------------------------------------------------------------------------
  function rail() {
    const mt = listedMetric();
    let rows = [...list];
    if (ui.dir) {
      rows = rows
        .map((m, i) => [getVal(m, mt.key), i, m])
        .sort((a, b) => (a[0] == null) - (b[0] == null) || (a[0] == null ? 0 : (merit(mt, a[0]) - merit(mt, b[0])) * ui.dir) || a[1] - b[1])
        .map((x) => x[2]);
    }
    order = rows.map((m) => m.id);
    const inner = (m) => {
      const v = getVal(m, mt.key);
      return `<span class="wb-swatch" style="--c:${m.color}"></span><span class="wb-gen${m.hero ? " is-hero" : ""}">${e(m.gen)}</span><b>${e(m.label)}</b><i>${v == null ? "" : e(formatVal(mt, v))}</i>`;
    };
    return `<header class="wb-rail-head">${seg("wbFilter", FILTERS.map(([k, zh, en]) => [k, say(zh, en)]), ui.filter, "filter")}
        <div class="wb-rail-cols"><span>${e(say("模型", "Model"))}<small>${order.length}</small></span>
          <button class="wb-sort" data-sort data-dir="${ui.dir}" data-ds-tip="${e(tip(mt.key))}" type="button">${e(say(mt.zh, mt.en))}<i></i></button></div></header>
      <div class="wb-list" id="wbList">${rows.map((m) =>
        `<button class="wb-row${m.ref ? " is-ref-row" : ""}${m.hero ? " is-hero-row" : ""}" data-model="${e(m.id)}" aria-pressed="${m.id === ui.model}" type="button">${inner(m)}</button>`).join("")}</div>`;
  }

  // ---- Top Headline KPI Cards ------------------------------------------------------------------
  function records() {
    const pool = list.filter((m) => !m.ref);
    const refModel = list.find((m) => m.id === "histgbdt");
    if (!pool.length) return "";
    const bestOf = (key) => {
      const mt = METRICS[key];
      const valid = pool.filter((m) => getVal(m, key) != null);
      return valid.reduce((a, b) => (merit(mt, getVal(b, key)) < merit(mt, getVal(a, key)) ? b : a));
    };
    const deltaBadge = (m, key) => {
      const mt = METRICS[key];
      const v = getVal(m, key);
      const refV = getVal(refModel, key);
      if (v == null || refV == null || refV === 0) return "";
      const g = Math.round((v / refV - 1) * 100);
      const better = mt.better === "low" ? g < 0 : g > 0;
      return `<b class="wb-delta" data-better="${better}" data-ds-tip="${e(say(`相对 HistGBDT 基线 (${formatVal(mt, refV)})`, `vs HistGBDT baseline (${formatVal(mt, refV)})`))}">${g > 0 ? "+" : g < 0 ? "−" : ""}${Math.abs(g)}%</b>`;
    };
    const cardSpecs = {
      all: [
        ["e_h_f60", say("电极末 1h MAE", "Elec F60 MAE")],
        ["e_h_full", say("电极全程 MAE", "Elec Full MAE")],
        ["e_l_c", say("电极跨周期 C-Index", "Elec CV C-Index")],
        ["f_l_auc", say("送粉跨周期 AUC", "Feed CV AUC")],
      ],
      electrode: [
        ["e_h_f60", say("末 1h MAE", "Final 1 h MAE")],
        ["e_h_full", say("全程 MAE", "Full-cycle MAE")],
        ["e_l_end120", say("跨周期末 2h MAE", "CV End 2 h MAE")],
        ["e_l_c", say("跨周期 C-Index", "CV C-Index")],
      ],
      feed: [
        ["f_h_f60", say("末 1h MAE", "Final 1 h MAE")],
        ["f_h_full", say("全程 MAE", "Full-cycle MAE")],
        ["f_h_rec", say("150m 预警召回率", "150m Recall")],
        ["f_l_auc", say("跨周期 150m AUC", "CV 150m AUC")],
      ],
    }[ui.filter];

    return cardSpecs.map(([key, title], idx) => {
      const mt = METRICS[key];
      const m = bestOf(key);
      const v = getVal(m, key);
      const fig = mt.share
        ? `${count(+(v * 100).toFixed(1), 1)}<small>%</small>`
        : `${count(v, mt.d)}${mt.unit ? `<small>${e(say(mt.unit, mt.unitEn))}</small>` : ""}`;
      return `<button class="wb-rec" data-model="${e(m.id)}" type="button" style="--d:${idx * 65}ms">
        <span>${e(title)}</span>${deltaBadge(m, key)}<strong>${fig}</strong><em>${e(m.label)}</em></button>`;
    }).join("");
  }

  // ---- Main Stage: 90°-Rotated Horizontal Multi-Dimension Capability Panorama -------------------
  function main() {
    return `<section class="wb-card wb-field"><header><h3>${e(say("模型全景", "Model panorama"))}</h3><span class="wb-sub">${e(say("对比基线：HistGBDT", "Baseline: HistGBDT"))}</span></header>
        <div class="wb-recs">${records()}</div>
        <div class="wb-lanes is-horizontal" id="wbLanes"></div></section>`;
  }

  // 90° rotated field: 6 vertical parallel dimension axes left -> right; each model is a smooth horizontal cubic Bezier curve!
  function drawField() {
    const host = $("wbLanes");
    if (!host || !host.clientWidth) return;
    const keys = AXIS_GROUPS[ui.filter] || AXIS_GROUPS.all;
    const W = host.clientWidth;
    const slim = W < 620;
    const box = $("wbMain");
    const availH = box ? box.clientHeight - (host.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop) - 26 : 420;
    const H = Math.max(330, Math.min(470, Math.round(availH || 390)));
    const padL = slim ? 36 : 58;
    const padR = slim ? 36 : 58;
    const topY = 56;
    const botY = H - 36;
    const spanY = botY - topY;
    const colW = (W - padL - padR) / Math.max(1, keys.length - 1);
    const bedW = Math.min(slim ? 46 : 74, Math.max(34, colW * 0.46));

    spots = new Map();
    const beds = [];
    const curves = [];
    const dots = [];
    const labelsRight = [];

    // Draw vertical parallel dimension columns left -> right
    keys.forEach((key, ci) => {
      const ax = axisOf(key);
      const mt = ax.mt;
      const cx = padL + ci * colW;
      const title = say(mt.zh, mt.en);

      beds.push(`<rect class="col-bed" x="${(cx - bedW / 2).toFixed(1)}" y="${topY - 16}" width="${bedW.toFixed(1)}" height="${(spanY + 32).toFixed(1)}" rx="12"/>`);
      beds.push(`<rect class="col-glow" x="${(cx - bedW / 2).toFixed(1)}" y="${topY - 16}" width="${bedW.toFixed(1)}" height="${(spanY + 32).toFixed(1)}" rx="12" fill="url(#wbTopGlow)"/>`);
      beds.push(`<rect class="col-goal" x="${(cx - bedW / 2 + 10).toFixed(1)}" y="${topY - 16}" width="${(bedW - 20).toFixed(1)}" height="3" rx="1.5"/>`);
      beds.push(`<line class="col-track" x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${topY}" y2="${botY}"/>`);

      // Single crisp column header naming the exact metric (e.g. MAE / C-Index / AUC)
      beds.push(`<text class="col-name" x="${cx.toFixed(1)}" y="26" text-anchor="middle" tabindex="0" data-ds-tip="${e(tip(key))}">${e(title)}</text>`);

      // 4 horizontal grid/ticks along the vertical axis (top = best value, bottom = worst value)
      for (let ti = 0; ti <= 3; ti++) {
        const frac = ti / 3; // 0 = bottom (worst), 1 = top (best)
        const ty = botY - frac * spanY;
        const val = mt.better === "low"
          ? ax.hi - frac * (ax.hi - ax.lo)
          : ax.lo + frac * (ax.hi - ax.lo);
        beds.push(`<line class="col-tick" x1="${(cx - 5).toFixed(1)}" x2="${(cx + 5).toFixed(1)}" y1="${ty.toFixed(1)}" y2="${ty.toFixed(1)}"/>`);
        beds.push(`<text class="col-num" x="${(cx - bedW / 2 + 5).toFixed(1)}" y="${(ty + 3.5).toFixed(1)}" text-anchor="start">${e(formatShort(mt, val))}</text>`);
      }

      // Direction footer at bottom of first/last columns
      if (ci === 0) {
        beds.push(`<text class="col-dir" x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle">${e(say("↑ 越高越强", "↑ Higher = better"))}</text>`);
      }
    });

    // Compute (x, y) for every model across all 6 vertical axes
    // Draw baselines first, then neural models, then hero PlasmaSurvNet v2.0 on top!
    const drawOrder = [...list].sort((a, b) => (b.ref - a.ref) || (a.hero - b.hero));

    drawOrder.forEach((m, mi) => {
      const pts = [];
      const runs = [];
      let curRun = [];
      keys.forEach((key, ci) => {
        const v = getVal(m, key);
        if (v == null) {
          if (curRun.length) { runs.push(curRun); curRun = []; }
          return;
        }
        const ax = axisOf(key);
        const cx = padL + ci * colW;
        const cy = botY - ax.norm(v) * spanY;
        const pt = { x: cx, y: cy, key, v, text: formatVal(ax.mt, v), title: say(ax.mt.zh, ax.mt.en) };
        pts.push(pt);
        curRun.push(pt);
      });
      if (curRun.length) runs.push(curRun);
      spots.set(m.id, pts);
      const cls = `wb-curve${m.hero ? " is-hero" : ""}${m.ref ? " is-ref" : ""}`;
      for (const run of runs) {
        if (run.length < 2) continue;
        // Horizontal smooth cubic Bezier curve across contiguous evaluated axes
        let d = `M${run[0].x.toFixed(1)} ${run[0].y.toFixed(1)}`;
        for (let i = 1; i < run.length; i++) {
          const a = run[i - 1], b = run[i];
          const mx = ((a.x + b.x) / 2).toFixed(1);
          d += ` C${mx} ${a.y.toFixed(1)} ${mx} ${b.y.toFixed(1)} ${b.x.toFixed(1)} ${b.y.toFixed(1)}`;
        }
        curves.push(`<path class="wb-curve-hit" data-model="${e(m.id)}" d="${d}" data-ds-tip="${e(`${m.label} · ${m.kind}`)}"/>`);
        curves.push(`<path class="${cls}" data-model="${e(m.id)}" style="--c:${m.color};--d:${mi * 45}ms" d="${d}" pathLength="1"/>`);
      }
      pts.forEach((p, pi) => {
        const r = m.hero ? 5 : 4;
        const mark = m.ref
          ? `<path class="dot" d="M0 -5 5 0 0 5 -5 0Z"/>`
          : `<circle class="dot" r="${r}"/>`;
        dots.push(`<g class="wb-pt${m.ref ? " is-ref" : ""}${m.hero ? " is-hero" : ""}" data-model="${e(m.id)}" style="--c:${m.color};--d:${Math.min(480, mi * 36 + pi * 18)}ms" transform="translate(${p.x.toFixed(1)} ${p.y.toFixed(1)})" data-ds-tip="${e(`${m.label} · ${p.title} ${p.text}`)}"><circle class="hit" r="10"/><circle class="halo" r="${r + 5}"/>${mark}</g>`);
      });
    });

    host.style.height = `${H}px`;
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${e(say("模型全景水平能力曲线：横轴为 6 项核心能力维度，纵轴越高表示能力越强", "Horizontal model capability curves across 6 evaluation dimensions"))}">
      <defs>
        <linearGradient id="wbTopGlow" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" class="glow-a"/>
          <stop offset="0.55" class="glow-b"/>
        </linearGradient>
      </defs>
      <g class="wb-cols">${beds.join("")}</g>
      <g class="wb-curves" id="wbCurves">${curves.join("")}</g>
      <g class="wb-dots">${dots.join("")}</g>
      <g id="wbTags">${labelsRight.join("")}</g>
    </svg>`;
    sync();
  }

  function sync() {
    const root = $("wbAtlas");
    if (!root) return;
    root.querySelectorAll("[data-model]").forEach((n) => {
      const id = n.dataset.model;
      n.classList.toggle("is-hot", id === hot);
      n.classList.toggle("is-sel", id === ui.model);
      if (n.classList.contains("wb-row")) n.setAttribute("aria-pressed", id === ui.model);
    });
    const host = $("wbLanes");
    const tags = $("wbTags");
    if (!host || !tags) return;
    const who = hot || ui.model;
    host.classList.toggle("has-focus", !!who);
    if (!who) {
      tags.innerHTML = "";
      return;
    }
    const pts = spots.get(who) || [];
    const W = host.clientWidth;
    tags.innerHTML = pts.map((p) => {
      const tx = Math.max(32, Math.min(W - 32, p.x));
      const ty = p.y < 76 ? p.y + 20 : p.y - 11;
      return `<text class="tag" x="${tx.toFixed(1)}" y="${ty.toFixed(1)}" text-anchor="middle">${e(p.text)}</text>`;
    }).join("");
  }

  function countUp(root) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const items = [...root.querySelectorAll("[data-count]")].map((n) => [n, +n.dataset.count, +n.dataset.d, n.textContent]);
    let t0 = 0;
    const frame = (now) => {
      t0 ||= now;
      const k = Math.min(1, (now - t0) / 650);
      const ease = 1 - (1 - k) ** 3;
      for (const [n, v, d, text] of items) {
        if (n.isConnected) n.textContent = k === 1 ? text : fmt(v * ease, d);
      }
      if (k < 1) requestAnimationFrame(frame);
    };
    if (items.length) requestAnimationFrame(frame);
  }

  // ---- Model Detail Inspector ------------------------------------------------------------------
  function inspector(m) {
    const at = order.indexOf(m.id);
    const keys = AXIS_GROUPS[ui.filter] || AXIS_GROUPS.all;
    const tool = (attr, name, label, cls = "") =>
      `<button class="wb-icon${cls}" ${attr} aria-label="${e(label)}" data-ds-tip="${e(label)}" type="button">${icon(name)}</button>`;
    const sec = (title, body, tools = "") => `<section class="wb-sec"><header><h3>${title}</h3>${tools}</header>${body}</section>`;

    const tile = (key, i) => {
      const mt = METRICS[key];
      const v = getVal(m, key);
      if (v == null) {
        return `<div class="wb-out" style="--d:${i * 55}ms"><span>${term(say(mt.zh, mt.en), key)}</span><strong>—</strong><em>${e(say("未测", "N/A"))}</em></div>`;
      }
      const ax = axisOf(key);
      const pool = list.filter((x) => getVal(x, key) != null);
      const rank = 1 + pool.filter((x) => merit(mt, getVal(x, key)) < merit(mt, v) - 1e-9).length;
      const place = say(`第 ${rank} / ${pool.length}`, `#${rank} of ${pool.length}`);
      const posPct = (x) => `${(ax.norm(x) * 100).toFixed(1)}%`; // 0% = worst (left), 100% = best (right)
      const fig = mt.share
        ? `${count(+(v * 100).toFixed(1), 1)}<small>%</small>`
        : `${count(v, mt.d)}${mt.unit ? `<small>${e(say(mt.unit, mt.unitEn))}</small>` : ""}`;
      const strip = `<div class="wb-strip" data-better="high" role="img" aria-label="${e(place)}">${pool.filter((x) => x !== m).map((x) =>
        `<i style="left:${posPct(getVal(x, key))}"></i>`).join("")}<i class="me" style="left:${posPct(v)};background:${m.color}"></i></div>`;
      return `<div class="wb-out" style="--d:${i * 55}ms"><span>${term(say(mt.zh, mt.en), key)}</span><strong>${fig}</strong>${strip}<em><b>${e(place)}</b>${e(say(mt.dirZh, mt.dirEn))}</em></div>`;
    };

    const liveBtn = m.live_id
      ? `<a class="wb-live-pill" href="/workbench/realtime-ann" data-live-model="${e(m.live_id)}">${e(say("在实时预测中查看 →", "Open in realtime →"))}</a>`
      : "";

    const parts = [
      `<header class="wb-ins-head"><div class="wb-ins-id"><span class="wb-swatch" style="--c:${m.color}"></span><span class="wb-gen${m.hero ? " is-hero" : ""}">${e(m.gen)}</span><span class="wb-sub">${e(m.params)} · ${e(m.kind)}</span></div>
        <div class="wb-ins-tools">${liveBtn}<span class="wb-sub" id="wbInsAt">${at < 0 ? "" : `${at + 1} / ${order.length}`}</span>${tool('data-step="-1"', "chevron", say("上一个模型", "Previous model"), " is-prev")}${tool('data-step="1"', "chevron", say("下一个模型", "Next model"), " is-next")}${tool("data-close", "close", say("返回模型全景", "Back to panorama"))}</div>
        <h2 id="wbInsName">${e(m.label)}</h2></header>`,
      `<div class="wb-outs" data-n="${keys.length}">${keys.map(tile).join("")}</div>`,
    ];

    // Full cross-protocol metrics table (Holdout vs LOCO-CV across Electrode & Feed)
    const minCell = (k) => { const v = getVal(m, k); return v == null ? say("未测", "N/A") : `${numStr(v, 1)} ${say("分", "m")}`; };
    const decCell = (k) => { const v = getVal(m, k); return v == null ? say("未测", "N/A") : numStr(v, 3); };
    const pctCell = (k) => { const v = getVal(m, k); return v == null ? say("未测", "N/A") : pctStr(v); };
    const rows = [
      [say("电极寿命 · 时间留出", "Electrode · Holdout"), minCell("e_h_f60"), minCell("e_h_end120"), minCell("e_h_full"), decCell("e_h_c"), decCell("e_h_auc")],
      [say("电极寿命 · 留一跨周期", "Electrode · LOCO-CV"), minCell("e_l_f60"), minCell("e_l_end120"), minCell("e_l_full"), decCell("e_l_c"), decCell("e_l_auc")],
      [say("送粉异常 · 时间留出", "Feed · Holdout"), minCell("f_h_f60"), minCell("f_h_end120"), minCell("f_h_full"), pctCell("f_h_rec"), decCell("f_h_auc")],
      [say("送粉异常 · 留一跨周期", "Feed · LOCO-CV"), "—", "—", minCell("f_l_full"), pctCell("f_l_rec"), decCell("f_l_auc")],
    ];
    parts.push(sec(
      term(say("全协议指标对照", "Cross-protocol benchmark"), "protocol"),
      `<div class="wb-scroll"><table class="wb-table"><thead><tr><th class="text">${e(say("任务与协议", "Task & split"))}</th><th>${e(say("末 1h MAE", "F60 MAE"))}</th><th>${e(say("末 2h MAE", "End2h MAE"))}</th><th>${e(say("全程 MAE", "Full MAE"))}</th><th>${e(say("C-Idx / 召回", "C-Idx / Rec"))}</th><th>${e(say("150m AUC", "150m AUC"))}</th></tr></thead><tbody>${rows.map((r) => `<tr><td class="text">${e(r[0])}</td><td>${e(r[1])}</td><td>${e(r[2])}</td><td><b>${e(r[3])}</b></td><td>${e(r[4])}</td><td>${e(r[5])}</td></tr>`).join("")}</tbody></table></div>`
    ));

    // Held-out cycle countdown trajectory (real PyTorch inference on L012 / L014)
    const lives = (data?.cycles || []).filter((c) => c.actual);
    const traj = data?.trajectories?.[m.id];
    if (traj && lives.length) {
      ui.cycle = lives.some((c) => c.id === ui.cycle) ? ui.cycle : lives[0].id;
      parts.push(sec(
        e(say("留出周期真实倒计时轨迹", "Held-out countdown trajectory")),
        `${seg("wbCycles", lives.map((c) => [c.id, c.id, m.cycles?.[c.id] == null ? "" : `${numStr(m.cycles[c.id], 0)} ${say("分", "m")}`]), ui.cycle, "cycle", " is-wrap")}<div class="wb-chart tall" id="wbTraj"></div>`
      ));
    } else if (m.cycles && Object.keys(m.cycles).length) {
      const chips = Object.entries(m.cycles).map(([cid, mae]) => `<span><b>${e(cid)}</b> ${numStr(mae, 0)} ${e(say("分", "m"))}</span>`).join("");
      parts.push(sec(e(say("各留出周期电极 MAE", "Per-cycle electrode MAE")), `<div class="wb-chips">${chips}</div>`));
    }

    return parts.join("");
  }

  function trajectory(m) {
    const c = (data?.cycles || []).find((v) => v.id === ui.cycle);
    const line = data?.trajectories?.[m.id]?.[c?.id];
    if (!c || !line) {
      $("wbTraj").innerHTML = `<p class="wb-none">${e(say("该周期暂无轨迹曲线", "No trajectory for this cycle"))}</p>`;
      return;
    }
    const x = c.actual.map((v) => +(c.actual[0] - v).toFixed(2));
    const colour = P2.color("--ds-series-1");
    const top = Math.max(c.actual[0], ...line[2]) * 1.12;
    draw("wbTraj", [
      { x, y: line[0], type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: line[2], name: say("25%–75% 区间", "25%–75% band"), type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: colour + "30", hoverinfo: "skip" },
      { ...P2.line(x, line[1], say("预测中位", "Predicted median")), hovertemplate: "%{y:,.1f} h<extra>%{fullData.name}</extra>", line: { width: 2.2, color: colour } },
      { ...P2.line(x, c.actual, say("实际剩余", "Actual remaining")), hovertemplate: "%{y:,.1f} h<extra>%{fullData.name}</extra>", line: { width: 2, color: P2.color("--ds-on-surface"), dash: "dot" } },
    ], {
      margin: { l: 52, r: 12, t: 34, b: 46 },
      legend: { orientation: "h", y: 1.13, x: 0 },
      xaxis: { title: { text: say("累计带电工作小时", "Elapsed working hours"), font: { size: 12 } }, showgrid: false, ticksuffix: " h" },
      yaxis: { range: [0, top], nticks: 6, ticksuffix: " h", title: { text: say("剩余带电小时", "Remaining working hours"), font: { size: 12 } } },
    });
  }

  // ---- Shell Lifecycle -------------------------------------------------------------------------
  const current = () => list.find((m) => m.id === ui.model) || null;
  const covering = () => { const p = $("wbInspect"); return !!p && !p.hidden && getComputedStyle(p).position === "absolute"; };

  function showRail() {
    const top = $("wbList")?.scrollTop || 0;
    P2StableDOM($("wbRail"), rail());
    window.DS?.scan($("wbRail"));
    if (window.P2StudioNav) {
      const nav = $("wbFilter");
      P2StudioNav.mount(nav);
      requestAnimationFrame(() => { if (nav.isConnected) P2StudioNav.reveal(nav); });
    }
    $("wbList").scrollTop = top;
    const at = order.indexOf(ui.model);
    if ($("wbInsAt")) $("wbInsAt").textContent = at < 0 ? "" : `${at + 1} / ${order.length}`;
  }

  function showMain(enter) {
    const root = $("wbMain");
    root.innerHTML = main();
    root.classList.toggle("is-enter", enter);
    if (enter) { countUp(root); setTimeout(() => root.classList.remove("is-enter"), 1200); }
    drawField();
    sync();
  }

  function showModel() {
    const m = current(), panel = $("wbInspect");
    $("wbAtlas").classList.toggle("has-model", !!m);
    panel.hidden = !m;
    panel.innerHTML = m ? inspector(m) : "";
    panel.scrollTop = 0;
    if (m) {
      if ($("wbTraj")) trajectory(m);
      countUp(panel);
    }
    $("wbMain").inert = $("wbRail").inert = covering();
    drawField();
    sync();
  }

  function select(id, from) {
    const was = ui.model;
    const row = (which) => $("wbRail").querySelector(`[data-model="${CSS.escape(which)}"]`);
    ui.model = id && id !== was ? id : from === "step" ? id : null;
    showModel();
    if (covering()) $("wbInspect").focus({ preventScroll: true });
    else if (ui.model) row(ui.model)?.scrollIntoView({ block: "nearest" });
    if (!ui.model && was) row(was)?.focus({ preventScroll: true });
  }

  function render() {
    $("wbTitle").textContent = say("训练工作台", "Training workbench");
    document.title = say("HA 训练工作台", "HA training workbench");
    $("wbMenuRealtime").textContent = say("实时预测", "Realtime prediction");
    if (data === null) {
      sheet().innerHTML = `<div class="wb-atlas"><div class="wb-main"><div class="wb-card ds-skeleton wb-skeleton"></div></div></div>`;
      return;
    }
    list = build();
    axes.clear();
    if (!list.length) {
      sheet().innerHTML = `<div class="wb-empty"><h2>${e(say("暂无已验证的模型训练记录", "No verified training records found"))}</h2></div>`;
      return;
    }
    if (!current()) ui.model = null;
    hot = null;
    const fresh = !$("wbAtlas");
    sheet().innerHTML = `<div class="wb-atlas" id="wbAtlas"><aside class="wb-rail" id="wbRail" aria-label="${e(say("全部模型", "All models"))}"></aside><div class="wb-main" id="wbMain"></div>
      <aside class="wb-inspect" id="wbInspect" aria-labelledby="wbInsName" tabindex="-1" hidden></aside></div>`;
    showRail();
    showMain(fresh);
    showModel();
  }

  P2.guard(async () => {
    P2.bindPrefs(render);
    const act = (ev) => {
      const key = ev.type === "keydown";
      const hit = (sel) => ev.target.closest(sel);
      const step = (by) => { const i = order.indexOf(ui.model), n = order.length; if (n) select(order[(i + by + n) % n], "step"); };
      if (key && ev.key === "Escape" && ui.model) return select(null);
      let t;
      if (key && /^Arrow(Up|Down)$/.test(ev.key) && (t = hit("button.wb-row"))) {
        ev.preventDefault();
        const rows = [...$("wbList").querySelectorAll("button.wb-row")];
        const next = rows[(rows.indexOf(t) + (ev.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length];
        next.focus();
        if (ui.model) select(next.dataset.model, "step");
        return;
      }
      if (key && ui.model && /^Arrow(Left|Right|Up|Down)$/.test(ev.key) && !hit("input,textarea,select")) {
        ev.preventDefault();
        return step(ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : -1);
      }
      if (key) return;
      if ((t = hit("a[data-live-model]"))) {
        try { sessionStorage.setItem("phase2FieldModel", t.dataset.liveModel); } catch {}
        return;
      }
      if ((t = hit("[data-filter]"))) {
        ui.filter = t.dataset.filter;
        ui.dir = 0;
        axes.clear();
        showRail();
        showMain(false);
        if (ui.model) showModel();
        return;
      }
      if (hit("[data-sort]")) {
        ui.dir = ui.dir === 0 ? 1 : ui.dir === 1 ? -1 : 0;
        showRail();
        return;
      }
      if (hit("[data-close]")) return select(null);
      if ((t = hit("[data-step]"))) return step(+t.dataset.step);
      if ((t = hit("[data-cycle]"))) {
        ui.cycle = t.dataset.cycle;
        for (const b of $("wbCycles").querySelectorAll("[data-cycle]")) {
          const on = b.dataset.cycle === ui.cycle;
          b.classList.toggle("is-active", on);
          b.setAttribute("aria-pressed", on);
        }
        const m = current();
        if (m) trajectory(m);
        return;
      }
      if ((t = hit("[data-model]"))) return select(t.dataset.model);
    };
    const point = (ev) => {
      const t = ev.target.closest?.("[data-model]");
      const next = t ? t.dataset.model : null;
      if (next !== hot) { hot = next; sync(); }
    };
    sheet().addEventListener("click", act);
    document.addEventListener("keydown", act);
    sheet().addEventListener("pointerover", point);
    sheet().addEventListener("pointerout", (ev) => {
      if (!ev.relatedTarget?.closest?.("[data-model]")) { if (hot) { hot = null; sync(); } }
    });
    sheet().addEventListener("focusin", point);
    sheet().addEventListener("focusout", (ev) => {
      if (!ev.relatedTarget?.closest?.("[data-model]")) { if (hot) { hot = null; sync(); } }
    });
    let rTimer = 0;
    window.addEventListener("resize", () => {
      clearTimeout(rTimer);
      rTimer = setTimeout(() => { if (!ui.model) drawField(); }, 90);
    });
    render();
    data = (await window.__wbResearch) || { models: [] };
    render();
  })();
})();
