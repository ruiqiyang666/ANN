/* Training workbench: PlasmaSurvNet model family benchmark & 90°-rotated horizontal capability panorama.
   Read-only. Data source: /static/research/plasmasurvnet-workbench.json (unified 6-metric zero-leakage protocol). */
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
  const ui = { filter: "all", split: "holdout", dir: 0, model: null, cycle: "L014" };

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
    e_h_near120_180: ["核心 1 · 电极 120–180m MAE：真实剩余 2–3 小时核心预警窗口内的平均绝对误差（分钟，越低越好）", "Core 1 · Electrode 120–180 min MAE in working minutes (lower is better)"],
    e_h_at150_mae: ["核心 2 · 电极 2.5h 处误差：真实剩余约 150 分钟（2.5 小时）决策点上的误差，同步查看偏早/偏晚方向（分钟，越低越好）", "Core 2 · Electrode error at 2.5 h remaining (150 min), with signed early/late bias (lower is better)"],
    e_h_lead_dev: ["核心 3 · 电极首报偏差：连续 30 秒预测 ≤150 分钟亮红灯时，首次报警提前量相对 2.5h 目标的平均偏离 |提前量−150|（分钟，越低越好）", "Core 3 · Electrode first-alert lead deviation |lead − 150m| under 30s ≤150m rule (lower is better)"],
    e_h_early_fpr: ["核心 4 · 电极远期早报率：真实剩余超过 5 小时（>300 分钟）或未失效周期中，误亮红灯的时间占比（越接近 0% 越好）", "Core 4 · Electrode early false-alarm share when real remaining > 5 h / non-failing (lower is better)"],
    e_h_jumps_ph: ["辅助 1 · 电极稳定性：每运行 1 小时，相邻 10 秒预测值突然跳变超过 30 分钟的次数（次/h，越低越好，对数刻度）", "Aux 1 · Electrode stability: adjacent 10s jumps > 30 min per working hour (lower is better, log scale)"],
    e_h_full: ["辅助 2 · 电极全程 MAE：全生命周期无上限平均绝对误差，仅作防发散辅助参考（分钟，越低越好）", "Aux 2 · Electrode full-cycle MAE, auxiliary reference only (lower is better)"],

    e_l_near_med: ["核心 1 · 电极跨周期交叉验证 120–180m 中位 MAE：按枪等权统计的典型新枪 2–3 小时误差，避免被单一极端周期拉偏（分钟，越低越好）", "Core 1 · Electrode LOCO-CV per-gun median 120–180 min MAE (lower is better)"],
    e_l_near120_180: ["核心 1 · 电极跨周期交叉验证 120–180m 全局 MAE（分钟，越低越好）", "Core 1 · Electrode LOCO-CV global 120–180 min MAE (lower is better)"],
    e_l_at150_mae: ["核心 2 · 电极跨周期交叉验证 2.5h 处误差：需在下一轮统一 6 指标 CV 中补测记录（分钟，越低越好）", "Core 2 · Electrode LOCO-CV 2.5 h error (pending unified CV re-run)"],
    e_l_lead_dev: ["核心 3 · 电极跨周期交叉验证首报偏差：各失效周期首次亮红灯提前量相对 150m 的平均偏差及漏报数（分钟，越低越好）", "Core 3 · Electrode LOCO-CV first-alert lead deviation & missed guns (lower is better)"],
    e_l_early_fpr: ["核心 4 · 电极跨周期交叉验证远期早报率：真实剩余 >300 分钟误亮红灯时间占比（越低越好）", "Core 4 · Electrode LOCO-CV >5 h early false-alarm share (lower is better)"],
    e_l_jumps_ph: ["辅助 1 · 电极跨周期交叉验证稳定性：每小时相邻 10 秒跳变 >30 分钟次数（次/h，越低越好，对数刻度）", "Aux 1 · Electrode LOCO-CV jumps > 30 min per working hour (lower is better, log scale)"],
    e_l_full: ["辅助 2 · 电极跨周期交叉验证全程 MAE，辅助参考（分钟，越低越好）", "Aux 2 · Electrode LOCO-CV full-cycle MAE, auxiliary reference (lower is better)"],

    f_h_near120_180: ["核心 1 · 送粉 120–180m MAE：距离送粉越界开工前 2–3 小时内的平均绝对误差（分钟，越低越好）", "Core 1 · Feedrate 120–180 min MAE in working minutes (lower is better)"],
    f_h_at150_mae: ["核心 2 · 送粉 2.5h 处误差：真实剩余 145–155 分钟窄窗上的平均绝对误差及偏早/偏晚方向（分钟，越低越好）", "Core 2 · Feedrate error in 145–155 min window with signed bias (lower is better)"],
    f_h_lead_dev: ["核心 3 · 送粉首报偏差：各送粉异常事件首次亮红灯（连续 30s ≤150m）相对 150m 的平均偏差及漏报事件数（分钟，越低越好）", "Core 3 · Feedrate first-alert lead deviation |lead − 150m| & missed episodes (lower is better)"],
    f_h_early_fpr: ["核心 4 · 送粉远期早报率：真实剩余 >300 分钟时误亮红灯的时间占比（越接近 0% 越好）", "Core 4 · Feedrate >5 h early false-alarm share (lower is better)"],
    f_h_jumps_ph: ["辅助 1 · 送粉稳定性：每运行 1 小时相邻 10 秒跳变 >30 分钟的次数（次/h，越低越好，对数刻度）", "Aux 1 · Feedrate stability: adjacent 10s jumps > 30 min per working hour (lower is better, log scale)"],
    f_h_full: ["辅助 2 · 送粉全程 MAE：全周期平均绝对误差，辅助参考（分钟，越低越好）", "Aux 2 · Feedrate full-cycle MAE, auxiliary reference only (lower is better)"],

    f_l_near120_180: ["核心 1 · 送粉跨周期交叉验证 120–180m MAE（分钟，越低越好）", "Core 1 · Feedrate LOCO-CV 120–180 min MAE (lower is better)"],
    f_l_at150_mae: ["核心 2 · 送粉跨周期交叉验证 2.5h 处误差：待统一 6 指标 CV 重跑补测", "Core 2 · Feedrate LOCO-CV 2.5 h error (pending unified CV re-run)"],
    f_l_lead_dev: ["核心 3 · 送粉跨周期交叉验证首报偏差：待统一 6 指标 CV 重跑补测", "Core 3 · Feedrate LOCO-CV first-alert lead deviation (pending unified CV re-run)"],
    f_l_early_fpr: ["核心 4 · 送粉跨周期交叉验证远期早报率：待统一 6 指标 CV 重跑补测", "Core 4 · Feedrate LOCO-CV >5 h early false-alarm share (pending unified CV re-run)"],
    f_l_jumps_ph: ["辅助 1 · 送粉跨周期交叉验证稳定性：待统一 6 指标 CV 重跑补测", "Aux 1 · Feedrate LOCO-CV stability (pending unified CV re-run)"],
    f_l_full: ["辅助 2 · 送粉跨周期交叉验证全程 MAE，辅助参考（分钟，越低越好）", "Aux 2 · Feedrate LOCO-CV full-cycle MAE, auxiliary reference (lower is better)"],

    protocol: ["统一 6 指标零泄露评估：4 项核心（120–180m MAE、2.5h 误差、首报偏差/漏报、>5h 远期早报）+ 2 项辅助（稳定性、全程 MAE）；亮红灯规则统一为连续 30 秒预测 ≤150 分钟", "Unified 6-metric zero-leakage protocol: 4 core + 2 auxiliary guardrails; red alert = 30s consecutive <= 150 min"],
  };

  const tip = (key) => (GLOSS[key] ? say(GLOSS[key][0], GLOSS[key][1]) : "");
  const term = (label, key) => `<span class="wb-term" tabindex="0" data-ds-tip="${e(tip(key))}">${e(label)}</span>`;
  const numStr = (v, d = 1) => (v == null ? "—" : fmt(v, d));
  const pctStr = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

  // Unified 6-metric catalog: 4 Core first, 2 Auxiliary last (for both Electrode & Feedrate across Holdout & LOCO-CV).
  const METRICS = {
    // Electrode Holdout
    e_h_near120_180: { key: "e_h_near120_180", zh: "120–180m MAE", en: "120–180m MAE", allZh: "电极 120–180m", allEn: "Elec 120–180m", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_at150_mae: { key: "e_h_at150_mae", zh: "2.5h 处误差", en: "2.5h Error", allZh: "电极 2.5h 误差", allEn: "Elec 2.5h Err", tier: "core", biasKey: "e_h_at150_bias", dirZh: "越接近 0 越好", dirEn: "Closer to 0 is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_lead_dev: { key: "e_h_lead_dev", zh: "首报偏差", en: "Alert Lead Dev", allZh: "电极首报偏差", allEn: "Elec Lead Dev", tier: "core", leadKey: "e_h_lead_med", missKey: "e_h_missed", evKey: "e_h_events", dirZh: "越近 150m 越好", dirEn: "Closer to 150m", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_h_early_fpr: { key: "e_h_early_fpr", zh: "远期早报率", en: "Early FPR >5h", allZh: "电极远期早报", allEn: "Elec Early FPR", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "", unitEn: "", better: "low", share: true, d: 1 },
    e_h_jumps_ph: { key: "e_h_jumps_ph", zh: "稳定性", en: "Stability", allZh: "电极稳定性", allEn: "Elec Stability", tier: "aux", scale: "log1p", dirZh: "越低越稳", dirEn: "Lower is steadier", unit: "次/h", unitEn: "/h", better: "low", d: 2 },
    e_h_full: { key: "e_h_full", zh: "全程 MAE", en: "Full MAE", allZh: "电极全程 MAE", allEn: "Elec Full MAE", tier: "aux", dirZh: "辅助参考", dirEn: "Aux reference", unit: "分", unitEn: "m", better: "low", d: 1 },

    // Electrode LOCO-CV
    e_l_near_med: { key: "e_l_near_med", zh: "120–180m 中位", en: "120–180m Med", allZh: "电极 CV 中位", allEn: "Elec CV Med", tier: "core", cvStats: true, dirZh: "按枪中位·越低越好", dirEn: "Per-gun median", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_near120_180: { key: "e_l_near120_180", zh: "120–180m 均值", en: "120–180m MAE", allZh: "电极 CV 120–180m", allEn: "Elec CV 120–180m", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_at150_mae: { key: "e_l_at150_mae", zh: "2.5h 处误差", en: "2.5h Error", allZh: "电极 CV 2.5h", allEn: "Elec CV 2.5h", tier: "core", biasKey: "e_l_at150_bias", dirZh: "越接近 0 越好", dirEn: "Closer to 0", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_lead_dev: { key: "e_l_lead_dev", zh: "首报偏差", en: "Alert Lead Dev", allZh: "电极 CV 首报", allEn: "Elec CV Lead", tier: "core", leadKey: "e_l_lead_med", missKey: "e_l_missed", evKey: "e_l_events", dirZh: "越近 150m 越好", dirEn: "Closer to 150m", unit: "分", unitEn: "m", better: "low", d: 1 },
    e_l_early_fpr: { key: "e_l_early_fpr", zh: "远期早报率", en: "Early FPR >5h", allZh: "电极 CV 早报", allEn: "Elec CV FPR", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "", unitEn: "", better: "low", share: true, d: 1 },
    e_l_jumps_ph: { key: "e_l_jumps_ph", zh: "稳定性", en: "Stability", allZh: "电极 CV 稳定", allEn: "Elec CV Stab", tier: "aux", scale: "log1p", dirZh: "越低越稳", dirEn: "Lower is steadier", unit: "次/h", unitEn: "/h", better: "low", d: 2 },
    e_l_full: { key: "e_l_full", zh: "全程 MAE", en: "Full MAE", allZh: "电极 CV 全程", allEn: "Elec CV Full", tier: "aux", dirZh: "辅助参考", dirEn: "Aux reference", unit: "分", unitEn: "m", better: "low", d: 1 },

    // Feed Holdout
    f_h_near120_180: { key: "f_h_near120_180", zh: "120–180m MAE", en: "120–180m MAE", allZh: "送粉 120–180m", allEn: "Feed 120–180m", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_at150_mae: { key: "f_h_at150_mae", zh: "2.5h 处误差", en: "2.5h Error", allZh: "送粉 2.5h 误差", allEn: "Feed 2.5h Err", tier: "core", biasKey: "f_h_at150_bias", dirZh: "越接近 0 越好", dirEn: "Closer to 0 is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_lead_dev: { key: "f_h_lead_dev", zh: "首报偏差", en: "Alert Lead Dev", allZh: "送粉首报偏差", allEn: "Feed Lead Dev", tier: "core", leadKey: "f_h_lead_med", missKey: "f_h_missed", evKey: "f_h_events", dirZh: "越近 150m 越好", dirEn: "Closer to 150m", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_h_early_fpr: { key: "f_h_early_fpr", zh: "远期早报率", en: "Early FPR >5h", allZh: "送粉远期早报", allEn: "Feed Early FPR", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "", unitEn: "", better: "low", share: true, d: 1 },
    f_h_jumps_ph: { key: "f_h_jumps_ph", zh: "稳定性", en: "Stability", allZh: "送粉稳定性", allEn: "Feed Stability", tier: "aux", scale: "log1p", dirZh: "越低越稳", dirEn: "Lower is steadier", unit: "次/h", unitEn: "/h", better: "low", d: 2 },
    f_h_full: { key: "f_h_full", zh: "全程 MAE", en: "Full MAE", allZh: "送粉全程 MAE", allEn: "Feed Full MAE", tier: "aux", dirZh: "辅助参考", dirEn: "Aux reference", unit: "分", unitEn: "m", better: "low", d: 1 },

    // Feed LOCO-CV
    f_l_near120_180: { key: "f_l_near120_180", zh: "120–180m MAE", en: "120–180m MAE", allZh: "送粉 CV 120–180m", allEn: "Feed CV 120–180m", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_l_at150_mae: { key: "f_l_at150_mae", zh: "2.5h 处误差", en: "2.5h Error", allZh: "送粉 CV 2.5h", allEn: "Feed CV 2.5h", tier: "core", biasKey: "f_l_at150_bias", dirZh: "越接近 0 越好", dirEn: "Closer to 0", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_l_lead_dev: { key: "f_l_lead_dev", zh: "首报偏差", en: "Alert Lead Dev", allZh: "送粉 CV 首报", allEn: "Feed CV Lead", tier: "core", leadKey: "f_l_lead_med", missKey: "f_l_missed", evKey: "f_l_events", dirZh: "越近 150m 越好", dirEn: "Closer to 150m", unit: "分", unitEn: "m", better: "low", d: 1 },
    f_l_early_fpr: { key: "f_l_early_fpr", zh: "远期早报率", en: "Early FPR >5h", allZh: "送粉 CV 早报", allEn: "Feed CV FPR", tier: "core", dirZh: "越低越好", dirEn: "Lower is better", unit: "", unitEn: "", better: "low", share: true, d: 1 },
    f_l_jumps_ph: { key: "f_l_jumps_ph", zh: "稳定性", en: "Stability", allZh: "送粉 CV 稳定", allEn: "Feed CV Stab", tier: "aux", scale: "log1p", dirZh: "越低越稳", dirEn: "Lower is steadier", unit: "次/h", unitEn: "/h", better: "low", d: 2 },
    f_l_full: { key: "f_l_full", zh: "全程 MAE", en: "Full MAE", allZh: "送粉 CV 全程", allEn: "Feed CV Full", tier: "aux", dirZh: "辅助参考", dirEn: "Aux reference", unit: "分", unitEn: "m", better: "low", d: 1 },
  };

  // Every view follows strict 4 Core (left) + 2 Aux (right) structure.
  const AXIS_GROUPS = {
    holdout: {
      all: ["e_h_near120_180", "e_h_early_fpr", "f_h_near120_180", "f_h_early_fpr", "e_h_jumps_ph", "f_h_full"],
      electrode: ["e_h_near120_180", "e_h_at150_mae", "e_h_lead_dev", "e_h_early_fpr", "e_h_jumps_ph", "e_h_full"],
      feed: ["f_h_near120_180", "f_h_at150_mae", "f_h_lead_dev", "f_h_early_fpr", "f_h_jumps_ph", "f_h_full"],
    },
    loco: {
      all: ["e_l_near_med", "e_l_lead_dev", "e_l_early_fpr", "f_l_near120_180", "e_l_jumps_ph", "f_l_full"],
      electrode: ["e_l_near_med", "e_l_at150_mae", "e_l_lead_dev", "e_l_early_fpr", "e_l_jumps_ph", "e_l_full"],
      feed: ["f_l_near120_180", "f_l_at150_mae", "f_l_lead_dev", "f_l_early_fpr", "f_l_jumps_ph", "f_l_full"],
    },
  };

  const FILTERS = [
    ["all", "全部", "All"],
    ["electrode", "电极寿命", "Electrode"],
    ["feed", "送粉速率", "Feedrate"],
  ];

  const SPLITS = [
    ["holdout", "留出测试", "Holdout"],
    ["loco", "跨周期交叉验证", "Cross-Cycle CV"],
  ];

  const activeKeys = () => (AXIS_GROUPS[ui.split] || AXIS_GROUPS.holdout)[ui.filter] || AXIS_GROUPS.holdout.all;
  const colLabel = (mt) => (ui.filter === "all" ? say(mt.allZh || mt.zh, mt.allEn || mt.en) : say(mt.zh, mt.en));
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
    if (mt.scale === "log1p") return v < 1 ? fmt(v, 1) : numStr(v, 0);
    return numStr(v, mt.d === 3 ? 2 : 0);
  };
  const formatBias = (b) => {
    if (b == null) return "";
    if (Math.abs(b) < 0.5) return say("基本无偏", "Unbiased");
    const dir = b > 0 ? say("偏晚", "late") : say("偏早", "early");
    return `${b > 0 ? "+" : "−"}${fmt(Math.abs(b), 1)}${say("分", "m")} (${dir})`;
  };
  const extraDetail = (m, mt) => {
    if (!m) return "";
    if (mt.biasKey) {
      const b = getVal(m, mt.biasKey);
      return b == null ? "" : formatBias(b);
    }
    if (mt.leadKey) {
      const ld = getVal(m, mt.leadKey);
      const ms = getVal(m, mt.missKey);
      const ev = getVal(m, mt.evKey);
      const bits = [];
      if (ld != null) bits.push(say(`提前 ${fmt(ld, 0)}m`, `Lead ${fmt(ld, 0)}m`));
      if (ms != null && ev != null) bits.push(say(`漏 ${ms}/${ev}`, `Miss ${ms}/${ev}`));
      return bits.join(" · ");
    }
    if (mt.cvStats) {
      const mean = getVal(m, "e_l_near_mean");
      const worst = getVal(m, "e_l_near_worst");
      const wid = getVal(m, "e_l_near_worst_id");
      const bits = [];
      if (mean != null) bits.push(say(`均 ${fmt(mean, 0)} 分`, `Mean ${fmt(mean, 0)}m`));
      if (worst != null) bits.push(say(`最差 ${wid || ""} ${fmt(worst, 0)} 分`, `Worst ${wid || ""} ${fmt(worst, 0)}m`));
      return bits.join(" · ");
    }
    return "";
  };

  const merit = (mt, v) => (mt.better === "low" ? v : -v);

  // Normalized 0..1 capability position where 1 = TOP (best) and 0 = BOTTOM (worst) on each vertical axis.
  function axisOf(key) {
    if (axes.has(key)) return axes.get(key);
    const mt = METRICS[key];
    const vs = list.map((m) => getVal(m, key)).filter((v) => v != null);
    if (!vs.length) {
      const emptyAx = { mt, empty: true, lo: 0, hi: 1, norm: () => 0.5, valAt: () => null };
      axes.set(key, emptyAx);
      return emptyAx;
    }
    const xf = (v) => (mt.scale === "log1p" ? Math.log1p(Math.max(0, v)) : v);
    const inv = (u) => (mt.scale === "log1p" ? Math.max(0, Math.expm1(u)) : u);
    const tvs = vs.map(xf);
    let minT = Math.min(...tvs);
    let maxT = Math.max(...tvs);
    const span = Math.max(1e-4, maxT - minT);
    const pad = span * 0.14;
    let lo = minT - pad;
    let hi = maxT + pad;
    if (mt.better === "low") {
      lo = Math.max(0, lo);
    } else if (mt.share || maxT <= 1.01) {
      lo = Math.max(0, Math.floor(lo * 20) / 20);
      hi = Math.min(1.0, Math.ceil(hi * 20) / 20);
    }
    const norm = (v) => {
      const r = (xf(v) - lo) / Math.max(1e-6, hi - lo);
      const t = mt.better === "low" ? 1 - r : r;
      return Math.max(0.03, Math.min(0.97, t));
    };
    const valAt = (frac) => {
      const u = mt.better === "low" ? hi - frac * (hi - lo) : lo + frac * (hi - lo);
      return inv(u);
    };
    const ax = { mt, empty: false, lo, hi, norm, valAt };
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

  // Left rail sorts by the #1 Core metric (120-180m MAE) of the active task & split.
  const listedMetric = () => {
    if (ui.filter === "feed") return METRICS[ui.split === "loco" ? "f_l_near120_180" : "f_h_near120_180"];
    return METRICS[ui.split === "loco" ? "e_l_near_med" : "e_h_near120_180"];
  };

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

  // ---- Top Headline KPI Cards (Always the 4 Core Metrics) --------------------------------------
  function records() {
    const pool = list.filter((m) => !m.ref);
    const refModel = list.find((m) => m.id === "histgbdt");
    if (!pool.length) return "";
    const bestOf = (key) => {
      const mt = METRICS[key];
      const valid = pool.filter((m) => getVal(m, key) != null);
      if (!valid.length) return null;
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

    const specsBySplit = {
      holdout: {
        all: [
          ["e_h_near120_180", say("电极 120–180m MAE", "Elec 120–180m MAE")],
          ["e_h_at150_mae", say("电极 2.5h 处误差", "Elec 2.5h Error")],
          ["f_h_near120_180", say("送粉 120–180m MAE", "Feed 120–180m MAE")],
          ["e_h_early_fpr", say("电极远期早报 (>5h)", "Elec Early FPR >5h")],
        ],
        electrode: [
          ["e_h_near120_180", say("120–180m MAE", "120–180m MAE")],
          ["e_h_at150_mae", say("2.5h 处误差", "2.5h Error")],
          ["e_h_lead_dev", say("首报偏差 (目标 150m)", "Alert Lead Dev")],
          ["e_h_early_fpr", say("远期早报率 (>5h)", "Early FPR >5h")],
        ],
        feed: [
          ["f_h_near120_180", say("120–180m MAE", "120–180m MAE")],
          ["f_h_at150_mae", say("2.5h 处误差", "2.5h Error")],
          ["f_h_lead_dev", say("首报偏差 (目标 150m)", "Alert Lead Dev")],
          ["f_h_early_fpr", say("远期早报率 (>5h)", "Early FPR >5h")],
        ],
      },
      loco: {
        all: [
          ["e_l_near_med", say("电极 CV 中位 MAE", "Elec CV Med MAE")],
          ["e_l_lead_dev", say("电极 CV 首报偏差", "Elec CV Lead Dev")],
          ["f_l_near120_180", say("送粉 CV 120–180m", "Feed CV 120–180m")],
          ["e_l_early_fpr", say("电极 CV 远期早报", "Elec CV Early FPR")],
        ],
        electrode: [
          ["e_l_near_med", say("120–180m 按枪中位", "120–180m Gun Med")],
          ["e_l_lead_dev", say("首报偏差 (目标 150m)", "Alert Lead Dev")],
          ["e_l_early_fpr", say("远期早报率 (>5h)", "Early FPR >5h")],
          ["e_l_jumps_ph", say("稳定性 (跳变/h)", "Stability (/h)")],
        ],
        feed: [
          ["f_l_near120_180", say("120–180m MAE", "120–180m MAE")],
          ["f_l_at150_mae", say("2.5h 处误差", "2.5h Error")],
          ["f_l_early_fpr", say("远期早报率 (>5h)", "Early FPR >5h")],
          ["f_l_full", say("全程 MAE (辅助)", "Full MAE (Aux)")],
        ],
      },
    };

    const cardSpecs = (specsBySplit[ui.split] || specsBySplit.holdout)[ui.filter];

    return cardSpecs.map(([key, title], idx) => {
      const mt = METRICS[key];
      const m = bestOf(key);
      if (!m) {
        return `<div class="wb-rec is-empty" style="--d:${idx * 65}ms">
          <span>${e(title)}</span><strong>—</strong><em>${e(say("待统一 6 指标 CV 补测", "Pending unified CV run"))}</em></div>`;
      }
      const v = getVal(m, key);
      const fig = mt.share
        ? `${count(+(v * 100).toFixed(1), 1)}<small>%</small>`
        : `${count(v, mt.d)}${mt.unit ? `<small>${e(say(mt.unit, mt.unitEn))}</small>` : ""}`;
      const sub = extraDetail(m, mt);
      const foot = sub ? `${m.label} · ${sub}` : m.label;
      return `<button class="wb-rec" data-model="${e(m.id)}" type="button" style="--d:${idx * 65}ms">
        <span>${e(title)}</span>${deltaBadge(m, key)}<strong>${fig}</strong><em>${e(foot)}</em></button>`;
    }).join("");
  }

  // ---- Main Stage: 90°-Rotated Horizontal Multi-Dimension Capability Panorama -------------------
  function main() {
    const splitSwitch = seg("wbSplit", SPLITS.map(([k, zh, en]) => [k, say(zh, en)]), ui.split, "split", " wb-split");
    return `<section class="wb-card wb-field"><header>
        <div class="wb-head-l"><h3>${e(say("模型全景", "Model panorama"))}</h3></div>
        <div class="wb-head-r">${splitSwitch}</div></header>
        <div class="wb-recs">${records()}</div>
        <div class="wb-lanes is-horizontal" id="wbLanes"></div></section>`;
  }

  // 90° rotated field: 6 vertical parallel dimension axes left -> right; each model is a smooth horizontal cubic Bezier curve!
  function drawField() {
    const host = $("wbLanes");
    if (!host || !host.clientWidth) return;
    const keys = activeKeys();
    const W = host.clientWidth;
    const slim = W < 640;
    const box = $("wbMain");
    const availH = box ? box.clientHeight - (host.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop) - 26 : 420;
    const H = Math.max(340, Math.min(470, Math.round(availH || 395)));
    const padL = slim ? 40 : 62;
    const padR = slim ? 40 : 62;
    const topY = 72;
    const botY = H - 36;
    const spanY = botY - topY;
    const colW = (W - padL - padR) / Math.max(1, keys.length - 1);
    const bedW = Math.min(slim ? 48 : 78, Math.max(36, colW * 0.48));

    spots = new Map();
    const beds = [];
    const curves = [];
    const dots = [];

    // Draw vertical parallel dimension columns left -> right
    const firstAuxIdx = keys.findIndex((k) => METRICS[k]?.tier === "aux");
    if (firstAuxIdx > 0) {
      const divX = padL + (firstAuxIdx - 0.5) * colW;
      beds.push(`<line class="col-divider" x1="${divX.toFixed(1)}" x2="${divX.toFixed(1)}" y1="6" y2="${(botY + 14).toFixed(1)}"/>`);
    }

    keys.forEach((key, ci) => {
      const ax = axisOf(key);
      const mt = ax.mt;
      const cx = padL + ci * colW;
      const title = colLabel(mt);
      const isAux = mt.tier === "aux";
      const tierText = isAux ? say("辅助", "Aux") : say("核心", "Core");
      const pillW = slim ? 34 : 40;

      beds.push(`<rect class="col-bed${isAux ? " is-aux" : ""}" x="${(cx - bedW / 2).toFixed(1)}" y="${topY - 16}" width="${bedW.toFixed(1)}" height="${(spanY + 32).toFixed(1)}" rx="12"/>`);
      if (!isAux && !ax.empty) {
        beds.push(`<rect class="col-glow" x="${(cx - bedW / 2).toFixed(1)}" y="${topY - 16}" width="${bedW.toFixed(1)}" height="${(spanY + 32).toFixed(1)}" rx="12" fill="url(#wbTopGlow)"/>`);
      }
      beds.push(`<rect class="col-goal${isAux ? " is-aux" : ""}" x="${(cx - bedW / 2 + 10).toFixed(1)}" y="${topY - 16}" width="${(bedW - 20).toFixed(1)}" height="${isAux ? 2 : 3}" rx="1.5"/>`);
      beds.push(`<line class="col-track${isAux ? " is-aux" : ""}" x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${topY}" y2="${botY}"/>`);

      // Tier pill badge + exact metric column title
      beds.push(`<rect class="col-tier-bg${isAux ? " is-aux" : ""}" x="${(cx - pillW / 2).toFixed(1)}" y="5" width="${pillW}" height="18" rx="9"/>`);
      beds.push(`<text class="col-tier${isAux ? " is-aux" : ""}" x="${cx.toFixed(1)}" y="17.5" text-anchor="middle">${e(tierText)}</text>`);
      beds.push(`<text class="col-name${isAux ? " is-aux" : ""}" x="${cx.toFixed(1)}" y="39" text-anchor="middle" tabindex="0" data-ds-tip="${e(tip(key))}">${e(title)}</text>`);

      if (ax.empty) {
        beds.push(`<text class="col-empty" x="${cx.toFixed(1)}" y="${((topY + botY) / 2).toFixed(1)}" text-anchor="middle">${e(say("待补测", "Pending"))}</text>`);
      } else {
        for (let ti = 0; ti <= 3; ti++) {
          const frac = ti / 3; // 0 = bottom (worst), 1 = top (best)
          const ty = botY - frac * spanY;
          const val = ax.valAt(frac);
          beds.push(`<line class="col-tick" x1="${(cx - 5).toFixed(1)}" x2="${(cx + 5).toFixed(1)}" y1="${ty.toFixed(1)}" y2="${ty.toFixed(1)}"/>`);
          beds.push(`<text class="col-num" x="${(cx - bedW / 2 + 5).toFixed(1)}" y="${(ty + 3.5).toFixed(1)}" text-anchor="start">${e(formatShort(mt, val))}</text>`);
        }
      }

      if (ci === 0) {
        beds.push(`<text class="col-dir" x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle">${e(say("↑ 越高越强", "↑ Higher = better"))}</text>`);
      }
    });

    // Draw baselines first, then neural models, then hero PlasmaSurvNet v2.0 on top
    const drawOrder = [...list].sort((a, b) => (b.ref - a.ref) || (a.hero - b.hero));

    drawOrder.forEach((m, mi) => {
      const pts = [];
      const runs = [];
      let curRun = [];
      keys.forEach((key, ci) => {
        const ax = axisOf(key);
        const v = getVal(m, key);
        if (ax.empty || v == null) {
          if (curRun.length) { runs.push(curRun); curRun = []; }
          return;
        }
        const cx = padL + ci * colW;
        const cy = botY - ax.norm(v) * spanY;
        const extra = extraDetail(m, ax.mt);
        const valTxt = formatVal(ax.mt, v);
        const pt = {
          x: cx,
          y: cy,
          key,
          v,
          text: valTxt,
          tipText: extra ? `${valTxt} · ${extra}` : valTxt,
          title: colLabel(ax.mt),
        };
        pts.push(pt);
        curRun.push(pt);
      });
      if (curRun.length) runs.push(curRun);
      spots.set(m.id, pts);
      const cls = `wb-curve${m.hero ? " is-hero" : ""}${m.ref ? " is-ref" : ""}`;
      for (const run of runs) {
        if (run.length < 2) continue;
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
        dots.push(`<g class="wb-pt${m.ref ? " is-ref" : ""}${m.hero ? " is-hero" : ""}" data-model="${e(m.id)}" style="--c:${m.color};--d:${Math.min(480, mi * 36 + pi * 18)}ms" transform="translate(${p.x.toFixed(1)} ${p.y.toFixed(1)})" data-ds-tip="${e(`${m.label} · ${p.title} ${p.tipText}`)}"><circle class="hit" r="10"/><circle class="halo" r="${r + 5}"/>${mark}</g>`);
      });
    });

    host.style.height = `${H}px`;
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${e(say("模型全景水平能力曲线：横轴为 4 项核心指标与 2 项辅助底线，纵轴越高表示表现越强", "Horizontal model capability curves across 4 core and 2 auxiliary metrics"))}">
      <defs>
        <linearGradient id="wbTopGlow" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" class="glow-a"/>
          <stop offset="0.55" class="glow-b"/>
        </linearGradient>
      </defs>
      <g class="wb-cols">${beds.join("")}</g>
      <g class="wb-curves" id="wbCurves">${curves.join("")}</g>
      <g class="wb-dots">${dots.join("")}</g>
      <g id="wbTags"></g>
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
      const ty = p.y < 86 ? p.y + 20 : p.y - 11;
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
    const keys = activeKeys();
    const tool = (attr, name, label, cls = "") =>
      `<button class="wb-icon${cls}" ${attr} aria-label="${e(label)}" data-ds-tip="${e(label)}" type="button">${icon(name)}</button>`;
    const sec = (title, body, tools = "") => `<section class="wb-sec"><header><h3>${title}</h3>${tools}</header>${body}</section>`;

    const tile = (key, i) => {
      const mt = METRICS[key];
      const v = getVal(m, key);
      const tierTag = mt.tier === "aux" ? `<i class="wb-tier is-aux">${e(say("辅助", "Aux"))}</i>` : `<i class="wb-tier">${e(say("核心", "Core"))}</i>`;
      if (v == null) {
        return `<div class="wb-out${mt.tier === "aux" ? " is-aux" : ""}" style="--d:${i * 55}ms"><span>${tierTag}${term(colLabel(mt), key)}</span><strong>—</strong><em>${e(say("未测 / 待补测", "N/A"))}</em></div>`;
      }
      const ax = axisOf(key);
      const pool = list.filter((x) => getVal(x, key) != null);
      const rank = 1 + pool.filter((x) => merit(mt, getVal(x, key)) < merit(mt, v) - 1e-9).length;
      const place = say(`第 ${rank} / ${pool.length}`, `#${rank} of ${pool.length}`);
      const posPct = (x) => `${(ax.norm(x) * 100).toFixed(1)}%`;
      const fig = mt.share
        ? `${count(+(v * 100).toFixed(1), 1)}<small>%</small>`
        : `${count(v, mt.d)}${mt.unit ? `<small>${e(say(mt.unit, mt.unitEn))}</small>` : ""}`;
      const strip = `<div class="wb-strip" data-better="high" role="img" aria-label="${e(place)}">${pool.filter((x) => x !== m).map((x) =>
        `<i style="left:${posPct(getVal(x, key))}"></i>`).join("")}<i class="me" style="left:${posPct(v)};background:${m.color}"></i></div>`;
      const extra = extraDetail(m, mt);
      return `<div class="wb-out${mt.tier === "aux" ? " is-aux" : ""}" style="--d:${i * 55}ms"><span>${tierTag}${term(colLabel(mt), key)}</span><strong>${fig}</strong>${strip}<em><b>${e(place)}</b>${e(extra || say(mt.dirZh, mt.dirEn))}</em></div>`;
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

    // Unified 6-metric cross-protocol benchmark table (Core 1-4 first, Aux 1-2 last)
    const minCell = (k) => { const v = getVal(m, k); return v == null ? "—" : `${numStr(v, 1)} ${say("分", "m")}`; };
    const biasCell = (k, bk) => {
      const v = getVal(m, k);
      if (v == null) return "—";
      const b = getVal(m, bk);
      const bTxt = b == null ? "" : ` (${b > 0 ? "+" : "−"}${fmt(Math.abs(b), 0)})`;
      return `${numStr(v, 1)} ${say("分", "m")}${bTxt}`;
    };
    const leadCell = (lk, mk, ek) => {
      const l = getVal(m, lk), ms = getVal(m, mk), ev = getVal(m, ek);
      if (l == null && ms == null) return "—";
      const partsCell = [];
      if (l != null) partsCell.push(`${fmt(l, 0)} ${say("分", "m")}`);
      if (ms != null && ev != null) partsCell.push(say(`漏 ${ms}/${ev}`, `miss ${ms}/${ev}`));
      return partsCell.join(" · ");
    };
    const pctCell = (k) => { const v = getVal(m, k); return v == null ? "—" : pctStr(v); };
    const jmpCell = (k) => { const v = getVal(m, k); return v == null ? "—" : `${numStr(v, 2)} ${say("次/h", "/h")}`; };
    const nearCvCell = () => {
      const med = getVal(m, "e_l_near_med");
      const worst = getVal(m, "e_l_near_worst");
      const wid = getVal(m, "e_l_near_worst_id");
      if (med == null) return minCell("e_l_near120_180");
      return worst != null
        ? `${fmt(med, 1)}${say("分", "m")} (${say("最差", "max")} ${wid || ""} ${fmt(worst, 0)})`
        : `${fmt(med, 1)} ${say("分", "m")}`;
    };

    const rows = [
      [say("电极 · 留出测试", "Elec · Holdout"), minCell("e_h_near120_180"), biasCell("e_h_at150_mae", "e_h_at150_bias"), leadCell("e_h_lead_med", "e_h_missed", "e_h_events"), pctCell("e_h_early_fpr"), jmpCell("e_h_jumps_ph"), minCell("e_h_full")],
      [say("电极 · 跨周期 CV", "Elec · Cross-Cycle CV"), nearCvCell(), biasCell("e_l_at150_mae", "e_l_at150_bias"), leadCell("e_l_lead_med", "e_l_missed", "e_l_events"), pctCell("e_l_early_fpr"), jmpCell("e_l_jumps_ph"), minCell("e_l_full")],
      [say("送粉 · 留出测试", "Feed · Holdout"), minCell("f_h_near120_180"), biasCell("f_h_at150_mae", "f_h_at150_bias"), leadCell("f_h_lead_med", "f_h_missed", "f_h_events"), pctCell("f_h_early_fpr"), jmpCell("f_h_jumps_ph"), minCell("f_h_full")],
      [say("送粉 · 跨周期 CV", "Feed · Cross-Cycle CV"), minCell("f_l_near120_180"), biasCell("f_l_at150_mae", "f_l_at150_bias"), leadCell("f_l_lead_med", "f_l_missed", "f_l_events"), pctCell("f_l_early_fpr"), jmpCell("f_l_jumps_ph"), minCell("f_l_full")],
    ];
    parts.push(sec(
      term(say("统一 6 指标全协议对照", "Unified 6-metric benchmark"), "protocol"),
      `<div class="wb-scroll"><table class="wb-table"><thead><tr><th class="text">${e(say("任务与协议", "Task & split"))}</th><th>${e(say("120–180m MAE", "120–180m MAE"))}</th><th>${e(say("2.5h 误差 (偏差)", "2.5h Err (Bias)"))}</th><th>${e(say("首报提前 / 漏报", "Lead / Miss"))}</th><th>${e(say("远期早报 (>5h)", "Early FPR >5h"))}</th><th class="is-aux-col">${e(say("稳定性 (辅助)", "Stability (Aux)"))}</th><th class="is-aux-col">${e(say("全程 MAE (辅助)", "Full MAE (Aux)"))}</th></tr></thead><tbody>${rows.map((r) => `<tr><td class="text">${e(r[0])}</td><td><b>${e(r[1])}</b></td><td>${e(r[2])}</td><td>${e(r[3])}</td><td>${e(r[4])}</td><td class="is-aux-col">${e(r[5])}</td><td class="is-aux-col">${e(r[6])}</td></tr>`).join("")}</tbody></table></div>`
    ));

    // Per-gun LOCO-CV 120-180m MAE breakdown (median / mean / worst)
    if (m.e_near_cycles && Object.keys(m.e_near_cycles).length) {
      const med = getVal(m, "e_l_near_med");
      const mean = getVal(m, "e_l_near_mean");
      const worst = getVal(m, "e_l_near_worst");
      const wid = getVal(m, "e_l_near_worst_id");
      const summary = `<span class="wb-sub">${e(say(
        `中位 ${numStr(med, 1)} 分 · 等权均值 ${numStr(mean, 1)} 分 · 最差 ${wid || "—"} (${numStr(worst, 1)} 分)`,
        `Median ${numStr(med, 1)}m · Mean ${numStr(mean, 1)}m · Worst ${wid || "—"} (${numStr(worst, 1)}m)`
      ))}</span>`;
      const chips = Object.entries(m.e_near_cycles).map(([cid, mae]) =>
        `<span class="${cid === wid ? "is-worst" : ""}"><b>${e(cid)}</b> ${numStr(mae, 1)} ${e(say("分", "m"))}</span>`).join("");
      parts.push(sec(e(say("跨周期交叉验证各枪 120–180m MAE", "Cross-cycle CV per-gun 120–180m MAE")), `<div class="wb-chips">${chips}</div>`, summary));
    }

    // Held-out cycle countdown trajectory (real inference on L012 / L014)
    const lives = (data?.cycles || []).filter((c) => c.actual);
    const traj = data?.trajectories?.[m.id];
    if (traj && lives.length) {
      ui.cycle = lives.some((c) => c.id === ui.cycle) ? ui.cycle : lives[0].id;
      parts.push(sec(
        e(say("留出周期真实倒计时轨迹", "Held-out countdown trajectory")),
        `${seg("wbCycles", lives.map((c) => [c.id, c.id, m.cycles?.[c.id] == null ? "" : `${numStr(m.cycles[c.id], 0)} ${say("分", "m")}`]), ui.cycle, "cycle", " is-wrap")}<div class="wb-chart tall" id="wbTraj"></div>`
      ));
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
    window.DS?.scan(root);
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
      window.DS?.scan(panel);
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
      if ((t = hit("[data-split]"))) {
        ui.split = t.dataset.split;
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
