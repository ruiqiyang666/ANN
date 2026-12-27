/* Training workbench · electrode-life research board (v3–v6), read-only.
   Every number comes from /static/research/life-research.json, which scripts/export_life_research.py
   compiles from the research runs' own reports and held-out predictions. None of these candidates
   has to be mounted as a live model for the board to work. Loaded on demand by workbench.js. */
(() => {
  "use strict";
  const { $, fmt, escape: e } = P2;
  const { say, table, td, hero, kpi, chips, hits, draw } = WB;
  const GEN = { v3: "--ds-series-1", v4: "--ds-series-2", v5: "--ds-series-3", v6: "--ds-series-4" };
  const NAME = {
    hazard: ["风险层", "Hazard layer"], life_tree: ["提升树", "Boosted trees"], life_gru: ["GRU 网络", "GRU network"], life_fusion: ["融合", "Fusion"],
    aft_linear6: ["AFT 线性 · 6", "AFT linear · 6"], aft_xgb6: ["AFT XGBoost · 6", "AFT XGBoost · 6"], aft_xgb23: ["AFT XGBoost · 23", "AFT XGBoost · 23"],
    pch_linear6: ["分段风险 线性 · 6", "Piecewise hazard linear · 6"], pch_mlp6: ["分段风险网络 · 6", "Piecewise hazard net · 6"], pch_mlp23: ["分段风险网络 · 23", "Piecewise hazard net · 23"],
    km_landmark: ["KM 基线 · 全体", "KM baseline · pooled"], km_age: ["KM 基线 · 按龄", "KM baseline · by age"],
    ipcw_hgb6: ["IPCW 分位树 · 6", "IPCW quantile trees · 6"], ipcw_hgb32: ["IPCW 分位树 · 32", "IPCW quantile trees · 32"],
    cqrnn6: ["CQRNN · 6", "CQRNN · 6"], cqrnn32: ["CQRNN · 32", "CQRNN · 32"], mix6: ["对数正态混合 · 6", "Lognormal mixture · 6"], mix32: ["对数正态混合 · 32", "Lognormal mixture · 32"],
    rsf32: ["随机生存森林 · 32", "Random survival forest · 32"], nested_selected: ["内层自动选型", "Nested selection"],
    warn_logit6: ["预警头 · 逻辑回归 6", "Warning head · logistic 6"], warn_hgb32: ["预警头 · 提升树 32", "Warning head · boosted trees 32"],
  };
  const name = (key) => (NAME[key] ? say(NAME[key][0], NAME[key][1]) : key);
  const isBase = (m) => m.key.startsWith("km_"), isNested = (m) => m.key === "nested_selected";
  const h = (v, d = 2) => (v == null ? "—" : fmt(v, d));
  const pct = (v) => (v == null ? "—" : `${Math.round(v * 100)}%`);
  const genMark = (gen) => `<i class="wbl-gen" style="--c:var(${GEN[gen]})"></i><span class="wbl-genid">${gen}</span>`;
  const label = (m) => `${genMark(m.gen)}<b title="${e(name(m.key))}">${e(name(m.key))}</b>${isNested(m) ? `<em class="wbl-tag">${e(say("选型", "selected"))}</em>` : isBase(m) ? `<em class="wbl-tag">${e(say("基线", "baseline"))}</em>` : ""}`;
  let data = null, mode = "loco", modelId = "v6:nested_selected", cycleId = null;

  const rows = () => data.models.filter((m) => m[mode]).sort((a, b) => a[mode].mae - b[mode].mae);
  const model = () => data.models.find((m) => m.id === modelId) || data.models[0];
  const observed = () => data.cycles.filter((c) => c.actual);

  function board() {
    const d = data, loco = d.models.filter((m) => !isBase(m)), n = d.protocol;
    const bestAll = loco.reduce((a, b) => (b.loco.mae < a.loco.mae ? b : a)), bestEnd = loco.reduce((a, b) => (b.loco.last2h < a.loco.last2h ? b : a));
    const heads = d.warning.filter((w) => w.id !== "nested_selected").length;
    cycleId = observed().some((c) => c.id === cycleId) ? cycleId : observed()[0].id;
    $("wbSheet").innerHTML = `<div class="wb-page">
      ${hero(`booth2 v3–v6 · ${fmt(d.dataset.origins, 0)} ${say("原点", "origins")} · LOCO ${n.loco_folds} ${say("折", "folds")} + ${say("前向", "forward")} ${n.forward_blocks.length} ${say("块", "blocks")}`,
        say("电极寿命研究 v3–v6", "Electrode life research v3–v6"),
        [say("研究候选 · 未发布", "Research · not released"), say("非新增盲测", "Not a new blind test"), say(`${d.dataset.observed} 次寿终 / ${d.dataset.cycles} 周期`, `${d.dataset.observed} ends of life / ${d.dataset.cycles} cycles`)],
        [kpi(say("候选与基线", "Candidates & baselines"), String(d.models.length), say(`4 代 · ${heads} 个独立预警头`, `4 generations · ${heads} warning heads`)),
          kpi(say("全程 MAE 最低", "Lowest overall MAE"), h(bestAll.loco.mae), `${bestAll.gen} · ${name(bestAll.key)}`, "h"),
          kpi(say("末 2 小时 MAE 最低", "Lowest last-2 h MAE"), h(bestEnd.loco.last2h), `${bestEnd.gen} · ${name(bestEnd.key)}`, "h"),
          kpi(say("常数基线", "Constant baseline"), h(d.baseline.mae), say(`末 2 小时 ${h(d.baseline.last2h)} h`, `last 2 h ${h(d.baseline.last2h)} h`), "h")], false)}
      <section class="wb-card c7"><header><h3>${e(say("候选排行", "Leaderboard"))}</h3>
        <div class="wb-seg" id="wblMode"><button data-mode="loco" type="button">${e(say("留一周期", "Leave-one-cycle-out"))}</button><button data-mode="forward" type="button">${e(say("时间前向", "Forward in time"))}</button></div></header>
        <div id="wblTable"></div></section>
      <div class="wbl-stack">
        <section class="wb-card wbl-grow"><header><h3>${e(say("误差分布", "Error map"))}</h3>
          <div class="wb-legend">${Object.keys(GEN).map((g) => `<span><i style="background:var(${GEN[g]})"></i>${g}</span>`).join("")}</div></header>
          <div class="wbl-scatter" id="wblScatter"></div></section>
        <section class="wb-card"><header><h3>${e(say("内层选型 · 逐折", "Nested selection · per fold"))}</h3><span class="wb-sub">${e(say("v6 − v5 · 自助区间", "v6 − v5 · bootstrap"))}</span></header>
          <div id="wblFolds"></div></section>
      </div>
      <section class="wb-card"><header><h3 id="wblTrajTitle"></h3><div class="wb-seg" id="wblCycles"></div></header>
        <div class="wbl-traj"><div class="wb-facts" id="wblTrajFacts"></div><div class="wb-chart tall" id="wblTraj"></div></div></section>
      <section class="wb-card c7"><header><h3>${e(say("逐周期 MAE · 留一周期", "MAE per cycle · leave-one-cycle-out"))}</h3>
        <div class="wb-legend wbl-ramp"><span>${e(say("低", "low"))}</span><i></i><span>${e(say("高", "high"))} (h)</span></div></header>
        <div id="wblHeat"></div></section>
      <section class="wb-card c5"><header><h3>${e(say("提前预警 · ≥ 20 分钟", "Early warning · ≥ 20 min"))}</h3>
        <span class="wb-sub">${e(say(`误报预算 ${n.false_budget_per_hour}/h`, `false budget ${n.false_budget_per_hour}/h`))}</span></header>
        <div id="wblWarn"></div></section></div>`;
    $("wblMode").onclick = (ev) => { const b = ev.target.closest("[data-mode]"); if (!b) return; mode = b.dataset.mode; if (!model()[mode]) modelId = rows()[0].id; paint(); };
    const pick = (ev) => { const t = ev.target.closest("[data-model]"); if (!t || (ev.type === "keydown" && ev.key !== "Enter")) return;
      modelId = t.dataset.model; if (t.dataset.cycle) cycleId = t.dataset.cycle; paint(); };
    for (const id of ["wblTable", "wblScatter", "wblHeat"]) { $(id).onclick = pick; $(id).onkeydown = pick; }
    $("wblCycles").onclick = (ev) => { const b = ev.target.closest("[data-cycle]"); if (b) { cycleId = b.dataset.cycle; trajectory(); heat(); } };
    paint();
  }
  function paint() {
    document.querySelectorAll("#wblMode button").forEach((b) => b.classList.toggle("is-active", b.dataset.mode === mode));
    leaderboard(); scatter(); folds(); trajectory(); heat(); warnings();
  }

  function leaderboard() {
    const list = rows(), top = Math.min(10, Math.max(...list.map((m) => m[mode].mae)));
    const bar = (v, gen) => `<span class="wbl-bar"><i style="--v:${Math.min(100, (v / top) * 100).toFixed(1)}%;--c:var(${GEN[gen]})"></i>${h(v)}</span>`;
    const cover = (v) => `<span class="wbl-bar cover"><i style="--v:${(v * 100).toFixed(1)}%"></i>${pct(v)}</span>`;
    $("wblTable").innerHTML = table([[say("模型", "Model"), 1], [say("全程 MAE h", "Overall MAE h")], [say("末 2 h", "Last 2 h")], [say("末 1 h", "Last 1 h")], [say("80% 区间覆盖", "80% interval cover")], [say("区间宽 h", "Width h")]],
      list.map((m) => { const v = m[mode];
        return `<tr class="${m.id === modelId ? "is-selected" : isBase(m) ? "is-off" : ""}" tabindex="0" data-model="${m.id}">${td(label(m), "text wbl-name")}${td(bar(v.mae, m.gen))}${td(h(v.last2h))}${td(h(v.last1h))}${td(cover(v.coverage))}${td(h(v.width, 1))}</tr>`; }));
  }

  function scatter() {
    const host = $("wblScatter"); if (!host || !host.clientWidth) return;
    const list = rows(), W = host.clientWidth, H = Math.max(280, host.clientHeight), L = 44, R = 16, T = 14, B = 40;
    const x0 = 4, x1 = 9, y0 = 2, y1 = 11;
    const px = (v) => L + ((Math.min(x1, Math.max(x0, v)) - x0) / (x1 - x0)) * (W - L - R), py = (v) => H - B - ((Math.min(y1, Math.max(y0, v)) - y0) / (y1 - y0)) * (H - T - B);
    const grid = [];
    for (let v = x0; v <= x1; v++) grid.push(`<line class="grid" x1="${px(v)}" x2="${px(v)}" y1="${T}" y2="${H - B}"/><text x="${px(v)}" y="${H - B + 16}" text-anchor="middle">${v}</text>`);
    for (let v = y0; v <= y1; v += (H < 380 ? 3 : 1)) grid.push(`<line class="grid" x1="${L}" x2="${W - R}" y1="${py(v)}" y2="${py(v)}"/><text x="${L - 8}" y="${py(v) + 4}" text-anchor="end">${v}</text>`);
    const base = mode === "loco" ? `<line class="base" x1="${px(data.baseline.mae)}" x2="${px(data.baseline.mae)}" y1="${T}" y2="${H - B}"/><line class="base" x1="${L}" x2="${W - R}" y1="${py(data.baseline.last2h)}" y2="${py(data.baseline.last2h)}"/>
      <text class="note" x="${W - R - 4}" y="${py(data.baseline.last2h) - 6}" text-anchor="end">${e(say("常数基线", "constant baseline"))}</text>` : "";
    const dots = list.map((m) => { const v = m[mode], cx = px(v.mae), cy = py(v.last2h), out = v.mae > x1 || v.last2h > y1, on = m.id === modelId;
      const tip = e([`${m.gen} · ${name(m.key)}`, say(`全程 MAE ${h(v.mae)} h`, `overall MAE ${h(v.mae)} h`), say(`末 2 小时 ${h(v.last2h)} h`, `last 2 h ${h(v.last2h)} h`), say(`区间覆盖 ${pct(v.coverage)}`, `interval cover ${pct(v.coverage)}`)].join("\n"));
      const mark = out ? `<path class="dot" d="M${cx - 7} ${cy - 6}L${cx + 5} ${cy}L${cx - 7} ${cy + 6}Z"/>` : isBase(m) ? `<circle class="dot open" cx="${cx}" cy="${cy}" r="5.5"/>`
        : `<circle class="dot" cx="${cx}" cy="${cy}" r="${isNested(m) ? 7.5 : 6}"/>${isNested(m) ? `<circle class="ring" cx="${cx}" cy="${cy}" r="11"/>` : ""}`;
      return `<g class="${on ? "is-current" : ""}" style="--c:var(${GEN[m.gen]})" tabindex="0" data-model="${m.id}" data-tip="${tip}"><circle class="hit" cx="${cx}" cy="${cy}" r="14"/>${on ? `<circle class="halo" cx="${cx}" cy="${cy}" r="15"/>` : ""}${mark}</g>`; });
    const cur = model()[mode];
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${e(say("全程 MAE 对末 2 小时 MAE", "Overall MAE against last-2 h MAE"))}">${grid.join("")}${base}
      <text class="axis" x="${(L + W - R) / 2}" y="${H - 6}" text-anchor="middle">${e(say("全程 MAE (h) · 越低越好", "Overall MAE (h) · lower is better"))}</text>
      <text class="axis" x="${L}" y="${T - 2}" text-anchor="start" transform="translate(0,0)">${e(say("末 2 小时 MAE (h)", "Last-2 h MAE (h)"))}</text>
      ${dots.join("")}<text class="pick" x="${W - R - 4}" y="${T + 12}" text-anchor="end">${e(`${model().gen} · ${name(model().key)}`)}</text>
      <text class="note" x="${W - R - 4}" y="${T + 30}" text-anchor="end">${e(`${h(cur.mae)} h · ${say("末 2 小时", "last 2 h")} ${h(cur.last2h)} h`)}</text></svg>`;
  }

  function folds() {
    const strip = (gen) => { const runs = data.folds[gen], count = {};
      runs.forEach((r) => { count[r.selected] = (count[r.selected] || 0) + 1; });
      const order = Object.keys(count).sort((a, b) => count[b] - count[a]), tone = [1, 0.55, 0.3, 0.18];
      return `<div class="wbl-fold"><span class="wbl-foldid">${genMark(gen)}</span><div class="wbl-cells">${runs.map((r) =>
        `<i style="--c:var(${GEN[gen]});--o:${tone[Math.min(3, order.indexOf(r.selected))]}" data-tip="${e(`${r.tag}\n${name(r.selected)}`)}"></i>`).join("")}</div>
        ${chips(order.map((k) => [name(k), count[k]]))}</div>`; };
    const ci = (title, b) => { const pos = (v) => `${((Math.max(-3, Math.min(3, v)) + 3) / 6) * 100}%`;
      return `<div class="wbl-ci"><span>${e(title)}</span><div class="track" role="img" aria-label="${e(`${b.difference} h [${b.interval[0]}, ${b.interval[1]}]`)}"><i class="zero"></i>
        <i class="band" style="left:${pos(b.interval[0])};width:calc(${pos(b.interval[1])} - ${pos(b.interval[0])})"></i><i class="point" style="left:${pos(b.difference)}"></i></div>
        <b>${b.difference > 0 ? "+" : "−"}${h(Math.abs(b.difference))} h</b><small>[${h(b.interval[0])}, +${h(b.interval[1])}]</small></div>`; };
    $("wblFolds").innerHTML = `${strip("v5")}${strip("v6")}<div class="wbl-cis">${ci(say("留一周期 MAE", "LOCO MAE"), data.bootstrap.loco)}${ci(say("时间前向 MAE", "Forward MAE"), data.bootstrap.forward)}</div>
      ${chips([[say("区间跨零 · 未达稳定改进", "Intervals cross zero · no stable gain")]])}`;
  }

  function trajectory() {
    const m = model(), list = observed(), c = list.find((v) => v.id === cycleId), line = data.trajectories[m.id]?.[c.id];
    $("wblTrajTitle").innerHTML = `${e(say("剩余寿命轨迹", "Remaining-life trajectory"))} · <span class="wbl-name">${label(m)}</span>`;
    $("wblCycles").innerHTML = list.map((v) => `<button class="${v.id === c.id ? "is-active" : ""}" data-cycle="${v.id}" type="button">${v.id}${v.short ? " ·" : ""}</button>`).join("");
    $("wblTrajFacts").innerHTML = [[say("周期", "Cycle"), `${c.id}${c.short ? say(" · 短寿命", " · short life") : ""}`], [say("加工寿命", "Processing life"), `${h(c.life_hours, 1)} h`],
      [say("该周期 MAE", "MAE in this cycle"), m.cycles[c.id] == null ? "—" : `${h(m.cycles[c.id])} h`], [say("区间", "Interval"), "q10 – q90"], [say("评分方式", "Scored by"), say("未见过该周期的模型", "a model that never saw the cycle")]]
      .map(([k, v]) => `<div><span>${e(k)}</span><strong>${e(v)}</strong></div>`).join("");
    if (!line) { $("wblTraj").innerHTML = ""; return; }
    const x = c.actual.map((v) => +(c.actual[0] - v).toFixed(2)), colour = P2.color(GEN[m.gen]), text = P2.color("--text"), top = Math.max(c.actual[0], ...line[1]) * 1.18;  // the median always stays in view; a very wide band may leave the frame
    draw("wblTraj", [
      { x, y: line[0], name: "q10", type: "scatter", mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: line[2], name: say("q10 – q90 区间", "q10 – q90 band"), type: "scatter", mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: colour + "33", hoverinfo: "skip" },
      { ...P2.line(x, line[1], say("预测中位数", "Predicted median")), line: { width: 2.2, color: colour } },
      { ...P2.line(x, c.actual, say("实际剩余", "Actual remaining")), line: { width: 2, color: text, dash: "dot" } },
    ], { margin: { l: 48, r: 14, t: 30, b: 42 }, legend: { orientation: "h", y: 1.12, x: 0 },
      xaxis: { title: { text: say("已加工小时", "Processing hours elapsed"), font: { size: 12 } }, showgrid: false, ticksuffix: " h" },
      yaxis: { range: [0, top], nticks: 6, title: { text: say("剩余加工小时", "Remaining processing hours"), font: { size: 12 } } } });
  }

  function heat() {
    const list = data.models.slice().sort((a, b) => a.loco.mae - b.loco.mae), cols = observed();
    const cell = (v, m, c) => v == null ? `<span class="wbl-cell none">—</span>`
      : `<span class="wbl-cell${m.id === modelId && c === cycleId ? " is-current" : ""}" style="--p:${Math.round(4 + Math.min(1, Math.max(0, (v - 1.5) / 10.5)) * 52)}%" ${c ? `tabindex="0" data-model="${m.id}" data-cycle="${c}"` : ""}>${fmt(v, 1)}</span>`;
    $("wblHeat").innerHTML = table([[say("模型", "Model"), 1], ...cols.map((c) => [`${c.id.slice(1)}${c.short ? "·" : ""}`]), [say("均值", "Mean")]],
      list.map((m) => `<tr class="${m.id === modelId ? "is-pick" : ""}">${td(label(m), "text wbl-name")}${cols.map((c) => td(cell(m.cycles[c.id], m, c.id))).join("")}${td(`<b>${h(m.loco.mae)}</b>`)}</tr>`), 'data-heat');
  }

  function warnings() {
    const list = [...data.models.filter((m) => m.alarms?.[mode]).map((m) => ({ gen: m.gen, key: m.key, a: m.alarms[mode], m })),
      ...data.warning.map((w) => ({ gen: "v6", key: w.id, a: w[mode], head: true }))].sort((a, b) => b.a.hit - a.a.hit || a.a.false - b.a.false);
    $("wblWarn").innerHTML = table([[say("模型", "Model"), 1], [say("提前命中", "On time")], [say("迟报", "Late")], [say("误报", "False")], ["/100 h"]],
      list.map((r) => `<tr>${td(r.m ? label(r.m) : `${genMark(r.gen)}<b>${e(r.key === "nested_selected" ? say("预警头 · 内层选型", "Warning head · nested") : name(r.key))}</b>`, "text wbl-name")}
        ${td(`${hits(r.a.hit, r.a.events)}`)}${td(fmt(r.a.late, 0))}${td(fmt(r.a.false, 0))}${td(fmt(r.a.false_per_100h, 1))}</tr>`));
  }

  window.WBLife = {
    async render() {
      data = data || await (await fetch("/static/research/life-research.json?v=20261120-life1")).json();
      board();
    },
    resize() { if (data && $("wblScatter")) scatter(); },
  };
})();
