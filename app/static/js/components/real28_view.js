/* Real 28-input model presentation.

   Active only when /api/simulation/config reports model_kind === "real28". The
   panel then shows recorded instrument rows, scores from the exported models and
   an explicit statement of what does not exist (health, pressure forecast,
   activations, calibrated probabilities, validated lifetime). It never reuses the
   21-input simulated model's thresholds or colours: a weak-label lifetime estimate
   must not be painted as a validated countdown. */
(() => {
  "use strict";
  const { $, fmt, escape: e, kv, percent } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const set = (id, value) => { const node = $(id); if (id === "rulValue") P2Display.readout(node,value); else if (node && node.textContent !== value) node.textContent = value; };
  let contract = null, config = null, language = null;
  const typeName = (key) => say(
    { voltage: "电压", feedrate: "送料", hopper_pressure: "料斗压力" }[key] || key,
    { voltage: "Voltage", feedrate: "Feed rate", hopper_pressure: "Pressure" }[key] || key,
  );
  const ruleText = (value) => P2.lang() !== "en" ? value : String(value || "—").split("、").map(v => ({
    "正常": "Normal", "暂无已完成产品": "No completed product", "电压偏低": "Low voltage",
    "送料超限": "Feed rate out of range", "料斗压力超限": "Hopper pressure out of range", "无预警": "No alert",
  }[v] || v)).join(" · ");
  const reasonText = (s) => say(s?.reason || "等待可用预测点", s?.status === "unpowered"
    ? "Not energized or missing current / power readings"
    : "Waiting for 120 s of continuous powered history after a data gap");

  function summaryOf(d) {
    return { version: d.real28?.version, period: d.real28?.period, trained: d.real28?.model_trained_through,
      neural: !!d.real28?.neural, algorithms: d.real28?.algorithms || {}, limits: d.prediction_limits || [], unavailable: d.unavailable_outputs || [] };
  }

  // Static captions written for the 21-input simulated model. Several carry a data-i18n key that
  // the shared dictionary re-applies on every preference change, so the key is retired first.
  const CAPTIONS = [
    ["[data-i18n='liveInputsTitle']", "实测读数", "Recorded inputs"],
    ["[data-i18n='nearFailureLabel']", "剩余件数", "Products left"],
    ["[data-i18n='anomalyLabel']", "5 分钟风险", "5-min risk"],
    ["[data-stage-block='1'] .pipeline-head strong", "运行趋势", "Operating trends"],
    ["[data-stage-block='2'] .pipeline-head strong", "模型推理", "Model inference · trees and lifetime AFT"],
    ["[data-stage-block='3'] .pipeline-head strong", "风险判断", "Risk assessment"],
    [".rul-readout span", "剩余寿命", "Estimated life"],
    [".alert-feed .feed-title", "当前状态", "Current state"],
    [".source-badge", "", ""],
    ["#confidenceLabel", "寿命范围", "Life range (P10–90)"],
    ["#pipelineDetailsLabel", "推理详情", "Inference details"],
  ];
  function captions() {
    CAPTIONS.forEach(([selector, zh, en], index) => {
      document.querySelectorAll(`${selector}, [data-real28-caption='${index}']`).forEach((node) => {
        node.removeAttribute("data-i18n");
        node.dataset.real28Caption = index;
        const value = say(zh, en);
        if (node.textContent !== value) node.textContent = value;
      });
    });
    const sourceBadge = document.querySelector('.source-badge');
    if (sourceBadge) sourceBadge.hidden = true;
    const trendsButton = document.querySelector('[data-inspect="features"]');
    if (trendsButton) trendsButton.ariaLabel = say("放大查看运行趋势", "Inspect operating trends");
    const riskButton = document.querySelector('[data-inspect="risk"]');
    if (riskButton) riskButton.ariaLabel = say("放大查看风险判断", "Inspect risk assessment");
    const healthTile = $("gunHealthOutput")?.closest(".metric-tile")?.querySelector("span");
    if (healthTile) healthTile.textContent = say("模型", "Model");
  }

  function relabel(d) {
    config = d;
    contract = summaryOf(d);
    language = P2.lang();
    captions();
    document.documentElement.dataset.neuralReady = String(contract.neural);
    if (contract.neural) document.querySelector("[data-stage-block='2'] .pipeline-head strong").textContent = say("神经网络", "Neural network");
    // The neuron figure owns its caption; refresh it now that the model kind is known.
    if (contract.neural) window.P2NeuralView?.refreshInputs();
    const detail = document.querySelector("section[data-detail='features'] .detail-context");
    if (detail) detail.textContent = say("28 项输入 · 292 项特征", "28 channels · 292 features");
    const featureNote = document.querySelector("section[data-detail='features'] .feature-scale-note");
    if (featureNote) featureNote.textContent = say("标准化值 · 训练集统计", "Standardized using training statistics");
    document.documentElement.dataset.modelKind = "real28";
    // Not a neural network: replace the neuron canvas with what actually runs.
    const surface = document.querySelector(".neural-surface");
    if (contract.neural) $("real28Flow")?.remove();
    if (surface && !contract.neural) {
      $("real28Flow")?.remove();
      surface.insertAdjacentHTML("beforeend",
        `<div id="real28Flow" class="real28-flow"><ol>` +
        `<li><b>28</b><span>${e(say("实测读数 · 1 Hz 回放", "recorded readings · 1 Hz replay"))}</span></li>` +
        `<li><b>292</b><span>${e(say("特征提取 · 每 10 秒 · 离线计算", "causal features · every 10 s · offline"))}</span></li>` +
        `<li><b>3 + 1</b><span>${e(say("风险模型 + 寿命 AFT · 请求时现算", "risk models + lifetime AFT · scored on request"))}</span></li>` +
        `</ol><p>${e(say("所选模型是集成树与弱标签 AFT，没有神经元与激活可显示。", "The selected models are tree ensembles and a weak-label AFT; there are no neurons or activations to show."))}</p></div>`);
    }
    const zoom = $("networkZoomBtn");
    if (zoom) zoom.hidden = !contract.neural;
  }

  function modelOption(d) {
    const select = $("modelSelect");
    if (!select) return;
    const realName = d.model?.real_weights && d.model?.name ? d.model.name : null;
    const name = realName || (contract.neural ? say("28 参数神经网络", "28-input neural network") : say("28 参数实测模型", "28-input model"));
    // Further models of the same replay, listed when their bundles are mounted: PlasmaSurvNet
    // sibling versions, the electrode warning (one model), and the electrode life models.
    const extra = [];
    for (const m of (d.models || [])) {
      if (!m?.selectable || !m.id || m.id === "active" || m.id === "booth2_display") continue;
      extra.push({
        id: m.id,
        label: say(m.label || m.id, m.label_en || m.label || m.id),
        desc: say(m.desc || "", m.desc_en || m.desc || ""),
        group: say(m.group || "PlasmaSurvNet 系列", m.group_en || m.group || "PlasmaSurvNet family"),
      });
    }
    if (d.booth2_display && document.documentElement.dataset.fieldLive === 'true' && !realName) {
      extra.push({id:'booth2_display', label:say('Booth2 电压与送粉 · 双剩余工作时间','Booth2 voltage & feed · Working min'),
        desc:say('距下一件低压与送粉越界产品开工的剩余带电工作分钟','Remaining working minutes to next low-voltage and feed anomaly'), group:say('双输出模型接口','Dual-output interface')});
    }
    if (d.electrode && window.P2Electrode) {
      window.P2Electrode.setup(d);
      extra.push({ id: "electrode", label: window.P2Electrode.option(), desc: say("循环神经网络：末期风险评分，无剩余寿命", "Recurrent network: end-of-life risk score, no remaining life"), group: say("风险与预警", "Risk and warning") });
    }
    if (d.life_models?.length && window.P2Life) {
      window.P2Life.setup(d);
      extra.push(...window.P2Life.options());
    }
    const current = extra.some((m) => m.id === select.value) ? select.value : "active";
    const algs = d.real28?.algorithms;
    const about = realName && algs?.voltage && algs?.feed
      ? `${algs.voltage} + ${algs.feed}`
      : say("三路风险网络 + 寿命 AFT：292 项特征", "Three risk networks + lifetime AFT: 292 features");
    const activeGroup = realName ? say("PlasmaSurvNet 系列", "PlasmaSurvNet family") : say("风险与预警", "Risk and warning");
    // data-group puts a small heading above the first option of each group in the menu.
    select.innerHTML = `<option value="active" data-desc="${e(about)}" data-group="${e(activeGroup)}">${e(name)}</option>` +
      extra.map((m) => `<option value="${e(m.id)}" data-desc="${e(m.desc)}" data-group="${e(m.group || "")}">${e(m.label)}</option>`).join("");
    select.value = current;
    select.disabled = false;
    select.title = say(
      `训练截至 ${contract.trained}，回放 ${contract.period?.[0]} 至 ${contract.period?.[1]} 的记录数据；不是实时设备预测`,
      `Trained through ${contract.trained}; replays recorded rows of ${contract.period?.[0]} to ${contract.period?.[1]}; not a live equipment forecast`);
  }

  function gauge(o) {
    const svg = $("gaugeCanvas"), cx = 160, cy = 119, r = 91;
    const point = (hours, radius) => { const a = Math.PI + (hours / 48) * Math.PI; return [cx + Math.cos(a) * radius, cy + Math.sin(a) * radius]; };
    const band = (from, to, color, width, radius = r, opacity = 1) => {
      if (to <= from) return "";
      const a = point(from, radius), b = point(to, radius);
      return `<path d="M ${a.join(" ")} A ${radius} ${radius} 0 0 1 ${b.join(" ")}" fill="none" stroke="${P2.color(color)}" stroke-width="${width}" stroke-linecap="butt"${opacity < 1 ? ` opacity="${opacity}"` : ""}/>`;
    };
    const ticks = [0, 12, 24, 36, 48].map((value) => {
      const a = point(value, r + 10), b = point(value, r + 15), label = point(value, r + 27);
      return `<path d="M ${a.join(" ")} L ${b.join(" ")}" stroke="${P2.color("--line-strong")}" stroke-width="1"/>` +
        `<text x="${label[0]}" y="${label[1] + 3}" fill="${P2.color("--muted")}" font-size="18" text-anchor="middle">${value}</text>`;
    }).join("");
    const interval = o?.rul_interval_hours;
    // Draw the confidence interval on a dedicated inner track so it never punches a gray hole through the colored arc.
    const span = Array.isArray(interval)
      ? band(Math.min(48, Math.max(0, interval[0])), Math.min(48, Math.max(interval[0], interval[1])), "--text", 3.5, r - 11, 0.55)
      : "";
    const value = Number.isFinite(o?.rul_hours) ? Math.min(48, Math.max(0, o.rul_hours)) : null;
    const angle = Math.PI + ((value ?? 0) / 48) * Math.PI, tip = point(value ?? 0, r - 12);
    const dx = -Math.sin(angle) * 3, dy = Math.cos(angle) * 3;
    const pointer = value == null ? "" :
      `<g id="gaugePointer"><path d="M ${cx + dx} ${cy + dy} L ${tip.join(" ")} L ${cx - dx} ${cy - dy} Z" fill="${P2.color("--text")}"/><circle cx="${cx}" cy="${cy}" r="5" fill="${P2.color("--panel")}" stroke="${P2.color("--text")}" stroke-width="2"/></g>`;
    const coloredBands =
      band(0, 12, "--red", 7) +
      band(12, 24, "--gauge-yellow", 7) +
      band(24, 48, "--green", 7);
    svg.innerHTML = `<path d="M ${cx - r + 17} ${cy} A ${r - 17} ${r - 17} 0 0 1 ${cx + r - 17} ${cy}" fill="none" stroke="${P2.color("--line")}" stroke-width="1"/>` +
      coloredBands + span + ticks + pointer;
    svg.setAttribute("aria-label", value == null
      ? say("剩余寿命估计不可用", "Lifetime estimate unavailable")
      : say(`弱标签寿命中位估计 ${fmt(value, 1)} 小时，范围 ${fmt(interval?.[0], 1)} 至 ${fmt(interval?.[1], 1)} 小时；未经校准`,
            `Weak-label median estimate ${fmt(value, 1)} h, range ${fmt(interval?.[0], 1)}–${fmt(interval?.[1], 1)} h; not calibrated`));
  }

  function riskText(o, compact = false) {
    if (!o) return say("无预测点", "No prediction");
    const fired = Object.keys(o.alarm_by_type || {}).filter((k) => o.alarm_by_type[k]);
    if (!fired.length) return say("未预警", "No alert");
    if (compact && fired.length > 1) return say(`${fired.length} 类预警`, `${fired.length} alerts`);
    return fired.map(typeName).join(" · ") + say(" 预警", " alert");
  }

  // The electrode models are further readings of the same replay; see components/electrode_view.js
  // and components/life_view.js. At most one of them owns the panel at a time.
  const views = () => [window.P2Electrode, window.P2Life].filter(Boolean);
  const second = (s) => views().find((view) => view.shows(s)) || null;
  function draw(s, tab = "life") {
    const view = second(s);
    views().forEach((other) => { if (other !== view) other.leave(); });
    if (view) {
      if (language !== P2.lang()) { relabel(config); modelOption(config); }
      return view.draw(s, tab);
    }
    const o = s?.outputs;
    // A language switch rebuilds every caption and the model name; otherwise only re-assert them.
    if (language !== P2.lang()) { relabel(config); modelOption(config); } else captions();
    set("riskBadge", say("寿命 · 实验", "Experimental"));
    $("riskBadge").className = "status-pill pending";
    set("rulValue", o ? `${fmt(o.rul_hours, 1)} h` : "—");
    set("confidence", o ? `${fmt(o.rul_interval_hours?.[0], 1)}–${fmt(o.rul_interval_hours?.[1], 1)} h` : "—");
    set("nearFailure", o ? fmt(o.rul_pieces, 0) : "—");
    set("anomalyScore", o ? percent(o.anomaly_300s_probability) : "—");
    set("gunHealthOutput", say("实验估计", "AFT estimate"));
    gauge(o);
    $("alertSummary").className = `alert-summary ${o && Object.values(o.alarm_by_type || {}).some(Boolean) ? "danger" : "pending"}`;
    $("alertSummary").innerHTML = `<strong>${e(o ? ruleText(o.anomaly_type) : say(s?.status === "unpowered" ? "设备未带电" : "该时段无预测点", s?.status === "unpowered" ? "Not energized" : "No landmark here"))}</strong>`;
    const reasons = P2.lang() === "en" && o ? [
      ...Object.keys(o.alarm_by_type || {}).filter(k => o.alarm_by_type[k]).map(k => `${typeName(k)} score ${fmt(o.risk_by_type[k], 3)} reached threshold ${fmt(o.alarm_thresholds[k], 3)}`),
      ...(!["正常", "暂无已完成产品"].includes(o.anomaly_type) ? [`Last completed product: ${ruleText(o.anomaly_type)}`] : []),
    ] : o?.warning_reasons;
    $("alertFeed").innerHTML = (reasons?.length ? reasons : [o ? say("当前未触发已启用的风险预警", "No enabled risk alerts are triggered") : reasonText(s)])
      .map((r) => `<div class="p2-note">${e(r)}</div>`).join("");
    $("warningBrief").hidden = true;
    trendSummary(s);
    set("inputHealth", s?.instrument?.inputs ? `${Object.values(s.instrument.inputs).filter((v) => v != null).length} / 28` : "—");
    P2NeuralView.update(s?.neural || null, s);
    // The shared view writes its own empty-state text on every update; this model has no such state.
    if (!contract.neural) set("neuronStatus", say("流程示意", "Schematic"));
    if (contract.neural) document.querySelector("[data-stage-block='2'] .pipeline-head strong").textContent = say("神经网络", "Neural network");
    $("riskSummary").innerHTML = `<div class="summary-count"><b class="risk-word">${e(riskText(o, true))}</b></div>` +
      ["voltage", "feedrate", "hopper_pressure"].map(k => `<div class="risk-score-row"><span>${e(typeName(k))}</span><strong>${o && Number.isFinite(o.risk_by_type?.[k]) ? percent(o.risk_by_type[k]) : "—"}</strong></div>`).join("");
    $("predictionQuick").innerHTML = o
      ? Object.entries(o.risk_by_type || {}).map(([k, v]) => kv(
          say({ voltage: "电压风险", feedrate: "送料风险", hopper_pressure: "压力风险" }[k],
              { voltage: "Voltage risk", feedrate: "Feed risk", hopper_pressure: "Pressure risk" }[k]),
          percent(v))).join("") +
        kv(say("预计发生时间", "Estimated time"), o.predicted_anomaly_eta_s == null ? "—" : `${fmt(o.predicted_anomaly_eta_s, 0)} s`)
      : kv(say("预测状态", "Prediction status"), say(s?.status === "unpowered" ? "设备未带电" : "暂无预测", s?.status === "unpowered" ? "Not energized" : "No prediction"));
    provenance(s);
    complete(s, tab);
  }

  function provenance(s) {
    const o = s?.outputs;
    if (!o) {
      $("outputWarningReasons").innerHTML = "";
      return;
    }
    const fired = Object.values(o.alarm_by_type || {}).some(Boolean);
    // Use the original three-card layout with this model's actual semantics.
    // Lifetime has no validated severity thresholds; risk colours follow its own alarms.
    const cards = [
      [say("剩余寿命", "Remaining life"), `${fmt(o.rul_hours, 1)} h`, ""],
      [say("当前状态", "Current state"), ruleText(o.anomaly_type), o.anomaly_type === "正常" ? "normal" : ""],
      [say("5 分钟风险", "5-minute risk"), riskText(o), fired ? "warning" : "normal"],
    ];
    $("outputWarningReasons").innerHTML = `<div class="status-explanations">${cards.map(([label, value, css]) =>
      `<article><span>${e(label)}</span><strong class="${css}">${e(value)}</strong></article>`).join("")}</div>`;
  }

  function complete(s, tab = "life") {
    if (second(s)) return second(s).complete(s, tab);
    if (!$("inspectionModal").open) return;
    const o = s?.outputs;
    provenance(s);
    if (!o) {
      $("completeOutput").innerHTML = kv(say("预测状态", "Prediction status"), reasonText(s));
      return;
    }
    let html = "";
    if (tab === "life") {
      html = kv(say("剩余带电寿命", "Remaining energized life"), `${fmt(o.rul_hours, 1)} h`) +
        kv(say("剩余可喷件数", "Remaining products"), fmt(o.rul_pieces, 0)) +
        kv(say("剩余寿命范围（小时）", "Lifetime range (hours)"), `${fmt(o.rul_interval_hours?.[0], 1)}–${fmt(o.rul_interval_hours?.[1], 1)} h`) +
        kv(say("剩余件数范围", "Product range"), `${fmt(o.rul_interval_pieces?.[0], 0)}–${fmt(o.rul_interval_pieces?.[1], 0)}`);
    } else if (tab === "pressure") {
      html = kv(say("料斗当前压力", "Current hopper pressure"), o.pressure_now == null ? "—" : `${fmt(o.pressure_now, 3)} bar`) +
        '<div id="pressureChart" class="p2-pressure-chart"></div>';
    } else {
      html = kv(say("当前状态", "Current state"), ruleText(o.anomaly_type)) +
        kv(say("未来5分钟预警", "5-minute alert"), riskText(o)) +
        Object.entries(o.risk_by_type).map(([k, v]) => kv(
          typeName(k) + say("风险", " risk"),
          `${percent(v)}${o.alarm_by_type[k] ? say(" · 预警", " · Alert") : ""}`)).join("") +
        kv(say("预计异常发生时间", "Estimated anomaly time"), o.predicted_anomaly_eta_s == null ? "—" : `${fmt(o.predicted_anomaly_eta_s, 0)} s`);
    }
    $("completeOutput").innerHTML = html;
    if (tab === "pressure") {
      const rows = s.instrument?.window?.rows || [];
      const traces = [1, 2].flatMap((channel) => {
        const x = [], y = [];
        rows.forEach((row, i) => {
          if (i && Date.parse(row.timestamp) - Date.parse(rows[i - 1].timestamp) > 1000) {
            x.push(row.timestamp.replace("T", " ")); y.push(null);
          }
          const pressure = row[`Press._Hopper_${channel}`];
          // Recorded timestamps already use the instrument wall clock.
          x.push(row.timestamp.replace("T", " "));
          y.push((row[`Feedrate_${channel}`] || 0) > 0 && Number.isFinite(pressure) ? pressure / 1000 : null);
        });
        return y.some(Number.isFinite) ? [P2.line(x, y, say(`料斗 ${channel} 实测`, `Hopper ${channel} measured`), { connectgaps: false })] : [];
      });
      P2.plot("pressureChart", traces, {
        margin: { l: 48, r: 10, t: 28, b: 28 }, yaxis: { title: "bar" },
        annotations: traces.length ? [] : [{ text: say("暂无活动料斗读数", "No active hopper readings"), xref: "paper", yref: "paper", x: .5, y: .5, showarrow: false }],
      });
    }
  }

  function trendData(s) {
    const features = new Map((s?.features || []).map(f => [f.key, f.value]));
    const active = [1, 2].filter(ch => Number(s?.inputs?.[`Feedrate_${ch}`]) > 0);
    return [
      { key: "voltage", title: say("电压波动", "Voltage variation"), unit: "V", prefix: "powered_Voltage", channels: [null], metric: "std" },
      { key: "feed", title: say("送料波动", "Feed variation"), unit: "g/min", channels: active, prefix: ch => `active${ch}_Feedrate_${ch}`, metric: "std" },
      { key: "pressure", title: say("压力变化", "Pressure trend"), unit: "mbar", channels: active, prefix: ch => `active${ch}_Press._Hopper_${ch}`, metric: "slope_per_hour" },
    ].map(group => ({...group, rows: group.channels.map(ch => ({ channel: ch, windows: [300, 900, 3600].map(seconds => {
      const prefix = typeof group.prefix === "function" ? group.prefix(ch) : group.prefix;
      const get = stat => { const v = features.get(`${prefix}_${stat}_${seconds}s`); return Number.isFinite(v) ? v : null; };
      return { seconds, mean: get("mean"), std: get("std"), slope_per_hour: get("slope_per_hour"), coverage: get("coverage") };
    }) })) }));
  }
  function trendSummary(s) {
    const groups = trendData(s);
    $("featureSummary").innerHTML = `<div class="trend-summary-note">${say("近 5 分钟 · 波动 σ", "Last 5 min · σ")}</div>` + groups.map(g => {
      const unit = g.metric === "slope_per_hour" ? `${g.unit}/h` : g.unit;
      const values = g.rows.map(row => { const value = row.windows[0][g.metric];
        return `${g.rows.length > 1 ? `${row.channel}:` : ""}${value == null ? "—" : fmt(value, 2)}`;
      }).join(" / ");
      return `<div class="trend-summary-row${g.rows.length > 1 ? " is-dual" : !g.rows.length ? " is-empty" : ""}" data-trend="${g.key}"><span>${e(g.title)}${g.rows.length === 1 && g.rows[0]?.channel ? ` · ${g.rows[0].channel}` : ""}</span><strong>${values || say("无活动通道", "No active channel")} <small>${g.rows.length ? e(unit) : ""}</small></strong></div>`;
    }).join("");
  }
  let trendChannel = null, trendSnapshot = null;
  function trendDetails(s) {
    trendSnapshot = s;
    const section = document.querySelector('[data-detail="features"]');
    if (!$("trendDetails")) {
      section.replaceChildren();
      const detail = document.createElement("div"); detail.id = "trendDetails";
      detail.onclick = event => {
        const button = event.target.closest('[data-trend-channel]');
        if (!button) return;
        trendChannel = Number(button.dataset.trendChannel); trendDetails(trendSnapshot);
      };
      section.append(detail);
    }
    const groups = trendData(s), channels = groups[1].rows.map(r => r.channel);
    if (!channels.includes(trendChannel)) trendChannel = channels[0] ?? null;
    const tabs = channels.length > 1 ? `<div class="trend-channel-switch" role="group" aria-label="${say("查看活动通道", "View active channel")}">` + channels.map(ch => `<button type="button" data-trend-channel="${ch}" aria-pressed="${ch === trendChannel}">${say("通道", "Channel")} ${ch}</button>`).join("") + '</div>' : '';
    $("trendDetails").innerHTML = tabs + '<div class="trend-detail-grid">' + groups.map(g => {
      const rows = g.key === "voltage" ? g.rows : g.rows.filter(r => r.channel === trendChannel);
      return `<article class="trend-detail-card" data-trend-detail="${g.key}"><header><h3>${e(g.title)}</h3><span>${e(g.unit)}</span></header>` +
        (rows.length ? rows.map(row => `${row.channel ? `<p class="trend-channel">${say("活动通道", "Active channel")} ${row.channel}</p>` : `<p class="trend-channel">${say("带电运行窗口", "Energized windows")}</p>`}<table><thead><tr><th>${say("窗口", "Window")}</th><th>${say("均值", "Mean")}</th><th>σ</th><th>${say("变化/h", "Slope/h")}</th><th>${say("覆盖", "Coverage")}</th></tr></thead><tbody>` + row.windows.map(w =>
          `<tr><th>${w.seconds / 60} ${say("分钟", "min")}</th><td>${fmt(w.mean, 2)}</td><td>${fmt(w.std, 2)}</td><td>${fmt(w.slope_per_hour, 2)}</td><td>${w.coverage == null ? "—" : percent(w.coverage)}</td></tr>`).join("") + '</tbody></table>').join("") : `<p class="p2-note">${say("当前无活动送料通道", "No feed channel is currently active")}</p>`) + '</article>';
    }).join("") + '</div>';
  }

  function summaries(s) {
    if (second(s)) return second(s).summaries(s);
    set("inspectionStamp", $("inspectionStamp").hidden ? "" : `${contract.neural ? say("神经网络 · ", "Neural networks · ") : ""}${say("实测回放 · 样本", "Recorded replay · sample")} ${(s?.seq ?? 0) + 1} · ${s?.timestamp?.slice(0, 19) ?? ""}`);
    trendDetails(s);
    const o = s?.outputs;
    $("riskScale").innerHTML = `<p class="risk-detail-note">${say("风险分数达到阈值时触发预警。", "An alert fires when its score reaches the threshold.")}</p><div class="risk-decision-table"><div class="risk-decision-head"><span>${say("风险类别", "Risk")}</span><span>${say("当前分数", "Score")}</span><span>${say("预警阈值", "Threshold")}</span><span>${say("判断", "Decision")}</span></div>` +
      ["voltage", "feedrate", "hopper_pressure"].map(k => {
        const threshold = o?.alarm_thresholds?.[k], enabled = Number.isFinite(threshold) && threshold <= 1;
        return `<div class="risk-decision-row"><span>${e(typeName(k))}</span><strong>${o && Number.isFinite(o.risk_by_type?.[k]) ? percent(o.risk_by_type[k]) : "—"}</strong><span>${enabled ? percent(threshold) : "—"}</span><span>${!o ? say("暂无预测", "No prediction") : !enabled ? "—" : o.alarm_by_type?.[k] ? say("已触发", "Alert") : say("未触发", "No alert")}</span></div>`;
      }).join("") + `</div>`;

  }

  function statusLine(s, fallback) {
    if (!s) return fallback;
    if (second(s)) return second(s).statusLine(s, fallback);
    if (s.outputs) return `${fallback} · ${fmt(s.outputs.latency_ms, 0)} ms`;
    return `${fallback} · ${reasonText(s)}`.trim();
  }

  window.P2Real28 = {
    active: () => document.documentElement.dataset.modelKind === "real28",
    setup(d) { relabel(d); modelOption(d); },
    draw, complete, summaries, statusLine, provenance,
  };
})();
