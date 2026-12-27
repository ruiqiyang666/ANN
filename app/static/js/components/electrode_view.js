/* Electrode end-of-life warning (frozen GRU-16 of ANN_data_policy model_v2).

   A second model on the same recorded replay, selected in the model list. It reuses the
   realtime layout of the 28-input view and replaces only what that model does not produce:
   there is no lifetime, so the dial shows the risk score against its alarm threshold. The
   score is uncalibrated and is therefore printed as a score, never as a percentage. */
(() => {
  "use strict";
  const { $, fmt, escape: e, kv } = P2;
  const say = (zh, en) => P2.say(zh, en);
  const set = (id, value) => { const node = $(id); if (id === "rulValue") P2Display.readout(node,value); else if (node && node.textContent !== value) node.textContent = value; };
  let config = null, entered = false;
  const HEAD_EN = { y_eol_30m: "End of life within 30 min", y_eol_45m: "End of life within 45 min",
    y_eol_60m: "End of life within 60 min", y_pre20_40m: "End of life in 20–40 min" };
  const INPUT_EN = { Voltage: "Gun voltage", Current: "Gun current", Power: "Gun power", Station_1: "Station 1 speed",
    Station_2: "Station 2 speed", Feedrate_1: "Feed rate 1", Feedrate_2: "Feed rate 2", "Press._Hopper_1": "Hopper pressure 1",
    "Press._Hopper_2": "Hopper pressure 2", active_feedrate: "Active feed rate", active_pressure: "Active hopper pressure",
    Voltage_mean60s: "Voltage 60 s mean", Voltage_std60s: "Voltage 60 s deviation" };
  const headName = (h) => say(h.label, HEAD_EN[h.key]);
  const inputName = (i) => say(i.label, INPUT_EN[i.key]);
  const clock = (iso) => (iso ? iso.slice(11, 19) : "—");
  const score = (v) => (Number.isFinite(v) ? fmt(v, 3) : "—");
  const minutes = (seconds) => say(`${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`, `${Math.floor(seconds / 60)} min ${seconds % 60} s`);

  const shows = (s) => s?.model_id === "electrode" && !!s.electrode;
  const state = (x) => !x || x.status !== "ok" ? say("非加工时段", "Not processing")
    : x.alarm_active ? say("已预警", "Alert") : x.above ? say("待确认", "Confirming") : say("未预警", "No alert");
  const idle = () => say("当前不在加工原点：模型只在确认加工的 10 秒原点评分", "Not at a processing origin: the model scores confirmed 10 s processing origins only");

  function captions() {
    const caption = (index, zh, en) => document.querySelectorAll(`[data-real28-caption='${index}']`).forEach((node) => {
      const value = say(zh, en);
      if (node.textContent !== value) node.textContent = value;
    });
    caption(1, "连续越阈", "Confirmations");
    caption(2, "历史覆盖", "History coverage");
    caption(3, "模型输入", "Model inputs");
    caption(4, "GRU 网络", "GRU network");
    caption(5, "预警判断", "Alert decision");
    caption(6, "末期风险评分", "End-of-life risk score");
    caption(7, "预警状态", "Alert state");
    caption(9, "报警阈值", "Alarm threshold");
    const tile = $("gunHealthOutput")?.closest(".metric-tile")?.querySelector("span");
    if (tile) tile.textContent = say("模型", "Model");
    const extra = $("additionalOutputsLabel");
    if (extra) { extra.removeAttribute("data-i18n"); extra.textContent = say("四个预测头", "Four prediction heads"); }
  }

  // Half dial of the raw score, 0 to 1, with the alarm threshold marked.
  function gauge(x) {
    const svg = $("gaugeCanvas"), cx = 160, cy = 119, r = 91;
    const point = (v, radius) => { const a = Math.PI + v * Math.PI; return [cx + Math.cos(a) * radius, cy + Math.sin(a) * radius]; };
    const arc = (from, to, color, width) => {
      const a = point(from, r), b = point(to, r);
      return `<path d="M ${a.join(" ")} A ${r} ${r} 0 0 1 ${b.join(" ")}" fill="none" stroke="${P2.color(color)}" stroke-width="${width}"/>`;
    };
    const ok = x?.status === "ok", value = ok ? Math.min(1, Math.max(0, x.score)) : null, limit = config.threshold;
    const ticks = [0, 0.5, 1].map((v) => {
      const a = point(v, r + 10), b = point(v, r + 15), label = point(v, r + 27);
      return `<path d="M ${a.join(" ")} L ${b.join(" ")}" stroke="${P2.color("--line-strong")}" stroke-width="1"/>` +
        (v === 1 ? "" : `<text x="${label[0]}" y="${label[1] + 3}" fill="${P2.color("--muted")}" font-size="18" text-anchor="middle">${v}</text>`);
    }).join("");
    const m1 = point(limit, r - 9), m2 = point(limit, r + 16), ml = point(limit, r + 34);
    const mark = `<path d="M ${m1.join(" ")} L ${m2.join(" ")}" stroke="${P2.color("--text")}" stroke-width="2"/>` +
      `<text x="${ml[0] - 4}" y="${ml[1] + 1}" fill="${P2.color("--text")}" font-size="18" text-anchor="middle">${fmt(limit, 2)}</text>`;
    const angle = Math.PI + (value ?? 0) * Math.PI, tip = point(value ?? 0, r - 12);
    const dx = -Math.sin(angle) * 3, dy = Math.cos(angle) * 3;
    const pointer = value == null ? "" :
      `<g id="gaugePointer"><path d="M ${cx + dx} ${cy + dy} L ${tip.join(" ")} L ${cx - dx} ${cy - dy} Z" fill="${P2.color("--text")}"/><circle cx="${cx}" cy="${cy}" r="5" fill="${P2.color("--panel")}" stroke="${P2.color("--text")}" stroke-width="2"/></g>`;
    svg.innerHTML = arc(0, 1, "--line", 7) + (value == null ? "" : arc(0, Math.max(0.004, value), x.alarm_active ? "--red" : "--line-strong", 7)) + ticks + mark + pointer;
    svg.setAttribute("aria-label", value == null ? say("当前无末期风险评分", "No end-of-life score at this moment")
      : say(`末期风险评分 ${score(value)}，报警阈值 ${fmt(limit, 2)}；未校准分数，不是概率`, `End-of-life risk score ${score(value)}, alarm threshold ${fmt(limit, 2)}; uncalibrated, not a probability`));
  }

  function draw(s, tab) {
    const x = s.electrode, ok = x.status === "ok";
    if (!entered) {
      entered = true;
      document.documentElement.dataset.realtimeModel = "electrode";
      document.querySelector(".output-tabs").hidden = true;
    }
    captions();
    set("riskBadge", say("电极 · 实验", "Electrode · experimental"));
    $("riskBadge").className = "status-pill pending";
    set("rulValue", ok ? score(x.score) : "—");
    set("confidence", fmt(config.threshold, 2));
    set("nearFailure", ok ? `${Math.min(x.confirmations, x.confirm_needed)} / ${x.confirm_needed}` : "—");
    set("anomalyScore", ok ? `${fmt(x.history_coverage * 100, 0)}%` : "—");
    set("gunHealthOutput", "GRU-16");
    gauge(x);
    $("alertSummary").className = `alert-summary ${ok && x.alarm_active ? "danger" : "pending"}`;
    $("alertSummary").innerHTML = `<strong>${e(state(x))}${ok && x.alarm_active ? ` · ${clock(x.alarm_at)}` : ""}</strong>`;
    $("alertSummary").title = ok && x.alarm_active ? say(`首次报警 ${clock(x.alarm_at)}，已持续 ${minutes(x.alarm_age_s)}`, `First alarm ${clock(x.alarm_at)}, ${minutes(x.alarm_age_s)} ago`) : "";
    $("warningBrief").hidden = true;
    set("inputHealth", s.instrument?.inputs ? `${Object.values(s.instrument.inputs).filter((v) => v != null).length} / 28` : "—");
    P2NeuralView.update(s.neural || null, s);
    $("neuronStatus").title = say("隐状态与输出权重为真实值；输入连线是候选门权重作用于 61 步中的最后一步",
      "Hidden state and head weights are exact; input lines are the candidate-gate weights at the last of 61 steps");
    const pick = (key) => x.inputs?.find((i) => i.key === key);
    $("featureSummary").innerHTML = `<div class="trend-summary-note">${say("当前加工原点", "Current origin")} · ${ok ? clock(x.origin) : "—"}</div>` +
      ["Voltage_mean60s", "Voltage_std60s", "active_feedrate"].map((key) => {
        const i = pick(key);
        return `<div class="trend-summary-row"><span>${e(i ? inputName(i) : say(key, key))}</span><strong>${i?.value == null ? "—" : fmt(i.value, 2)} <small>${e(i?.unit || "")}</small></strong></div>`;
      }).join("");
    $("riskSummary").innerHTML = `<div class="summary-count"><b class="risk-word">${e(state(x))}</b></div>` +
      [[say("评分", "Score"), ok ? score(x.score) : "—"], [say("阈值", "Threshold"), fmt(config.threshold, 2)],
        [say("首次报警", "First alarm"), ok && x.alarm_active ? clock(x.alarm_at) : "—"]]
        .map(([k, v]) => `<div class="risk-score-row"><span>${e(k)}</span><strong>${e(v)}</strong></div>`).join("");
    $("predictionQuick").innerHTML = ok ? x.heads.map((h) => kv(headName(h), score(h.score))).join("")
      : kv(say("预测状态", "Prediction status"), state(x));
    provenance(s);
    complete(s, tab);
  }

  function provenance(s) {
    const x = s.electrode, ok = x.status === "ok";
    const cards = [
      [say("末期风险评分", "End-of-life risk score"), ok ? score(x.score) : "—", ""],
      [say("预警状态", "Alert state"), state(x), ok && x.alarm_active ? "warning" : ok ? "normal" : ""],
      [say("首次报警", "First alarm"), ok && x.alarm_active ? clock(x.alarm_at) : "—", ""],
    ];
    $("outputWarningReasons").innerHTML = `<div class="status-explanations">${cards.map(([label, value, css]) =>
      `<article><span>${e(label)}</span><strong class="${css}">${e(value)}</strong></article>`).join("")}</div>`;
  }

  function complete(s) {
    if (!$("inspectionModal").open) return;
    const x = s.electrode;
    provenance(s);
    if (x.status !== "ok") { $("completeOutput").innerHTML = kv(say("预测状态", "Prediction status"), idle()); return; }
    $("completeOutput").innerHTML = x.heads.map((h) => kv(headName(h), score(h.score))).join("") +
      kv(say("报警阈值（30 分钟头）", "Alarm threshold (30 min head)"), fmt(config.threshold, 2)) +
      kv(say("连续越阈原点", "Consecutive origins above threshold"), `${x.confirmations} / ${x.confirm_needed}`) +
      kv(say("加工原点", "Processing origin"), `${clock(x.origin)} · ${say(`${x.origin_age_s} 秒前`, `${x.origin_age_s} s ago`)}`) +
      kv(say("60 分钟历史覆盖", "60 min history coverage"), `${fmt(x.history_coverage * 100, 0)}%`);
  }

  function summaries(s) {
    const x = s.electrode, ok = x.status === "ok";
    const features = document.querySelector('[data-detail="features"]');
    if (!features.hidden) set("inspectionTitle", say("模型输入", "Model inputs"));
    if (!document.querySelector('[data-detail="risk"]').hidden) set("inspectionTitle", say("预警判断", "Alert decision"));
    if (!$("electrodeInputs")) {
      features.replaceChildren();
      const host = document.createElement("div");
      host.id = "electrodeInputs";
      features.append(host);
    }
    $("electrodeInputs").innerHTML = `<p class="risk-detail-note">${say(
      `${config.sensors} 个传感器加活动料斗与 60 秒电压统计，共 13 个通道；每个加工原点回看 ${config.history_minutes} 分钟、每分钟取一点。标准化用训练集中位数与四分位距。`,
      `${config.sensors} sensors plus the active hopper pair and 60 s voltage statistics: 13 channels. Each origin looks back ${config.history_minutes} minutes, one point per minute, scaled by the training median and interquartile range.`)}</p>` +
      (ok ? `<div class="risk-decision-table electrode-inputs"><div class="risk-decision-head"><span>${say("通道", "Channel")}</span><span>${say("当前值", "Value")}</span><span>${say("标准化", "Scaled")}</span><span>${say("历史覆盖", "Coverage")}</span></div>` +
        x.inputs.map((i) => `<div class="risk-decision-row"><span>${e(inputName(i))}</span><strong>${i.value == null ? "—" : `${fmt(i.value, 2)} ${e(i.unit)}`}</strong><span>${i.value == null ? "—" : fmt(i.z, 2)}</span><span>${fmt(i.coverage * 100, 0)}%</span></div>`).join("") + "</div>"
        : `<p class="p2-note">${e(idle())}</p>`);
    const p = config.alarm_policy, test = config.evaluation.splits.test;
    const event = config.evaluation.events.find((v) => v.cycle === x.cycle_id);
    $("riskScale").innerHTML = `<p class="risk-detail-note">${say(
      `连续 ${p.confirm_origins} 个原点达到阈值（间隔不超过 ${p.max_confirm_gap_seconds} 秒）才报警；${p.release_seconds / 60} 分钟无信号结束该次过程，${p.cooldown_seconds / 60} 分钟内不重复报警。`,
      `An alarm needs ${p.confirm_origins} consecutive origins at the threshold (at most ${p.max_confirm_gap_seconds} s apart); an episode ends after ${p.release_seconds / 60} min without signal and is not repeated within ${p.cooldown_seconds / 60} min.`)}</p>` +
      `<div class="risk-decision-table"><div class="risk-decision-head"><span>${say("预测头", "Head")}</span><span>${say("当前分数", "Score")}</span><span>${say("报警阈值", "Threshold")}</span><span>${say("判断", "Decision")}</span></div>` +
      (ok ? x.heads : []).map((h) => {
        const alarm = h.key === config.head;
        return `<div class="risk-decision-row"><span>${e(headName(h))}</span><strong>${score(h.score)}</strong><span>${alarm ? fmt(config.threshold, 2) : "—"}</span><span>${alarm ? e(state(x)) : "—"}</span></div>`;
      }).join("") + "</div>" + (ok ? "" : `<p class="p2-note">${e(idle())}</p>`) +
      `<p class="risk-detail-note">${say(
        `冻结评估（历史测试）：${test.total_events} 次电极末期事件中 ${test.hit20} 次提前至少 20 分钟，${fmt(test.operating_hours, 1)} 个生产小时内误报 ${test.false_alarms} 条。`,
        `Frozen evaluation (historical test): ${test.hit20} of ${test.total_events} end-of-life events alarmed at least 20 min ahead; ${test.false_alarms} false alarms in ${fmt(test.operating_hours, 1)} production hours.`)}` +
      (event ? " " + say(`本周期事后标注的失败开始时刻为 ${event.time.slice(5, 19)}，模型看不到该时刻。`, `Post-hoc label of this cycle: failure started ${event.time.slice(5, 19)}; the model never sees it.`) : "") + "</p>";
    const reasons = !ok ? [idle()] : x.alarm_active
      ? [say(`30 分钟末期评分连续越过阈值 ${fmt(config.threshold, 2)}，于 ${clock(x.alarm_at)} 报警`, `The 30 min score stayed at the ${fmt(config.threshold, 2)} threshold and alarmed at ${clock(x.alarm_at)}`)]
      : [say("当前未触发电极末期预警", "No electrode end-of-life alert is active")];
    $("alertFeed").innerHTML = reasons.map((r) => `<div class="p2-note">${e(r)}</div>`).join("");
  }

  function statusLine(s, fallback) {
    const x = s.electrode;
    return x.status === "ok" ? `${fallback} · ${say("原点", "origin")} ${clock(x.origin)}` : `${fallback} · ${state(x)}`;
  }

  // Back to the 28-input view: undo what that view does not rewrite on its own.
  function leave() {
    if (!entered) return;
    entered = false;
    delete document.documentElement.dataset.realtimeModel;
    document.querySelector(".output-tabs").hidden = false;
    $("electrodeInputs")?.remove();
    $("neuronStatus").removeAttribute("title");
    $("alertSummary").removeAttribute("title");
    const extra = $("additionalOutputsLabel");
    if (extra) extra.textContent = say("更多预测指标", "More predictions");
  }

  window.P2Electrode = {
    setup(d) { config = d.electrode; },
    option: () => say("电极末期预警 · GRU-16", "Electrode end-of-life · GRU-16"),
    shows, draw, complete, summaries, statusLine, leave,
  };
})();
