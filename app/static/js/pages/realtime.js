(() => {
  "use strict";
  const { $, fmt, escape: e, kv, api, guard, plot, line } = P2;
  let d,
    s,
    sessionId = null,
    playing = false,
    busy = false,
    controlBusy = false,
    streamError = "",
    tab = "life",
    modelId = "active";
  const selected = new Set(["gun_voltage", "powder_feed_rate"]);
  // The real 28-input replay has its own outputs and limits; see components/real28_view.js.
  const real28 = () => d?.model_kind === "real28" && !!window.P2Real28;
  const riskNames = {
    green: "正常",
    yellow: "关注",
    orange: "警告",
    red: "严重",
    normal: "正常",
    watch: "关注",
    warning: "警告",
    critical: "严重",
    danger: "严重",
    unavailable: "整枪更换中",
  };
  const learnerNames = {
    reg: "多目标回归",
    clf: "当前异常",
    forecast: "未来异常",
    eta: "发生时间",
  };
  const text = (id, value) => {
    const el = $(id), next = String(value);
    if (el.textContent !== next) el.textContent = next;
  };
  const interval = (a, unit) => (a ? `${fmt(a[0], 1)}–${fmt(a[1], 1)} ${unit}` : "—");
  // A stable display scale from the complete simulation, not a device safety limit.
  function displayMaximum(key) {
    const observed = d.validation?.parameter_stats?.find((p) => p.key === key)?.max;
    if (!Number.isFinite(observed) || observed <= 0) return null;
    const padded = observed * 1.1,
      unit = 10 ** Math.floor(Math.log10(padded));
    return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((n) => n * unit >= padded) * unit;
  }
  function gauge(v) {
    const svg = $("gaugeCanvas"),
      cx = 160,
      cy = 119,
      r = 91;
    const point = (hours, radius) => {
      const a = Math.PI + (hours / 48) * Math.PI;
      return [cx + Math.cos(a) * radius, cy + Math.sin(a) * radius];
    };
    let previous = 0;
    const bands = [
      [12, "--red"],
      [24, "--gauge-yellow"],
      [48, "--green"],
    ]
      .map(([end, color]) => {
        const a = point(previous, r),
          b = point(end, r);
        previous = end;
        return `<path d="M ${a.join(" ")} A ${r} ${r} 0 0 1 ${b.join(" ")}" fill="none" stroke="${P2.color(color)}" stroke-width="7"/>`;
      })
      .join("");
    const ticks = [0, 4, 12, 24, 36, 48]
      .map((value) => {
        const a = point(value, r + 10),
          b = point(value, r + 15),
          label = point(value, r + 27);
        return (
          `<path d="M ${a.join(" ")} L ${b.join(" ")}" stroke="${P2.color("--line-strong")}" stroke-width="1"/>` +
          ([0, 12, 24, 48].includes(value)
            ? `<text x="${label[0]}" y="${label[1] + 3}" fill="${P2.color("--muted")}" font-size="18" font-weight="500" text-anchor="middle">${value}</text>`
            : "")
        );
      })
      .join("");
    const valid = v != null && Number.isFinite(v),
      value = valid ? Math.min(48, Math.max(0, v)) : 0;
    const tip = point(value, r - 12),
      angle = Math.PI + (value / 48) * Math.PI,
      dx = -Math.sin(angle) * 3,
      dy = Math.cos(angle) * 3;
    const pointer = valid
      ? `<g id="gaugePointer"><path d="M ${cx + dx} ${cy + dy} L ${tip.join(" ")} L ${cx - dx} ${cy - dy} Z" fill="${P2.color("--text")}"/><circle cx="${cx}" cy="${cy}" r="5" fill="${P2.color("--panel")}" stroke="${P2.color("--text")}" stroke-width="2"/></g>`
      : "";
    svg.innerHTML = `<path d="M ${cx - r + 17} ${cy} A ${r - 17} ${r - 17} 0 0 1 ${cx + r - 17} ${cy}" fill="none" stroke="${P2.color("--line")}" stroke-width="1"/>${bands}${ticks}${pointer}`;
    svg.setAttribute(
      "aria-label",
      valid ? `剩余带电寿命 ${fmt(v, 1)} 小时；仪表范围0至48小时` : "剩余带电寿命暂无可用预测",
    );
  }
  function cards() {
    if (window.P2RealtimeInputs) {
      window.P2RealtimeInputs.render();
      return;
    }
    if (!s) return;
    $("parameterList").innerHTML = d.fields
      .map((f, i) => {
        const x = s.inputs[f.key],
          num = f.type === "number",
          max = num ? displayMaximum(f.key) : null,
          value = num ? fmt(x) : f.key === "operation_state" ? P2.state(x) : x;
        const pct = max ? Math.max(0, Math.min(100, (x / max) * 100)) : 0;
        return `<button type="button" class="param-card${num ? "" : " text-card"}${selected.has(f.key) ? " is-charted hot" : ""}" data-key="${f.key}" aria-pressed="${selected.has(f.key)}" title="${e(P2.field(f.key))}：${e(value)} ${e(f.unit)}${num ? " · 点击切换窗口曲线" : ""}"><span class="param-title"><span class="param-chart-dot"></span><strong>${e(f.key === "machine_message" ? "机器消息" : P2.field(f.key))}</strong></span><span class="param-value-row"><span class="param-value">${e(value)}</span></span><span class="param-unit">${e(f.unit)}</span>${num ? `<span class="param-bar" data-max="${max ?? ""}" data-value="${x}"><span style="width:${pct}%"></span></span>` : ""}</button>`;
      })
      .join("");
  }
  function windowPlot() {
    if (window.P2RealtimeInputs) {
      window.P2RealtimeInputs.plot();
      return;
    }
    if (!s) return;
    const w = s.window;
    const traces = [...selected].map((k) => {
      const a = w.map((r) => r[k]),
        mean = a.reduce((a, b) => a + b, 0) / a.length,
        sd = Math.sqrt(a.reduce((n, v) => n + (v - mean) ** 2, 0) / a.length) || 1;
      return line(
        w.map((r) => r.timestamp),
        a.map((v) => (v - mean) / sd),
        P2.field(k),
        {
          customdata: a,
          hovertemplate:
            "%{x}<br>%{customdata:.3f} " + e(P2.unit(k)) + "<extra>" + e(P2.field(k)) + "</extra>",
        },
      );
    });
    const shapes = [];
    let start = 0;
    for (let j = 1; j <= w.length; j++)
      if (j === w.length || w[j].operation_state !== w[start].operation_state) {
        if (w[start].operation_state === "exchange")
          shapes.push({
            type: "rect",
            xref: "x",
            yref: "paper",
            x0: w[start].timestamp,
            x1: w[j - 1].timestamp,
            y0: 0,
            y1: 1,
            fillcolor: P2.color("--amber"),
            opacity: 0.13,
            line: { width: 0 },
          });
        start = j;
      }
    plot("windowChart", traces, {
      margin: { l: 38, r: 10, t: 27, b: 28 },
      yaxis: { title: "Z", gridcolor: P2.color("--line") },
      shapes,
    });
  }
  function complete() {
    if (!$("inspectionModal").open || inspection !== "outputs") return;
    if (real28()) return window.P2Real28.complete(s, tab);
    const o = s?.outputs;
    if (!o) {
      $("completeOutput").innerHTML = s?.status === "model_unavailable"
        ? kv("预测状态", P2.say("模拟采样运行中，等待模型接入", "Sampling is running; awaiting a prediction model"))
        : kv("窗口状态", `准备中，还需 ${s?.needed ?? 0} 秒`);
      return;
    }
    let h = "";
    if (tab === "life") {
      h =
        kv("剩余带电寿命", fmt(o.rul_hours) + " h") +
        kv("剩余可喷件数", fmt(o.rul_pieces, 0)) +
        kv("剩余寿命范围（小时）", interval(o.rul_interval_hours, "")) +
        kv("剩余件数范围", interval(o.rul_interval_pieces, "件")) +
        kv("喷枪健康度", fmt(o.gun_health, 1) + " / 100") +
        kv("料斗健康度", fmt(o.tank_health, 1) + " / 100");
    } else if (tab === "pressure") {
      h =
        kv("料斗当前压力", fmt(o.pressure_now, 3) + " bar") +
        kv("60秒后预测压力", fmt(o.pressure_60s, 3) + " bar") +
        kv("预测趋势", o.pressure_trend) +
        '<div id="pressureChart" class="p2-pressure-chart"></div>';
    } else {
      h =
        kv("当前异常类型", o.anomaly_type) +
        kv("当前异常概率", P2.percent(o.anomaly_probability)) +
        kv("未来5分钟最可能状态", o.next_anomaly_type) +
        kv("未来5分钟异常概率", P2.percent(o.anomaly_300s_probability)) +
        kv(
          "预计异常发生时间",
          o.predicted_anomaly_eta_s == null
            ? "暂无明确预报"
            : fmt(o.predicted_anomaly_eta_s, 0) + " 秒",
        ) +
        "<h4>原因候选 Top-3</h4>" +
        o.root_candidates
          .map((r, i) => kv(`${i + 1}. ${P2.field(r.parameter)}`, P2.percent(r.score)))
          .join("") +
        (!o.root_candidates.length
          ? `<p class="empty-evidence">${o.anomaly_type === "正常" ? "当前未识别到异常，因此不列出异常原因。" : "已识别到异常，但目前没有足够的参数贡献证据。"}</p>`
          : "");
    }
    $("completeOutput").innerHTML = h;
    if (tab === "pressure") {
      const x = s.window.map((r) => r.timestamp);
      plot(
        "pressureChart",
        [
          line(
            x,
            s.window.map((r) => r.powder_tank_pressure),
            "当前轨迹",
          ),
          {
            type: "scatter",
            mode: "markers",
            x: [new Date(Date.parse(s.timestamp) + 60000).toISOString()],
            y: [o.pressure_60s],
            name: "+60秒预测",
          },
        ],
        { margin: { l: 38, r: 10, t: 28, b: 28 } },
      );
    }
  }
  function draw() {
    if (!s) return;
    cards();
    windowPlot();
    if (real28()) {
      updateControls();
      window.P2Real28.draw(s, tab);
      summaries();
      return;
    }
    const o = s.outputs;
    const life = lifeState(o),
      rn = life.text,
      riskClass = life.css;
    updateControls();
    ["riskBadge"].forEach((id) => text(id, "寿命 · " + rn));
    $("riskBadge").className = `status-pill ${riskClass}`;
    P2Display.readout($("rulValue"), o ? fmt(o.rul_hours, 1) + " h" : "—");
    text("confidence", interval(o?.rul_interval_hours, "h"));
    text("nearFailure", fmt(o?.rul_pieces, 0));
    text("anomalyScore", P2.percent(o?.anomaly_300s_probability));
    if (!window.P2RealtimeInputs) text("inputHealth", `${Object.keys(s.inputs).length} / 21`);
    gauge(o?.rul_hours);
    $("featureList").innerHTML =
      (s.features || [])
        .map(
          (f) =>
            `<div class="p2-feature"><div class="p2-feature-head"><span>${e(P2.field(f.key))}</span><strong>${fmt(f.z, 1)}σ</strong></div><span class="feature-track" aria-label="同工况偏移，3σ满格"><i style="width:${Math.min(100, (Math.abs(f.z) / 3) * 100)}%"></i></span><small>μ ${fmt(f.mean)} · σ ${fmt(f.std, 3)} · Δ/s ${fmt(f.slope, 3)}</small></div>`,
        )
        .join("") || `<p class="p2-note">${s.status === "model_unavailable" ? P2.say("待模型接入，尚无训练分布参考", "Awaiting model and training reference") : "等待完整60秒窗口"}</p>`;
    P2NeuralView.update(s.neural || null, s);
    $("riskScale").innerHTML =
      `<div class="p2-risk-current">${fmt(o?.rul_hours, 1)} h</div><div class="p2-risk-track"><i style="width:25%;background:var(--red)"></i><i style="width:25%;background:var(--gauge-yellow)"></i><i style="width:50%;background:var(--green)"></i></div><div class="p2-risk-scale"><span style="left:0">0</span><span style="left:8.333%">4</span><span style="left:25%">12</span><span style="left:50%">24</span><span style="left:100%">48h</span></div><ul class="p2-risk-rules"><li>≤ 24h：关注</li><li>≤ 12h：警告</li><li>≤ 4h：严重</li><li>稳定工况偏离 > 3σ：参数预警</li></ul><p class="p2-note">当前：${e(rn)}<br>整枪更换时寿命不可用。时间阈值为模拟测试口径。</p>`;
    $("alertSummary").className =
      `alert-summary ${!o ? "pending" : o.anomaly_type === "正常" ? "normal" : "danger"}`;
    $("alertSummary").innerHTML =
      `<strong>${e(!o ? s.status === "model_unavailable" ? P2.say("待模型接入", "Awaiting model") : "等待完整窗口" : o.anomaly_type === "正常" ? "未识别到异常" : o.anomaly_type)}</strong>`;
    $("alertFeed").innerHTML =
      (o?.warning_reasons || []).map((r) => `<div class="p2-note">${e(r)}</div>`).join("") ||
      `<div class="p2-note">${!o ? P2.say("尚无预测判断", "Prediction unavailable") : "当前无触发原因"}</div>`;
    summaries();
    complete();
  }
  const stream = window.P2LiveSession;
  function updateControls() {
    text("pipelineDetailsLabel", P2.say("推理详情", "Inference details"));
    text("playButton", playing ? P2.say("暂停", "Pause") : P2.say("继续", "Resume"));
    text("resetButton", P2.say("重新生成", "New simulation"));
    const disable = (id, value) => {
      if ($(id).disabled !== value) $(id).disabled = value;
    };
    // Background polling must not dim or rebuild the controls on every sample.
    disable("resetButton", controlBusy || (!s && busy));
    disable("modelSelect", controlBusy || !d?.neural);
    disable("playButton", !sessionId || controlBusy);
    if (!real28()) $("modelSelect").title = P2.say(
      d?.prediction_ready ? "当前为21参数模型演示；28项显示读数尚未完成模型训练与验证" : "代码模拟采样，等待模型接入",
      d?.prediction_ready ? "21-input model demonstration; the 28 displayed readings are not a trained or validated 28-input model" : "Code-generated sampling; awaiting a prediction model",
    );
    if (real28() && s && !streamError) {
      disable("modelSelect", controlBusy);
      text("resetButton", d.default_replay_segment ? P2.say("重新回放", "Replay again") : P2.say("下一回放片段", "Next replay segment"));
      text("streamStatus", window.P2Real28.statusLine(s,
        `${playing ? P2.say("回放中", "Replaying") : P2.say("已暂停", "Paused")} · ${s.timestamp.slice(0, 19).replace("T", " ")}`));
      $("streamStatus").title = P2.lang() === "en" ? s.instrument?.source?.name || "Recorded replay" : s.instrument?.source?.label || "";
      return;
    }
    text("streamStatus", streamError
      ? P2.say("连接中断 · 已暂停", "Connection interrupted · paused")
      : !s ? P2.say("正在准备输入…", "Preparing inputs…")
      : `${playing ? P2.say("运行中", "Running") : P2.say("已暂停", "Paused")} · ${P2.say("样本", "Sample")} ${(s.seq + 1).toLocaleString()} · ${s.status === "model_unavailable" ? P2.say("待模型接入", "Awaiting model") : fmt(s.outputs?.latency_ms, 0) + " ms"}`);
    $("streamStatus").title = streamError;
  }
  function lifeState(o) {
    if (!o) return { text: s?.status === "model_unavailable" ? P2.say("待模型接入", "Awaiting model") : "准备中", css: "pending" };
    if (o.rul_hours == null) return { text: "更换中", css: "pending" };
    return o.rul_hours <= 4
      ? { text: "严重", css: "danger" }
      : o.rul_hours <= 12
        ? { text: "警告", css: "warning" }
        : o.rul_hours <= 24
          ? { text: "关注", css: "warning" }
          : { text: "充足", css: "normal" };
  }
  function statusExplanation(o) {
    if (!o) return `<p>${s?.status === "model_unavailable" ? P2.say("模拟采样运行中，等待模型接入。", "Sampling is running; awaiting a prediction model.") : "正在积累完整预测窗口。"}</p>`;
    const life = lifeState(o);
    return `<div class="status-explanations"><article><span>寿命提示</span><strong class="${life.css}">${e(life.text)}</strong></article><article><span>当前异常</span><strong class="${o.anomaly_type === "正常" ? "normal" : "danger"}">${e(o.anomaly_type === "正常" ? "未识别到异常" : o.anomaly_type)}</strong></article><article><span>未来5分钟异常风险</span><strong class="${o.anomaly_300s_probability >= 0.5 ? "warning" : "normal"}">${P2.percent(o.anomaly_300s_probability)}</strong></article></div>`;
  }
  let inspection = "",
    inspectionTrigger;
  function inspect(kind, trigger) {
    inspection = kind;
    $("inspectionStamp").hidden = true;
    inspectionTrigger = trigger;
    const titles = { features: "特征提取", risk: "风险校准", outputs: "完整预测输出" };
    text("inspectionTitle", real28() && kind === "features" ? P2.say("运行趋势", "Operating trends") : real28() && kind === "risk" ? P2.say("风险判断", "Risk assessment") : titles[kind]);
    document
      .querySelectorAll("[data-detail]")
      .forEach((el) => (el.hidden = el.dataset.detail !== kind));
    $("inspectionModal").showModal();
    summaries();
    cards();
    complete();
    $("inspectionClose").focus();
  }
  function summaries() {
    if (real28()) return window.P2Real28.summaries(s, tab);
    const o = s.outputs,
      features = [...(s.features || [])].sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
    text("inspectionStamp", `${P2.say("模拟输入 · 样本", "Simulated input · sample")} ${(s.seq + 1).toLocaleString()}`);
    $("featureSummary").innerHTML = features.length
      ? `<div class="summary-count"><b>${s.outputs?.history_context === "完整观测周期" ? 149 : 88}</b><span>项派生特征</span></div><div class="summary-label">同工况偏移 Top 3</div>${features
          .slice(0, 3)
          .map(
            (f) =>
              `<div class="summary-row"><span>${e(P2.field(f.key))}</span><strong>${fmt(f.z, 1)}σ</strong></div>`,
          )
          .join("")}`
      : `<p class="p2-note">${s.status === "model_unavailable" ? P2.say("待模型接入", "Awaiting model") : "等待完整 60 秒窗口"}</p>`;
    $("riskSummary").innerHTML =
      `<div class="summary-count"><b class="risk-word">${e(lifeState(o).text)}</b></div><div class="threshold-row"><i class="threshold-watch"></i><span>关注</span><strong>≤ 24 h</strong></div><div class="threshold-row"><i class="threshold-warning"></i><span>警告</span><strong>≤ 12 h</strong></div><div class="threshold-row"><i class="threshold-critical"></i><span>严重</span><strong>≤ 4 h</strong></div><div class="summary-label">稳定工况偏离 &gt; 3σ 预警</div>`;
    const reasons = o?.warning_reasons || [];
    $("outputWarningReasons").innerHTML = statusExplanation(o);
    const warningBrief = !o
      ? s.status === "model_unavailable" ? P2.say("等待模型接入后开始判断", "Detection requires a prediction model") : P2.say("积累连续60秒数据后开始判断", "Detection starts after 60 seconds of continuous data.")
      : o.anomaly_type !== "正常"
        ? P2.say("详情查看参数贡献", "View parameter contributions for details.")
        : o.rul_hours != null && o.rul_hours <= 24
          ? P2.say("剩余寿命已进入提示范围", "Remaining life is within the alert range.")
          : "";
    text("warningBrief", warningBrief);
    $("warningBrief").hidden = !warningBrief;
    $("anomalyScore").dataset.severity = !o
      ? "pending"
      : o.anomaly_300s_probability >= 0.5
        ? "warning"
        : "normal";
    text("gunHealthOutput", fmt(o?.gun_health, 0) + " / 100");
    $("predictionQuick").innerHTML =
      kv("料斗健康度", fmt(o?.tank_health, 0) + " / 100") +
      kv("60 秒后料斗压力", fmt(o?.pressure_60s, 3) + " bar") +
      kv("压力趋势", o?.pressure_trend || "—") +
      kv(
        "预计异常发生时间",
        o?.predicted_anomaly_eta_s == null
          ? "暂无明确预报"
          : fmt(o.predicted_anomaly_eta_s, 0) + " 秒",
      );
  }
  guard(async () => {
    try {
      d = await P2.init({ simulation: true });
    } catch (cause) {
      window.P2Launch?.fail(cause);
      throw cause;
    }
    stream.configure?.(d);
    $("modelSelect").innerHTML =
      (d.neural
        ? `<option value="active">${e(d.lifetime ? "Lifecycle-PLE 模型组" : d.neural.name)}</option>`
        : "") + `<option value="baseline">${d.prediction_ready ? "ExtraTrees · 对照基线" : P2.say("待模型接入", "Awaiting model")}</option>`;
    modelId = d.neural ? "active" : "baseline";
    $("modelSelect").value = modelId;
    $("modelSelect").disabled = !d.neural;
    if (real28()) {
      window.P2Real28.setup(d);
      modelId = "active";
    }
    $("modelSelect").onchange = guard(async () => {
      const requestedModel = $("modelSelect").value;
      await stream.selectModel(requestedModel);
    });
    document.querySelector(".backlink").href = "/workbench/";
    const selectParameter = (ev) => {
      const card = ev.target.closest("[data-key]");
      if (!card) return;
      if (d.fields.find((x) => x.key === card.dataset.key).type !== "number") {
        return;
      }
      const k = card.dataset.key;
      selected.has(k) ? selected.delete(k) : selected.add(k);
      cards();
      windowPlot();
    };
    $("parameterList").onclick = selectParameter;
    document
      .querySelectorAll("[data-inspect]")
      .forEach((b) => (b.onclick = () => inspect(b.dataset.inspect, b)));
    $("inspectionClose").onclick = () => $("inspectionModal").close();
    $("inspectionModal").addEventListener("close", () => {
      (inspectionTrigger?.isConnected
        ? inspectionTrigger
        : document.querySelector(
            '#parameterList [data-key="' + inspectionTrigger?.dataset.key + '"]',
          )
      )?.focus();
      inspection = "";
    });
    $("inspectionModal").addEventListener("click", (ev) => {
      const r = $("inspectionModal").getBoundingClientRect();
      if (
        ev.target === $("inspectionModal") &&
        (ev.clientX < r.left || ev.clientX > r.right || ev.clientY < r.top || ev.clientY > r.bottom)
      )
        $("inspectionModal").close();
    });
    $("playButton").onclick = guard(async () => {
      if (playing) stream.pause(); else await stream.resume();
    });
    $("resetButton").onclick = guard(() => stream.reset());
    document.querySelectorAll("[data-output-tab]").forEach(
      (b) =>
        (b.onclick = () => {
          tab = b.dataset.outputTab;
          document
            .querySelectorAll("[data-output-tab]")
            .forEach((x) => x.classList.toggle("active", x === b));
          complete();
        }),
    );
    P2.bindPrefs(draw);
    let equipmentContext = null;
    const updateEquipmentBack = () => {
      $("equipmentBack").hidden = !equipmentContext;
      text("equipmentBack", P2.say("← 返回设备", "← Back to equipment"));
    };
    function focusEquipment(context) {
      const current = stream.getState();
      if (!context || !["simulated", "recorded_replay"].includes(context.source) || context.sessionId !== current.sessionId) return false;
      // An anomaly context must still address the paused sample the user selected.
      if (context.kind === "anomaly" && (current.playing || context.seq !== current.snapshot?.seq)) return false;
      equipmentContext = context;
      updateEquipmentBack();
      if (context.kind !== "anomaly") P2RealtimeInputs.clearFocus();
      renderCurrent();
      if ($("inspectionModal").open) $("inspectionModal").close();
      const selected = P2RealtimeInputs.selectKeys(context.fields, {
        focusTime: context.kind === "anomaly" ? context.timestamp : null,
      });
      if (context.kind === "anomaly" && !selected) {
        document.querySelector('[data-output-tab="anomaly"]').click();
        inspect("outputs", $("equipmentBack"));
      } else if (selected) {
        const chart = $("windowChart");
        chart.setAttribute("tabindex", "-1");
        chart.focus({ preventScroll: true });
        if (matchMedia("(max-width: 1199px)").matches) chart.scrollIntoView({ block: "center" });
      }
      return true;
    }
    $("equipmentBack").onclick = () => {
      if ($("inspectionModal").open) $("inspectionModal").close();
      window.parent.HAportal?.returnToEquipment();
    };
    new MutationObserver(updateEquipmentBack).observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
    window.P2Realtime = { getState: stream.getState, focusEquipment, getEquipmentContext: () => equipmentContext };
    window.haRealtime = { selectModel: (id) => stream.selectModel(id) };
    let painted = null;
    const renderCurrent = () => {
      if (!s || !P2.active()) return;
      painted = s;
      document.querySelector(".app-shell").dataset.modelId = s.model_id || modelId;
      window.P2RealtimeInputs.setSample(s.instrument);
      document.querySelector(".app-shell").dataset.sampleSeq = s.seq;
      draw();
    };
    const unsubscribe = stream.subscribe((state) => {
      ({ sessionId, playing, busy, controlBusy, modelId } = state);
      streamError = state.error;
      s = state.snapshot;
      if (equipmentContext && equipmentContext.sessionId !== state.sessionId) {
        equipmentContext = { ...equipmentContext, sessionId: state.sessionId, seq: s?.seq,
          timestamp: s?.timestamp, kind: "realtime", fields: [] };
        P2RealtimeInputs.clearFocus();
        updateEquipmentBack();
      }
      if (state.playing) P2RealtimeInputs.clearFocus();
      $("modelSelect").toggleAttribute("data-ds-loading", !!state.pendingModelId);
      if (state.pendingModelId) $("modelSelect").dataset.pendingLabel =
        [...$("modelSelect").options].find((option) => option.value === state.pendingModelId)?.textContent || "";
      else delete $("modelSelect").dataset.pendingLabel;
      $("modelSelect").value = modelId;
      updateControls();
      if (s !== painted) renderCurrent();
    });
    addEventListener("phase2:visible", renderCurrent);
    document.addEventListener("visibilitychange", renderCurrent);
    addEventListener("pagehide", unsubscribe);
    if (window.P2Launch) {
      window.P2Launch.ready({
        config: d,
        pause: () => stream.pause(),
        getState: stream.getState,
        modelName: () => $("modelSelect").selectedOptions[0]?.textContent || "",
        start: async () => {
          if (stream.getState().snapshot) await stream.reset();
          else await stream.start(d.neural || real28() ? "active" : "baseline");
          return stream.getState();
        },
      });
    } else {
      await stream.start(d.neural || real28() ? "active" : "baseline");
    }
    const equipmentEntry = window.parent !== window ? window.parent.HAportal?.takeEquipmentContext() : null;
    if (equipmentEntry) focusEquipment(equipmentEntry);
  })();
})();
