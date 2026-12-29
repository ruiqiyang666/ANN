/* Rail and curves consume the same atomic snapshot as the model outputs. */
(() => {
  "use strict";
  const { $, escape: e, fmt } = P2;
  // Each pair stays two original fields; grouping is display-only.
  const single = [
    ["Argon", "氩气流量", "NLPM"],
    ["Nitrogen", "氮气流量", "NLPM"],
    ["AirJet", "喷枪前端冷却气压", "bar"],
    ["Silvent", "转台侧冷却气压", "bar"],
    ["Current", "喷枪电流", "A"],
    ["Power", "喷枪功率", "kW"],
    ["Voltage", "喷枪电压", "V"],
    ["Cooling_water_flow", "冷却水流量", "L/min"],
    ["Conductivity", "冷却水电导率", "µS/cm"],
    ["Cooling_water_inlet_temp.", "冷却水入口温度", "°C"],
    ["Cooling_water_outlet_temp.", "冷却水出口温度", "°C"],
  ];
  const paired = [
    ["Feedrate", "送料量", "g/min"],
    ["Disk", "送粉盘设定", "%"],
    ["Carrier_gas", "载气流量", "NLPM"],
    ["Feed_Factor", "送料系数", "—"],
    ["Press._Hopper", "料斗压力", "mbar"],
    ["Stirrer", "搅拌器设定", "%"],
    ["Weight_Hopper", "料斗重量", "kg"],
    ["Station", "转台转速", "rpm"],
  ];
  const groups = [
    ...single.map(([key, name, unit]) => ({ keys: [key], name, unit })),
    ...paired.map(([key, name, unit]) => ({ keys: [`${key}_1`, `${key}_2`], name, unit })),
    { keys: ["O2_Sensor"], name: "环境氧气", unit: "%" },
  ];
  const groupByKey = new Map(groups.flatMap((group) => group.keys.map((key) => [key, group])));
  const shortNames = {
    AirJet: ["前端冷却气压", "Front air"],
    Silvent: ["转台冷却气压", "Table air"],
    Argon: ["氩气流量", "Argon"],
    Nitrogen: ["氮气流量", "Nitrogen"],
    Current: ["喷枪电流", "Current"],
    Power: ["喷枪功率", "Power"],
    Voltage: ["喷枪电压", "Voltage"],
    Cooling_water_flow: ["冷却水流量", "Water flow"],
    Conductivity: ["冷却水电导率", "Conductivity"],
    "Cooling_water_inlet_temp.": ["入口水温", "Inlet temp."],
    "Cooling_water_outlet_temp.": ["出口水温", "Outlet temp."],
    Feedrate_1: ["送料量", "Feed rate"],
    Disk_1: ["送粉盘设定", "Disk setting"],
    Carrier_gas_1: ["载气流量", "Carrier gas"],
    Feed_Factor_1: ["送料系数", "Feed factor"],
    "Press._Hopper_1": ["料斗压力", "Hopper pressure"],
    Stirrer_1: ["搅拌器设定", "Stirrer"],
    Weight_Hopper_1: ["料斗重量", "Hopper weight"],
    Station_1: ["转台转速", "Table speed"],
    O2_Sensor: ["环境氧气", "Oxygen"],
  };
  function fieldList() {
    return groups.flatMap((group) =>
      group.keys.map((key, i) => ({
        key,
        type: "number",
        unit: group.unit,
        name: shortNames[group.keys[0]][P2.lang() === "en" ? 1 : 0] + (group.keys.length === 2 ? ` ${i + 1}` : ""),
        label:
          shortNames[group.keys[0]][P2.lang() === "en" ? 1 : 0] +
          (group.keys.length === 2 ? ` ${i + 1}` : ""),
      })),
    );
  }
  let sample = null, focusTime = null;
  const selected = new Set(["Voltage", "Feedrate_1", "Feedrate_2"]);
  const stamp = (value) => value?.slice(0, 19);
  const localTime = (value) => Date.parse(stamp(value) + "Z");
  const isoTime = (value) => new Date(value).toISOString().slice(0, 19);
  const count = groups.reduce((sum, group) => sum + group.keys.length, 0);
  // Zero is a valid reading. Prefer the nonzero channel for compact display,
  // retain both when both are nonzero, and preserve every raw value in the tooltip.
  function readings(group, inputs = {}) {
    const values = group.keys.map((key, i) => ({ key, channel: i + 1, value: inputs[key] }));
    const valid = values.filter(({ value }) => Number.isFinite(value));
    const nonzero = valid.filter(({ value }) => value !== 0);
    return nonzero.length ? nonzero : valid.length ? valid : values;
  }
  function activeKey(group, channels) {
    if (group.keys.length !== 2) return null;
    const channel = channels?.[group.keys[0].slice(0, -2)];
    return channel === 1 || channel === 2 ? group.keys[channel - 1] : null;
  }
  function curveValue(group, row, key) {
    const active = activeKey(group, row.active_channels);
    // During a handover, the other physical channel is inactive, not a measured zero.
    return active && active !== key ? null : row[key];
  }
  function curveKeys(group, rows) {
    if (group.keys.length === 1) return group.keys;
    const active = activeKey(group, sample?.active_channels);
    const current = group.keys.filter((key) => Number.isFinite(sample?.inputs[key]) && sample.inputs[key] !== 0);
    const candidates = active ? [active] : current.length ? current : group.keys;
    // Drop only inactive/all-zero pairs. A nonzero constant and a real zero within
    // an active channel's history remain data; single-channel readings are untouched.
    return candidates.filter((key) => rows.some((row) => {
      const value = curveValue(group, row, key);
      return Number.isFinite(value) && value !== 0;
    }));
  }
  function spark(group) {
    const rows = sample?.window.rows || [];
    const keys = curveKeys(group, rows);
    const numbers = rows
      .flatMap((row) => keys.map((key) => curveValue(group, row, key)))
      .filter(Number.isFinite);
    const lo = numbers.length ? Math.min(...numbers) : 0;
    const hi = numbers.length ? Math.max(...numbers) : 0;
    const paths = keys
      .map((key) => {
        let down = false;
        const points = rows
          .map((row, i) => {
            const value = curveValue(group, row, key);
            if (!Number.isFinite(value)) {
              down = false;
              return "";
            }
            const gap = i > 0 && localTime(row.timestamp) - localTime(rows[i - 1].timestamp) > 1000;
            const x = 2 + (i / Math.max(1, rows.length - 1)) * 68;
            const y = hi === lo ? 10 : 18 - ((value - lo) / (hi - lo)) * 16;
            const point = `${down && !gap ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
            down = true;
            return point;
          })
          .join(" ");
        return `<path d="${points}" class="spark-channel-${group.keys.indexOf(key) + 1}"/>`;
      })
      .join("");
    return `<svg class="real-input-spark" viewBox="0 0 72 20" aria-hidden="true">${paths}</svg>`;
  }
  // Smoothed per-channel running (mean, sd) prevents the entire 60s curve & Y-axis
  // from jumping vertically whenever a single spike enters or exits the sliding window.
  const smoothStats = new Map();
  function stableStats(key, valid) {
    const rawMean = valid.reduce((a, b) => a + b, 0) / (valid.length || 1);
    const rawSd = Math.sqrt(valid.reduce((n, v) => n + (v - rawMean) ** 2, 0) / (valid.length || 1));
    const floorSd = Math.max(Math.abs(rawMean) * 0.002, 0.05);
    const safeSd = Math.max(rawSd, floorSd);
    const prev = smoothStats.get(key);
    if (!prev) {
      const init = { mean: rawMean, sd: safeSd };
      smoothStats.set(key, init);
      return init;
    }
    const alpha = 0.08;
    const next = {
      mean: prev.mean + alpha * (rawMean - prev.mean),
      sd: Math.max(prev.sd + alpha * (safeSd - prev.sd), floorSd),
    };
    smoothStats.set(key, next);
    return next;
  }
  let lastPlotSig = "";
  function plot(force = false) {
    const rows = sample?.window.rows || [];
    const fields = new Map(fieldList().map((field) => [field.key, field]));
    const visible = new Set(groups.flatMap((group) => curveKeys(group, rows)));
    const activeKeys = [...selected].filter((key) => visible.has(key));
    const lastRow = rows[rows.length - 1];
    const sig = [
      P2.lang(),
      document.documentElement.dataset.theme || "",
      focusTime || "",
      activeKeys.join(","),
      rows.length,
      lastRow?.seq ?? lastRow?.timestamp ?? "",
      activeKeys.map((k) => lastRow?.[k] ?? "").join("|"),
    ].join("#");
    if (!force && sig === lastPlotSig) return;
    lastPlotSig = sig;
    const n = rows.length;
    const lastMs = n ? localTime(rows[n - 1].timestamp) : 0;
    const traces = activeKeys.map((key) => {
      const group = groupByKey.get(key);
      const valid = rows.map((row) => curveValue(group, row, key)).filter(Number.isFinite);
      const { mean, sd } = stableStats(key, valid);
      const x = [],
        y = [],
        meta = [];
      rows.forEach((row, i) => {
        const relSec = n > 1 ? Math.round((localTime(row.timestamp) - lastMs) / 1000) : 0;
        if (i && localTime(row.timestamp) - localTime(rows[i - 1].timestamp) > 1500) {
          x.push(relSec - 0.5);
          y.push(null);
          meta.push([null, ""]);
        }
        x.push(relSec);
        const value = curveValue(group, row, key);
        const wall = stamp(row.timestamp).slice(11, 19);
        meta.push([Number.isFinite(value) ? value : null, wall]);
        y.push(Number.isFinite(value) ? Math.max(-3.05, Math.min(3.05, (value - mean) / sd)) : null);
      });
      const field = fields.get(key);
      return P2.line(x, y, field.label, {
        customdata: meta,
        connectgaps: false,
        line: { width: 1.85, shape: "spline", smoothing: 0.65 },
        hovertemplate: `%{customdata[1]}<br>%{customdata[0]:.3f} ${e(field.unit)}<extra>${e(field.label)}</extra>`,
      });
    });
    const focusRel = focusTime && n ? Math.round((localTime(focusTime) - lastMs) / 1000) : null;
    P2.plot("windowChart", traces, {
      margin: { l: 40, r: 22, t: 28, b: 26 },
      xaxis: {
        range: [-60, 2],
        fixedrange: true,
        automargin: false,
        tickmode: "array",
        tickvals: [-60, -45, -30, -15, 0],
        ticktext: ["-60s", "-45s", "-30s", "-15s", P2.say("现在", "Now")],
        showgrid: true,
        zeroline: false,
      },
      yaxis: {
        title: { text: "Z (σ)", standoff: 4 },
        range: [-3.2, 3.2],
        fixedrange: true,
        automargin: false,
        tickmode: "array",
        tickvals: [-3, -2, -1, 0, 1, 2, 3],
        gridcolor: P2.color("--line"),
        zeroline: true,
        zerolinewidth: 1,
      },
      shapes: focusRel != null && focusRel >= -59 && focusRel <= 0
        ? [{ type: "line", xref: "x", yref: "paper", x0: focusRel, x1: focusRel, y0: 0, y1: 1, line: { color: P2.color("--accent"), width: 1.5, dash: "dot" } }]
        : [],
      annotations: traces.length
        ? []
        : [
            {
              text: selected.size
                ? P2.say("所选双通道暂无活动数据", "No active data for the selected channels")
                : P2.say("点选左侧参数查看曲线", "Select a parameter to view its curve"),
              xref: "paper",
              yref: "paper",
              x: 0.5,
              y: 0.5,
              showarrow: false,
            },
          ],
    });
  }
  function render() {
    const en = P2.lang() === "en";
    const fields = new Map((sample?.fields || []).map((field) => [field.key, field]));
    $("inputHealth").textContent = `${count} ${en ? "inputs" : "项"}`;
    $("inputHealth").title = sample?.data_source === "recorded_replay"
      ? (en ? "28 recorded instrument readings (replay) · real 28-input model" : "28 项实测回放读数 · 28 参数实测模型")
      : sample?.simulation_basis === "code_defaults"
      ? (en ? "28 code-generated demo readings · awaiting model" : "28 项代码演示模拟读数 · 待模型接入")
      : en
      ? "28 simulated display readings · 21-input model demonstration"
      : "28 项模拟展示读数 · 当前为21参数模型演示";
    $("inputHealth").title += sample ? `\n${sample.source.name}\n${sample.timestamp}` : "";
    const row = (group) => {
      const pair = group.keys.length === 2;
      const label = shortNames[group.keys[0]][en ? 1 : 0];
      const raw = group.keys
        .map((key) => `${key}: ${sample?.inputs[key] ?? "—"} ${group.unit}`)
        .join("\n");
      const values = group.keys
        .map((key, i) => ({ value: sample?.inputs[key], channel: i + 1 }))
        .map(
          ({ value, channel }) =>
            `<span class="real-reading${value === 0 ? " is-zero" : value == null ? " is-missing" : ""}"${pair ? ` data-channel="${channel}" aria-label="${en ? "Channel" : "通道"} ${channel}: ${fmt(value)}"` : ""}>${fmt(value)}</span>`,
        )
        .join("");
      const on = group.keys.some((key) => selected.has(key));
      return `<button type="button" class="param-card real-input-row${pair ? " is-paired" : " is-single"}${on ? " is-selected" : ""}" data-real-key="${e(group.keys[0])}" data-fields="${e(group.keys.join("|"))}" aria-pressed="${on}" title="${e(label + "\n" + raw)}"><span class="real-input-name"><span>${e(label)}</span>${spark(group)}</span>${values}<span class="real-input-unit">${e(group.unit)}</span></button>`;
    };
    $("parameterList").innerHTML =
      `<div class="real-input-head"><span>${en ? "Equipment" : "设备参数"} <small>12</small></span><span class="real-single-heading">${en ? "Value" : "当前值"}</span><span>${en ? "Unit" : "单位"}</span></div>` +
      groups
        .filter((group) => group.keys.length === 1)
        .map(row)
        .join("") +
      `<div class="real-input-head is-paired"><span>${en ? "Channels" : "双通道参数"} <small>8 × 2</small></span><span>${en ? "Ch. 1" : "通道 1"}</span><span>${en ? "Ch. 2" : "通道 2"}</span><span>${en ? "Unit" : "单位"}</span></div>` +
      groups
        .filter((group) => group.keys.length === 2)
        .map(row)
        .join("");
    window.P2NeuralView?.refreshInputs();
  }
  $("parameterList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-real-key]");
    if (!button) return;
    const group = groups.find((group) => group.keys[0] === button.dataset.realKey);
    if (!group) return;
    // A table row selects a parameter pair; its plotted channel follows each snapshot.
    // Explicit field selections from equipment/anomaly inspection remain unchanged.
    const keys = group.keys;
    const remove = keys.every((key) => selected.has(key));
    focusTime = null;
    keys.forEach((key) => (remove ? selected.delete(key) : selected.add(key)));
    render();
    plot();
    // Rebuilding the live table must not drop keyboard focus.
    $("parameterList")
      .querySelector(`[data-real-key="${group.keys[0]}"]`)
      ?.focus({ preventScroll: true });
  });
  window.P2RealtimeInputs = {
    render,
    readings,
    groups,
    fields: fieldList,
    getSample: () => sample,
    getSelection: () => [...selected],
    getFocusTime: () => focusTime,
    clearFocus: () => { focusTime = null; },
    selectKeys: (keys, options = {}) => {
      const allowed = new Set(fieldList().map((field) => field.key));
      const valid = keys.filter((key) => allowed.has(key));
      if (!valid.length) return false;
      selected.clear();
      valid.forEach((key) => selected.add(key));
      focusTime = options.focusTime ? stamp(options.focusTime).replace("T", " ") : null;
      render();
      plot();
      return true;
    },
    plot,
    setSample: (value) => {
      if (sample?.source.id !== value?.source.id) focusTime = null;
      sample = value;
    },
  };
  new MutationObserver(render).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang"],
  });
  render();
})();
