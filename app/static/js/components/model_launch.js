/* 18769 presentation: a single translucent frosted-glass hero launch stage that starts
   sampling and inference only on an explicit action, reveals and connects the selected preview
   parameters one by one, draws the real first window, activations and prediction, keeps
   updating live, and hands over only on a second explicit action. */
// One physical hopper supplies every paired display field. This never rewrites
// the model's 28 raw inputs or assumes that the larger setting is the active one.
((root) => {
  const active = (values) => {
    const a = values?.Feedrate_1, b = values?.Feedrate_2;
    if (!Number.isFinite(a) || !Number.isFinite(b) || a < 0 || b < 0) return {id:null,state:'unknown'};
    if (a > 0 && b > 0) return {id:null,state:'multiple'};
    return a > 0 ? {id:1,state:'active'} : b > 0 ? {id:2,state:'active'} : {id:null,state:'idle'};
  };
  const key = (keys, values) => keys.length === 1 ? keys[0] : active(values).id ? keys[active(values).id - 1] : null;
  const history = (rows, keys, inputs) => {
    const selected = key(keys, inputs || rows.at(-1));
    if (!selected) return [];
    const result = [];
    for (let i = rows.length - 1; i >= 0; i--) {
      const row = rows[i];
      if (key(keys, row) !== selected || !Number.isFinite(row[selected])) break;
      if (i < rows.length - 1) {
        const next = rows[i + 1];
        const gap = row.timestamp && next.timestamp ? (Date.parse(next.timestamp) - Date.parse(row.timestamp))/1000
          : Number.isFinite(row.seq) && Number.isFinite(next.seq) ? next.seq - row.seq : 1;
        if (!Number.isFinite(gap) || gap <= 0 || gap > 3) break;
      }
      result.push(row[selected]);
    }
    return result.reverse();
  };
  root.P2HopperPreview = Object.freeze({active, key, history});
})(globalThis);
(() => {
  "use strict";
  if (typeof document === 'undefined') return;
  const dialog = document.getElementById("modelLaunch");
  if (!dialog) return;
  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let qualityFrame = 0;
  function checkMotionBudget() {
    cancelAnimationFrame(qualityFrame);
    if (reduced.matches || document.hidden || !dialog.open || dialog.dataset.motionQuality) return;
    let previous = 0, samples = 0, slow = 0;
    function sample(now) {
      if (!dialog.open || document.hidden || reduced.matches) return;
      if (previous) {
        samples++;
        if (now - previous > 34) slow++;
      }
      previous = now;
      // A single delayed network response or long initial frame is not a rendering signal.
      if (slow >= 6 && slow * 2 >= samples) dialog.dataset.motionQuality = 'light';
      else if (samples < 24) qualityFrame = requestAnimationFrame(sample);
    }
    qualityFrame = requestAnimationFrame(sample);
  }
  const SVG = "http://www.w3.org/2000/svg";
  const copy = {
    product: ["HA · ANN 实时预测", "HA · ANN live inference"],
    eyebrow: ["等离子喷涂 · 喷枪寿命与异常预测", "Plasma spraying · gun life and anomaly prediction"],
    factInputs: ["采集输入", "Acquired inputs"], factWindow: ["数据窗口", "Data window"],
    factRefresh: ["刷新间隔", "Refresh"], unitItems: ["项", ""], unitSeconds: ["秒", "s"],
    selectedModel: ["本次使用", "Selected model"], check: ["检查模型与输入", "Check model and inputs"],
    window: ["建立 60 秒采样窗口", "Build the 60-second window"],
    footer: ["模拟输入，非真实设备预测 · 每一帧输入与输出对应同一采样序号", "Simulated inputs, not a forecast for real equipment · inputs and outputs share each sample ID"],
    keys: ["Enter 启动 · F 全屏 · R 重新演示", "Enter starts · F full screen · R replay"],
    inputs: ["输入预览 · 8 项", "Input Preview"], inputCount: ["", "8 parameters"], network: ["神经网络", "Neural network"], outputs: ["模型输出", "Model outputs"],
    rul: ["电极剩余带电时间", "Electrode working life"],
    feed: ["距送粉异常时间", "Feed anomaly ETA"],
    // Real 28-input labels; the footer carries the suite brand.
    footer28: ["设备智能监测", "Equipment intelligence"],
    network28: ["神经网络", "Neural network"], rul28: ["电极剩余带电时间", "Electrode working life"],
    factRefresh28: ["预测间隔", "Prediction step"],
  };
  // Eight requested preview channels including both primary forecast signals (Voltage & Feed rate).
  const CHANNELS = [
    [["Voltage"], "电压", "Voltage", "V"],
    [["Power"], "功率", "Power", "kW"],
    [["Stirrer_1","Stirrer_2"], "搅拌器", "Stirrer", "%"],
    [["Current"], "电流", "Current", "A"],
    [["Disk_1","Disk_2"], "送粉盘", "Powder disk", "%"],
    [["Feed_Factor_1","Feed_Factor_2"], "送料系数", "Feed factor", "—"],
    [["Weight_Hopper_1","Weight_Hopper_2"], "料斗重量", "Hopper weight", "kg"],
    [["Feedrate_1","Feedrate_2"], "送粉速率", "Feed rate", "g/min"]
  ];
  const ASSOCIATION = [.870,.870,.280,.276,.238,.233,.212,.840];
  const ROW = (i) => 78 + i * 38;
  const CONNECT_START = 0.10;
  const CONNECT_STEP = 0.175;
  const CONNECT_AT = (i) => +(CONNECT_START + i * CONNECT_STEP).toFixed(3);
  const SPARK = [216, 360];
  const LAYERS = [[456, 6, 46], [548, 4, 60], [640, 3, 70]];
  const GAUGE = { cx: 784, cy: 172, r: 54 };
  const WIDTH = SPARK[1] - SPARK[0];
  // Display sensitivity only (in each channel's unit), never alarm/model thresholds.
  const FLOW_NOISE = [.05,.08,.1,1,.1,.1,.01,.06];
  const flowEdges = [], flowMemory = CHANNELS.map(() => ({ key: null, score: 0, valid: false }));
  let flowStamp = null, flowSeenAt = null, flowWatch = 0;
  // Long enough for all 8 parameters to appear & connect one by one, followed by neural layers.
  const MIN_START_MS = 2800;
  // The cursor returns to the window's start, then writes the 60 samples in one pass.
  const HOME_MS = 240, WRITE_MS = 1300;
  // Entry always waits for an explicit second action; the preview keeps streaming.
  const attached = (() => {
    try {
      const shared = parent !== window ? parent.P2LiveSession?.getState() : null;
      return !!shared && !!(shared.snapshot || shared.playing || shared.busy);
    } catch {
      return false;
    }
  })();
  let series = [], sweepFrame = 0, settled = true;
  let service = null, phase = attached ? "running" : "checking", busy = false, error = "", disposed = false;
  let predictionReady = false, first = null, launches = 0, live = null;
  let preview = null, previewActive = false, previewFrame = 0, unsubscribeLive = null;
  const real28 = () => predictionReady && service?.config?.model_kind === "real28";
  const fieldLive = () => service?.config?.input_mode === "kepware_live";
  const en = () => root.lang.startsWith("en");
  const say = (zh, english) => (en() ? english : zh);
  const isRicky = snapshot => !!service?.config?.ricky_model && snapshot?.model_id===service.config.ricky_model.id;
  const selectedSignal = snapshot => {
    if (snapshot?.status !== 'ok') return null;
    const signal = snapshot.model_id === 'electrode' ? snapshot.electrode : snapshot.life;
    return signal?.status === 'ok' && signal.model_id === snapshot.model_id ? signal : null;
  };
  const timeHours = snapshot => {
    const vMin = snapshot?.booth2?.voltage?.processing_eligible ? snapshot.booth2.voltage.predicted_remaining_min : null;
    if (Number.isFinite(vMin) && vMin >= 0) return vMin / 60;
    return isRicky(snapshot) ? snapshot?.ricky?.calendar_hours
      : snapshot?.model_id === 'electrode' || snapshot?.model_id?.startsWith('life') ? selectedSignal(snapshot)?.rul_hours : snapshot?.outputs?.rul_hours;
  };
  const feedHours = snapshot => {
    const fMin = snapshot?.booth2?.feed?.processing_eligible ? snapshot.booth2.feed.predicted_remaining_min : null;
    if (Number.isFinite(fMin) && fMin >= 0) return fMin / 60;
    const outMin = snapshot?.outputs?.feed_remaining_min;
    return Number.isFinite(outMin) && outMin >= 0 ? outMin / 60 : null;
  };
  const tr = (key) => isRicky(preview || first) && key==='rul' ? say('距低压末期','Time to end')
    : fieldLive() && key === "window" ? say("建立现场采样窗口", "Build the live sampling window")
    : copy[real28() && copy[key + "28"] ? key + "28" : key][en() ? 1 : 0];
  const text = (id, value) => {
    const node = $(id);
    if (node && node.textContent !== value) node.textContent = value;
  };
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, reduced.matches ? 0 : ms));
  const formats = new Map();
  const number = (value, digits) => {
    const key = `${en()}:${digits}`;
    if (!formats.has(key)) formats.set(key, new Intl.NumberFormat(en() ? "en-US" : "zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits }));
    return formats.get(key).format(Number(value));
  };
  const svg = (tag, attrs = {}, parent) => {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    parent?.appendChild(node);
    return node;
  };
  /* ---------- Launch visual: clean floating pipeline on frosted glass ---------- */
  const pipeline = $("launchPipeline");
  const nodes = LAYERS.map(([x, count, gap]) =>
    Array.from({ length: count }, (_, i) => [x, 208 + (i - (count - 1) / 2) * gap]));
  const arc = (from, to, r) => {
    const point = (h) => [GAUGE.cx + Math.cos(Math.PI + (h / 48) * Math.PI) * r, GAUGE.cy + Math.sin(Math.PI + (h / 48) * Math.PI) * r];
    const [a, b] = [point(from), point(to)];
    return `M${a[0].toFixed(1)} ${a[1].toFixed(1)}A${r} ${r} 0 0 1 ${b[0].toFixed(1)} ${b[1].toFixed(1)}`;
  };
  function buildPipeline() {
    const defs = svg("defs", {}, pipeline);
    const scanClip = svg("clipPath", { id: "launchScanClip" }, defs);
    svg("rect", { x: 211, y: 53, width: 154, height: 312, rx: 9 }, scanClip);
    // The cursor splits the window: written samples on its left, pending baselines on its right.
    svg("rect", { id: "launchWritten", x: SPARK[0] - 4, y: 50, width: 0, height: 318 }, svg("clipPath", { id: "launchWrittenClip" }, defs));
    svg("rect", { id: "launchPending", x: SPARK[0] - 1, y: 50, width: WIDTH + 5, height: 318 }, svg("clipPath", { id: "launchPendingClip" }, defs));
    [["launchScanHalo", [[0, 0], [.5, .2], [1, 0]]], ["launchScanWake", [[0, 0], [1, .14]]]].forEach(([id, stops]) => {
      const gradient = svg("linearGradient", { id }, defs);
      stops.forEach(([offset, opacity]) => svg("stop", { class: "lp-stop", offset, "stop-opacity": opacity }, gradient));
    });
    // A single gleam crosses the finished window.
    const gleam = svg("linearGradient", { id: "launchGleam" }, defs);
    [[0, 0], [.5, .45], [1, 0]].forEach(([offset, opacity]) => svg("stop", { class: "lp-stop", offset, "stop-opacity": opacity }, gleam));

    const heads = svg("g", { class: "lp-heads" }, pipeline);
    svg("text", { x: 16, y: 17, "data-copy": "inputs" }, heads);
    svg("text", { class: "lp-input-count", x: 16, y: 33, "data-copy": "inputCount" }, heads);
    svg("text", { x: 548, y: 24, "text-anchor": "middle", "data-copy": "network" }, heads);
    svg("text", { class: "lp-prediction-output", x: GAUGE.cx, y: 24, "text-anchor": "middle", "data-copy": "outputs" }, heads);

    const links = svg("g", { class: "lp-links" }, pipeline);
    const connectPulses = svg("g", { class: "lp-connect-pulses", "aria-hidden": "true" }, pipeline);
    const flows = svg("g", { class: "lp-flows", "aria-hidden": "true" }, pipeline);
    // Sparse startup paths keep their clock and finish the current journey
    // before retiring when the live preview begins.
    const scanFlows = svg("g", { class: "lp-scan-flows", "aria-hidden": "true" }, pipeline);
    const scanFlow = (d,layer) => {
      const path=svg('path',{d,pathLength:1,style:`--lp-layer:${layer};--scan-delay:${[0,.3,.6][scanFlows.children.length%3]}s`},scanFlows);
      path.addEventListener('animationiteration',()=>{
        if(pipeline.dataset.flow!=='scanning')path.dataset.scanFinished='true';
      });
      return path;
    };
    const curve = (a, b) => `M${a[0]} ${a[1]}C${(a[0] + b[0]) / 2} ${a[1]} ${(a[0] + b[0]) / 2} ${b[1]} ${b[0]} ${b[1]}`;
    // Inter-layer wires energize right after the selected input channels finish plugging into Layer 0.
    const wire = (d, layer, y, extra = {}) =>
      svg("path", { d, pathLength: 1, style: `--lp-at:${(1.40 + layer * .3 + (y - ROW(0)) / 266 * .14).toFixed(2)}s`, ...extra }, links);
    const flow = (d, layer, id, parent = flows) => {
      const group = svg("g", { class: "lp-flow-edge", "data-edge": id, style: "opacity:0" }, parent);
      svg("path", { d, pathLength: 1, style: `--lp-layer:${layer};--flow-phase:${(-layer * .43).toFixed(2)}s` }, group);
      const channel=id.startsWith('input:')?Number(id.split(':')[1]):flowEdges.length%CHANNELS.length;
      const score=ASSOCIATION[channel],period=4+9*(1-score);
      group.dataset.channel=String(channel);group.dataset.correlation=score.toFixed(4);group.dataset.period=period.toFixed(3);
      group.style.setProperty('--flow-period',period.toFixed(3)+'s');
      group.style.setProperty('--flow-delay',(-((flowEdges.length*.73)%period)).toFixed(3)+'s');
      flowEdges.push({ id, group, channel });
    };
    CHANNELS.forEach((_, i) => {
      const from = [366, ROW(i)];
      const at = CONNECT_AT(i);
      const near = [...nodes[0]].sort((p, q) => Math.abs(p[1] - from[1]) - Math.abs(q[1] - from[1]));
      near.forEach((to) => {
        svg("path", {
          d: curve(from, [to[0] - 9.5, to[1]]),
          pathLength: 1,
          class: "lp-input-wire",
          "data-row": i,
          style: `--connect-at:${at}s`,
        }, links);
        flow(curve(from, [to[0] - 9.5, to[1]]), 0, `input:${i}:${nodes[0].indexOf(to)}`);
      });
      if(i%3===1)scanFlow(curve(from,[near[0][0]-9.5,near[0][1]]),0);
      svg("path", {
        d: curve(from, [near[0][0] - 9.5, near[0][1]]),
        pathLength: 1,
        class: "lp-connect-pulse",
        "data-row": i,
        style: `--connect-at:${at}s`,
      }, connectPulses);
    });
    for (let l = 0; l < 2; l++)
      nodes[l].forEach((a, i) => nodes[l + 1].forEach((b, j) => {
        wire(curve([a[0] + 9.5, a[1]], [b[0] - 9.5, b[1]]), l + 1, a[1]);
        flow(curve([a[0] + 9.5, a[1]], [b[0] - 9.5, b[1]]), l + 1, `${l}:${i}:${j}`);
        if((i+j+l)%4===0)scanFlow(curve([a[0]+9.5,a[1]],[b[0]-9.5,b[1]]),l+1);
      }));
    const outputFlows = svg("g", { class: "lp-output-flows lp-prediction-output", "aria-hidden": "true" }, pipeline);
    nodes[2].forEach((a, i) => {
      const d = curve([a[0] + 9.5, a[1]], [GAUGE.cx - GAUGE.r - 12, GAUGE.cy - 4]);
      wire(d, 3, a[1], { class: "lp-prediction-output" });
      flow(d, 3, `output:${i}`, outputFlows);
    });

    svg("rect", { class: "lp-window", x: 210, y: 52, width: 156, height: 314, rx: 10 }, pipeline);
    // Target brackets that snap onto the window once the first 60s sweep completes.
    svg("path", { class: "lp-reticle", d: "M206 60V48h12M358 48h12v12M370 358v12h-12M218 370h-12v-12", "aria-hidden": "true" }, pipeline);
    const clock = svg("g", { class: "lp-clock", "aria-hidden": "true" }, pipeline);
    // Sixty marks sit cleanly inside the top & bottom window edges; they light up as samples are written.
    let marks = "";
    for (let i = 0; i < 60; i++) {
      const x = SPARK[0] + i / 59 * WIDTH;
      const tick = i % 10 === 0 || i === 59 ? 6 : 3;
      const d = `M${x} 54v${tick}M${x} 364v-${tick}`;
      svg("path", { d }, clock);
      marks += d;
    }
    svg("path", { class: "lp-clock-lit", d: marks, "clip-path": "url(#launchWrittenClip)", "aria-hidden": "true" }, pipeline);
    svg("text", { class: "lp-window-tag", id: "launchWindowTag", x: 366, y: 33, "text-anchor": "end" }, pipeline);

    const rows = svg("g", { class: "lp-rows" }, pipeline);
    CHANNELS.forEach((_, i) => {
      const y = ROW(i);
      const at = CONNECT_AT(i);
      const row = svg("g", { class: "lp-row", "data-row": i, style: `--row-delay:${i * .06}s;--connect-at:${at}s` }, rows);
      svg("circle", { class: "lp-pin-ring", cx: 16, cy: y, r: 5.0, "aria-hidden": "true" }, row);
      svg("circle", { class: "lp-pin", cx: 16, cy: y, r: 2.2, "aria-hidden": "true" }, row);
      svg("text", { class: "lp-label", x: 28, y: y + 4 }, row);
      svg("text", { class: "lp-value", x: 198, y: y + 4, "text-anchor": "end" }, row).textContent = "—";
      svg("path", { class: "lp-idle", d: `M${SPARK[0]} ${y}H${SPARK[1]}`, "clip-path": "url(#launchPendingClip)" }, row);
      svg("path", { class: "lp-connect-beam", d: `M${SPARK[0]} ${y}H${SPARK[1]}`, pathLength: 1, "aria-hidden": "true" }, row);
      svg("path", { class: "lp-spark", d: "", "clip-path": "url(#launchWrittenClip)" }, row);
      svg("circle", { class: "lp-port-ring", cx: 366, cy: y, r: 5.0, "aria-hidden": "true" }, row);
      svg("circle", { class: "lp-port", cx: 366, cy: y, r: 2.2, "aria-hidden": "true" }, row);
      svg("circle", { class: "lp-tip-ring", cx: SPARK[1], cy: y, r: 5.5, "aria-hidden": "true" }, row);
      svg("circle", { class: "lp-tip", cx: SPARK[1], cy: y, r: 2.4, "aria-hidden": "true" }, row);
    });

    const scan = svg("g", { "clip-path": "url(#launchScanClip)", "aria-hidden": "true" }, pipeline);
    const sweep = svg("g", { class: "lp-scan", id: "launchScan" }, scan);
    svg("rect", { class: "lp-scan-wake", x: 172, y: 54, width: 44, height: 310, fill: "url(#launchScanWake)" }, sweep);
    svg("rect", { class: "lp-scan-halo", x: 204, y: 54, width: 24, height: 310, fill: "url(#launchScanHalo)" }, sweep);
    svg("path", { d: "M216 54V364M212 55h8M212 363h8" }, sweep);
    svg("rect", { class: "lp-gleam", x: SPARK[0] - 46, y: 54, width: 46, height: 310, fill: "url(#launchGleam)" }, scan);

    const sockets = svg("g", { class: "lp-sockets", "aria-hidden": "true" }, pipeline);
    nodes.forEach((list, l) => list.forEach(([x, y]) => svg("circle", { cx: x, cy: y, r: 15.5, "data-layer": l, style: `--lp-layer:${l}` }, sockets)));
    // One ring per node: it opens as power reaches the layer, and again when real activations arrive.
    const ripples = svg("g", { class: "lp-ripples", "aria-hidden": "true" }, pipeline);
    nodes.forEach((list, l) => list.forEach(([x, y]) => svg("circle", { cx: x, cy: y, r: 9.5, style: `--lp-layer:${l}` }, ripples)));
    const layer = svg("g", { class: "lp-nodes" }, pipeline);
    nodes.forEach((list, l) => list.forEach(([x, y]) => svg("circle", { cx: x, cy: y, r: 9.5, "data-layer": l }, layer)));

    const gauge = svg("g", { class: "lp-gauge lp-prediction-output" }, pipeline);
    svg("path", { class: "lp-band lp-band-red", d: arc(0, 12, GAUGE.r) }, gauge);
    svg("path", { class: "lp-band lp-band-amber", d: arc(12, 24, GAUGE.r) }, gauge);
    svg("path", { class: "lp-band lp-band-green", d: arc(24, 48, GAUGE.r) }, gauge);
    svg("path", { class: "lp-gauge-span", id: "launchGaugeSpan", d: "", "aria-hidden": "true" }, gauge);
    svg("path", { class: "lp-gauge-trace", id: "launchGaugeTrace", d: arc(0, 48, GAUGE.r - 8), pathLength: 1, "aria-hidden": "true" }, gauge);
    [0, 12, 24, 48].forEach(h => {
      const a=Math.PI+(h/48)*Math.PI, endpoint=h===0||h===48;
      const x=GAUGE.cx+Math.cos(a)*(endpoint?GAUGE.r:GAUGE.r+17);
      const y=endpoint?GAUGE.cy+16:GAUGE.cy+Math.sin(a)*(GAUGE.r+17);
      svg("text",{class:"lp-tick",x,y,"data-hours":h,"text-anchor":"middle","dominant-baseline":"middle"},gauge).textContent=h?`${h} h`:"0";
    });
    svg("title",{},gauge).textContent="0–12 h / 12–24 h / 24–48 h：显示分段，不表示已验证的安全阈值。";
    const needle = svg("g", { class: "lp-needle", id: "launchNeedle" }, gauge);
    needle.style.transformOrigin = `${GAUGE.cx}px ${GAUGE.cy}px`;
    svg("path", { d: `M${GAUGE.cx} ${GAUGE.cy - 2.5}L${GAUGE.cx - GAUGE.r + 12} ${GAUGE.cy}L${GAUGE.cx} ${GAUGE.cy + 2.5}Z` }, needle);
    svg("circle", { cx: GAUGE.cx, cy: GAUGE.cy, r: 4.5 }, gauge);
    svg("text", { class: "lp-gauge-value", id: "launchRul", x: GAUGE.cx, y: GAUGE.cy + 36, "text-anchor": "middle" }, gauge).textContent = "—";
    svg("text", { class: "lp-gauge-label", x: GAUGE.cx, y: GAUGE.cy + 55, "text-anchor": "middle", "data-copy": "rul" }, gauge);
    // Secondary dual output: refined mini-card with calibrated horizontal bar below the semicircle gauge.
    const cardX = GAUGE.cx - 74, cardY = GAUGE.cy + 69, cardW = 148, cardH = 70;
    svg("rect", { class: "lp-feed-card", id: "launchFeedCard", x: cardX, y: cardY, width: cardW, height: cardH, rx: 12 }, gauge);
    svg("circle", { class: "lp-feed-dot", id: "launchFeedDot", cx: cardX + 15, cy: cardY + 16, r: 3.2, "data-state": "idle" }, gauge);
    svg("text", { class: "lp-feed-label", id: "launchFeedLabel", x: cardX + 24, y: cardY + 19.5, "text-anchor": "start", "data-copy": "feed" }, gauge);
    svg("text", { class: "lp-feed-value", id: "launchFeedValue", x: GAUGE.cx, y: cardY + 46, "text-anchor": "middle" }, gauge).textContent = "—";
    const barX = cardX + 14, barY = cardY + 57, barW = cardW - 28;
    svg("rect", { class: "lp-feed-track", x: barX, y: barY, width: barW, height: 3.5, rx: 1.75 }, gauge);
    svg("rect", { class: "lp-feed-fill", id: "launchFeedBar", x: barX, y: barY, width: 0, height: 3.5, rx: 1.75 }, gauge);
    // 2.5 h (150 working min) threshold tick on 0–12 h scale
    const tickX = +(barX + (2.5 / 12) * barW).toFixed(1);
    svg("line", { class: "lp-feed-mark", x1: tickX, y1: barY - 1.5, x2: tickX, y2: barY + 5 }, gauge);

  }
  /* ---------- 60fps HiDPI Canvas fiber-optic light stream engine (silky ribbon streams, zero dots) ---------- */
  const flowEngine = (() => {
    const canvas = $("launchFlowCanvas");
    const ctx = canvas?.getContext("2d");
    const bezier = (ax, ay, bx, by) => {
      const mx = (ax + bx) * 0.5;
      return { ax, ay, cx1: mx, cy1: ay, cx2: mx, cy2: by, bx, by };
    };
    const evalCubic = (c, t) => {
      const u = 1 - t, uu = u * u, tt = t * t;
      return [
        uu * u * c.ax + 3 * uu * t * c.cx1 + 3 * u * tt * c.cx2 + tt * t * c.bx,
        uu * u * c.ay + 3 * uu * t * c.cy1 + 3 * u * tt * c.cy2 + tt * t * c.by,
      ];
    };
    const inputPaths = CHANNELS.map((_, i) => {
      const y = ROW(i);
      const sorted = nodes[0]
        .map((pt, idx) => ({ pt, idx, dist: Math.abs(pt[1] - y) }))
        .sort((a, b) => a.dist - b.dist);
      return sorted.map(({ pt, idx }) => ({
        curve: bezier(366, y, pt[0] - 9.5, pt[1]),
        fromChannel: i,
        toLayer: 0,
        toIdx: idx,
      }));
    });
    const layerPaths = [0, 1].map((l) => {
      const out = [];
      nodes[l].forEach((a, i) => nodes[l + 1].forEach((b, j) => {
        out.push({
          curve: bezier(a[0] + 9.5, a[1], b[0] - 9.5, b[1]),
          fromLayer: l,
          fromIdx: i,
          toLayer: l + 1,
          toIdx: j,
        });
      }));
      return out;
    });
    const outputPaths = nodes[2].map((a, i) => ({
      curve: bezier(a[0] + 9.5, a[1], GAUGE.cx - GAUGE.r - 12, GAUGE.cy - 4),
      fromLayer: 2,
      fromIdx: i,
    }));

    const nodePulse = nodes.map((list) => new Float32Array(list.length));
    const streams = [];
    const MAX_STREAMS = 72;
    let rafId = 0, lastTs = 0, liveBlend = 0, activeMode = "idle", alertLevel = 0, alertBlend = 0, outputEnabled = false;
    let spawnCarry = new Float32Array(CHANNELS.length);
    let scanCarry = 0, hiddenCarry = 0, outCarry = 0;

    const FLOW_X_START = 366;
    const FLOW_X_END = GAUGE.cx - GAUGE.r - 12;

    function mixColor(a, b, t) {
      return [
        Math.round(a[0] + (b[0] - a[0]) * t),
        Math.round(a[1] + (b[1] - a[1]) * t),
        Math.round(a[2] + (b[2] - a[2]) * t),
      ];
    }

    function mix3(a, mid, b, t) {
      if (t <= 0) return a;
      if (t >= 1) return b;
      return t < 0.5 ? mixColor(a, mid, t * 2) : mixColor(mid, b, (t - 0.5) * 2);
    }

    function alertProgressAtX(x) {
      if (alertBlend <= 0.01) return 0;
      const u = Math.max(0, Math.min(1, (x - FLOW_X_START) / (FLOW_X_END - FLOW_X_START)));
      return Math.pow(u, 1.15) * alertBlend;
    }

    function paletteAt(x, isLight) {
      const t = alertProgressAtX(x);
      if (isLight) {
        const base = { main: [104, 48, 224], tip: [68, 128, 244], bloom: [126, 78, 238] };
        if (t <= 0.005) return base;
        const mid = { main: [176, 44, 152], tip: [214, 72, 156], bloom: [188, 62, 166] };
        const warn = { main: [224, 38, 72], tip: [248, 92, 108], bloom: [232, 54, 88] };
        return {
          main: mix3(base.main, mid.main, warn.main, t),
          tip: mix3(base.tip, mid.tip, warn.tip, t),
          bloom: mix3(base.bloom, mid.bloom, warn.bloom, t),
        };
      }
      // Dark velvety plum-obsidian stage: berry-magenta smoothly warms into radiant coral-crimson left-to-right on alert
      const base = { main: [216, 76, 152], tip: [255, 228, 242], bloom: [186, 52, 132] };
      if (t <= 0.005) return base;
      const mid = { main: [236, 72, 118], tip: [255, 218, 226], bloom: [212, 52, 102] };
      const warn = { main: [255, 78, 78], tip: [255, 224, 198], bloom: [242, 62, 74] };
      return {
        main: mix3(base.main, mid.main, warn.main, t),
        tip: mix3(base.tip, mid.tip, warn.tip, t),
        bloom: mix3(base.bloom, mid.bloom, warn.bloom, t),
      };
    }

    function spawn(path, opts) {
      if (streams.length >= MAX_STREAMS) return;
      streams.push({
        path,
        t: 0,
        length: opts.length,
        speed: opts.speed,
        alpha: opts.alpha,
        width: opts.width,
        stage: opts.stage || "hidden",
        delivered: false,
      });
    }

    function resize() {
      if (!canvas) return false;
      const rect = pipeline.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return false;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.round(rect.width * dpr);
      const h = Math.round(rect.height * dpr);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      return true;
    }

    function drawStream(s, sx, sy, isLight) {
      const headT = Math.min(1, s.t);
      const tailT = Math.max(0, s.t - s.length);
      if (headT - tailT < 0.015) return;

      const [hx, hy] = evalCubic(s.path.curve, headT);
      const [mx] = evalCubic(s.path.curve, (tailT + headT) * 0.5);
      const [tx, ty] = evalCubic(s.path.curve, tailT);
      // Smooth envelope at both wire ends — zero abrupt pop-in or pop-out
      const entryFade = Math.min(1, s.t / 0.18);
      const exitFade = Math.min(1, (1 + s.length - s.t) / 0.22);
      const alpha = Math.max(0, Math.min(1, s.alpha * entryFade * exitFade));
      if (alpha < 0.02) return;

      const steps = 14;
      const trace = () => {
        ctx.beginPath();
        for (let i = 0; i <= steps; i++) {
          const u = tailT + ((headT - tailT) * i) / steps;
          const [x, y] = evalCubic(s.path.curve, u);
          if (i === 0) ctx.moveTo(x * sx, y * sy);
          else ctx.lineTo(x * sx, y * sy);
        }
      };

      const scale = Math.min(sx, sy);
      const colTail = paletteAt(tx, isLight);
      const colMid = paletteAt(mx, isLight);
      const colHead = paletteAt(hx, isLight);
      const [btr, btg, btb] = colTail.bloom;
      const [bmr, bmg, bmb] = colMid.bloom;
      const [htr, htg, htb] = colHead.tip;
      const [mtr, mtg, mtb] = colTail.main;
      const [mmr, mmg, mmb] = colMid.main;
      const [mhr, mhg, mhb] = colHead.main;

      // Pass 1: Whisper-soft optical aura hugging the curve (continuous gradient along x)
      const bloomGrad = ctx.createLinearGradient(tx * sx, ty * sy, hx * sx, hy * sy);
      bloomGrad.addColorStop(0, `rgba(${btr},${btg},${btb},0)`);
      bloomGrad.addColorStop(0.55, `rgba(${bmr},${bmg},${bmb},${(alpha * (isLight ? 0.16 : 0.22)).toFixed(3)})`);
      bloomGrad.addColorStop(0.86, `rgba(${htr},${htg},${htb},${(alpha * (isLight ? 0.22 : 0.30)).toFixed(3)})`);
      bloomGrad.addColorStop(1, `rgba(${htr},${htg},${htb},0)`);
      trace();
      ctx.strokeStyle = bloomGrad;
      ctx.lineWidth = (s.width * 3.1) * scale;
      ctx.lineCap = "round";
      ctx.stroke();

      // Pass 2: Razor-sharp fiber-optic core filament tapering cleanly to 0 at both ends
      const coreGrad = ctx.createLinearGradient(tx * sx, ty * sy, hx * sx, hy * sy);
      coreGrad.addColorStop(0, `rgba(${mtr},${mtg},${mtb},0)`);
      coreGrad.addColorStop(0.32, `rgba(${mtr},${mtg},${mtb},${(alpha * 0.55).toFixed(3)})`);
      coreGrad.addColorStop(0.64, `rgba(${mmr},${mmg},${mmb},${(alpha * 0.88).toFixed(3)})`);
      coreGrad.addColorStop(0.84, `rgba(${mhr},${mhg},${mhb},${(alpha * 0.96).toFixed(3)})`);
      coreGrad.addColorStop(0.93, `rgba(${htr},${htg},${htb},${alpha.toFixed(3)})`);
      coreGrad.addColorStop(1, `rgba(${htr},${htg},${htb},0)`);
      trace();
      ctx.strokeStyle = coreGrad;
      ctx.lineWidth = s.width * scale;
      ctx.lineCap = "round";
      ctx.stroke();
    }

    function step(now) {
      rafId = 0;
      if (disposed || !ctx || reduced.matches || document.hidden || !dialog.open) return;
      const dt = lastTs ? Math.min(0.05, (now - lastTs) / 1000) : 0.016;
      lastTs = now;

      const wantActive = activeMode === "scanning" || activeMode === "active";
      if (!wantActive && streams.length === 0) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        return;
      }
      if (!resize()) {
        rafId = requestAnimationFrame(step);
        return;
      }

      const vbWidth = predictionReady ? 880 : 700;
      const sx = canvas.width / vbWidth;
      const sy = canvas.height / 380;
      const targetBlend = activeMode === "active" ? 1 : 0;
      liveBlend += (targetBlend - liveBlend) * Math.min(1, dt * 2.8);
      alertBlend += (alertLevel - alertBlend) * Math.min(1, dt * 1.4);

      if (wantActive) {
        // 1. Continuous scanning fiber streams (gently yield to feature-driven streams)
        const scanWeight = 1 - liveBlend * 0.9;
        if (scanWeight > 0.08) {
          scanCarry += dt * 3.6 * scanWeight;
          while (scanCarry >= 1) {
            scanCarry -= 1;
            const ch = Math.floor(Math.random() * CHANNELS.length);
            const target = inputPaths[ch][Math.floor(Math.random() * 2)];
            spawn(target, { length: 0.36, speed: 0.82, alpha: 0.72 * scanWeight, width: 1.55 });
          }
        }

        // 2. Per-channel live feature-driven optical streams
        if (liveBlend > 0.05) {
          for (let i = 0; i < CHANNELS.length; i++) {
            const mem = flowMemory[i];
            if (!mem.valid) continue;
            const act = Math.max(0.06, Math.min(1, mem.score));
            const rate = (0.34 + act * 1.75) * liveBlend;
            spawnCarry[i] += dt * rate;
            if (spawnCarry[i] >= 1) {
              spawnCarry[i] -= 1;
              const fan = act > 0.45 ? Math.min(3, inputPaths[i].length) : 2;
              const pick = inputPaths[i][Math.floor(Math.random() * fan)];
              spawn(pick, {
                length: 0.28 + act * 0.18,
                speed: 0.56 + act * 0.52,
                alpha: (0.38 + act * 0.56) * liveBlend,
                width: 1.2 + act * 0.7,
              });
            }
          }
        }

        // 3. Harmonic hidden-layer flow continuity
        hiddenCarry += dt * (2.2 + liveBlend * 1.8);
        while (hiddenCarry >= 1) {
          hiddenCarry -= 1;
          const layerIdx = Math.random() < 0.56 ? 0 : 1;
          const list = layerPaths[layerIdx];
          const chosen = list[Math.floor(Math.random() * list.length)];
          const energy = Math.max(0.22, nodePulse[layerIdx][chosen.fromIdx]);
          spawn(chosen, {
            length: 0.34 + energy * 0.14,
            speed: 0.66 + energy * 0.36,
            alpha: 0.34 + energy * 0.52,
            width: 1.2 + energy * 0.55,
          });
        }

        // 4. Sleek converging streams into the right-hand model gauge
        if (predictionReady && (outputEnabled || activeMode === "scanning")) {
          outCarry += dt * (1.6 + liveBlend * 1.2);
          while (outCarry >= 1) {
            outCarry -= 1;
            const chosen = outputPaths[Math.floor(Math.random() * outputPaths.length)];
            const energy = Math.max(0.32, nodePulse[2][chosen.fromIdx]);
            spawn(chosen, {
              length: 0.40,
              speed: 0.78 + energy * 0.28,
              alpha: 0.48 + energy * 0.42,
              width: 1.45 + energy * 0.45,
              stage: "output",
            });
          }
        }
      }

      // Advance streams & cascade cleanly on node arrival
      for (let i = streams.length - 1; i >= 0; i--) {
        const s = streams[i];
        s.t += s.speed * dt;
        if (!s.delivered && s.t >= 0.96) {
          s.delivered = true;
          if (s.path.toLayer != null) {
            const arr = nodePulse[s.path.toLayer];
            arr[s.path.toIdx] = Math.min(1, arr[s.path.toIdx] + 0.55 * s.alpha);
            if (s.path.toLayer < 2 && streams.length < MAX_STREAMS - 3 && Math.random() < 0.52) {
              const nextOptions = layerPaths[s.path.toLayer].filter((c) => c.fromIdx === s.path.toIdx);
              if (nextOptions.length) {
                const next = nextOptions[Math.floor(Math.random() * nextOptions.length)];
                spawn(next, {
                  length: s.length,
                  speed: s.speed * 0.96,
                  alpha: s.alpha * 0.92,
                  width: s.width * 0.95,
                });
              }
            } else if (s.path.toLayer === 2 && predictionReady && outputEnabled && Math.random() < 0.62) {
              spawn(outputPaths[s.path.toIdx], {
                length: 0.42,
                speed: 0.86,
                alpha: Math.min(0.92, s.alpha * 1.04),
                width: Math.max(1.5, s.width),
                stage: "output",
              });
            }
          }
        }
        if (s.t >= 1 + s.length) {
          streams.splice(i, 1);
        }
      }

      for (let l = 0; l < nodePulse.length; l++) {
        const arr = nodePulse[l];
        for (let k = 0; k < arr.length; k++) {
          arr[k] = Math.max(0, arr[k] - dt * 1.45);
        }
      }

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const isLight = root.dataset.theme === "light";
      ctx.save();
      ctx.globalCompositeOperation = isLight ? "source-over" : "lighter";

      for (const s of streams) {
        const dimmed = isLight ? s : { ...s, alpha: s.alpha * 0.82 };
        drawStream(dimmed, sx, sy, isLight);
      }

      // Hairline precision node rings (color smoothly warms from layer 0 -> layer 2 on alert)
      const unitScale = Math.min(sx, sy);
      for (let l = 0; l < nodes.length; l++) {
        const layerCol = paletteAt(LAYERS[l][0], isLight);
        const [mr, mg, mb] = layerCol.main;
        for (let k = 0; k < nodes[l].length; k++) {
          const g = nodePulse[l][k];
          if (g < 0.05) continue;
          const [nx, ny] = nodes[l][k];
          const ringR = (9.8 + (1 - g) * 5.2) * unitScale;
          ctx.beginPath();
          ctx.arc(nx * sx, ny * sy, ringR, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(${mr},${mg},${mb},${(g * (isLight ? 0.55 : 0.72)).toFixed(3)})`;
          ctx.lineWidth = 1.25 * unitScale;
          ctx.stroke();
        }
      }
      ctx.restore();

      rafId = requestAnimationFrame(step);
    }

    function ensureRunning() {
      if (!rafId && !disposed && !reduced.matches && !document.hidden && dialog.open) {
        lastTs = 0;
        rafId = requestAnimationFrame(step);
      }
    }

    return {
      setMode(mode, opts = {}) {
        activeMode = mode;
        if (typeof opts.alert === "number") alertLevel = opts.alert;
        if (typeof opts.outputEnabled === "boolean") outputEnabled = opts.outputEnabled;
        if (mode === "scanning" || mode === "active") ensureRunning();
      },
      stop() {
        activeMode = "idle";
        streams.length = 0;
        if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
        if (ctx && canvas) ctx.clearRect(0, 0, canvas.width, canvas.height);
      },
      getStats: () => ({ activeMode, liveBlend: +liveBlend.toFixed(2), streams: streams.length, running: Boolean(rafId) }),
    };
  })();
  function channelKey(rows, keys, inputs) {
    return P2HopperPreview.key(keys, inputs || rows.at(-1) || {});
  }
  function channel(rows, keys, inputs) {
    return P2HopperPreview.history(rows, keys, inputs);
  }
  // Light follows recent input activity. This small graph is a schematic, not the
  // trained network topology, feature attribution, or a causal explanation.
  function clearFlow(state = "waiting") {
    pipeline.dataset.flow = state;
    pipeline.querySelectorAll(".lp-row").forEach(row => {
      row.style.setProperty("--input-activity", "0");
      delete row.dataset.flowKey; delete row.dataset.flowScore;
    });
    flowMemory.forEach(m => { m.key = null; m.score = 0; m.valid = false; });
    flowStamp = null; flowSeenAt = null;
    if (state === "waiting" || state === "stale" || state === "paused") {
      flowEngine.setMode("idle");
    }
  }
  function flowLabel() {
    const title = pipeline.querySelector(".lp-flow-description");
    if (title) title.textContent = say("光流由各路传感器实时特征活跃度独立驱动，电压与送粉速率越接近工艺边界光流越强。", "Optical flow is driven independently by each channel's live feature activity.");
  }
  function paintScanFlow(snapshot=null){
    if(reduced.matches || snapshot?.replay_paused)return clearFlow('paused');
    pipeline.dataset.flow='scanning';
    flowEngine.setMode('scanning', { outputEnabled: predictionReady, alert: 0 });
  }
  function paintFlow(snapshot) {
    flowLabel();
    if(!settled || phase==='starting')return paintScanFlow(snapshot);
    if (!snapshot) return clearFlow();
    if(snapshot.replay_paused)return clearFlow('paused');
    const rows = snapshot.instrument?.window?.rows || [];
    const stamp = rows.at(-1)?.timestamp ?? rows.at(-1)?.seq ?? snapshot.timestamp ?? snapshot.seq;
    if (stamp == null) return clearFlow();
    const now = performance.now(), fresh = stamp !== flowStamp;
    if (fresh) { flowStamp = stamp; flowSeenAt = now; }
    if (flowSeenAt != null && now - flowSeenAt > 6000) {
      clearFlow("stale"); flowStamp = stamp; flowSeenAt = now - 6001;
      return;
    }
    const valid = CHANNELS.map(([keys], i) => {
      const key = channelKey(rows, keys, snapshot.instrument?.inputs);
      const current = (snapshot.instrument?.inputs || rows.at(-1) || {})[key];
      const values = channel(rows, keys, snapshot.instrument?.inputs).slice(-12);
      if (flowMemory[i].key !== key) { flowMemory[i].key = key; flowMemory[i].score = 0; }
      const usable=Number.isFinite(current)&&values.length>=4;
      flowMemory[i].valid = usable;
      const mean=usable?values.reduce((a,b)=>a+b,0)/values.length:0;
      let activity=usable?Math.min(1,Math.abs(current-mean)/Math.max(Math.abs(mean)*.015,FLOW_NOISE[i])):0;
      // Boost primary forecast signals when approaching process limits (< 51 V or outside 9.1-11.1 g/min)
      if (usable && key === 'Voltage') {
        const proximity = Math.max(0, Math.min(1, (54.8 - current) / 3.8));
        activity = Math.max(activity, 0.28 + proximity * 0.72);
      } else if (usable && (key === 'Feedrate_1' || key === 'Feedrate_2')) {
        const proximity = Math.max(0, Math.min(1, Math.abs(current - 10.1) / 1.0));
        activity = Math.max(activity, 0.25 + proximity * 0.75);
      }
      if(fresh)flowMemory[i].score+=(activity-flowMemory[i].score)*.45;
      const row=pipeline.querySelector(`.lp-row[data-row="${i}"]`);
      row.style.setProperty('--input-activity',usable?String(.25+.75*flowMemory[i].score):'0');
      if(usable){row.dataset.flowKey=key;row.dataset.flowScore=flowMemory[i].score.toFixed(3);}
      else {delete row.dataset.flowKey;delete row.dataset.flowScore;}
      return usable;
    });
    const available=valid.some(Boolean);
    pipeline.dataset.flow=available?'active':'waiting';
    const vAlert = Boolean(snapshot?.booth2?.voltage?.alarm_latched || snapshot?.booth2?.voltage?.alarm_triggered);
    const fAlert = Boolean(snapshot?.booth2?.feed?.alarm_latched || snapshot?.booth2?.feed?.alarm_triggered);
    const hasOut = snapshot.status !== 'holding' && (Number.isFinite(timeHours(snapshot)) || Number.isFinite(feedHours(snapshot)));
    flowEngine.setMode(available && !reduced.matches ? 'active' : 'idle', {
      outputEnabled: hasOut,
      alert: vAlert || fAlert ? 1 : 0,
    });
  }

  function watchFlow() {
    clearTimeout(flowWatch);
    if (disposed || phase !== "ready" || document.hidden) return;
    flowWatch = setTimeout(() => {
      if (flowSeenAt != null && performance.now() - flowSeenAt > 6000) {
        const stamp = flowStamp;
        clearFlow("stale"); flowStamp = stamp; flowSeenAt = performance.now() - 6001;
      }
      else if(live?.playing && !live?.error && live?.snapshot)paintFlow(live.snapshot);
      watchFlow();
    }, 200);
  }
  function paintLiveReadings(snapshot) {
    const rows = snapshot?.instrument?.window?.rows || [];
    const inputs = snapshot?.instrument?.inputs;
    pipeline.querySelectorAll(".lp-row").forEach((row, i) => {
      const [keys,,,unit] = CHANNELS[i];
      const key = channelKey(rows, keys, inputs);
      const value = (inputs || rows.at(-1) || {})[key];
      const label = row.querySelector(".lp-value");
      const hopper = keys.length > 1 ? P2HopperPreview.active(inputs || rows.at(-1)) : null;
      const empty = !hopper || hopper.id ? say('读数不可用','Unavailable')
        : hopper.state === 'idle' ? say('未送料','Idle')
        : hopper.state === 'multiple' ? say('双罐送料','Dual feed') : say('待识别','Unknown');
      row.dataset.hopperState = hopper?.state || 'unpaired';
      const next = Number.isFinite(value) ? `${number(value, Math.abs(value) >= 100 ? 0 : 1)} ${unit}` : keys.length > 1 ? empty : "—";
      if (label.textContent !== next) label.textContent = next;
      if (!Number.isFinite(value)) {
        row.dataset.sample = "empty";
        row.querySelector(".lp-spark").setAttribute("d", "");
      }
    });
  }
  function paintInputs(snapshot) {
    const rows = snapshot?.instrument?.window?.rows || [];
    series = [];
    pipeline.querySelectorAll(".lp-row").forEach((row, i) => {
      const [keys, , , unit] = CHANNELS[i];
      const values = rows.length ? channel(rows, keys, snapshot?.instrument?.inputs).filter(Number.isFinite) : [];
      const spark = row.querySelector(".lp-spark"), label = row.querySelector(".lp-value");
      if (values.length < 2) {
        spark.setAttribute("d", "");
        row.dataset.sample = "empty";
        label.textContent = "—";
        return;
      }
      const low = Math.min(...values), high = Math.max(...values), span = high - low || 1, y = ROW(i);
      const at = (v) => y + 10 - ((v - low) / span) * 20;
      spark.setAttribute("d", values.map((v, j) => `${j ? "L" : "M"}${(SPARK[0] + (j / (values.length - 1)) * WIDTH).toFixed(1)} ${at(v).toFixed(1)}`).join(""));
      row.dataset.sample = "ready";
      const digits = Math.abs(values.at(-1)) >= 100 ? 0 : 1;
      series.push({ values, at, label, shown: -1, format: (v) => `${number(v, digits)} ${unit}`, tips: row.querySelectorAll(".lp-tip, .lp-tip-ring") });
    });
  }
  function writeTo(p) {
    const x = p * WIDTH, edge = 3 + x + 5 * p;
    $("launchScan").style.transform = `translateX(${x.toFixed(2)}px)`;
    $("launchWritten").setAttribute("width", edge.toFixed(2));
    $("launchPending").setAttribute("x", (SPARK[0] - 4 + edge).toFixed(2));
    $("launchPending").setAttribute("width", (WIDTH + 8 - edge).toFixed(2));
    for (const row of series) {
      const f = p * (row.values.length - 1), j = Math.min(row.values.length - 2, Math.floor(f)), k = Math.round(f);
      const value = row.values[j] + (row.values[j + 1] - row.values[j]) * (f - j);
      row.tips.forEach((tip) => { tip.setAttribute("cx", (SPARK[0] + x).toFixed(2)); tip.setAttribute("cy", row.at(value).toFixed(2)); });
      if (k !== row.shown) { row.shown = k; row.label.textContent = row.format(row.values[k]); }
    }
  }
  const windowSeconds = () => fieldLive() && (preview || first)?.instrument?.window?.rows?.length
    ? (preview || first).instrument.window.rows.at(-1).seq - (preview || first).instrument.window.rows[0].seq + 1
    : service?.config?.neural?.window_seconds ?? 60;
  const tagWindow = (p = 1) => text("launchWindowTag", `${Math.round(p * windowSeconds())} s`);
  function settle(snapshot) {
    cancelAnimationFrame(sweepFrame);
    writeTo(series.length ? 1 : 0);
    tagWindow();
    pipeline.dataset.sweep = series.length ? "done" : "idle";
    paintOutputs(snapshot);
    settled = true;
    beginLivePreview();
  }
  function paintPipeline(snapshot) {
    paintInputs(snapshot);
    settle(snapshot);
  }
  function present(snapshot, from) {
    paintInputs(snapshot);
    if (reduced.matches || !series.length) return settle(snapshot);
    cancelAnimationFrame(sweepFrame);
    settled = false;
    pipeline.dataset.sweep = "writing";
    paintScanFlow(snapshot);
    writeTo(0);
    tagWindow(0);
    const scan = $("launchScan"), began = performance.now();
    scan.style.transform = `translateX(${from.toFixed(2)}px)`;
    const step = (now) => {
      if (disposed) return;
      if (reduced.matches) return settle(snapshot);
      const elapsed = now - began;
      if (elapsed < HOME_MS) scan.style.transform = `translateX(${(from * (1 - elapsed / HOME_MS) ** 3).toFixed(2)}px)`;
      else {
        const t = Math.min(1, (elapsed - HOME_MS) / WRITE_MS);
        if (t >= 1) return settle(snapshot);
        const p = (1 - Math.cos(Math.PI * t)) / 2;
        writeTo(p);
        tagWindow(p);
      }
      sweepFrame = requestAnimationFrame(step);
    };
    sweepFrame = requestAnimationFrame(step);
  }
  function paintOutputs(snapshot) {
    paintFlow(snapshot);
    const layers = snapshot?.neural?.activation_layers || [];
    pipeline.querySelectorAll(".lp-nodes circle").forEach((circle) => circle.style.removeProperty("--lp-strength"));
    nodes.forEach((list, l) => {
      const values = layers[l]?.values;
      if (!values?.length) return;
      const picked = values.map((v, i) => [Math.abs(v), i]).sort((a, b) => b[0] - a[0]).slice(0, list.length).sort((a, b) => a[1] - b[1]);
      const peak = Math.max(...picked.map(([v]) => v)) || 1;
      pipeline.querySelectorAll(`.lp-nodes circle[data-layer="${l}"]`).forEach((circle, i) =>
        circle.style.setProperty("--lp-strength", (0.28 + 0.72 * (picked[i]?.[0] ?? 0) / peak).toFixed(2)));
    });
    const outputs = snapshot?.outputs;
    pipeline.dataset.activations = layers.length ? "real" : real28() && outputs ? "schematic" : "none";
    const hours = timeHours(snapshot);
    const shown = Number.isFinite(hours) ? Math.min(48, Math.max(0, hours)) : 0;
    const needle = $("launchNeedle");
    needle.style.transform = `rotate(${(shown / 48) * 180}deg)`;
    $("launchGaugeTrace").style.strokeDashoffset = String(1 - shown / 48);
    const signal = selectedSignal(snapshot);
    const auxiliary = snapshot?.model_id === 'electrode' || snapshot?.model_id?.startsWith('life');
    const rawRange=isRicky(snapshot)?snapshot?.ricky?.calendar_range_hours:auxiliary ? signal?.rul_interval_hours : outputs?.rul_interval_hours;
    const range = real28() && Array.isArray(rawRange) ? rawRange.map((h) => Math.min(48, Math.max(0, h))) : null;
    $("launchGaugeSpan").setAttribute("d", range ? arc(range[0], Math.max(range[0], range[1]), GAUGE.r - 12) : "");
    pipeline.dataset.prediction = Number.isFinite(hours) ? "ready" : "none";
    countUp($("launchRul"), Number.isFinite(hours) ? hours : null, " h");
    const fHours = feedHours(snapshot);
    const feedNode = $("launchFeedValue"), feedDot = $("launchFeedDot"), feedCard = $("launchFeedCard"), feedBar = $("launchFeedBar");
    if (feedNode) countUp(feedNode, Number.isFinite(fHours) ? fHours : null, " h");
    const fAlert = Boolean(snapshot?.booth2?.feed?.alarm_latched || snapshot?.booth2?.feed?.alarm_triggered);
    if (feedDot) {
      feedDot.dataset.state = Number.isFinite(fHours) ? "ready" : "idle";
      feedDot.dataset.alert = String(fAlert);
    }
    if (feedCard) feedCard.dataset.alert = String(Number.isFinite(fHours) && fAlert);
    if (feedBar) {
      const ratio = Number.isFinite(fHours) ? Math.min(1, Math.max(0.06, fHours / 12)) : 0;
      feedBar.setAttribute("width", (ratio * 120).toFixed(1));
      feedBar.dataset.alert = String(fAlert);
    }
    let label = say('电极剩余带电时间', 'Remaining electrode life');
    pipeline.querySelector('[data-copy="rul"]').textContent = label;
    const feedLabelNode = $("launchFeedLabel");
    if (feedLabelNode) feedLabelNode.textContent = say('距送粉异常时间', 'Feed anomaly ETA');
  }
  function countUp(node, target, suffix) {
    if (target != null && node._target === target && node._language === root.lang) return;
    cancelAnimationFrame(node._frame);
    node._target = target;
    node._language = root.lang;
    if (target == null) {
      node.textContent = "—";
      node._value = null;
      return;
    }
    const from = Number.isFinite(node._value) ? node._value : target;
    const began = performance.now(), duration = reduced.matches ? 0 : 420;
    const step = (now) => {
      const t = duration ? Math.min(1, (now - began) / duration) : 1;
      if (disposed) return;
      node._value = from + (target - from) * (1 - (1 - t) ** 3);
      node.textContent = number(node._value, 1) + suffix;
      if (t < 1) node._frame = requestAnimationFrame(step);
    };
    node._frame = requestAnimationFrame(step);
  }
  function queuePreview(force = false) {
    if (!previewActive || phase !== "ready" || !settled || disposed || document.hidden) return;
    cancelAnimationFrame(previewFrame);
    previewFrame = requestAnimationFrame(() => updatePreview(force));
  }
  function updatePreview(force = false) {
    if (disposed || document.hidden || phase !== "ready") return;
    const unavailable = !!live?.error || !live?.snapshot;
    const previousState = pipeline.dataset.live;
    pipeline.dataset.live = unavailable ? "error" : live.playing ? "live" : "paused";
    if (unavailable) {
      if (previousState !== "error" || force) {
        paintInputs(null); writeTo(0); paintOutputs(null);
      }
      text("launchStatus", say("数据连接中断，等待恢复", "Live data unavailable · reconnecting"));
      text("launchPreviewState", say("读数暂不可用", "Readings unavailable"));
      return;
    }
    if (!live.playing) clearFlow("paused");
    if (preview !== live.snapshot || previousState === "error" || force) {
      preview = live.snapshot;
      paintInputs(preview); writeTo(series.length ? 1 : 0);
      paintLiveReadings(preview); paintOutputs(preview); tagWindow();
      if (!live.playing) clearFlow("paused");
      const at = Date.parse(preview.timestamp);
      const stamp = Number.isFinite(at) ? new Intl.DateTimeFormat(en() ? "en-GB" : "zh-CN", {timeZone:"Asia/Shanghai",hour:"2-digit",minute:"2-digit",second:"2-digit",hour12:false}).format(at) : "—";
      const held=isRicky(preview)&&preview.status==='holding';
      text("launchPreviewState", say("采样时间 · ", "Sample time · ") + stamp + (held?say(` · 上次有效预测 ${String(preview.ricky.origin).slice(11,19)}（${Math.floor(preview.prediction_age_seconds)} 秒前）`,` · Last valid prediction ${String(preview.ricky.origin).slice(11,19)} (${Math.floor(preview.prediction_age_seconds)} s ago)`):''));
      setStep("frame", preview.outputs || selectedSignal(preview) ? "done" : "waiting");
    }
    const waiting = fieldLive() && live.playing && !preview.outputs && !selectedSignal(preview);
    const waitingLabels = {
      unpowered: ['设备未带电', 'Equipment not energized'],
      offline: ['采集连接中断', 'Collector unavailable'],
      warming_up: ['正在建立预测窗口', 'Building prediction window'],
      waiting_samples: ['等待有效采样', 'Waiting for valid samples'],
      idle: ['等待加工开始', 'Waiting for processing'],
      waiting_cycle: ['等待有效喷枪编号', 'Waiting for gun identifier'],
      model_unavailable: ['模型暂不可用', 'Model unavailable'],
      error: ['推理异常，等待恢复', 'Inference error; awaiting recovery'],
    };
    const waitLabel = waitingLabels[preview.status] || ['等待预测', 'Awaiting prediction'];
    const activeModelTag = service?.config?.model?.real_weights && service?.config?.model?.name ? `${service.config.model.name} · ` : "";
    text("launchStatus", waiting ? say(...waitLabel) + (preview.needed > 0 ? say(` · 还需 ${preview.needed} 秒`, ` · ${preview.needed} s remaining`) : '')
      : live.playing && !live.snapshot?.replay_paused
        ? service?.config?.environment?.id === "local_mock"
          ? say(`${activeModelTag}本地模拟测试 · 再次点击进入`, `${activeModelTag}Local mock · click again to enter`)
          : service?.config?.local_replay
            ? say(`${activeModelTag}历史回放中 · 再次点击进入`, `${activeModelTag}Recorded replay · click again to enter`)
            : say(`${activeModelTag}实时更新中 · 再次点击进入`, `${activeModelTag}Live updating · click again to enter`)
        : say(`${activeModelTag}采样已暂停 · 再次点击进入`, `${activeModelTag}Paused · click again to enter`));
  }
  function beginLivePreview() {
    if (phase !== "ready" || previewActive || disposed) return;
    previewActive = true;
    watchFlow();
    Promise.resolve(window.P2LiveSession.resume()).then(() => queuePreview(true)).catch(cause => {
      live = {...live, error:cause.message || "unavailable"}; queuePreview(true);
    });
  }
  /* ---------- Launch stage state ---------- */
  function setStep(name, state) {
    const step = dialog.querySelector(`[data-launch-step="${name}"]`);
    if (step) step.dataset.state = state;
  }
  function render() {
    dialog.dataset.phase = phase;
    dialog.dataset.modelReady = String(predictionReady);
    pipeline.setAttribute("viewBox", predictionReady ? "0 0 880 380" : "0 0 700 380");
    pipeline.dataset.modelKind = real28() ? "real28" : "";
    pipeline.setAttribute("aria-label", fieldLive()
      ? say("现场采样、网络流程示意与模型输出", "Live samples, network schematic and model outputs")
      : real28()
      ? say("实测回放读数、集成树与 AFT 流程示意、寿命估计与风险分数", "Recorded readings, a schematic of the tree and AFT models, the weak-label life estimate and risk scores")
      : predictionReady
      ? say("采样、神经网络与预测输出", "Samples, neural network and prediction outputs")
      : say("采样与神经网络流程示意", "Samples and an illustrative neural network"));
    root.dataset.launchState = phase;
    try {
      if (parent !== window) parent.dispatchEvent(new CustomEvent("phase2:launch", { detail: { phase } }));
    } catch {}
    document.querySelectorAll("[data-launch-copy]").forEach((node) => { node.textContent = tr(node.dataset.launchCopy); });
    const keysNode = dialog.querySelector('[data-launch-copy="keys"]');
    if (phase === "ready" && keysNode) keysNode.textContent = say("Enter 进入 · F 全屏", "Enter opens overview · F full screen");
    const footer = dialog.querySelector('[data-launch-copy="footer"]');
    if (footer) {
      footer.classList.toggle("launch-brand-signoff", real28());
      if (real28()) {
        const wordmark = document.createElement("span");
        wordmark.className = "ds-wordmark";
        wordmark.setAttribute("role", "img");
        wordmark.setAttribute("aria-label", "DePuy Synthes");
        const label = document.createElement("span");
        label.textContent = tr("footer");
        footer.replaceChildren(wordmark, label);
      }
    }
    pipeline.querySelectorAll("[data-copy]").forEach((node) => { node.textContent = tr(node.dataset.copy); });
    const inputsHead = pipeline.querySelector('[data-copy="inputs"]');
    if (inputsHead) inputsHead.setAttribute("y", en() ? "17" : "24");
    pipeline.querySelectorAll(".lp-label").forEach((node, i) => { node.textContent = CHANNELS[i][en() ? 2 : 1]; });
    text("launchLanguage", en() ? "中文" : "English");
    text("launchTheme", root.dataset.theme === "dark" ? say("浅色", "Light") : say("深色", "Dark"));
    if (settled) tagWindow();
    text("launchTitle", say("HA 产线 ANN 预测", "HA Line ANN Prediction"));
    const hours = timeHours(first);
    const status = {
      checking: say("正在检查运行环境", "Checking environment"),
      idle: predictionReady ? say("模型已就绪", "Model ready") : say("仅采样模式", "Sampling only"),
      starting: predictionReady ? say("正在依次接入参数…", "Connecting channels…") : say("正在接入采样…", "Connecting inputs…"),
      ready: Number.isFinite(hours)
        ? say(`首帧就绪 · ${number(hours, 1)} h`, `Ready · ${number(hours, 1)} h`)
        : say("首帧采样已就绪", "First sample ready"),
      leaving: service?.onEnter ? say("进入平台总览", "Opening overview") : say("进入实时看板", "Opening live panel"),
      running: say("演示运行中", "Presentation running"),
      error: say("启动未完成，请重试", "Start failed · retry"),
    };
    text("launchStatus", status[phase]);
    text("launchStartLabel", busy && phase === "starting" ? say("正在接入…", "Connecting…")
      : phase === "checking" ? say("正在检查…", "Checking…")
      : phase === "error" ? say("重试启动", "Try again")
      : phase === "ready" || phase === "leaving" ? service?.onEnter ? say("进入平台总览", "Open overview") : say("进入实时看板", "Open the live panel")
      : launches ? say("重新启动", "Start again")
      : real28() ? say("启动预测", "Start prediction")
      : predictionReady ? say("启动模型", "Start model") : say("启动采样预览", "Start sampling"));
    $("launchStart").disabled = phase === "checking" || phase === "starting" || phase === "leaving";
    $("launchError").hidden = !error;
    text("launchError", error);
    renderControls();
    if (!previewActive) {
      text("launchPreviewState", phase === "starting"
        ? say("正在依次接通 8 项预览通道…", "Connecting 8 preview channels…")
        : "");
    }
    queuePreview(true);
  }
  function fail(cause) {
    if (disposed) return;
    busy = false;
    phase = "error";
    clearFlow('waiting');
    error = cause?.message || say("暂时无法启动，请稍后重试。", "Unable to start. Please try again.");
    if (!dialog.open) dialog.showModal();
    render();
  }
  async function start() {
    if (phase === "ready") return enter();
    if (busy || disposed || phase === "checking" || phase === "leaving") return;
    if (!service) { location.reload(); return; }
    busy = true;
    error = "";
    first = null;
    preview = null;
    previewActive = false;
    delete pipeline.dataset.live;
    phase = "starting";
    checkMotionBudget();
    paintPipeline(null);
    paintScanFlow();
    render();
    try {
      // Keep the live SSE stream active during the 60s sweep so the handoff to
      // live feature-driven optical flow is completely seamless (zero blackout / zero pause flash).
      const firstFrame = service.start();
      const [result] = await Promise.all([firstFrame, wait(MIN_START_MS)]);
      if (disposed) return;
      if (!result?.snapshot || result.error) throw Error(result?.error || say("未收到有效采样。", "No valid sample was received."));
      if (predictionReady && !result.snapshot.outputs && !real28() && !fieldLive())
        throw Error(say("采样已返回，但预测未就绪。请检查模型后重试。", "Samples arrived, but predictions are unavailable. Check the model and retry."));
      first = result.snapshot;
      live = result;
      launches++;
      busy = false;
      const cursor = new DOMMatrixReadOnly(getComputedStyle($("launchScan")).transform).m41;
      phase = "ready";
      present(first, cursor);
      render();
      $("launchStart").focus({ preventScroll: true });
    } catch (cause) {
      service?.pause();
      fail(cause);
    }
  }
  async function enter() {
    if (phase !== "ready" || disposed) return;
    if (!settled) settle(first);
    phase = "leaving";
    clearTimeout(flowWatch);
    flowEngine.stop();
    render();
    const parts = [document.querySelector(".topbar"), ...document.querySelectorAll(".dashboard-grid > .panel")];
    if (!reduced.matches)
      parts.forEach((part, i) => part?.animate(
        [{ opacity: 0, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }],
        { duration: 560, delay: 120 + i * 80, easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards" },
      ));
    await wait(400);
    if (disposed) return;
    dialog.close();
    try {
      await window.P2LiveSession.resume();
    } catch (cause) {
      fail(cause);
      return;
    }
    if (disposed) return;
    phase = "running";
    render();
    service?.onEnter?.();
    document.querySelector(".app-shell")?.focus({ preventScroll: true });
    dispatchEvent(new Event("resize"));
  }
  function replay() {
    if (dialog.open || busy || disposed || !service) return;
    service.onReplay?.();
    tour.close();
    window.P2LiveSession.pause();
    first = null;
    preview = null;
    previewActive = false;
    delete pipeline.dataset.live;
    error = "";
    phase = "idle";
    paintPipeline(null);
    dialog.showModal();
    checkMotionBudget();
    render();
    $("launchStart").focus({ preventScroll: true });
  }
  /* ---------- Presenter controls on the live panel ---------- */
  function mountControls() {
    const bar = document.querySelector(".topbar .run-state");
    if (!bar || $("demoControls")) return;
    bar.insertAdjacentHTML("afterbegin",
      `<div class="demo-controls" id="demoControls" role="group">
        <button type="button" class="model-select demo-button" id="demoReplay"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10a6 6 0 1 0 1.8-4.3M4 3.5v3.2h3.2"/></svg><span></span></button>
        <button type="button" class="model-select demo-button" data-fullscreen-toggle><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 7.5V3h4.5M12.5 3H17v4.5M17 12.5V17h-4.5M7.5 17H3v-4.5"/></svg><span data-fullscreen-label></span></button>
      </div>`);
    $("demoReplay").onclick = replay;
    document.querySelectorAll("[data-fullscreen-toggle]").forEach((button) => { button.onclick = toggleFullscreen; });
    const shell = document.querySelector(".app-shell");
    if (shell && !shell.hasAttribute("tabindex")) shell.tabIndex = -1;
  }
  function renderControls() {
    if (fieldLive()) renderFullscreen();
    if (!$("demoControls")) return;
    $("demoReplay").querySelector("span").textContent = say("重新演示", "Replay");
    $("demoReplay").title = say("回到启动页重新演示 (R)", "Back to the launch stage (R)");
    renderFullscreen();
  }
  const host = (() => {
    try { return parent !== window && parent.document ? parent.document : document; } catch { return document; }
  })();
  function renderFullscreen() {
    const full = !!host.fullscreenElement;
    document.querySelectorAll("[data-fullscreen-toggle]").forEach((button) => {
      button.hidden = !host.fullscreenEnabled;
      button.setAttribute("aria-pressed", String(full));
      button.title = say("全屏 (F)", "Full screen (F)");
      const label = button.querySelector("[data-fullscreen-label]");
      if (label) label.textContent = full ? say("退出全屏", "Exit full screen") : say("全屏", "Full screen");
    });
  }
  function toggleFullscreen() {
    const request = host.fullscreenElement ? host.exitFullscreen() : host.documentElement.requestFullscreen?.();
    Promise.resolve(request).catch(() => {});
  }
  /* ---------- Guided tour: three panels in data order ---------- */
  const tour = (() => {
    const layer = $("demoTour"), frame = $("demoTourFrame"), card = $("demoTourCard");
    const steps = [
      [".parameter-panel", "输入", "Input",
        "采集参数流", "Live inputs",
        "28 项读数每秒刷新：左侧为当前值，迷你曲线为最近 60 秒走势。点击任一参数，可在中间窗口叠加查看。所有读数为模拟输入。",
        "28 readings refresh every second, with 60-second sparklines. Click a parameter to overlay it in the window chart. All readings are simulated."],
      [".center-stage", "推理", "Inference",
        "实时推理流程", "Inference pipeline",
        "最近 60 个采样组成数据窗口，依次经过特征提取、神经网络推理和风险校准；神经元激活来自模型的真实计算。",
        "The latest 60 samples form the window; features, network inference and risk calibration follow. Activations are the model's real computation."],
      [".output-panel", "输出", "Output",
        "模型输出", "Model outputs",
        "剩余带电寿命、当前异常和未来 5 分钟风险，与输入使用同一采样序号，逐秒同步更新。这是已有 21 参数模型的模拟演示，不是真实设备预测。",
        "Remaining life, current anomaly and 5-minute risk share the inputs' sample ID and update every second. A demonstration of the existing 21-input model, not a forecast for real equipment."],
    ];
    let index = -1;
    const target = () => document.querySelector(steps[index][0]);
    function place() {
      if (index < 0) return;
      const box = target()?.getBoundingClientRect();
      if (!box) return;
      const pad = 6;
      Object.assign(frame.style, { top: `${box.top - pad}px`, left: `${box.left - pad}px`, width: `${box.width + pad * 2}px`, height: `${box.height + pad * 2}px` });
      const width = card.offsetWidth, height = card.offsetHeight, gap = 18;
      const narrow = innerWidth < 760;
      card.classList.toggle("is-sheet", narrow);
      if (narrow) { card.style.left = card.style.top = ""; return; }
      const right = innerWidth - box.right - gap >= width + 12;
      const left = box.left - gap >= width + 12;
      const x = right ? box.right + gap : left ? box.left - gap - width : Math.max(12, Math.min(innerWidth - width - 12, box.left + (box.width - width) / 2));
      const y = right || left ? Math.max(12, Math.min(innerHeight - height - 12, box.top + 24)) : Math.max(12, Math.min(innerHeight - height - 12, box.bottom - height - 24));
      card.style.left = `${x}px`;
      card.style.top = `${y}px`;
    }
    function show(next) {
      index = Math.max(0, Math.min(steps.length - 1, next));
      const [, kickerZh, kickerEn, titleZh, titleEn, bodyZh, bodyEn] = steps[index];
      text("demoTourIndex", `${index + 1} / ${steps.length}`);
      text("demoTourKicker", say(kickerZh, kickerEn));
      text("demoTourTitle", say(titleZh, titleEn));
      text("demoTourText", say(bodyZh, bodyEn));
      text("demoTourPrev", say("上一步", "Back"));
      text("demoTourNext", index === steps.length - 1 ? say("完成", "Done") : say("下一步", "Next"));
      text("demoTourClose", say("结束讲解", "End tour"));
      $("demoTourPrev").disabled = index === 0;
      target()?.scrollIntoView({ block: "nearest", behavior: reduced.matches ? "auto" : "smooth" });
      requestAnimationFrame(place);
      renderControls();
    }
    function open(step) {
      if (dialog.open) return;
      layer.hidden = false;
      root.dataset.demoTour = "open";
      show(step);
      $("demoTourNext").focus({ preventScroll: true });
    }
    function close() {
      if (layer.hidden) return;
      layer.hidden = true;
      index = -1;
      delete root.dataset.demoTour;
      renderControls();
      $("demoTourButton")?.focus({ preventScroll: true });
    }
    $("demoTourPrev").onclick = () => show(index - 1);
    $("demoTourNext").onclick = () => (index === steps.length - 1 ? close() : show(index + 1));
    $("demoTourClose").onclick = close;
    addEventListener("resize", place);
    addEventListener("scroll", place, true);
    return { open, close, isOpen: () => !layer.hidden, step: (delta) => show(index + delta), refresh: () => index >= 0 && show(index) };
  })();
  /* ---------- Keys, preferences and API for realtime.js ---------- */
  addEventListener("keydown", (event) => {
    if(document.getElementById('localReplayDialog')?.open)return;
    if (event.repeat && event.key === "Enter" && dialog.open) { event.preventDefault(); return; }
    if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || disposed) return;
    const key = event.key.toLowerCase(), field = event.target.closest?.("input, select, textarea, [contenteditable]");
    if (dialog.open) {
      if (key === "enter" && !event.target.closest?.("button, a") && !$("launchStart").disabled) {
        event.preventDefault();
        start();
      } else if (key === "f" && !field) toggleFullscreen();
      return;
    }
    if (field || document.querySelector("dialog[open]")) return;
    if (tour.isOpen()) {
      if (key === "escape") { event.preventDefault(); tour.close(); return; }
      if (key === "arrowright") { event.preventDefault(); tour.step(1); return; }
      if (key === "arrowleft") { event.preventDefault(); tour.step(-1); return; }
    }
    if (phase !== "running") return;
    if (key === "f") toggleFullscreen();
    else if (key === "r") replay();
  });
  host.addEventListener("fullscreenchange", () => { renderFullscreen(); requestAnimationFrame(() => dispatchEvent(new Event("resize"))); });
  dialog.addEventListener("cancel", (event) => { event.preventDefault(); if (!busy) $("launchStart").focus(); });
  dialog.addEventListener("click", (event) => { if (phase === "ready" && event.target.closest(".launch-visual")) enter(); });
  $("launchStart").onclick = start;
  $("launchTheme").onclick = () => window.HAtheme?.set(root.dataset.theme === "dark" ? "light" : "dark");
  $("launchLanguage").onclick = () => { window.HAi18n?.set(en() ? "zh" : "en").applyDom(); render(); };
  document.querySelectorAll("[data-fullscreen-toggle]").forEach((button) => { button.onclick = toggleFullscreen; });
  const observer = new MutationObserver(() => { render(); tour.refresh(); });
  observer.observe(root, { attributes: true, attributeFilter: ["lang", "data-theme"] });
  const onMotionChange = () => {
    checkMotionBudget();
    if (reduced.matches && !settled) settle(first);
    queuePreview(true);
  };
  const onVisibility = () => {
    root.dataset.launchVisible = document.hidden ? "false" : "true";
    if (document.hidden) {
      cancelAnimationFrame(qualityFrame);
      clearTimeout(flowWatch);
      cancelAnimationFrame(previewFrame);
      flowEngine.stop();
      if (!settled && first) settle(first);
    } else { checkMotionBudget(); queuePreview(true); watchFlow(); }
  };
  document.addEventListener("visibilitychange", onVisibility);
  reduced.addEventListener("change", onMotionChange);
  addEventListener("pagehide", () => {
    disposed = true;
    flowEngine.stop();
    cancelAnimationFrame(qualityFrame);
    clearTimeout(flowWatch);
    unsubscribeLive?.();
    document.removeEventListener("visibilitychange", onVisibility);
    cancelAnimationFrame(previewFrame);
    cancelAnimationFrame(sweepFrame);
    cancelAnimationFrame($("launchRul")._frame);
    reduced.removeEventListener("change", onMotionChange);
    observer.disconnect();
  });
  window.P2Launch = {
    ready(options) {
      service = options;
      predictionReady = !!options.config.prediction_ready;
      if (phase === "checking") phase = "idle";
      if (!unsubscribeLive) unsubscribeLive = window.P2LiveSession.subscribe(state => {
        live = state; renderControls(); queuePreview();
      });
      mountControls();
      render();
      if (dialog.open) $("launchStart").focus({ preventScroll: true });
    },
    fail,
    replay,
    tour: (step = 0) => tour.open(step),
    getState: () => ({ phase, busy, predictionReady, error, launches, settled, tour: tour.isOpen(), flow: flowEngine.getStats(), first: first && { seq: first.seq, rul_hours: timeHours(first) ?? null, feed_hours: feedHours(first) ?? null } }),
  };
  buildPipeline();
  svg("title", { class: "lp-flow-description" }, pipeline);
  paintPipeline(null);
  render();
  if (!attached) dialog.showModal();
  checkMotionBudget();
})();
