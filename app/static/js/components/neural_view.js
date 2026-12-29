/* Neuron figure for the realtime page.
 *
 * Every mark comes from the model payload: sampled real neurons, their real activations and the
 * real weights between them. Nothing is drawn for a model that is not connected.
 *
 * Reading the figure
 *   - Independent networks (one per risk) each get a lane; the last layer is one read-out per lane.
 *   - Neutral rings are neurons; fill strength is the activation of the current prediction.
 *   - The drawn neuron sample is fixed by weights and spacing, independently of activations.
 *     Faint curves are real weights; highlighted routes trace the largest activation x weight
 *     contributions among the displayed neurons. Dashed means negative.
 *   - Each new prediction blends routes and lights the layers in order from inputs to outputs. Repeated polling
 *     of the same prediction never restarts motion or reassigns a neuron's position.
 */
(() => {
  "use strict";
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : 0.5 - 0.5 * Math.cos(Math.PI * t));
  const EDGE_MIN_MAGNITUDE = 0.02,
    TWEEN_MS = 780,
    ROUTE_FADE_MS = 980,
    HOP_MS = 480,
    RESET_MS = 220,
    LIGHT_RISE_MS = 440,
    REST_LIGHT = 0.30,
    FLASH_MS = 640,
    WAVE_GAP_MS = 380,
    BREATH_PERIOD_MS = 2800,
    INTRO_STEP_MS = 220,
    INTRO_FADE_MS = 480,
    INTRO_PULSE_DELAY_MS = 420;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const scratch = document.createElement("canvas").getContext("2d");
  const rgb = (name) => {
    scratch.fillStyle = "#888888";
    scratch.fillStyle = P2.color(name) || "#888888";
    const value = scratch.fillStyle;
    if (value[0] === "#") return [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16));
    return value.match(/[\d.]+/g).slice(0, 3).map(Number);
  };
  const paint = (c, alpha) => `rgba(${c[0]},${c[1]},${c[2]},${clamp(alpha, 0, 1)})`;
  const LAYER_EN = {
    "特征输入": "Inputs", "隐藏层 1": "Hidden 1", "隐藏层 2": "Hidden 2", "风险输出": "Risk",
    "融合表征": "Fused", "隐藏层1": "Hidden 1", "隐藏层2": "Hidden 2", "原始输出": "Raw out",
    "采集输入": "Inputs", "隐藏层": "Hidden", "模型输出": "Outputs",
    "序列输入": "Sequence in", "GRU 隐状态": "GRU state", "末期风险": "End of life", "分段风险": "Hazard by interval",
    "状态与特征": "State & features",
  };
  // The pipeline card is narrow: its captions use the short form.
  const LAYER_SHORT = {
    "特征输入": "输入", "隐藏层 1": "隐藏 1", "隐藏层 2": "隐藏 2", "风险输出": "输出",
    "融合表征": "表征", "隐藏层1": "隐藏 1", "隐藏层2": "隐藏 2", "原始输出": "输出",
    "采集输入": "输入", "模型输出": "输出", "序列输入": "输入", "GRU 隐状态": "隐状态", "末期风险": "输出", "分段风险": "分段风险",
    "状态与特征": "输入",
  };
  const LAYER_SHORT_EN = { "Hidden 1": "Layer 1", "Hidden 2": "Layer 2", "Raw out": "Out", Outputs: "Out", "Hazard by interval": "Hazard",
    "State & features": "Inputs" };
  const TASK_EN = { voltage: "Voltage", feedrate: "Feed", hopper_pressure: "Pressure",
    y_eol_30m: "30 min", y_eol_45m: "45 min", y_eol_60m: "60 min", y_pre20_40m: "20–40 min" };
  const pendingGraph = {
    layers: [
      { name: "采集输入", units: 28 },
      { name: "隐藏层", units: 0 },
      { name: "模型输出", units: 0 },
    ],
    connections: [],
  };
  // Stable sample: strongest outgoing weights plus evenly spaced neighbours. A changing
  // activation cannot replace a neuron in a slot. Routes are explicitly scoped to this sample.
  function select(p, perLane, keep) {
    const layers = p.graph.layers,
      last = layers.length - 1,
      grouped = layers.every((l) => l.groups?.length),
      acts = layers.map((l) => p.activation_layers.find((a) => a.name === l.name).values),
      lanes = grouped ? layers[0].groups.map((_, k) => layers.map((l) => l.groups[k])) : [layers.map((l) => ({ start: 0, units: l.units }))],
      range = (g) => Array.from({ length: g.units }, (_, i) => g.start + i),
      picked = layers.map(() => []);
    lanes.forEach((groups) => groups.forEach((g, i) => {
      const all = range(g), want = Math.min(g.units, perLane), weights = p.graph.connections.find(c => c.from === i);
      const score = (u) => weights ? range(groups[weights.to]).reduce((s, v) => s + Math.abs(weights.weights[v][u]), 0) : 0;
      const ranked = all.map(u => [u, score(u)]).sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      const chosen = new Set(ranked.slice(0, weights ? Math.ceil(want / 2) : 0).map(([u]) => u));
      const spaced = Array.from({length: want}, (_, k) => all[Math.round(k * (all.length - 1) / Math.max(1, want - 1))]);
      for (const u of [...spaced, ...all]) { if (chosen.size >= want) break; chosen.add(u); }
      picked[i].push(...[...chosen].sort((a, b) => a - b));
    }));
    const routes = lanes.map((groups, lane) => {
      const units = layers.map(() => new Set()), edges = [];
      const shown = (i) => picked[i].filter(u => u >= groups[i].start && u < groups[i].start + groups[i].units);
      const outs = shown(last);
      (outs.length <= 4 ? outs : outs.slice().sort((a, b) => Math.abs(acts[last][b]) - Math.abs(acts[last][a])).slice(0, 3))
        .forEach((u) => units[last].add(u));
      for (let l = last; l > 0; ) {
        const c = p.graph.connections.find((x) => x.to === l);
        if (!c) break;
        const share = (from, to) => Math.abs(c.weights[to][from] * acts[c.from][from]);
        const targets = [...units[l]];
        const kept = shown(c.from)
          .map((from) => [from, targets.reduce((sum, to) => sum + share(from, to), 0)])
          .filter(([, v]) => v > 1e-9).sort((a, b) => b[1] - a[1]).slice(0, keep).map(([from]) => from);
        if (!kept.length) break;
        const seen = new Set(), found = [];
        const add = (from, to) => {
          if (seen.has(from + ":" + to) || share(from, to) <= 1e-9) return;
          seen.add(from + ":" + to);
          found.push({ fromLayer: c.from, toLayer: l, from, to, weight: c.weights[to][from], share: share(from, to) });
        };
        const best = (list, score) => list.reduce((a, b) => (score(b) > score(a) ? b : a));
        kept.forEach((from) => add(from, best(targets, (to) => share(from, to))));
        targets.forEach((to) => add(best(kept, (from) => share(from, to)), to));
        const peak = Math.max(...found.map((e) => e.share));
        found.forEach((e) => edges.push({ ...e, level: e.share / peak }));
        kept.forEach((from) => units[c.from].add(from));
        l = c.from;
      }
      return { lane, units, edges };
    });
    const place = picked.map((list) => new Map(list.map((u, i) => [u, i])));
    return {
      routes: routes.map((r) => ({
        lane: r.lane,
        units: r.units.map((set, i) => new Set([...set].map((u) => place[i].get(u)))),
        edges: r.edges.map((e) => ({ ...e, from: place[e.fromLayer].get(e.from), to: place[e.toLayer].get(e.to) })),
        // Identity of the route in real neuron indices, independent of what is drawn around it.
        signature: r.edges.map((e) => `${e.fromLayer}:${e.from}>${e.to}`).sort().join(" "),
      })),
      payload: {
        ...p,
        graph: {
          layers: layers.map((l, i) => ({
            ...l,
            total_units: l.total_units || l.units,
            units: picked[i].length,
            unit_indices: picked[i].map((j) => l.unit_indices?.[j] ?? j),
            labels: picked[i].map((j) => l.labels?.[j] || String(j + 1)),
            groups: grouped ? l.groups.map((g) => ({
              ...g,
              start: picked[i].filter((j) => j < g.start).length,
              units: picked[i].filter((j) => j >= g.start && j < g.start + g.units).length,
            })) : undefined,
          })),
          connections: p.graph.connections.map((c) => ({
            ...c,
            weights: picked[c.to].map((j) => picked[c.from].map((k) => c.weights[j][k])),
          })),
        },
        activation_layers: layers.map((l, i) => ({ name: l.name, values: picked[i].map((j) => acts[i][j]) })),
      },
    };
  }
  function createRenderer(canvasId, overlayId, compact) {
    const canvas = document.getElementById(canvasId),
      ctx = canvas.getContext("2d"),
      overlay = document.getElementById(overlayId);
    // raw: payload activations; to/from: per-layer strengths in 0..1 between which the fill eases.
    const view = { graph: pendingGraph, heads: [], raw: [], to: [], from: [], web: [], paths: [], old: null, hover: null };
    const clock = { intro: null, tween: null, pulse: null, routeFade: null };
    let frame = 0,
      connected = false,
      stamp = null,
      pulses = 0,
      overlayKey = "",
      geometry = null,
      modelKey = null,
      sampleCapacity = null;

    const grouped = () => connected && view.graph.layers.every((l) => l.groups?.length);
    const laneOf = (layer, unit) =>
      grouped() ? view.graph.layers[layer].groups.findIndex((g) => unit >= g.start && unit < g.start + g.units) : 0;
    // A connected model can still have moments without a prediction (for example, not energized).
    const emptyText = () => document.documentElement.dataset.fieldLive === "true"
      ? P2.say("等待有效输入", "Awaiting valid inputs")
      : document.documentElement.dataset.neuralReady === "true"
      ? P2.say("当前时刻无预测点", "No prediction at this moment")
      : P2.say("等待神经网络接入", "Waiting for a neural network");
    const headName = (head, long) => {
      const name = P2.lang() === "en" ? TASK_EN[head.task] || head.task : head.label;
      return long ? P2.say(`${name}风险`, `${name} risk`) : name;
    };

    function layout(w, h) {
      const layers = view.graph.layers,
        gauges = view.heads.length > 0,
        lanes = grouped() ? layers[0].groups.length : 1;
      const top = compact ? 40 : 54,
        bottom = h - (compact ? 4 : 12),
        x0 = compact ? 30 : grouped() ? 150 : 34,
        x1 = Math.max(x0 + 60, w - (gauges ? (compact ? 62 : 124) : compact ? 20 : 34)),
        laneH = (bottom - top) / lanes,
        pad = compact ? 6 : 14,
        gaugeR = compact ? 8 : 12;
      const widest = Math.max(2, ...layers.map((l) => (l.total_units || l.units) / lanes));
      const columns = layers.map((l, i) => {
        const x = x0 + (i / Math.max(1, layers.length - 1)) * (x1 - x0),
          gauge = gauges && i === layers.length - 1,
          nodes = new Array(l.units);
        let radius = compact ? 4 : 5.5;
        const groups = grouped() ? l.groups : [{ start: 0, units: l.units, total_units: l.total_units || l.units }];
        groups.forEach((g, lane) => {
          const mid = top + (lane + 0.5) * laneH,
            full = laneH - pad * 2;
          // Wider real layers occupy more of the lane, so 292 > 64 > 32 > 1 reads as a funnel.
          const spread = full * (0.5 + (0.5 * Math.log(Math.max(2, g.total_units || g.units))) / Math.log(widest));
          const pitch = g.units > 1 ? spread / g.units : full;
          radius = Math.min(radius, Math.max(1.5, pitch * 0.36));
          for (let j = 0; j < g.units; j++) nodes[g.start + j] = { x, y: mid + (j - (g.units - 1) / 2) * pitch, lane };
        });
        return { ...l, x, nodes, gauge, radius: gauge ? gaugeR : radius };
      });
      return { w, h, top, bottom, lanes, laneH, columns };
    }

    // Strongest real weights per lane and gap: the quiet background web.
    function web() {
      const budget = grouped() ? (compact ? 9 : 28) : compact ? 36 : 110;
      return view.graph.connections.filter((c) => c.weights).map((c) => {
        const lanes = new Map();
        c.weights.forEach((row, to) => row.forEach((weight, from) => {
          const size = Math.abs(weight);
          if (!(size >= EDGE_MIN_MAGNITUDE)) return;
          const lane = laneOf(c.to, to);
          if (laneOf(c.from, from) !== lane) return;
          if (!lanes.has(lane)) lanes.set(lane, []);
          lanes.get(lane).push({ from, to, weight, size });
        }));
        const lines = [];
        lanes.forEach((list) => {
          list.sort((a, b) => b.size - a.size);
          const peak = list[0]?.size || 1;
          list.slice(0, budget).forEach((line) => lines.push({ ...line, level: line.size / peak }));
        });
        return { from: c.from, to: c.to, weights: c.weights, lines };
      });
    }

    const edgeKey = e => `${e.fromLayer}:${e.from}>${e.toLayer}:${e.to}`;
    function routeFrame(now) {
      const t = clock.routeFade == null ? 1 : ease((now - clock.routeFade) / ROUTE_FADE_MS);
      return view.paths.map((p, i) => {
        const old = new Map((view.old?.[i]?.edges || []).map(e => [edgeKey(e), e]));
        const current = new Map(p.edges.map(e => [edgeKey(e), e]));
        return {...p, edges:[...new Set([...old.keys(), ...current.keys()])].map(key => {
          const a = old.get(key), b = current.get(key), opacity = (a?.opacity ?? (a ? 1 : 0));
          return {...(b || a), level:(a?.level ?? b.level) + ((b?.level ?? a.level) - (a?.level ?? b.level)) * t,
            opacity: opacity + ((b ? 1 : 0) - opacity) * t};
        }).filter(e => e.opacity > .0001)};
      });
    }

    // Briefly soften the preceding result, then reveal each layer as the wave reaches it.
    // Capture these levels on interruption so a faster new prediction cannot flash the graph.
    function layerLight(layer, now) {
      if (!clock.pulse) return 1;
      const elapsed = now - clock.pulse.start, start = clock.pulse.from[layer] ?? REST_LIGHT;
      if (elapsed < 0) return start;
      const base = start + (REST_LIGHT - start) * ease(elapsed / RESET_MS);
      return base + (1 - base) * ease((elapsed - RESET_MS - layer * HOP_MS) / LIGHT_RISE_MS);
    }

    function resize() {
      const rect = canvas.getBoundingClientRect(),
        w = Math.max(1, Math.floor(rect.width)),
        h = Math.max(1, Math.floor(rect.height)),
        ratio = window.devicePixelRatio || 1;
      if (canvas.width !== Math.floor(w * ratio) || canvas.height !== Math.floor(h * ratio)) {
        canvas.width = Math.floor(w * ratio);
        canvas.height = Math.floor(h * ratio);
      }
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      return { w, h };
    }

    function curve(a, b, ra, rb) {
      const x0 = a.x + ra, x3 = b.x - rb, mx = (x0 + x3) / 2;
      const at = (t) => {
        const u = 1 - t, m = 3 * u * t;
        return [u * u * u * x0 + m * mx + t * t * t * x3, (u * u * u + m * u) * a.y + (m * t + t * t * t) * b.y];
      };
      return {
        at,
        stroke(upTo = 1, from = 0) {
          if (upTo <= from) return;
          ctx.beginPath();
          ctx.moveTo(...at(from));
          if (from === 0 && upTo >= 1) ctx.bezierCurveTo(mx, a.y, mx, b.y, x3, b.y);
          else for (let i = 1; i <= 18; i++) ctx.lineTo(...at(from + ((upTo - from) * i) / 18));
          ctx.stroke();
        },
      };
    }

    function strength(layer, unit, now) {
      const target = view.to[layer]?.[unit];
      if (target == null) return null;
      if (clock.tween == null) return target;
      const start = view.from[layer]?.[unit] ?? target;
      return start + (target - start) * ease((now - clock.tween - RESET_MS - layer * HOP_MS) / TWEEN_MS);
    }

    function draw(now) {
      const { w, h } = resize();
      ctx.globalAlpha = 1;
      ctx.clearRect(0, 0, w, h);
      const c = { ink: rgb("--soft"), text: rgb("--text"), line: rgb("--line"), strong: rgb("--line-strong"), muted: rgb("--muted"), signal: rgb("--accent") };
      if (!connected) {
        geometry = null;
        if(document.documentElement.dataset.fieldLive!=="true")drawPending(w, h, c);
        syncOverlay(w, h);
        return;
      }
      const g = (geometry = layout(w, h)),
        cols = g.columns,
        intro = clock.intro == null ? null : now - clock.intro,
        layerIn = (i) => (intro == null ? 1 : ease((intro - i * INTRO_STEP_MS) / INTRO_FADE_MS)),
        pulse = clock.pulse && now >= clock.pulse.start ? now - clock.pulse.start - RESET_MS : null,
        waiting = clock.pulse && pulse == null,
        breath = reduced.matches ? 0.5 : 0.5 + 0.5 * Math.sin((now / BREATH_PERIOD_MS) * Math.PI * 2),
        breathGlow = 0.84 + 0.16 * breath,
        hover = view.hover;
      ctx.lineCap = "round";

      // Lanes: one independent network each.
      if (g.lanes > 1) {
        ctx.strokeStyle = paint(c.line, 0.9);
        ctx.lineWidth = 1;
        for (let k = 1; k < g.lanes; k++) {
          const y = Math.round(g.top + k * g.laneH) + 0.5;
          ctx.beginPath();
          ctx.moveTo(compact ? 8 : 16, y);
          ctx.lineTo(w - (compact ? 8 : 16), y);
          ctx.stroke();
        }
        if (!compact) {
          const font = getComputedStyle(document.body).fontFamily;
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          view.heads.forEach((head, k) => {
            const y = g.top + (k + 0.5) * g.laneH;
            ctx.font = `600 13px ${font}`;
            ctx.fillStyle = paint(c.text, 0.92);
            ctx.fillText(headName(head, true), 16, y - 9);
            ctx.font = `11px ${font}`;
            ctx.fillStyle = paint(c.muted, 1);
            ctx.fillText(view.graph.layers.map((l) => l.groups[k].total_units).join(" → "), 16, y + 9);
          });
        }
      }

      // Background web of the strongest weights.
      ctx.lineWidth = compact ? 0.75 : 0.85;
      view.web.forEach((gap) => {
        const a = cols[gap.from], b = cols[gap.to], fade = layerIn(gap.to);
        if (fade <= 0) return;
        gap.lines.forEach((line) => {
          ctx.strokeStyle = paint(c.ink, (0.05 + 0.2 * line.level) * fade * (hover ? 0.45 : 1));
          curve(a.nodes[line.from], b.nodes[line.to], a.radius, b.radius + (b.gauge ? 3 : 0)).stroke();
        });
      });

      // Every weight of the hovered neuron.
      if (hover) {
        ctx.lineWidth = 1;
        view.web.forEach((gap) => {
          if (gap.to !== hover.layer && gap.from !== hover.layer) return;
          const a = cols[gap.from], b = cols[gap.to];
          const list = gap.to === hover.layer
            ? gap.weights[hover.unit].map((weight, from) => ({ from, to: hover.unit, weight }))
            : gap.weights.map((row, to) => ({ from: hover.unit, to, weight: row[hover.unit] }));
          const peak = Math.max(...list.map((e) => Math.abs(e.weight)), 1e-9);
          list.forEach((e) => {
            if (Math.abs(e.weight) < EDGE_MIN_MAGNITUDE) return;
            ctx.strokeStyle = paint(c.text, 0.12 + (0.6 * Math.abs(e.weight)) / peak);
            ctx.setLineDash(e.weight < 0 ? [3, 3] : []);
            curve(a.nodes[e.from], b.nodes[e.to], a.radius, b.radius + (b.gauge ? 3 : 0)).stroke();
          });
        });
        ctx.setLineDash([]);
      }

      // Cross-fade route weights at fixed neuron positions; a pulse travels over the lines
      // without erasing them. A pulse denotes a new prediction, even if its route is unchanged.
      const routeEdge = (edge, alpha, upTo, from = 0) => {
        const a = cols[edge.fromLayer], b = cols[edge.toLayer];
        ctx.strokeStyle = paint(c.signal, (0.42 + 0.48 * edge.level) * alpha * breathGlow);
        ctx.lineWidth = (compact ? 1.15 : 1.35) + edge.level * (compact ? 1.05 : 1.55);
        ctx.setLineDash(!compact && edge.weight < 0 ? [4, 3] : []);
        const path = curve(a.nodes[edge.from], b.nodes[edge.to], a.radius, b.radius + (b.gauge ? 3 : 0));
        path.stroke(upTo, from);
        return path;
      };
      const pulsing = (lane) => !!clock.pulse?.lanes.has(lane);
      const sparks = [], arrivals = new Map();
      const litNodes = new Map(), paths = routeFrame(now);
      paths.forEach(p => p.edges.forEach(e => {
        const light = Math.min(layerLight(e.fromLayer, now), layerLight(e.toLayer, now));
        const reveal = pulsing(p.lane) && pulse != null ? ease((pulse - e.fromLayer * HOP_MS) / HOP_MS) : 0;
        // Draw separate travelled/untravelled pieces, so settling never removes a double stroke.
        routeEdge(e, e.opacity * layerIn(e.toLayer) * light, 1, reveal);
        if (reveal > 0) routeEdge(e, e.opacity * layerIn(e.toLayer) * layerLight(e.fromLayer, now), reveal);
        for (const key of [e.fromLayer + ':' + e.from, e.toLayer + ':' + e.to]) litNodes.set(key, Math.max(litNodes.get(key) || 0, e.opacity));
      }));
      paths.forEach((p) => p.edges.forEach((e) => {
        if (!pulsing(p.lane)) return;
        if (waiting) return;
        const t = (pulse - e.fromLayer * HOP_MS) / HOP_MS;
        if (t <= 0) return;
        const a = cols[e.fromLayer], b = cols[e.toLayer];
        const path = curve(a.nodes[e.from], b.nodes[e.to], a.radius, b.radius + (b.gauge ? 3 : 0));
        if (t < 1 && e.opacity > 0.15) {
          const head = ease(t);
          const tail = Math.max(0, head - 0.22);
          sparks.push({ pt: path.at(head), path, tail, head, alpha: Math.sin(Math.PI * clamp(t, 0, 1)) * e.opacity });
        }
        arrivals.set(e.toLayer + ":" + e.to, pulse - (e.fromLayer + 1) * HOP_MS);
        if (!arrivals.has(e.fromLayer + ":" + e.from)) arrivals.set(e.fromLayer + ":" + e.from, pulse - e.fromLayer * HOP_MS);
      }));
      ctx.setLineDash([]);

      // Neurons with gentle breathing aura.
      cols.forEach((col, i) => {
        const fade = layerIn(i);
        if (fade <= 0) return;
        col.nodes.forEach((node, unit) => {
          const light = layerLight(i, now), lit = (litNodes.get(i + ':' + unit) || 0) * light;
          const value = strength(i, unit, now);
          const hovered = hover && hover.layer === i && hover.unit === unit;
          if (col.gauge) {
            if (!reduced.matches && lit > 0.1) {
              ctx.beginPath();
              ctx.arc(node.x, node.y, col.radius + 3.2 + 2.6 * breath, 0, Math.PI * 2);
              ctx.strokeStyle = paint(c.signal, (0.10 + 0.14 * breath) * lit * fade);
              ctx.lineWidth = 1.4;
              ctx.stroke();
            }
            return drawGauge(node, col.radius, view.heads[unit], lit, fade * (.25 + .75 * light), hovered, c);
          }
          const tone = c.ink.map((v, k) => v + (c.signal[k] - v) * lit);
          if (!reduced.matches && lit > 0.15) {
            ctx.beginPath();
            ctx.arc(node.x, node.y, col.radius + 1.8 + 1.8 * breath, 0, Math.PI * 2);
            ctx.fillStyle = paint(c.signal, (0.06 + 0.10 * breath) * lit * fade);
            ctx.fill();
          }
          ctx.beginPath();
          ctx.arc(node.x, node.y, col.radius, 0, Math.PI * 2);
          ctx.fillStyle = paint(tone, (value == null ? 0 : .08 + .22 * lit + (.84 - .14 * lit) * value) * fade * (.35 + .65 * light) * breathGlow);
          ctx.fill();
          ctx.strokeStyle = hovered ? paint(c.text, 0.95) : paint(tone, (.46 + .49 * lit) * fade);
          ctx.lineWidth = hovered ? 1.6 : 1 + .3 * lit;
          ctx.stroke();
        });
      });

      // Soft breathing arrival ripples and travelling light ribbons through every layer.
      arrivals.forEach((age, key) => {
        if (age < 0 || age > FLASH_MS) return;
        const [layer, unit] = key.split(":").map(Number), node = cols[layer].nodes[unit], q = age / FLASH_MS;
        ctx.beginPath();
        ctx.arc(node.x, node.y, cols[layer].radius + 2 + 7.5 * ease(q), 0, Math.PI * 2);
        ctx.strokeStyle = paint(c.signal, 0.52 * Math.sin(Math.PI * (1 - q * 0.85)) * (1 - q));
        ctx.lineWidth = 1.3;
        ctx.stroke();
      });
      sparks.forEach(({ pt: [x, y], path, tail, head, alpha }) => {
        ctx.save();
        ctx.setLineDash([]);
        ctx.strokeStyle = paint(c.signal, 0.42 * alpha);
        ctx.lineWidth = compact ? 2.4 : 3.2;
        path.stroke(head, tail);
        ctx.restore();
        ctx.beginPath();
        ctx.arc(x, y, compact ? 5.2 : 7.0, 0, Math.PI * 2);
        ctx.fillStyle = paint(c.signal, 0.20 * alpha);
        ctx.fill();
        ctx.beginPath();
        ctx.arc(x, y, compact ? 2.0 : 2.6, 0, Math.PI * 2);
        ctx.fillStyle = paint(c.text, 0.92 * alpha);
        ctx.fill();
      });
      ctx.globalAlpha = 1;
      syncOverlay(w, h);
    }

    // One risk read-out: ring = calibrated score of 0..100 %, tick = alarm threshold when one exists.
    function drawGauge(node, r, head, lit, fade, hovered, c) {
      const score = clamp(Number(head?.score) || 0, 0, 1),
        threshold = Number(head?.threshold),
        alarm = !!head?.alarm,
        start = -Math.PI / 2,
        width = compact ? 2 : 2.6;
      if (alarm) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
        ctx.fillStyle = paint(c.signal, 0.2 * fade);
        ctx.fill();
      }
      ctx.beginPath();
      ctx.arc(node.x, node.y, r, 0, Math.PI * 2);
      ctx.strokeStyle = hovered ? paint(c.text, 0.9) : paint(c.ink, 0.42 * fade);
      ctx.lineWidth = width;
      ctx.stroke();
      if (score > 0.002) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, r, start, start + Math.PI * 2 * score);
        ctx.strokeStyle = paint(c.signal, fade);
        ctx.stroke();
      }
      if (!compact && threshold > 0 && threshold <= 1) {
        const a = start + Math.PI * 2 * threshold;
        ctx.beginPath();
        ctx.moveTo(node.x + Math.cos(a) * (r - 3.5), node.y + Math.sin(a) * (r - 3.5));
        ctx.lineTo(node.x + Math.cos(a) * (r + 3.5), node.y + Math.sin(a) * (r + 3.5));
        ctx.strokeStyle = paint(c.text, 0.8 * fade);
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(node.x, node.y, r * 0.36, 0, Math.PI * 2);
      ctx.fillStyle = alarm || lit ? paint(c.signal, fade) : paint(c.ink, 0.78 * fade);
      ctx.fill();
    }

    // No model: the sampled inputs exist, the network does not. No neurons are invented.
    function drawPending(w, h, c) {
      const top = compact ? 42 : 54, bottom = h - (compact ? 10 : 16), x = compact ? 26 : 44, count = view.graph.layers[0].units;
      ctx.strokeStyle = paint(c.ink, 0.42);
      ctx.lineWidth = 1;
      for (let i = 0; i < count; i++) {
        ctx.beginPath();
        ctx.arc(x, top + ((i + 0.5) * (bottom - top)) / count, compact ? 1.6 : 2.6, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.setLineDash([2, 4]);
      ctx.strokeStyle = paint(c.strong, 0.8);
      const mid = (top + bottom) / 2, reach = w * 0.34 - 6;
      [0.18, 0.5, 0.82].forEach((f) => {
        const y = top + (bottom - top) * f;
        ctx.beginPath();
        ctx.moveTo(x + 8, y);
        ctx.bezierCurveTo((x + reach) / 2, y, (x + reach) / 2, mid, reach, mid);
        ctx.stroke();
      });
      ctx.setLineDash([]);
    }

    // Captions and read-outs are real text; rebuilt only when their content or position changes.
    function syncOverlay(w, h) {
      const key = [w, h, stamp, connected, P2.lang(), view.graph.layers.map((l) => l.units), connected || emptyText()].join("|");
      if (key === overlayKey) return;
      overlayKey = key;
      overlay.replaceChildren();
      overlay.dataset.view = compact ? "compact" : "detail";
      overlay.dataset.heads = String(view.heads.length);
      overlay.dataset.state = connected ? "ready" : "waiting";
      const el = (tag, cls, text) => {
        const node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text != null) node.textContent = text;
        return node;
      };
      if(!connected&&document.documentElement.dataset.fieldLive==="true")return void overlay.append(el("div","nn-empty",emptyText()));
      const layers = view.graph.layers, edge = compact ? 30 : 44;
      layers.forEach((l, i) => {
        const x = geometry ? geometry.columns[i].x : [edge, w * 0.5, w - edge - 8][i] ?? w / 2;
        const en = LAYER_EN[l.name] || l.name;
        const caption = el("div", "nn-cap", P2.lang() === "en" ? (compact && LAYER_SHORT_EN[en]) || en : (compact && LAYER_SHORT[l.name]) || l.name);
        caption.style.left = clamp(x, edge, w - edge) + "px";
        const group = grouped() && i < layers.length - 1 ? l.groups[0] : null,
          shown = group ? group.units : l.units,
          total = group ? group.total_units : l.total_units || l.units;
        caption.append(el("span", "", !l.units ? P2.say("待接入", "pending")
          : grouped() && i === layers.length - 1 ? String(shown)
          : total > shown ? `${shown} / ${total}` : String(shown)));
        if (grouped() && i === layers.length - 1) caption.title = P2.say("三路风险网络各 1 个输出节点", "One output node per risk network");
        if (total > shown) caption.title = P2.say(`固定显示 ${shown} 个抽样节点，实际 ${total} 个；高亮为所示节点中的主要贡献路径`, `${shown} fixed sampled of ${total} units; highlights trace contributions within the displayed sample`);
        overlay.append(caption);
      });
      if (!connected) return void overlay.append(el("div", "nn-empty", emptyText()));
      const out = geometry.columns.at(-1);
      view.heads.forEach((head, i) => {
        const node = out.nodes[i];
        if (!node) return;
        const score = Number(head.score), threshold = Number(head.threshold);
        const label = el("div", "nn-head");
        label.dataset.task = head.task;
        label.title = headName(head, true);
        label.dataset.alarm = String(!!head.alarm);
        label.style.left = node.x + out.radius + (compact ? 7 : 12) + "px";
        label.style.top = node.y + "px";
        label.append(el("b", "", headName(head, !compact)),
          el("strong", "", !Number.isFinite(score) ? "—" : head.unit === "score" ? clamp(score, 0, 1).toFixed(3) : P2Display.percent(clamp(score, 0, 1))));
        // An uncalibrated head is printed as a score; only calibrated risks read as percentages.
        const limit = head.unit === "score" ? threshold.toFixed(2) : P2Display.percent(threshold);
        if (!compact) label.append(el("small", "", head.alarm ? P2.say("预警", "Alert")
          : threshold > 0 && threshold <= 1 ? P2.say(`阈值 ${limit}`, `Threshold ${limit}`)
          : P2.say("未设阈值", "No threshold")));
        overlay.append(label);
      });
    }

    canvas.addEventListener("pointermove", (event) => {
      const rect = canvas.getBoundingClientRect(), x = event.clientX - rect.left, y = event.clientY - rect.top;
      let hit = null;
      geometry?.columns.forEach((col, layer) => col.nodes.forEach((n, unit) => {
        if (Math.hypot(n.x - x, n.y - y) < Math.max(8, col.radius + 3)) hit = { layer, unit };
      }));
      if (hit?.layer === view.hover?.layer && hit?.unit === view.hover?.unit) return;
      view.hover = hit;
      if (hit) {
        const l = view.graph.layers[hit.layer], head = geometry.columns[hit.layer].gauge ? view.heads[hit.unit] : null,
          group = l.groups?.find((g) => hit.unit >= g.start && hit.unit < g.start + g.units),
          value = Number(view.raw[hit.layer]?.[hit.unit]);
        canvas.title = head
          ? `${headName(head, true)} ${head.unit === "score" ? clamp(Number(head.score) || 0, 0, 1).toFixed(4) : P2Display.percent(clamp(Number(head.score) || 0, 0, 1))}`
          : (group ? (P2.lang() === "en" ? TASK_EN[group.task] || group.task : group.label) + " · " : "") + (hit.layer === 0 && l.labels?.[hit.unit] && Number.isNaN(Number(l.labels[hit.unit]))
            ? l.labels[hit.unit]
            : `${P2.lang() === "en" ? LAYER_EN[l.name] || l.name : l.name} · ${P2.say("神经元", "Neuron")} ${(l.unit_indices?.[hit.unit] ?? hit.unit) + 1}`) +
            ` · ${P2.say("激活", "Activation")} ${Number.isFinite(value) ? value.toFixed(4) : "—"}`;
      } else canvas.removeAttribute("title");
      render();
    });
    canvas.addEventListener("pointerleave", () => {
      view.hover = null;
      canvas.removeAttribute("title");
      render();
    });

    const visible = () => P2.active() && canvas.getClientRects().length > 0;
    let pendingFull = null;
    function pulseEnd() {
      const hops = Math.max(1, view.graph.layers.length - 1);
      return clock.pulse ? clock.pulse.start + RESET_MS + hops * HOP_MS + Math.max(FLASH_MS, LIGHT_RISE_MS) : 0;
    }
    function busyUntil() {
      const hops = Math.max(1, view.graph.layers.length - 1);
      return Math.max(
        clock.intro == null ? 0 : clock.intro + view.graph.layers.length * INTRO_STEP_MS + INTRO_FADE_MS,
        clock.tween == null ? 0 : clock.tween + RESET_MS + hops * HOP_MS + TWEEN_MS,
        clock.routeFade == null ? 0 : clock.routeFade + ROUTE_FADE_MS,
        pulseEnd(),
      );
    }
    function settle() {
      clock.intro = clock.tween = clock.pulse = clock.routeFade = null;
      view.old = null;
    }
    function render() {
      if (visible()) draw(performance.now());
    }
    function animate(now) {
      frame = 0;
      if (!visible() || reduced.matches || !connected) {
        settle();
        pendingFull = null;
        return render();
      }
      if (now >= busyUntil()) {
        settle();
        if (pendingFull && now >= (clock.lastWaveEnd || 0) + WAVE_GAP_MS) {
          const queued = pendingFull;
          pendingFull = null;
          api.set(queued, true);
          return;
        }
        if (!clock.lastWaveEnd) clock.lastWaveEnd = now;
      }
      draw(now);
      // Keep gentle ambient breathing loop alive while connected and visible
      frame = requestAnimationFrame(animate);
    }
    function play(lanes, now, delay = 0, from = null) {
      clock.lastWaveEnd = 0;
      clock.pulse = { start: now + delay, lanes, from: from || view.graph.layers.map(() => REST_LIGHT) };
      pulses++;
    }
    reduced.addEventListener('change', () => { if (reduced.matches) { cancelAnimationFrame(frame);frame=0;settle();pendingFull=null;render(); } });
    const api = {
      set(full, fromQueue = false) {
        const next = full?.prediction_id ?? full?.sample_id ?? null, now = performance.now();
        const capacity = full ? this.capacity(full) : null;
        const fresh = stamp !== next || connected !== !!full;
        // Polling may return the same prediction twice. Keep its in-flight animation intact.
        if (!fresh && capacity === sampleCapacity) { if (!frame && connected && !reduced.matches && visible()) frame = requestAnimationFrame(animate); else render(); return; }
        const key = full ? JSON.stringify([full.topology, full.tasks, full.graph]) : null;
        const sameModel = connected && key === modelKey && capacity === sampleCapacity;
        // Never abort an in-flight propagation wave mid-journey: queue the latest prediction
        // so the current wave glides all the way to the output gauges and breathes naturally!
        if (sameModel && !fromQueue && !reduced.matches && visible() && (now < busyUntil() || (clock.lastWaveEnd && now < clock.lastWaveEnd + WAVE_GAP_MS))) {
          pendingFull = full;
          if (full?.heads) view.heads = full.heads;
          if (!frame) frame = requestAnimationFrame(animate);
          return;
        }
        pendingFull = null;
        const pick = full ? select(full, capacity, compact ? 2 : 3) : null, payload = pick?.payload;
        const previous = sameModel ? routeFrame(now) : null;
        const lights = sameModel ? view.graph.layers.map((_, i) => layerLight(i, now)) : null;
        const strengths = sameModel ? view.to.map((layer, i) => layer.map((_, u) => strength(i, u, now))) : null;
        cancelAnimationFrame(frame); frame = 0;
        settle();
        connected = !!payload; stamp = next; modelKey = key; sampleCapacity = capacity;
        view.graph = payload?.graph || pendingGraph;
        view.heads = payload?.heads || [];
        view.hover = null; canvas.removeAttribute('title');
        if (!connected) {
          Object.assign(view, { raw: [], to: [], from: [], web: [], paths: [] });
        } else {
          const raw = view.graph.layers.map(l => payload.activation_layers.find(a => a.name === l.name)?.values || []);
          view.raw = raw;
          view.to = raw.map(values => {
            const peak = Math.max(1, ...values.map(v => Math.abs(Number(v) || 0)));
            return values.map(v => Math.abs(Number(v) || 0) / peak);
          });
          view.from = strengths || view.to;
          if (!sameModel) view.web = web();
          view.paths = pick.routes;
          if (fresh && !reduced.matches && visible()) {
            if (!sameModel) {
              clock.intro = now;
              play(new Set(view.paths.map(p => p.lane)), now, INTRO_PULSE_DELAY_MS);
            } else {
              clock.tween = now;
              view.old = previous;
              clock.routeFade = now;
              play(new Set(view.paths.map(p => p.lane)), now, 0, lights);
            }
          }
        }
        render();
        if (connected && !reduced.matches && visible()) frame = requestAnimationFrame(animate);
      },
      // Entrance for a surface that has just become visible (the detail dialog).
      enter() {
        if (!connected || reduced.matches) return render();
        const now = performance.now();
        settle();
        clock.intro = now;
        play(new Set(view.paths.map((p) => p.lane)), now, INTRO_PULSE_DELAY_MS);
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(animate);
      },
      // Sampled neurons per layer that fit: within one lane for independent networks.
      capacity(payload) {
        const lanes = payload?.graph?.layers.every((l) => l.groups?.length) ? payload.graph.layers[0].groups.length : 0;
        if (!lanes) return compact ? 12 : 28;
        if (!compact) return 10;
        const laneH = (canvas.getBoundingClientRect().height - 44) / lanes;
        return clamp(Math.floor((laneH - 12) / 8), 3, 7);
      },
      render,
      debug: () => ({
        connected,
        animated: !!frame,
        predictionId: stamp,
        waveStarts: pulses,
        routeTransition: clock.routeFade != null && performance.now() < clock.routeFade + ROUTE_FADE_MS,
        heads: view.heads.map((h) => ({ ...h })),
        layers: view.graph.layers.map((l) => ({ name: l.name, units: l.units, unit_indices: l.unit_indices })),
        edges: view.graph.connections.length,
        routes: view.paths.map((p) => p.signature),
        routeEdges: routeFrame(performance.now()).map(p => p.edges),
        layerLights: view.graph.layers.map((_, i) => layerLight(i, performance.now())),
        nodes: geometry?.columns.map(c => c.nodes.map(n => ({x:n.x,y:n.y}))) || [],
        outputs: geometry?.columns.at(-1).nodes.map((n) => ({ x: Math.round(n.x), y: Math.round(n.y) })) || [],
      }),
    };
    return api;
  }
  const main = createRenderer("networkCanvas", "neuralOverlay", true),
    detail = createRenderer("networkDetailCanvas", "networkOverlay", false);
  const modal = document.getElementById("networkModal");
  function valid(p) {
    return (
      p?.model_type === "neural_network" &&
      p.real_neuron_activations_available === true &&
      [9, 21, 28].includes(p.input_parameter_count) &&
      Array.isArray(p.graph?.layers) &&
      p.graph.layers.length > 1 &&
      p.graph.layers.every((l) => Number.isInteger(l.units) && l.units > 0) &&
      Array.isArray(p.graph.connections) &&
      p.graph.connections.every(
        (e) =>
          Number.isInteger(e.from) &&
          Number.isInteger(e.to) &&
          p.graph.layers[e.from] &&
          p.graph.layers[e.to] &&
          e.weights?.length === p.graph.layers[e.to].units &&
          e.weights.every(
            (row) => row.length === p.graph.layers[e.from].units && row.every(Number.isFinite),
          ),
      ) &&
      p.graph.layers.every((l) => {
        const a = p.activation_layers?.find((a) => a.name === l.name);
        return a?.values?.length === l.units && a.values.every(Number.isFinite);
      })
    );
  }
  let inputContext = null;
  function inputSparks(context) {
    if (context) inputContext = context;
    const host = document.getElementById("networkInputs");
    if (!host || !modal.open) return;
    const instrument = window.P2RealtimeInputs;
    const sample = instrument?.getSample();
    const useInstrument = instrument && inputContext?.data_source !== "simulated";
    const fields = useInstrument ? instrument.fields() : P2.data?.fields || [];
    const inputs = useInstrument ? sample?.inputs || {} : inputContext?.inputs || {};
    const history = useInstrument ? sample?.window.rows || [] : inputContext?.window || [];
    if (!host) return;
    host.dataset.channels = fields.length;
    host.setAttribute(
      "aria-label",
      P2.say(
        `${fields.length} 项输入及最近曲线`,
        `${fields.length} input channels and recent curves`,
      ),
    );
    host.replaceChildren();
    for (const f of fields) {
      const row = document.createElement("div");
      row.className = "network-feature-label";
      const spark = document.createElement("canvas");
      spark.className = "network-feature-spark";
      spark.width = 180;
      spark.height = 32;
      const name = document.createElement("span");
      name.className = "network-feature-name";
      name.textContent = f.label || P2.field(f.key);
      row.title =
        (f.name || P2.field(f.key)) +
        " · " +
        String(inputs[f.key] ?? "—") +
        " " +
        (f.unit || "") +
        (sample ? `\n${sample.timestamp}\n${sample.source.name}` : "");
      row.dataset.parameter = f.key;
      const value = document.createElement("span");
      value.className = "network-feature-value";
      value.textContent = (f.type === "number" || typeof inputs[f.key] === "number") ? P2.fmt(inputs[f.key]) : P2.state(inputs[f.key]) || "—";
      const node = document.createElement("i");
      node.className = "network-input-node";
      row.append(name, spark, value, node);
      host.append(row);
      const raw = history.map((x) => x[f.key]);
      const categories = [...new Set(raw)];
      const values = raw.map((v) =>
        (f.type === "number" || typeof inputs[f.key] === "number") ? (Number.isFinite(v) ? v : null) : categories.indexOf(v),
      );
      const finite = values.filter(Number.isFinite);
      const ctx = spark.getContext("2d"),
        lo = finite.length ? Math.min(...finite) : 0,
        hi = finite.length ? Math.max(...finite) : 0,
        y = (v) => 27 - ((v - lo) / (hi - lo || 1)) * 22;
      ctx.strokeStyle = P2.color("--accent");
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      let penDown = false;
      values.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          penDown = false;
          return;
        }
        const x = 3 + (i / Math.max(1, values.length - 1)) * 174;
        const gap =
          i > 0 && Date.parse(history[i].timestamp) - Date.parse(history[i - 1].timestamp) > 1000;
        if (!penDown || gap) ctx.moveTo(x, y(v));
        else {
          if (f.type && f.type !== "number") ctx.lineTo(x, y(values[i - 1]));
          ctx.lineTo(x, y(v));
        }
        penDown = true;
      });
      ctx.stroke();
      spark.dataset.samples = finite.length;
      spark.dataset.parameter = f.key;
    }
  }
  let shown = null;
  function update(payload, context) {
    const p = (shown = valid(payload) ? payload : null);
    main.set(p);
    detail.set(p);
    inputSparks(context);
    document.getElementById("neuronStatus").textContent = p ? P2.say("真实激活", "Live") : P2.say("待接入", "Pending");
  }
  document.getElementById("networkZoomBtn").onclick = () => {
    modal.showModal();
    inputSparks();
    detail.enter();
    document.getElementById("networkModalClose").focus();
  };
  document.getElementById("networkModalClose").onclick = () => modal.close();
  modal.addEventListener("close", () => document.getElementById("networkZoomBtn").focus());
  // The number of neurons that fit depends on the size, so a resize samples the same prediction again.
  addEventListener("resize", () => {
    main.set(shown);
    detail.set(shown);
  });
  window.P2NeuralView = {
    update,
    refreshInputs: () => {
      inputSparks();
    },
    render: () => {
      main.render();
      detail.render();
    },
    getState: main.debug,
  };
  update(null);
})();
