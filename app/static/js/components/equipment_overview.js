/* Patch values in place: live updates never replace focused equipment controls. */
(() => {
  "use strict";
  function trendRows(snapshot, kind) {
    const instrument = snapshot?.instrument;
    const replay = ["recorded_replay", "kepware_live"].includes(snapshot?.data_source);
    if ((!replay && snapshot?.data_source !== "simulated") || instrument?.seq !== snapshot?.seq)
      return [];
    const rows = instrument?.window?.rows;
    if (!Array.isArray(rows) || !rows.length) return [];
    // Recorded rows carry their wall-clock second, not a sample number or a channel flag.
    if (replay ? rows.at(-1).timestamp !== instrument.timestamp : rows.at(-1).seq !== snapshot.seq)
      return [];
    return rows.slice(-60).map((row) => {
      const channel = replay
        ? P2EquipmentState.feedingChannel(row)
        : row.active_channels?.["Feedrate"] ?? P2EquipmentState.feedingChannel(row);
      const value =
        kind === "voltage"
          ? row.Voltage
          : [1, 2].includes(channel)
            ? row[`Feedrate_${channel}`]
            : null;
      return {
        seq: replay ? Date.parse(row.timestamp) / 1000 : row.seq,
        timestamp: String(row.timestamp || ""),
        value: Number.isFinite(value) ? value : null,
      };
    });
  }
  window.P2EquipmentTrend = { rows: trendRows };
  function mount(root, { open }) {
    const $ = (id) => root.querySelector(`#${id}`);
    let selected = P2EquipmentState.devices[0].id,
      current = null,
      lastState = {},
      lastLang = "zh",
      trendKind = "voltage",
      sparkSeq = "";
    const text = (id, value) => {
      const node = $(id),
        next = String(value ?? "—");
      if (node.textContent !== next) node.textContent = next;
    };
    root.querySelectorAll("[data-equipment-action]").forEach((button) => {
      button.addEventListener("click", () =>
        open(button.dataset.equipmentAction, selected, button),
      );
    });
    root.querySelectorAll("[data-device]").forEach((button) =>
      button.addEventListener("click", () => {
        selected = button.dataset.device;
        render(lastState, lastLang);
        dispatchEvent(new CustomEvent("phase2:equipment-selection", { detail: selected }));
      }),
    );
    $("equipmentAsk").onclick = () => window.P2John?.open($("equipmentAsk"));
    $("equipmentPlan").onclick = () => window.P2Maintenance?.add(selected);
    const shadowLabels = {
      accepted: ["确认跟进", "Accepted"],
      deferred: ["延后观察", "Deferred"],
      dismissed: ["误报忽略", "Dismissed"],
    };
    root.querySelectorAll("[data-shadow-decision]").forEach((btn) => {
      btn.onclick = async () => {
        const decision = btn.dataset.shadowDecision;
        const snap = current?.snapshot;
        const noteEl = $("shadowFeedbackNote");
        const feedAlert = Boolean(snap?.booth2?.feed?.alarm_latched || snap?.booth2?.feed?.alarm_triggered);
        const channel = feedAlert ? "feed" : "voltage";
        const remMin = snap?.booth2?.[channel]?.predicted_remaining_min;
        const hours = Number.isFinite(remMin) ? +(remMin / 60).toFixed(2) : null;
        btn.disabled = true;
        try {
          const r = await fetch("/api/audit/shadow", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Phase2-Request": "1" },
            body: JSON.stringify({
              channel,
              decision,
              cycle_id: snap?.gun_id || snap?.booth2?.cycle_id || "unknown",
              predicted_hours: hours,
              model_version: snap?.booth2?.[channel]?.model_version || lastState?.config?.model?.name || "unconfigured",
            }),
          });
          if (!r.ok) throw Error("HTTP " + r.status);
          const data = await r.json();
          const say = (zh, en) => (lastLang === "en" ? en : zh);
          const lbl = say(...(shadowLabels[decision] || [decision, decision]));
          if (noteEl) noteEl.textContent = say(`已记录 · ${lbl}（累计 ${data.summary.shadow_total} 条）`, `Logged · ${lbl} (${data.summary.shadow_total} total)`);
        } catch {
          if (noteEl) noteEl.textContent = lastLang === "en" ? "Save failed" : "记录失败";
        } finally {
          btn.disabled = false;
        }
      };
    });
    root.querySelectorAll("[data-trend-key]").forEach((button) => {
      button.onclick = () => {
        trendKind = button.dataset.trendKey;
        drawTrend();
      };
    });
    const evidence = root.querySelector(".equipment-evidence");
    const evidenceTabs = [...root.querySelectorAll("[data-evidence-pane]")];
    function showEvidence(pane) {
      evidence.dataset.pane = pane;
      evidenceTabs.forEach((button) => {
        const active = button.dataset.evidencePane === pane;
        button.setAttribute("aria-selected", String(active));
        button.tabIndex = active ? 0 : -1;
      });
      drawTrend();
    }
    evidenceTabs.forEach((button) => {
      button.onclick = () => showEvidence(button.dataset.evidencePane);
      button.onkeydown = (event) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
        event.preventDefault();
        const next =
          event.key === "Home"
            ? evidenceTabs[0]
            : event.key === "End"
              ? evidenceTabs[1]
              : evidenceTabs.find((b) => b !== button);
        next.click();
        next.focus();
      };
    });
    // Read-out under the pointer: the nearest sample, its value and time.
    let trendProbe = null, trendTouch = false,
      trendAt = null;
    function probeTrend() {
      const svg = $("equipmentTrendSvg");
      svg.querySelector(".trend-probe")?.remove();
      if (trendAt === null || !trendProbe?.points.length) return;
      const box = svg.getBoundingClientRect(),
        at = (trendAt - box.left) * (svg.viewBox.baseVal.width / box.width);
      const [px, py, row] = trendProbe.points.reduce((a, b) => (Math.abs(b[0] - at) < Math.abs(a[0] - at) ? b : a));
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", "trend-probe");
      const side = px > (trendProbe.left + trendProbe.right) / 2 ? "end" : "start";
      g.innerHTML = `<line x1="${px}" x2="${px}" y1="${trendProbe.top}" y2="${trendProbe.bottom}"/><circle cx="${px}" cy="${py}" r="4.5"/><text x="${Math.max(trendProbe.left + 34, px + (side === "end" ? -8 : 8))}" y="13" text-anchor="${side}"></text>`;
      g.lastChild.textContent = trendProbe.label(row);
      svg.append(g);
    }
    const trendSvg = $("equipmentTrendSvg");
    trendSvg.tabIndex = 0;
    trendSvg.addEventListener("pointerdown", event => { trendTouch=event.pointerType!=="mouse";trendAt=event.clientX;probeTrend(); });
    trendSvg.addEventListener("pointermove", event => { if(event.pointerType==="mouse"||event.buttons){trendAt=event.clientX;probeTrend();} });
    trendSvg.addEventListener("pointerleave", () => { if(!trendTouch){trendAt=null;probeTrend();} });
    trendSvg.addEventListener("keydown", event => {
      if(event.key==='Escape'){trendAt=null;probeTrend();return;}
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key)||!trendProbe?.points.length)return;
      event.preventDefault();const points=trendProbe.points,box=trendSvg.getBoundingClientRect(),scale=box.width/trendSvg.viewBox.baseVal.width;
      let i=trendAt==null?points.length-1:points.reduce((best,p,n)=>Math.abs(box.left+p[0]*scale-trendAt)<Math.abs(box.left+points[best][0]*scale-trendAt)?n:best,0);
      i=event.key==='Home'?0:event.key==='End'?points.length-1:Math.max(0,Math.min(points.length-1,i+(event.key==='ArrowLeft'?-1:1)));
      trendAt=box.left+points[i][0]*scale;probeTrend();
    });
    function drawTrend() {
      if (!current) return;
      const say = (zh, en) => (lastLang === "en" ? en : zh);
      const svg = $("equipmentTrendSvg"),
        plot = svg.parentElement;
      const rows = trendRows(current.snapshot, trendKind);
      const valid = rows.filter((row) => row.value !== null && Number.isFinite(row.seq));
      const width = Math.max(260, plot.clientWidth),
        height = Math.max(130, plot.clientHeight);
      const unit = trendKind === "voltage" ? "V" : "g/min";
      const name =
        trendKind === "voltage"
          ? say("电压", "Voltage")
          : say("送粉速率", "Feed rate");
      root
        .querySelectorAll("[data-trend-key]")
        .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.trendKey === trendKind)));
      text(
        "equipmentTrendWindow",
        rows.length
          ? say("近 60 秒", "Last 60 s")
          : say("等待数据接入", "Awaiting data source"),
      );
      if (current.stale)
        text("equipmentTrendWindow", say("最后有效采样 · 已暂停", "Last verified sample · paused"));
      svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
      svg.setAttribute(
        "aria-label",
        name +
          " · " +
          (valid.length
            ? `${valid.length} ${
                (current.replay || current.fieldLive)
                  ? say("个实测采样点", "recorded samples")
                  : say("个模拟采样点", "simulated samples")
              }`
            : say("暂无数据", "No data")),
      );
      svg.dataset.count = valid.length;
      svg.dataset.last = valid.at(-1)?.value ?? "";
      svg.dataset.kind = trendKind;
      svg.replaceChildren();
      const node = (tag, attrs, content) => {
        const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        if (content !== undefined) el.textContent = content;
        svg.append(el);
        return el;
      };
      const left = trendKind === "voltage" ? 42 : 54,
        right = width - 12,
        top = 24,
        bottom = height - 27;
      const values = valid.map((row) => row.value);
      const min = values.length ? Math.min(...values) : 0,
        max = values.length ? Math.max(...values) : 1;
      const span = Math.max(max - min, Math.abs(max) * 0.02, 0.1),
        padding = span * 0.15;
      const raw = (span + 2 * padding) / 3,
        magnitude = 10 ** Math.floor(Math.log10(raw));
      const step = [1, 2, 5, 10].find((n) => n * magnitude >= raw) * magnitude;
      const middle = (min + max) / 2;
      const low = Math.floor((middle - span / 2 - padding) / step) * step,
        high = Math.ceil((middle + span / 2 + padding) / step) * step;
      const y = (value) => bottom - ((value - low) / (high - low)) * (bottom - top);
      const format = (value) =>
        value.toLocaleString(lastLang === "en" ? "en-US" : "zh-CN", {
          maximumFractionDigits: Math.min(4,Math.max(0,-Math.floor(Math.log10(step)))),
        });
      node("text", { x: left, y: 12, class: "trend-axis" }, unit);
      for (let i = 0; i <= Math.round((high - low) / step); i++) {
        const value = low + i * step,
          at = y(value);
        node("line", { x1: left, y1: at, x2: right, y2: at, class: "trend-grid" });
        if (valid.length)
          node(
            "text",
            { x: left - 10, y: at + 4, "text-anchor": "end", class: "trend-axis" },
            format(value),
          );
      }
      trendProbe = null;
      $("equipmentTrendEmpty").hidden = valid.length > 0;
      text("equipmentTrendEmpty", say("暂无采样数据", "No samples available"));
      if (!valid.length) return;
      const first = rows[0],
        last = rows.at(-1);
      const x = (seq) =>
        left + ((seq - first.seq) / Math.max(1, last.seq - first.seq)) * (right - left);
      let path = "",
        previous = null;
      const runs = [];
      for (const row of rows) {
        if (row.value === null || !Number.isFinite(row.seq)) {
          previous = null;
          continue;
        }
        const joined = previous !== null && row.seq === previous + 1;
        if (!joined) runs.push([]);
        runs.at(-1).push([x(row.seq), y(row.value), row]);
        path += `${joined ? "L" : "M"}${x(row.seq).toFixed(2)},${y(row.value).toFixed(2)} `;
        previous = row.seq;
      }
      // The line fades down to the axis; a gap in the samples is a gap in the area too.
      node("defs", {}).innerHTML =
        '<linearGradient id="equipmentTrendFade" x1="0" y1="0" x2="0" y2="1"><stop class="trend-fade-a" offset="0"/><stop class="trend-fade-b" offset="1"/></linearGradient>';
      for (const run of runs.filter((r) => r.length > 1))
        node("path", { class: "trend-area", d: `M${run[0][0].toFixed(2)},${bottom} ${run.map(([px, py]) => `L${px.toFixed(2)},${py.toFixed(2)}`).join(" ")} L${run.at(-1)[0].toFixed(2)},${bottom} Z` });
      trendProbe = { points: runs.flat(), top, bottom, left, right, label: (row) => `${P2Display.number(row.value)} ${unit} · ${P2Display.time(row.timestamp)}` };
      node("path", { d: path, class: "trend-line" });
      const tail = valid.at(-1);
      node("circle", { cx: x(tail.seq), cy: y(tail.value), r: 3, class: "trend-current" });
      probeTrend();
      const stamps = [first, rows[Math.floor((rows.length - 1) / 2)], last].filter((row,index,all)=>all.findIndex(r=>r.seq===row.seq)===index);
      stamps.forEach((row, i) =>
        node(
          "text",
          {
            x: x(row.seq),
            y: height - 5,
            "text-anchor": i === 0 ? "start" : i === stamps.length-1 ? "end" : "middle",
            class: "trend-axis",
          },
          row.timestamp.slice(11, 19),
        ),
      );
      node(
        "title",
        {},
        `${name}: ${format(tail.value)} ${unit}; ${say("范围", "Range")} ${format(min)}–${format(max)} ${unit}`,
      );
    }
    new ResizeObserver(drawTrend).observe($("equipmentTrendSvg").parentElement);
    function render(state, lang) {
      lastState = state;
      lastLang = lang;
      current = P2EquipmentState.project(state, lang, selected);
      const primary = P2EquipmentState.project(state, lang);
      const say = (zh, en) => (lang === "en" ? en : zh);
      const format = (value, decimals = 2) =>
        value === null
          ? "—"
          : value.toLocaleString(lang === "en" ? "en-US" : "zh-CN", {
              minimumFractionDigits: decimals,
              maximumFractionDigits: decimals,
            });
      const life = P2PortalWarning.present(
        current.snapshot,
        lang,
        current.snapshot ? "ready" : state.error ? "error" : "loading",
        state.config,
        state,
      );
      if (!current.device.source)
        Object.assign(life, {
          eta: "—",
          etaUnit: "",
          etaHint: "",
          life: "—",
          lifeUnit: "",
          lifeState: say("不可用", "Unavailable"),
          lifeHint: "",
          lifeLevel: "unknown",
        });
      root.querySelectorAll("[data-device]").forEach((button) => {
        const item = P2EquipmentState.project(state, lang, button.dataset.device);
        button.setAttribute("aria-pressed", String(button.dataset.device === selected));
        button.dataset.state = item.status;
        button.querySelector("[data-station-state]").textContent = item.statusText;
      });
      root.dataset.selectedDevice = selected;
      root.dataset.sampleSeq = current.snapshot?.seq ?? "";
      root.dataset.sessionId = state.sessionId || "";
      root.dataset.modelId = state.modelId || "";
      root.dataset.streamState = current.status;
      const envBadge = state.config?.environment;
      const modelBadge = state.config?.model;
      const envText = envBadge ? (lang === "en" ? envBadge.en : envBadge.zh) : "";
      const modelText = modelBadge ? (lang === "en" ? modelBadge.en : modelBadge.zh) : "";
      const badgeLabel = [envText, modelText].filter(Boolean).join(" · ") || primary.statusText;
      text("systemStatus", primary.stale ? primary.statusText : badgeLabel);
      $("systemStatus").dataset.state = primary.stale ? "error" : envBadge?.live_company ? "ready" : "partial";
      $("systemStatus").hidden = !primary.stale && !envText && !modelText;
      $("equipmentPause").hidden = !primary.stale;
      $("overviewError").hidden = !state.error;
      text(
        "overviewError",
        state.error
          ? (state.snapshot ? say("显示最后一次有效采样。", "Showing the last verified sample.") : say("尚未收到现场读数。", "No live readings received.")) + " " + state.error
          : "",
      );
      text("equipmentCount", primary.totals.equipment);
      text("runningCount", primary.totals.running);
      text("anomalyCount", primary.totals.anomalies);
      $("anomalyCount").dataset.active = primary.totals.anomalies > 0;
      text("missingCount", primary.totals.missing);
      text("equipmentName", current.name);
      text("equipmentCode", current.code);
      $("equipmentCode").hidden = !current.code;
      text("equipmentVoltage", format(current.voltage));
      const liveInputs = current.snapshot?.instrument?.inputs;
      const feedCh = current.device.source && !current.stale ? P2EquipmentState.feedingChannel(liveInputs) : null;
      const feedVal = feedCh ? liveInputs?.[`Feedrate_${feedCh}`] : null;
      text("equipmentPressure", format(Number.isFinite(feedVal) ? feedVal : null));
      text(
        "equipmentPressureChannel",
        feedCh ? say("通道 ", "Ch. ") + feedCh : "—",
      );
      text("equipmentAnomaly", current.anomaly.text);
      $("equipmentAnomalyBlock").dataset.level = current.stale || current.anomaly.active === null
        ? "unknown"
        : current.anomaly.active
          ? "critical"
          : "normal";
      text("equipmentEta", life.eta);
      text("equipmentEtaUnit", life.etaUnit);
      text("equipmentEtaHint", life.etaHint);
      $("equipmentEtaBlock").dataset.level = current.stale ? "unknown" : life.etaLevel;
      text("equipmentLife", life.life);
      document.querySelector('#equipmentLifeBlock h3').textContent = life.lifeLabel || say('电极剩余带电时间', 'Electrode working life');
      document.querySelector('#equipmentEtaBlock h3').textContent = say('距送粉异常时间', 'Time to feed anomaly');
      text("equipmentLifeUnit", life.lifeUnit);
      text("equipmentLifeState", life.lifeState);
      text("equipmentLifeRange", life.lifeHint);
      $("equipmentLifeBlock").dataset.level = current.stale ? "unknown" : life.lifeLevel;
      const aiBtn = $("overviewAiDiagnose");
      if (aiBtn) {
        const vAl = !current.stale && life.lifeLevel === "critical";
        const fAl = !current.stale && life.etaLevel === "critical";
        const anyAl = vAl || fAl;
        aiBtn.dataset.alert = String(anyAl);
        aiBtn.textContent = anyAl ? say("Vega 诊断", "Vega") : say("Vega", "Vega");
        aiBtn.onclick = () => {
          const copilot = window.P2VegaCopilot;
          if (!copilot) return;
          const ch = vAl && fAl ? "both" : vAl ? "voltage" : fAl ? "feed" : "auto";
          const summary = say(
            `总览 · 电极 ${life.life}${life.lifeUnit} · 送粉 ${life.eta}${life.etaUnit}`,
            `Overview · Electrode ${life.life}${life.lifeUnit} · Feed ${life.eta}${life.etaUnit}`
          );
          if (anyAl) copilot.diagnose({ page: "overview", device_id: selected, channel: ch, alert: true, summary });
          else copilot.open({ page: "overview", device_id: selected, channel: ch, alert: false, summary });
        };
      }
      // Both hero tiles carry a symmetrical short trace of the estimates shown in this session.
      const sparkKey = `${selected}:${state.sessionId}:${current.snapshot?.model_id}`;
      if (window.DS && current.snapshot && sparkSeq !== `${sparkKey}:${current.snapshot.seq}`) {
        sparkSeq = `${sparkKey}:${current.snapshot.seq}`;
        if (Number.isFinite(life.numericLife)) DS.spark($("equipmentLifeSpark"), DS.trail(`life:${sparkKey}`, life.numericLife, 36));
        if (Number.isFinite(life.numericEta)) DS.spark($("equipmentEtaSpark"), DS.trail(`eta:${sparkKey}`, life.numericEta, 36));
      }
      if (!current.snapshot || !current.device.source || !Number.isFinite(life.numericLife)) $("equipmentLifeSpark").replaceChildren();
      if (!current.snapshot || !current.device.source || !Number.isFinite(life.numericEta)) $("equipmentEtaSpark").replaceChildren();
      text(
        "equipmentSample",
        String(current.snapshot?.timestamp || "")
          .replace("T", " ")
          .slice(0, 19),
      );
      text(
        "equipmentModel",
        !current.device.source
          ? ""
          : (current.replay || current.fieldLive)
            ? life.modelName ? life.modelName + (life.research ? say(" · 研究", " · research") : say(" · 实验", " · experimental")) : ""
            : current.snapshot?.status === "model_unavailable"
              ? say("代码模拟 · 待模型接入", "Code simulation · awaiting model")
              : state.modelId === "baseline"
                ? "ExtraTrees"
                : "Lifecycle-PLE",
      );
      root.querySelectorAll("[data-equipment-action]").forEach((button) => {
        const kind = button.dataset.equipmentAction;
        button.disabled =
          !current.snapshot ||
          state.controlBusy ||
          current.stale ||
          (kind === "anomaly" && !current.anomaly.active) ||
          (kind === "pressure" && current.pressure === null) ||
          (kind === "voltage" && current.voltage === null);
      });
      $("equipmentAnomalyOpen").hidden = !current.anomaly.active;
      drawTrend();
      $("equipmentPause").disabled = state.controlBusy || (!primary.snapshot && !state.error);
      $("equipmentPause").dataset.state = primary.stale ? "reconnect" : state.playing ? "playing" : "paused";
      text(
        "equipmentPauseLabel",
        primary.stale
          ? say("重新连接", "Reconnect")
          : state.playing
            ? say("暂停", "Pause")
            : say("继续", "Resume"),
      );
    }
    return { render, getSelection: () => selected, getProjection: () => current };
  }
  window.P2EquipmentOverview = { mount };
})();
