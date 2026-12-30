(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const inputView = window.P2RealtimeInputs;
  const modelView = window.P2Real28;
  const say = (zh, en) => P2.say(zh, en);
  const displayStamp = value => value ? new Date(Date.parse(value)+8*3600_000).toISOString().slice(0,19)+'+08:00' : value;
  let historyRows = [], observationStamp = null;
  let readings = [];
  let connected = false;
  let busy = false;
  let pollTimer = 0, closed = false;
  let stream = null, sseBlockedUntil = 0;
  const POLL_MS = 500;
  let initialized = false;
  let inference = {};
  let sample = null;
  let outputTab = "life";
  let selectedModel = sessionStorage.getItem('phase2FieldPageModel') || sessionStorage.getItem('phase2FieldModel') || 'active';
  const boothSelected = () => selectedModel === 'booth2_display';
  function remember() {
    if (boothSelected()) sessionStorage.setItem('phase2FieldPageModel',selectedModel);
    else { sessionStorage.removeItem('phase2FieldPageModel'); sessionStorage.setItem('phase2FieldModel',selectedModel); }
  }
  let config = null;
  let configBusy = false, configError = '', configRetryAt = 0;
  const model = $("modelSelect");
  const source = { id: "plasma2", name: "Kepware · Booth2 / Plasma2" };
  const inferenceStatus = () => {
    if (!initialized) return configError ? say('模型配置暂不可用，正在重试', 'Model configuration unavailable; retrying') : say('正在读取模型配置', 'Loading model configuration');
    const reason = inference.reason || "等待现场采样";
    const en = {
      unpowered: "Equipment not energized",
      offline: "Collector unavailable",
      stalled: "Live sampling has stopped updating",
      model_unavailable: "28-input model package unavailable",
      waiting_samples: "Waiting for fresh current and power samples",
      warming_up: "Collecting a continuous sample window",
      idle: "Outside a confirmed processing period",
      waiting_cycle: "Waiting for a valid gun identifier",
      history_limit: "Waiting for a new observation block",
      error: "Live feature or model evaluation failed",
      connection_error: "Dashboard connection interrupted; retrying",
    }[inference.status] || "Waiting for field samples";
    const seconds = inference.needed;
    return say(reason, en) + (seconds > 0 ? say(` · 还需 ${seconds} 秒`, ` · ${seconds} s remaining`) : "");
  };
  const isLocalMock = () => document.documentElement.dataset.localReplay === "true";
  const msg = () => {
    if (!connected) return say("采集连接暂不可用", "Collector unavailable");
    const envText = config?.environment ? say(config.environment.zh, config.environment.en) : "";
    if (envText) {
      return envText;
    }
    return isLocalMock()
      ? say("本地模拟测试 · 非现场", "Local mock · Not live")
      : say("现场采集已连接", "Collector connected");
  };
  const msgTitle = () => {
    const modelNote = config?.model ? say(config.model.zh, config.model.en) : "";
    return modelNote ? `${source.name} · ${modelNote}` : source.name;
  };

  function labels() {
    document.querySelector(".brand-block h1").textContent = say("实时预测", "Realtime prediction");
    document.querySelector(".parameter-panel h2").textContent = say("现场读数", "Live readings");
    document.querySelector(".center-stage h2").textContent = say("实时推理流程", "Live inference");
    document.querySelector(".output-panel > .panel-head h2").textContent = say("模型输出", "Model outputs");
    if (selectedModel === 'active' || selectedModel === 'plasmasurvnet_v1') document.querySelector(".rul-readout span").textContent = say("预计剩余带电寿命", "Estimated energized life");
    document.querySelector("[data-i18n=windowStageTitle]").textContent = say("现场趋势 · 最近 60 秒", "Live trend · last 60 seconds");
    $("fieldConnection").textContent = msg();
    $("fieldConnection").title = msgTitle();
    const hasOutput = inference.status === 'ok' && connected && initialized;
    const signal=inference.life||inference.electrode;
    $("riskSummary").dataset.tone=hasOutput&&(signal?.alarm_active||Object.values(inference.outputs?.alarm_by_type||{}).some(Boolean))?'alarm':hasOutput&&signal?.above?'watch':'normal';
    $("fieldInferenceState").hidden=hasOutput;
    $("fieldInferenceState").textContent = inferenceStatus() + (connected
      ? say('。条件满足后自动预测。', '. Predictions resume when inputs qualify.')
      : say('。正在等待最新现场数据。', '. Awaiting fresh field data.'));
    if (!hasOutput) {
      $("riskBadge").textContent = say('等待预测','Awaiting prediction');
      $("riskBadge").title = inferenceStatus();
      $("featureSummary").innerHTML = `<div class="field-waiting"><span>${say("有效现场读数", "Valid live readings")}</span><strong>${(connected?readings.filter(f=>Number.isFinite(f.value)&&f.quality==='good').length:0)} / 28</strong><span>${say("特征窗口待就绪", "Feature window pending")}</span></div>`;
      $("neuronStatus").textContent = say("模型已加载 · 等待有效输入", "Model loaded · awaiting valid inputs");
      if (!initialized) $("neuronStatus").textContent = say("等待模型配置", "Waiting for model configuration");
      $("riskSummary").textContent = "—";
      $("alertSummary").textContent = say("暂无预测结果", "No prediction available");
      document.querySelectorAll(".neural-surface .life-idle").forEach(n=>n.textContent=say("预测曲线待生成", "Prediction curve pending"));
      $("completeOutput").textContent = say("暂无预测结果", "No prediction available");
      $("predictionQuick").innerHTML = P2.kv(say("预测状态", "Prediction status"), inferenceStatus());
      for (const id of ["rulValue", "anomalyScore", "nearFailure"]) $(id).textContent = "—";
      P2Display.readout($("rulValue"),"—");
      $("confidence").textContent=selectedModel==='electrode'&&Number.isFinite(config?.electrode?.threshold)?P2.fmt(config.electrode.threshold,2):"—";
    } else {
      const incomplete=(inference.life||inference.electrode)?.cycle_start_confirmed===false;
      $("riskBadge").textContent = incomplete?say('周期不完整 · 实验','Partial cycle · Experimental'):say("现场 · 实验", "Live · Experimental");
      $("riskBadge").title = incomplete?say('未观察到本喷枪安装起点，寿命估计只基于已记录的加工历史','Gun installation was not observed; estimates use only recorded processing history'):'';
    }
    model.disabled = !initialized;
    model.title = say("选择现场推理模型", "Select live inference model");
    for (const button of document.querySelectorAll("[data-inspect], #networkZoomBtn")) {
      button.disabled = !hasOutput;
      button.title = hasOutput ? "" : inferenceStatus();
    }
  }

  function render(inputsChanged = true) {
    window.P2Booth2.draw(boothSelected(),inference,connected);
    if (!readings.length) {
      labels();
      if(!boothSelected()) window.P2ProductionOutputs?.draw(null, inferenceStatus());
      return;
    }
    const now = Date.now();
    const rows = historyRows.map(row => ({...row,timestamp:displayStamp(row.timestamp)}));
    const inputs = Object.fromEntries(readings.map((field) => [field.key, connected&&field.quality==='good' ? field.value : null]));
    const fields = readings.map((field) => ({...field, label: field.name}));
    const instrument = {
      source, data_source: "kepware_live", inputs, fields,
      timestamp: displayStamp(observationStamp), window: { rows },
    };
    if (inputsChanged) inputView.setSample(instrument);
    const available=initialized&&connected&&inference.status==='ok';
    const result={...inference};
    if(!available){
      const waiting={status:connected?(inference.status||'warming_up'):'offline',reason:inference.reason,model_id:selectedModel};
      if(selectedModel==='electrode')result.electrode=waiting;
      else if(selectedModel.startsWith('life'))result.life=waiting;
    }
    sample = {
      ...result, status: initialized ? result.status : 'loading',
      outputs: available ? inference.outputs : null, neural: available ? inference.neural : null,
      inputs, instrument, model_id: selectedModel, model_kind: "real28", data_source: "kepware_live",
      timestamp: inference.timestamp || instrument.timestamp,
    };
    for(const key of ['life','electrode']) if(sample[key]){
      const value=sample[key];sample[key]={...value,origin:displayStamp(value.origin),alarm_at:displayStamp(value.alarm_at),
        origin_age_s:value.origin?Math.max(0,Math.floor((now-Date.parse(value.origin))/1000)):0};
    }
    if (initialized && !boothSelected()) modelView.draw(sample, outputTab);
    if (boothSelected() && config && model.dataset.boothLang!==P2.lang()) {
      modelView.setup(config); model.value=selectedModel; model.dataset.boothLang=P2.lang();
    }
    labels();
    if(!boothSelected()) window.P2ProductionOutputs?.draw(sample, inferenceStatus());
    if (inputsChanged) {
      inputView.render();
      inputView.plot();
      $("inputHealth").textContent = `${Object.values(inputs).filter(Number.isFinite).length} / 28`;
      $("inputHealth").title = msg();
      const byKey = new Map(readings.map((r) => [r.key, r]));
      for (const button of document.querySelectorAll("[data-fields]")) {
        button.title += "\n" + button.dataset.fields.split("|").map((key) => {
          const row = byKey.get(key);
          const age = row?.age_seconds;
          return `${key} · ${age == null ? say("无更新时间", "No update timestamp") : say(`上次通知 ${age} 秒前`, `last notification ${age} s ago`)}`;
        }).join("\n");
      }
    }
  }

  function applyReply(reply, requestedModel) {
    if (requestedModel !== selectedModel) return;
    readings = reply.values;
    connected = reply.connected;
    inference = reply.inference || {};
    historyRows = reply.window?.rows || [];
    observationStamp = reply.window?.timestamp || reply.generated_at;
    if (!connected) {
      if (inference.status !== 'stalled') inference = {status:'offline',reason:'采集服务不可用'};
      historyRows = [];
    }
    render();
  }

  function closeStream() {
    if (stream) {
      stream.close();
      stream = null;
    }
  }

  function openStream() {
    if (closed || document.hidden || window.__haPortalHidden || typeof EventSource === 'undefined' || Date.now() < sseBlockedUntil) {
      return false;
    }
    closeStream();
    clearTimeout(pollTimer);
    const requestedModel = selectedModel;
    const url = '/api/real/stream?model=' + encodeURIComponent(requestedModel) + '&interval=0.5';
    try {
      const es = new EventSource(url);
      stream = es;
      es.addEventListener('snapshot', event => {
        if (stream !== es || closed) return;
        try {
          applyReply(JSON.parse(event.data), requestedModel);
        } catch {}
      });
      es.onerror = () => {
        if (stream !== es) return;
        closeStream();
        sseBlockedUntil = Date.now() + 10000;
        if (!closed) poll();
      };
      return true;
    } catch {
      sseBlockedUntil = Date.now() + 10000;
      return false;
    }
  }

  async function poll() {
    if (busy || closed) return;
    clearTimeout(pollTimer);
    if (document.hidden || window.__haPortalHidden) { closeStream(); pollTimer = setTimeout(poll, POLL_MS); return; }
    busy = true;
    const began = performance.now();
    await loadModelConfig();
    if (!closed && !stream && Date.now() >= sseBlockedUntil && openStream()) {
      busy = false;
      return;
    }
    const requestedModel = selectedModel;
    try {
      const reply = await P2.api("/api/real/field-snapshot?model=" + encodeURIComponent(requestedModel), {signal:AbortSignal.timeout(8000)});
      applyReply(reply, requestedModel);
    } catch (error) {
      if (requestedModel !== selectedModel) return;
      connected = false;historyRows=[];
      inference = {status: "connection_error", reason: "看板连接中断，正在重试"};
      render();
    } finally {
      busy = false;
      if (!closed && !stream) {
        pollTimer = setTimeout(poll, requestedModel !== selectedModel ? 0 : Math.max(50, POLL_MS - (performance.now() - began)));
      }
    }
  }
  model.options[0].value = "active";
  model.disabled = true;
  model.onchange = () => {
    selectedModel = model.value;
    remember();
    if (!['unpowered', 'offline', 'stalled'].includes(inference.status)) {
      inference = { status: 'warming_up', reason: '正在切换模型' };
    }
    render(false);
    closeStream();
    requestAnimationFrame(() => {
      if (!closed && !openStream()) poll();
    });
  };
  for (const button of document.querySelectorAll("[data-inspect]")) {
    button.onclick = () => {
      const kind = button.dataset.inspect;
      const title = {
        features: say("运行趋势", "Operating trends"),
        risk: say("风险判断", "Risk assessment"),
        outputs: say("完整预测输出", "Complete model outputs"),
      };
      $("inspectionStamp").hidden = true;
      $("inspectionTitle").textContent = title[kind];
      for (const section of document.querySelectorAll("[data-detail]")) {
        section.hidden = section.dataset.detail !== kind;
      }
      $("inspectionModal").showModal();
      modelView.summaries(sample);
      modelView.complete(sample, outputTab);
      window.P2ProductionOutputs?.details(sample, outputTab, inferenceStatus());
    };
  }
  $("inspectionClose").onclick = () => $("inspectionModal").close();
  for (const button of document.querySelectorAll("[data-output-tab]")) {
    button.onclick = () => {
      outputTab = button.dataset.outputTab;
      for (const tab of document.querySelectorAll("[data-output-tab]")) tab.classList.toggle("active", tab === button);
      modelView.complete(sample, outputTab);
      window.P2ProductionOutputs?.details(sample, outputTab, inferenceStatus());
    };
  }
  async function loadModelConfig() {
    if (initialized || configBusy || Date.now() < configRetryAt) return;
    configBusy = true;
    try {
      const reply = await P2.api('/api/simulation/config', {signal:AbortSignal.timeout(8000)});
      if (reply.model_kind !== 'real28') throw Error('Unexpected model configuration');
      config={...reply,life_models:(reply.life_models||[]).filter(m=>['life','life_tree','life_gru','life_fusion'].includes(m.id))};
      modelView.setup(config);
      if (![...model.options].some(o=>o.value===selectedModel)) selectedModel='active';
      remember();
      model.value=selectedModel;
      initialized = true;configError='';
    } catch (error) {
      configError=error.message;configRetryAt=Date.now()+2000;
    } finally { configBusy = false; }
  }
  P2.bindPrefs(render);
  render();
  poll();
  window.addEventListener('phase2:visible', () => { if (!stream) poll(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) closeStream(); else if (!stream) poll(); });
  window.addEventListener('pagehide', () => { closed = true; closeStream(); clearTimeout(pollTimer); });
  window.addEventListener('pageshow', event => { if (event.persisted) { closed = false; poll(); } });
})();
