/* Dual working-time overview presentation: electrode life (voltage < 51 V) & feed anomaly (hours). */
(() => {
  "use strict";
  const finite = (value) => typeof value === "number" && Number.isFinite(value);

  function waitingHint(snapshot, text) {
    if (snapshot?.needed > 0 && snapshot.status === "warming_up")
      return text(`正在积累连续样本，还需 ${snapshot.needed} 秒`, `Collecting continuous samples, ${snapshot.needed} s remaining`);
    const reasons = {
      unpowered: ["设备未带电", "Equipment not energized"],
      stalled: ["现场采样已停滞", "Live sampling has stopped updating"],
      offline: ["采集服务未连接", "Collector unavailable"],
      model_unavailable: ["待模型接入", "Awaiting model"],
      warming_up: ["正在积累连续样本", "Collecting continuous samples"],
      waiting_cycle: ["等待有效喷枪编号", "Waiting for a valid gun identifier"],
      waiting_samples: ["等待有效的电流和功率读数", "Waiting for fresh current and power readings"],
      idle: ["当前不在加工时段", "Outside a processing period"],
      paused_stale: ["上次加工预测已过期", "Last processing prediction is stale"],
      waiting_history: ["正在准备本周期历史", "Preparing cycle history"],
      error: ["实时推理暂不可用", "Live inference unavailable"],
    };
    return text(...(reasons[snapshot?.status] || ["等待可用预测", "Waiting for a prediction"]));
  }

  function feedForecast(snapshot, state, text, number) {
    const view = { eta: "—", etaUnit: "", etaLevel: "unknown", etaHint: "" };
    if (state.error) {
      view.etaHint = text("连接中断，等待最新预测", "Connection interrupted. Waiting for a fresh prediction.");
      return view;
    }
    if (snapshot?.status !== "ok") {
      view.etaHint = waitingHint(snapshot, text);
      return view;
    }
    const feed = snapshot?.booth2?.feed;
    const min = feed?.processing_eligible ? feed.predicted_remaining_min : null;
    if (finite(min) && min >= 0) {
      const hours = min / 60;
      view.eta = number(hours, 1);
      view.etaUnit = text("带电小时", "working h");
      view.etaLevel = feed.alarm_latched || feed.alarm_triggered ? "critical" : "estimate";
      const minText = number(min, 0);
      view.etaHint = feed.alarm_latched || feed.alarm_triggered
        ? text(`预警已触发 · 约 ${minText} 工作分钟`, `Alert active · ~${minText} working min`)
        : text(`约 ${minText} 工作分钟 · < 9.1 或 > 11.1 g/min`, `~${minText} working min · < 9.1 or > 11.1 g/min`);
    } else {
      view.etaHint = text("等待送粉速率异常模型预测", "Awaiting feed anomaly forecast");
    }
    return view;
  }

  function present(snapshot, lang = "zh", mode = "ready", config = null, state = {}) {
    const en = lang === "en";
    const text = (zh, english) => (en ? english : zh);
    const number = (value, decimals = 1) =>
      value.toLocaleString(en ? "en-US" : "zh-CN", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      });

    const result = {
      eta: "—",
      etaUnit: "",
      etaLevel: "unknown",
      etaHint: "",
      life: "—",
      lifeUnit: text("带电小时", "working h"),
      lifeLevel: "unknown",
      lifeState: text("待预测", "Pending"),
      lifeHint: "",
      lifeLabel: text("电极剩余带电时间", "Electrode working life"),
      source: config?.environment ? text(config.environment.zh, config.environment.en) : text("实时监测", "Live monitoring"),
      sample: String(snapshot?.timestamp || "").replace("T", " ").slice(0, 19),
      numericLife: null,
      modelName: config?.model ? text(config.model.zh, config.model.en) : text("双剩余工作时间接口", "Dual working-time interface"),
      research: false,
    };

    if (mode !== "ready") {
      result.source = mode === "loading" ? text("连接中", "Connecting") : text("待就绪", "Unavailable");
      result.etaHint = mode === "error"
        ? text("暂时无法读取预测", "Prediction could not be loaded")
        : mode === "loading"
          ? text("正在读取当前样本", "Loading the current sample")
          : text("尚未配置模型", "Model is not configured");
      result.lifeHint = text("实测数据仍可在数据中心查看", "Instrument data remains available in Data center");
      return result;
    }

    Object.assign(result, feedForecast(snapshot, state, text, number));

    if (state.error || snapshot?.status !== "ok") {
      result.lifeState = text("待预测", "Pending");
      result.lifeHint = state.error
        ? text("连接中断，等待最新预测", "Connection interrupted")
        : waitingHint(snapshot, text);
      return result;
    }

    const voltage = snapshot?.booth2?.voltage;
    const vMin = voltage?.processing_eligible ? voltage.predicted_remaining_min : null;
    const hours = finite(vMin) && vMin >= 0
      ? vMin / 60
      : finite(snapshot?.outputs?.rul_hours) && snapshot.outputs.rul_hours >= 0
        ? snapshot.outputs.rul_hours
        : null;

    if (finite(hours)) {
      result.numericLife = hours;
      result.life = number(hours, 1);
      const alert = Boolean(voltage?.alarm_latched || voltage?.alarm_triggered);
      result.lifeLevel = alert ? "critical" : "estimate";
      result.lifeState = alert ? text("预警已触发", "Alert active") : "";
      result.lifeHint = finite(vMin)
        ? text(`约 ${number(vMin, 0)} 工作分钟 · 距下件 < 51 V 低压开工`, `~${number(vMin, 0)} working min · next < 51 V start`)
        : text("按带电工作时长估计", "Estimated in energized working hours");
    } else {
      result.lifeState = text("待预测", "Pending");
      result.lifeHint = text("等待电极剩余时间模型预测", "Awaiting electrode working-time forecast");
    }
    return result;
  }

  window.P2PortalWarning = { present };
})();
