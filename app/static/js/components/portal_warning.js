/* Presentation of existing model outputs; no clock-based failure dates or invented ETAs. */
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
      model_unavailable: ["模型暂不可用", "Model unavailable"],
      warming_up: ["正在积累连续样本", "Collecting continuous samples"],
      waiting_cycle: ["等待有效喷枪编号", "Waiting for a valid gun identifier"],
      waiting_samples: ["等待有效的电流和功率读数", "Waiting for fresh current and power readings"],
      idle: ["当前不在加工时段", "Outside a processing period"],
      history_limit: ["等待新的采样段", "Waiting for a new observation block"],
      error: ["实时推理暂不可用", "Live inference unavailable"],
    };
    return text(...(reasons[snapshot?.status] || ["等待可用预测", "Waiting for a prediction"]));
  }

  function pressure(snapshot, state, text, number) {
    const view = { eta: "—", etaUnit: "", etaLevel: "unknown", etaHint: "" };
    if (state.error) {
      view.etaHint = text("连接中断，等待最新预测", "Connection interrupted. Waiting for a fresh prediction.");
    } else if (state.pendingModelId || (state.modelId && state.modelId !== snapshot?.model_id)) {
      view.etaHint = text("等候所选模型的预测", "Waiting for the selected model");
    } else if (snapshot?.status !== "ok") {
      view.etaHint = waitingHint(snapshot, text);
    } else if (snapshot.model_kind !== "real28" || snapshot.model_id !== "active") {
      view.etaHint = P2PressureTime.describe(P2PressureTime.read(null), text);
    } else if (!snapshot.outputs || (snapshot.seq != null && snapshot.outputs.seq !== snapshot.seq)) {
      view.etaHint = text("等待当前采样的罐压预测", "Waiting for a pressure prediction for this sample");
    } else {
      const timing = P2PressureTime.read(snapshot.outputs);
      view.etaHint = P2PressureTime.describe(timing, text);
      const formatted = P2PressureTime.format(timing, text, number);
      view.eta = formatted.value;
      view.etaUnit = formatted.unit;
      if (timing.hours !== null) view.etaLevel = "estimate";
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
      lifeUnit: text("带电小时", "energized h"),
      lifeLevel: "unknown",
      lifeState: text("待预测", "Pending"),
      lifeHint: "",
      source: text("模拟预测", "Simulation"),
      sample: "",
      numericLife: null,
      modelName: "",
      research: false,
    };
    const id = snapshot?.model_id || "active";
    const model = config?.life_models?.find((item) => item.id === id);
    if (snapshot?.model_kind === "real28") {
      result.modelName = id === "electrode"
        ? text("电极末期预警 · GRU-16", "Electrode end-of-life · GRU-16")
        : model
          ? text(model.name, model.name_en)
          : ["active", "baseline"].includes(id)
            ? config?.real28?.neural || snapshot?.neural
              ? text("28 参数神经网络", "28-input neural network")
              : text("28 参数实测模型", "28-input model")
            : snapshot?.life?.model_id === id ? snapshot.life.model_name || id : id;
      result.research = !!model?.research;
    }
    if (mode !== "ready") {
      result.source =
        mode === "loading"
          ? text("连接中", "Connecting")
          : text("预测待就绪", "Prediction unavailable");
      result.etaHint =
        mode === "error"
          ? text("暂时无法读取预测", "Prediction could not be loaded")
          : mode === "loading"
            ? text("正在读取当前样本", "Loading the current sample")
            : text("尚未配置预测数据与模型", "Prediction data and model are not configured");
      result.lifeHint = text(
        "实测数据仍可在数据中心查看",
        "Instrument data remains available in Data center",
      );
      return result;
    }
    Object.assign(result, pressure(snapshot, state, text, number));
    const output = snapshot?.outputs;
    if (snapshot?.model_kind !== "real28") result.lifeUnit = text("小时", "h");
    // Measured 28-input replay: experimental scores judged by their own thresholds and a
    // weak-label life estimate. Neither is graded with the simulated model's severity bands.
    if (snapshot?.model_kind === "real28") {
      result.source = snapshot.data_source === "kepware_live" ? text("现场采集", "Live data") : text("实测数据", "Measured data");
      result.sample = String(snapshot.timestamp || "").replace("T", " ").slice(0, 19);
      // The default outputs remain the 28-input model's contract. Extra models own their
      // separate prediction block; absence must never fall back to the default estimate.
      if (!["active", "baseline"].includes(id)) {
        const warningOnly = id === "electrode";
        const selected = warningOnly ? snapshot.electrode
          : snapshot.life?.model_id === id ? snapshot.life : null;
        if (selected?.status !== "ok") {
          result.lifeState = text("无预测点", "No prediction");
          result.lifeHint = snapshot.data_source === "kepware_live" ? text(snapshot.reason || "等待有效加工数据", "Awaiting valid processing data") : text("当前不在加工原点", "Not at a processing origin");
          return result;
        }
        if (warningOnly) {
          result.lifeState = text("不输出寿命", "Life not provided");
          result.lifeHint = text("此模型提供末期预警评分", "This model provides an end-of-life warning score");
          return result;
        }
        result.lifeState = text("暂无带电寿命", "Unavailable");
        result.lifeHint = text("所选模型仅估计剩余加工时长", "This model estimates remaining processing time only");
        return result;
      }
      if (!output || snapshot.status !== "ok" || state.error || state.pendingModelId ||
          (state.modelId && state.modelId !== id) || (snapshot.seq != null && output.seq !== snapshot.seq)) {
        result.lifeState = text("无预测点", "No prediction");
        result.lifeHint = state.error ? text("连接中断，等待最新预测", "Waiting for a fresh prediction after disconnection")
          : snapshot.status === "ok" ? text("等待当前采样的带电寿命估计", "Waiting for this sample's energized life estimate")
          : waitingHint(snapshot, text);
        return result;
      }
      const life = output.rul_hours;
      if (finite(life) && life >= 0) {
        result.numericLife = life;
        result.life = number(life);
        result.lifeLevel = "estimate";
        result.lifeState = "";
        result.lifeHint = "";
      } else result.lifeState = text("无预测点", "No prediction");
      return result;
    }
    if (!output) {
      if (snapshot?.status === "model_unavailable") {
        result.source = text("代码模拟采样", "Code-generated simulation");
        result.lifeState = text("待模型接入", "Awaiting model");
        result.lifeHint = text("模拟采样运行中，预测模型尚未接入", "Sampling is running; prediction model is not configured");
        result.sample = String(snapshot.timestamp || "").replace("T", " ").slice(0, 19);
        return result;
      }
      result.lifeHint = text("预测窗口尚未就绪", "Prediction window is not ready");
      return result;
    }
    const life = output.rul_hours;
    if (finite(life) && life >= 0) {
      result.numericLife = life;
      result.life = number(life);
      result.lifeLevel =
        life <= 4 ? "critical" : life <= 12 ? "warning" : life <= 24 ? "watch" : "normal";
      result.lifeState = {
        critical: text("严重", "Critical"),
        warning: text("警告", "Warning"),
        watch: text("关注", "Watch"),
        normal: text("充足", "Sufficient"),
      }[result.lifeLevel];
      const interval = output.rul_interval_hours;
      result.lifeHint =
        Array.isArray(interval) &&
        interval.length === 2 &&
        interval.every(finite) &&
        interval[0] >= 0 &&
        interval[1] >= interval[0]
          ? text(
              `预测范围 ${number(interval[0])}–${number(interval[1])} 小时`,
              `Prediction range ${number(interval[0])}–${number(interval[1])} h`,
            )
          : text("预测范围暂不可用", "Prediction range unavailable");
    } else
      result.lifeHint = text("当前样本不提供寿命估计", "Life estimate unavailable for this sample");
    result.sample = String(snapshot?.timestamp || "")
      .replace("T", " ")
      .slice(0, 19);
    return result;
  }
  window.P2PortalWarning = { present };
})();
