/* Equipment identity is separate from simulation sessions and historical data sources. */
(() => {
  "use strict";
  const devices = Object.freeze(
    Array.from({ length: 4 }, (_, index) =>
      Object.freeze({
        id: index === 0 ? "sim-spray-01" : `spray-0${index + 1}`,
        code: index === 0 ? "SIM-01" : `EQ-0${index + 1}`,
        number: index + 1,
        source: index === 0 ? "simulated" : null,
        realSourceId: null,
      }),
    ),
  );
  const direct = {
    gun_voltage: "Voltage",
    gun_current: "Current",
    net_power: "Power",
    primary_gas_flow: "Argon",
    secondary_gas_flow: "Nitrogen",
    air_jet: "AirJet",
    silvent_air_knife: "Silvent",
    cooling_water_flow: "Cooling_water_flow",
    cooling_water_conductivity: "Conductivity",
  };
  const paired = {
    powder_tank_pressure: "Press._Hopper",
    powder_feed_rate: "Feedrate",
    feeder_carrier_gas: "Carrier_gas",
    feeder_disk_speed: "Disk",
    feeder_stirrer_speed: "Stirrer",
  };
  const faults = {
    冷却水路受限: "Cooling water restriction",
    载气泄漏: "Carrier gas leak",
    送粉机构卡滞: "Powder feed jam",
    主气供给下降: "Primary gas supply drop",
    料斗压力损失: "Hopper pressure loss",
  };
  // Verdicts of the plant rules for the most recent completed product (recorded replay).
  const rules = {
    电压偏低: "Low voltage",
    送料超限: "Feed rate out of limits",
    料斗压力超限: "Hopper pressure out of limits",
  };
  const REPLAY = "recorded_replay";
  // The server names the stream it runs, so the first paint already carries the right labels.
  const declared =
    typeof document === "undefined" ? null : document.documentElement.dataset.liveSource || null;
  const finite = Number.isFinite;
  // Recorded rows carry no channel flag. The feeding line is the one with a positive feed
  // rate, the rule the replay itself uses for its pressure reading.
  function feedingChannel(readings, base = "Press._Hopper") {
    return (
      [1, 2].find((n) => finite(readings?.[`${base}_${n}`]) && readings[`Feedrate_${n}`] > 0) ??
      null
    );
  }
  function channelKey(instrument, base) {
    const flagged = instrument?.active_channels?.[base];
    const channel =
      flagged === 1 || flagged === 2
        ? flagged
        : [REPLAY, "kepware_live"].includes(instrument?.data_source)
          ? feedingChannel(instrument.inputs, base)
          : null;
    return channel ? `${base}_${channel}` : null;
  }
  function contributors(snapshot) {
    const instrument = snapshot?.instrument;
    return [
      ...new Set(
        (snapshot?.outputs?.root_candidates || [])
          .map(
            ({ parameter }) =>
              direct[parameter] || (paired[parameter] && channelKey(instrument, paired[parameter])),
          )
          .filter((key) => key && finite(instrument?.inputs?.[key])),
      ),
    ].slice(0, 3);
  }
  function project(state = {}, lang = "zh", deviceId = devices[0].id) {
    const device = devices.find((item) => item.id === deviceId);
    if (!device) throw new RangeError("Unknown equipment");
    const say = (zh, en) => (lang === "en" ? en : zh);
    // The first unit shows the one stream the server runs: code simulation or recorded replay.
    const live = state.snapshot?.data_source || declared;
    const source = device.source && [REPLAY, "kepware_live"].includes(live) ? live : device.source;
    const fieldLive = source === "kepware_live";
    const replay = source === REPLAY;
    const snapshot = source && state.snapshot?.data_source === source ? state.snapshot : null;
    const instrument = snapshot?.instrument?.seq === snapshot?.seq ? snapshot?.instrument : null;
    const output = snapshot?.outputs?.seq === snapshot?.seq ? snapshot?.outputs : null;
    const pressureKey = channelKey(instrument, "Press._Hopper");
    const values = instrument?.inputs || {};
    const type = typeof output?.anomaly_type === "string" ? output.anomaly_type.trim() : "";
    const b2 = snapshot?.booth2;
    const b2vAlert = Boolean(b2?.voltage?.alarm_latched || b2?.voltage?.alarm_triggered || output?.alarm_by_type?.voltage);
    const b2fAlert = Boolean(b2?.feed?.alarm_latched || b2?.feed?.alarm_triggered || output?.alarm_by_type?.feedrate);
    const hasDualForecast = Boolean(b2?.voltage || b2?.feed || output?.alarm_by_type);
    // A replay reports the rule verdict of the last completed product; none yet is not a fault.
    const abnormal = hasDualForecast
      ? (b2vAlert || b2fAlert)
      : !type || (replay && type === "暂无已完成产品")
        ? null
        : !["正常", "normal"].includes(type.toLowerCase());
    const powered = fieldLive ? finite(values.Current) && finite(values.Power) ? values.Current > 100 && values.Power > 5 : null : replay ? snapshot?.status !== "unpowered" : null;
    const stale = Boolean(device.source && state.error);
    const status = !device.source
      ? "unconfigured"
      : stale
        ? "stale"
        : !snapshot
          ? "loading"
          : !state.playing
            ? "paused"
            : "running";
    const operation = snapshot?.inputs?.operation_state;
    const operations = {
      spraying: say("喷涂中", "Spraying"),
      powder_clear: say("清粉中", "Clearing powder"),
      exchange: say("更换中", "Exchanging"),
      feed_prepare: say("送料准备", "Preparing feed"),
    };
    return {
      device,
      source,
      replay, fieldLive,
      snapshot,
      status,
      stale,
      name: say("喷涂设备 ", "Spray unit ") + String(device.number).padStart(2, "0"),
      code: fieldLive ? "Plasma2" : replay ? "" : device.code,
      sourceLabel: !source
        ? say("暂无数据", "No data")
        : fieldLive ? say("现场采集", "Live collector") : replay
          ? say("实测数据", "Measured data")
          : say("模拟数据", "Simulation"),
      statusText: {
        unconfigured: say("暂无数据", "No data"),
        stale: say("连接中断 · 已暂停", "Disconnected · paused"),
        loading: say("正在连接", "Connecting"),
        paused: say("已暂停", "Paused"),
        running: fieldLive ? powered === null ? say("带电状态未知", "Power state unknown") : powered ? say("带电运行", "Energized") : say("已连接 · 未带电", "Connected · not energized") : say("运行中", "Running"),
      }[status],
      operation: !device.source
        ? say("尚未接入数据", "No data source")
        : operations[operation] || say("工况未知", "Unknown operating state"),
      voltage: finite(values.Voltage) ? values.Voltage : null,
      pressure: pressureKey && finite(values[pressureKey]) ? values[pressureKey] : null,
      pressureKey,
      pressureChannel: pressureKey ? Number(pressureKey.at(-1)) : null,
      anomaly: {
        active: abnormal,
        text: !device.source
          ? say("暂无数据", "No data")
          : hasDualForecast
            ? b2vAlert && b2fAlert
              ? say("电极与送粉预警", "Electrode & feed alert")
              : b2vAlert
                ? say("电极低压预警", "Electrode alert")
                : b2fAlert
                  ? say("送粉异常预警", "Feed alert")
                  : say("正常", "Normal")
            : (replay || fieldLive) && snapshot && !output
              ? powered
                ? say("当前时刻无预测点", "No prediction at this moment")
                : say("设备未带电", "Not energized")
              : abnormal === null
                ? replay && type
                  ? say("暂无已完成产品", "No completed product yet")
                  : say("等待预测", "Awaiting prediction")
                : abnormal
                ? replay
                  ? say("最近完成产品：", "Last completed product: ") +
                    type
                      .split("、")
                      .map((item) => (lang === "en" ? rules[item] || item : item))
                      .join(say("、", ", "))
                  : lang === "en"
                    ? faults[type] || type
                    : type
                : replay
                  ? say("最近完成产品：正常", "Last completed product: normal")
                  : say("未识别到异常", "No anomaly detected"),
      },
      totals: {
        equipment: devices.length,
        running: replay || fieldLive
          ? !snapshot || stale
            ? null
            : Number(Boolean(state.playing && powered))
          : !snapshot || stale || !operations[operation]
            ? null
            : Number(state.playing && operation !== "exchange"),
        anomalies: stale || abnormal === null ? null : Number(abnormal),
        missing: devices.filter((item) => !item.source).length,
      },
    };
  }
  function context(state, kind, deviceId) {
    const item = project(state, "zh", deviceId);
    if (!item.snapshot || state.controlBusy || item.stale) return null;
    const fields =
      kind === "voltage"
        ? ["Voltage"]
        : kind === "pressure"
          ? [item.pressureKey].filter(Boolean)
          : kind === "anomaly"
            ? contributors(item.snapshot)
            : [];
    return {
      deviceId: item.device.id,
      source: item.source,
      sessionId: state.sessionId,
      seq: item.snapshot.seq,
      timestamp: item.snapshot.timestamp,
      fields,
      kind,
    };
  }
  window.P2EquipmentState = { devices, project, context, channelKey, contributors, feedingChannel };
})();
