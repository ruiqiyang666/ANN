/* Both company views read the same energized-time prediction for the current sample. */
(() => {
  "use strict";
  function read(outputs) {
    if (!outputs) return { state: "unsupported", hours: null };
    const eta = outputs.pressure_energized_eta;
    if (eta == null) return { state: "noModel", hours: null };
    if (eta.status === "insufficient_inputs") return { state: "noInputs", hours: null };
    if (!["ok", "research"].includes(eta.status) || !Number.isFinite(eta.hours) || eta.hours < 0)
      return { state: "unavailable", hours: null };
    const validated = Number.isSafeInteger(eta.heldout_episodes) && eta.heldout_episodes > 0 &&
      Number.isFinite(eta.event_mean_distance_hours) && eta.event_mean_distance_hours >= 0;
    return { state: eta.status, hours: eta.hours, validation: validated ?
      { episodes: eta.heldout_episodes, errorHours: eta.event_mean_distance_hours } : null };
  }

  function describe(value, translate) {
    switch (value.state) {
      case "ok": return translate("计至下一段罐压异常首件开工", "Until the first product in the next pressure episode starts");
      case "research": return translate("历史模型试算 · 仅累计带电时间", "Research estimate · energized time only");
      case "unsupported": return translate("所选模型未提供罐压带电时间", "No energized pressure time from this model");
      case "noModel": return translate("当前模型尚未接入罐压带电时间预测", "No energized pressure-time model connected");
      case "noInputs": return translate("缺少活动罐和已完成产品的罐压数据", "Active-hopper and completed-product pressure data unavailable");
      default: return translate("当前样本暂无带电时间估计", "Energized time is unavailable for this sample");
    }
  }

  function format(value, translate, number) {
    if (value.hours === null) return { value: "—", unit: "" };
    if (value.hours < 1)
      return { value: number(value.hours * 60, 1), unit: translate("带电分钟", "energized min") };
    return { value: number(value.hours, 1), unit: translate("带电小时", "energized h") };
  }

  window.P2PressureTime = { read, describe, format };
})();
