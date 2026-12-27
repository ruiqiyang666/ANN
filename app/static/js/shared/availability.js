(() => {
  "use strict";
  async function check() {
    if (["real-data", "portal", "chat"].includes(document.documentElement.dataset.page)) return;
    try {
      const response = await fetch("/api/health");
      if (!response.ok) return;
      const health = await response.json();
      if (health.simulation_ready && document.documentElement.dataset.page === "realtime") return;
      if (health.ready !== false) return;
      const zh = !document.documentElement.lang.startsWith("en");
      const message = zh
        ? "模拟数据/模型尚未配置，预测与训练报告暂不可用。实测数据可在数据中心独立查看。"
        : "Simulation data/models are not configured; prediction and model reports are unavailable. Instrument data can be viewed independently in Data center.";
      document.documentElement.dataset.artifacts = "missing";
      if (document.documentElement.dataset.page === "training") {
        // The whole page reports on these artifacts, so it gets one clear empty state
        // instead of a notice over rows of blank figures.
        let empty = document.getElementById("artifactEmpty");
        if (!empty) {
          empty = document.createElement("section");
          empty.id = "artifactEmpty";
          empty.setAttribute("role", "status");
          empty.innerHTML = "<h2></h2><p></p><div><button type='button' data-go='realtime'></button><button type='button' data-go='data'></button></div>";
          empty.addEventListener("click", (event) => {
            const view = event.target.closest("[data-go]")?.dataset.go;
            if (!view) return;
            try {
              if (parent !== window && parent.HAportal) return parent.HAportal.open(view);
            } catch {}
            location.href = view === "data" ? "/data/" : "/workbench/realtime-ann";
          });
          document.querySelector(".training-workbench")?.append(empty);
        }
        empty.querySelector("h2").textContent = zh ? "训练报告尚未接入" : "No training reports yet";
        empty.querySelector("p").textContent = zh
          ? "此服务未配置模拟数据与模型产物，训练与测试报告暂不可用。实测模型的输出见实时预测，实测数据见数据中心。"
          : "Simulation data and model artifacts are not configured on this service, so training and test reports are unavailable. See Realtime prediction for the measured model and Data center for instrument data.";
        empty.querySelector("[data-go='realtime']").textContent = zh ? "打开实时预测" : "Open realtime prediction";
        empty.querySelector("[data-go='data']").textContent = zh ? "打开数据中心" : "Open data center";
        return;
      }
      let notice = document.getElementById("artifactNotice");
      if (!notice) {
        notice = document.createElement("div");
        notice.id = "artifactNotice";
        notice.setAttribute("role", "status");
        notice.style.cssText =
          "position:fixed;bottom:12px;left:12px;right:12px;z-index:10000;padding:12px 16px;background:#293341;color:#fff;border:1px solid #60758d;border-radius:8px;font:14px/1.6 sans-serif;pointer-events:none";
        document.body.appendChild(notice);
      }
      notice.textContent = message;
      for (const id of ["systemStatus", "stat-rows", "snapshotMeta", "activeModelLabel"]) {
        const el = document.getElementById(id);
        if (el)
          el.textContent = zh ? "模拟数据/模型尚未配置" : "Simulation data/models not configured";
      }
    } catch {}
  }
  check();
  new MutationObserver(check).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang"],
  });
})();
