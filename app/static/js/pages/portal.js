(() => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    frames = new Map();
  const paths = {
    realtime: "/workbench/realtime-ann",
    data: "/data/?v=20261107-refine1",
    training: "/workbench/",
    chat: "/chat/?v=20261107-agent2",
  };
  // The suite opens on the launch stage: its realtime page starts sampling from there.
  const launchMode = document.documentElement.dataset.launch === "true";
  // A failed start keeps the navigation reachable, so "error" is not a stage phase.
  const STAGE_PHASES = ["checking", "idle", "starting", "ready"];
  let launchPhase = null;
  const requestedTheme = new URLSearchParams(location.search).get("theme");
  let view = "overview",
    theme = ["light", "dark"].includes(requestedTheme)
      ? requestedTheme
      : localStorage.getItem("haTheme") || "light",
    lang = localStorage.getItem("haLang") || "zh",
    lastWarning = { mode: "loading", snapshot: null },
    refreshing = false;
  const stream = window.P2LiveSession;
  let pendingEquipment = null,
    pendingChat = null,
    pendingData = null,
    returnTrigger = null,
    overviewScroll = 0;
  const equipment = P2EquipmentOverview.mount($("overview"), { open: openEquipment });
  function deliverChat(frame) {
    if (pendingChat && view === "chat" && frame?.contentWindow.P2Chat?.openContext(pendingChat))
      pendingChat = null;
  }
  function deliverData(frame) {
    if(!pendingData||view!=='data')return;
    try {
      const request=pendingData;
      const child=frame?.contentWindow;
      if(!request.start && ['overview','quality','sources'].includes(request.tab)) {
        if(!child?.P2SiteNavigation)return;
        child.P2SiteNavigation.show(request.tab);
      } else {
        if(!child?.P2RealData)return;
        if(request.start)child.P2RealData.explore(request.start,request.end,request.fieldKeys);
        else child.P2RealData.show(request.tab);
      }
      pendingData=null;
    } catch {}
  }
  function openChat(context) {
    // No device means the instrument-data scope (John's briefing hands off this way).
    const deviceId = context?.deviceId ?? null;
    if (deviceId !== null && !P2EquipmentState.devices.some((d) => d.id === deviceId)) return;
    pendingChat = {
      deviceId,
      prompt: String(context?.prompt || "").slice(0, 6000),
    };
    show("chat");
    deliverChat(frames.get("chat"));
  }
  function getChatEquipmentContext(deviceId) {
    const state = stream.getState();
    const item = P2EquipmentState.project(state, lang, deviceId);
    if (item.device.source && (item.stale || !item.snapshot || (!item.fieldLive && !state.sessionId)))
      throw new Error(
        lang === "en"
          ? "Restore equipment sampling before sending."
          : "请先恢复设备采样，再发送问题。",
      );
    return {
      data_source: "equipment",
      device_id: deviceId,
      session_id: item.device.source ? state.sessionId : null,
      simulation_model: state.modelId || "active",
      maintenance_plans: (window.P2Maintenance?.getPlans() || [])
        .filter((p) => p.deviceId === deviceId)
        .sort((a, b) => b.date.localeCompare(a.date))
        .slice(0, 20),
    };
  }
  function deliverEquipment(frame) {
    if (!pendingEquipment || view !== "realtime") return;
    if (frame?.contentWindow.P2Realtime?.focusEquipment(pendingEquipment)) pendingEquipment = null;
  }
  function openEquipment(kind, deviceId, trigger) {
    const state = stream.getState();
    if(document.documentElement.dataset.fieldLive === "true"){show("realtime");return;}
    const context = P2EquipmentState.context(state, kind, deviceId);
    if (!context) return;
    // Pause invalidates any in-flight tick, keeping this exact anomaly sample visible.
    if (kind === "anomaly") stream.pause();
    returnTrigger = trigger;
    overviewScroll = $("overview").scrollTop;
    pendingEquipment = context;
    show("realtime");
    deliverEquipment(frames.get("realtime"));
  }
  function returnToEquipment() {
    window.P2Maintenance?.show("floor");
    show("overview");
    $("overview").scrollTop = overviewScroll;
    (returnTrigger?.isConnected ? returnTrigger : $("equipmentSelect")).focus({
      preventScroll: true,
    });
  }
  function prefs({ persist = true } = {}) {
    document.documentElement.dataset.theme = theme;
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    if (persist) {
      localStorage.setItem("haTheme", theme);
      localStorage.setItem("haLang", lang);
    }
    const themeLabel =
      lang === "en"
        ? theme === "dark"
          ? "Light mode"
          : "Dark mode"
        : theme === "dark"
          ? "浅色模式"
          : "深色模式";
    // The icon names the theme the button switches to; the name itself is the tooltip.
    $("theme-toggle").innerHTML = window.DS?.icon(theme === "dark" ? "sun" : "moon") || "";
    $("theme-toggle").setAttribute("aria-label", themeLabel);
    $("theme-toggle").dataset.dsTip = themeLabel;
    $("lang-toggle").textContent = lang === "zh" ? "EN" : "中文";
    $("lang-toggle").setAttribute("aria-label", lang === "zh" ? "Switch to English" : "切换为中文");
    document
      .querySelectorAll("[data-zh]")
      .forEach((el) => (el.textContent = el.dataset[lang === "zh" ? "zh" : "en"]));
    for (const frame of frames.values()) sync(frame);
    paintWarning(lastWarning);
    layoutNav();
  }
  // Drawer on wide windows, rail when collapsed or narrower, bottom bar on phones.
  function layoutNav() {
    const body = document.body;
    const mode =
      innerWidth <= 850
        ? "bar"
        : body.classList.contains("mobile-nav")
          ? "modal"
          : innerWidth <= 1100 || body.classList.contains("nav-hidden")
            ? "rail"
            : "drawer";
    const changed = body.dataset.nav !== mode;
    body.dataset.nav = mode;
    document.querySelector("#sidebar nav").classList.toggle("ds-nav--bar", mode === "bar");
    document.querySelectorAll(".nav-item").forEach((item) => {
      // In the rail the name is a tooltip; elsewhere it is printed beside or under the icon.
      if (mode === "rail") {
        item.dataset.dsTip = item.querySelector(".nav-label").textContent;
        item.dataset.dsTipSide = "right";
      } else {
        delete item.dataset.dsTip;
      }
    });
    const dock = $("johnDock");
    if (mode === "rail" || mode === "bar") {
      dock.dataset.dsTip = "Vega";
      dock.dataset.dsTipSide = mode === "rail" ? "right" : "bottom";
    } else {
      delete dock.dataset.dsTip;
    }
    $("theme-toggle").dataset.dsTipSide = mode === "bar" ? "bottom" : mode === "rail" ? "right" : "top";
    if (changed) for (const f of frames.values()) sync(f);
  }
  function sync(frame) {
    try {
      const w = frame.contentWindow;
      w.document.documentElement.classList.add("p2-embedded");
      if (w.HAtheme?.get() !== theme) w.HAtheme?.set(theme, { persist: false });
      if (w.HAi18n?.get() !== lang) w.HAi18n?.set(lang, { persist: false }).applyDom();
      w.__haPortalHidden = frame.hidden;
      if (!frame.hidden) w.dispatchEvent(new Event("phase2:visible"));
      w.dispatchEvent(new Event("resize"));
    } catch {}
  }
  function paintLaunch() {
    const staged = view === "realtime" && STAGE_PHASES.includes(launchPhase);
    if (document.body.classList.contains("launch-stage") === staged) return;
    document.body.classList.toggle("launch-stage", staged);
    for (const f of frames.values()) sync(f);
  }
  // Builds a page frame. show() does it on demand; warm() does it ahead of time, hidden.
  function mount(next) {
    const frame = document.createElement("iframe");
    frame.title = document.querySelector(`.nav-item[data-view="${next}"] span`).textContent;
    // The stage is where sampling starts. Once the shared stream runs (the overview
    // started it), the realtime page opens on its live panel instead.
    const live = stream.getState();
    const staged =
      next === "realtime" && launchMode && !(live.snapshot || live.playing || live.busy);
    frame.src = paths[next];
    frame.allow = "fullscreen";
    if (staged) launchPhase = "checking";
    frame.hidden = true;
    $("frameArea").append(frame);
    frames.set(next, frame);
    frame.addEventListener("load", () => {
      frame.dataset.loaded = "1";
      sync(frame);
      if (next === "realtime") deliverEquipment(frame);
      if (next === "chat") deliverChat(frame);
      if (next === "data") deliverData(frame);
      if (view === next) $("frameLoading").hidden = true;
      if (staged && view === next) frame.contentWindow.focus();
      try {
        frame.contentDocument.addEventListener("click", (ev) => {
          const link = ev.target.closest("a[href]");
          if (!link || link.hasAttribute("download")) return;
          const u = new URL(link.href);
          const entry = Object.entries(paths).find(([, p]) => p.split("?")[0] === u.pathname);
          if (u.origin === location.origin && entry) {
            if (entry[0] === view) return;
            ev.preventDefault();
            show(entry[0]);
          }
        });
      } catch {}
    });
    return frame;
  }
  // Once the overview is live, the other pages load quietly one after another, so opening
  // them later is immediate. The realtime page is left alone: its launch stage starts sampling.
  let warming = false;
  async function warm() {
    if (warming || navigator.connection?.saveData) return;
    if (document.documentElement.dataset.fieldLive === "true" && document.documentElement.hasAttribute("data-demo")) return;
    warming = true;
    for (const key of ["chat", "training", "data"]) {
      if (key === 'training' && window.P2Auth && !P2Auth.can('workbench.read')) continue;
      await new Promise((done) => (window.requestIdleCallback ? requestIdleCallback(done, { timeout: 1500 }) : setTimeout(done, 300)));
      if (frames.has(key) || document.hidden) continue;
      const frame = mount(key);
      await new Promise((done) => { frame.addEventListener("load", done, { once: true }); setTimeout(done, 20000); });
    }
  }
  function show(next, history = true) {
    if (next === 'training' && window.P2Auth && !P2Auth.can('workbench.read')) next = 'overview';
    if (next !== "overview" && !paths[next]) next = "overview";
    view = next;
    document.body.dataset.view = next;
    if (next !== "realtime") pendingEquipment = null;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === next);
      b.setAttribute("aria-current", b.dataset.view === next ? "page" : "false");
    });
    $("overview").hidden = next !== "overview";
    $("frameArea").hidden = next === "overview";
    $("frameLoading").hidden = true;
    for (const [key, f] of frames) {
      f.hidden = key !== next;
      f.contentWindow.__haPortalHidden = f.hidden;
    }
    document.body.classList.remove("mobile-nav");
    layoutNav();
    if (next === "overview") {
      refresh();
    } else {
      const frame = frames.get(next) || mount(next);
      $("frameLoading").hidden = frame.dataset.loaded === "1";
      frame.hidden = false;
      sync(frame);
      if (next === "chat") deliverChat(frame);
      if (next === "data") deliverData(frame);
    }
    paintLaunch();
    if (history) window.history.replaceState({}, "", `#${next}`);
    window.dispatchEvent(new Event("phase2:view"));
  }
  function paintWarning(state) {
    lastWarning = state;
    equipment.render(state, lang);
    window.P2RoleHome?.render(state, lang);
  }

  async function refresh() {
    if (refreshing || view !== "overview" || document.hidden) return;
    refreshing = true;
    try {
      await stream.start();
    } catch {
    } finally {
      refreshing = false;
    }
  }
  stream.subscribe((state) => {
    paintWarning({ ...state, mode: state.error ? "error" : state.snapshot ? "ready" : "loading" });
    if (state.snapshot && !warming && !STAGE_PHASES.includes(launchPhase)) setTimeout(warm, 2500);
  });
  document.querySelectorAll(".nav-item").forEach((b) => (b.onclick = () => show(b.dataset.view)));
  document.querySelectorAll("[data-open]").forEach((b) => (b.onclick = () => show(b.dataset.open)));
  $("equipmentPause").onclick = async () => {
    const state = stream.getState();
    try {
      if (!state.snapshot) await stream.start();
      else if (state.playing) stream.pause();
      else await stream.resume();
    } catch {}
  };
  $("theme-toggle").onclick = () => {
    theme = theme === "dark" ? "light" : "dark";
    prefs();
  };
  $("lang-toggle").onclick = () => {
    lang = lang === "zh" ? "en" : "zh";
    prefs();
  };
  const settleNav = () => {
    layoutNav();
    // The frames lay out against the new width once the navigation has finished moving.
    for (const f of frames.values()) sync(f);
    setTimeout(() => {
      for (const f of frames.values()) sync(f);
    }, 380);
  };
  $("nav-collapse").onclick = () => {
    if (document.body.classList.contains("mobile-nav")) document.body.classList.remove("mobile-nav");
    else {
      document.body.classList.add("nav-hidden");
      localStorage.setItem("ha-portal-nav", "hidden");
    }
    settleNav();
  };
  $("nav-expand").onclick = () => {
    if (innerWidth <= 1100) document.body.classList.add("mobile-nav");
    else {
      document.body.classList.remove("nav-hidden");
      localStorage.setItem("ha-portal-nav", "shown");
    }
    settleNav();
  };
  // The modal drawer closes on a press outside it or on Escape.
  document.addEventListener("pointerdown", (event) => {
    if (document.body.dataset.nav !== "modal" || event.target.closest("#sidebar")) return;
    document.body.classList.remove("mobile-nav");
    settleNav();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || document.body.dataset.nav !== "modal") return;
    document.body.classList.remove("mobile-nav");
    settleNav();
  });
  let navWidth = innerWidth;
  window.addEventListener("resize", () => {
    if (navWidth === innerWidth) return;
    navWidth = innerWidth;
    if (innerWidth > 1100 || innerWidth <= 850) document.body.classList.remove("mobile-nav");
    layoutNav();
  });
  if (localStorage.getItem("ha-portal-nav") === "hidden") document.body.classList.add("nav-hidden");
  window.HAportal = {
    getView: () => view,
    getDataQuality: () =>
      view === "data"
        ? frames.get("data")?.contentWindow.P2RealQuality?.getState?.() || null
        : null,
    openDataQuality: () => {
      if (view === "data") frames.get("data")?.contentWindow.P2RealQuality?.open?.();
    },
    openRealtime: () => show("realtime"),
    openEquipment,
    openChat,
    getChatEquipmentContext,
    returnToEquipment,
    getEquipmentSelection: equipment.getSelection,
    takeEquipmentContext: () => {
      if (view !== "realtime") return null;
      const context = pendingEquipment;
      pendingEquipment = null;
      return context;
    },
    openData: (tab = "trends") => {
      tab = ["anomalies", "sources", "overview", "quality"].includes(tab) ? tab : "trends";
      sessionStorage.setItem("phase2DataTab", tab);
      pendingData={tab};
      show("data");
      deliverData(frames.get("data"));
    },
    open: show,
    // AI answers link to a time range; the data frame applies it now or on first load.
    exploreData: (start, end, fields = []) => {
      const range = {
        start,
        end,
        fieldKeys: fields.length ? fields : ["Voltage", "Current"],
        tab: "trends",
      };
      try {
        const saved = JSON.parse(sessionStorage.getItem("phase2SimpleDataView")) || {};
        sessionStorage.setItem("phase2SimpleDataView", JSON.stringify({ ...saved, ...range }));
      } catch {}
      sessionStorage.setItem("phase2DataTab", "trends");
      pendingData=range;
      show("data");
      deliverData(frames.get("data"));
    },
    getDataView: () => {
      try {
        const state = frames.get("data")?.contentWindow.P2RealData?.getState();
        return state?.start ? { start: state.start, end: state.end, fields: state.selected } : null;
      } catch {
        return null;
      }
    },
    getLiveState: stream.getState,
  };
  window.addEventListener("phase2:launch", (event) => {
    launchPhase = event.detail?.phase || null;
    if (launchPhase === "running") sessionStorage.setItem("p2Launched", "1");
    paintLaunch();
  });
  window.addEventListener("hashchange", () => show(location.hash.slice(1), false));
  window.addEventListener("storage", (e) => {
    if (e.key !== "haTheme" && e.key !== "haLang") return;
    // Queued events can be stale. Read the latest preferences without echoing them.
    const nextTheme = localStorage.getItem("haTheme") === "dark" ? "dark" : "light";
    const nextLang = localStorage.getItem("haLang") === "en" ? "en" : "zh";
    if (theme === nextTheme && lang === nextLang) return;
    theme = nextTheme;
    lang = nextLang;
    prefs({ persist: false });
  });
  prefs();
  // Every field-dashboard document starts at the launch stage, including reloads
  // from another section. Hash navigation remains available after entering.
  const fieldLive = document.documentElement.dataset.fieldLive === "true";
  const firstVisit = !fieldLive && launchMode && !sessionStorage.getItem("p2Launched");
  if (fieldLive) {
    show("overview");
    window.P2SiteStartup?.open();
  } else {
    show(location.hash.slice(1) || (firstVisit ? "realtime" : "overview"), false);
  }
  setInterval(refresh, 15000);
})();
