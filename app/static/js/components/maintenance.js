/* Browser-local maintenance plans. These records never become equipment labels or model inputs. */
(() => {
  "use strict";
  const KEY = "phase2-maintenance-v1" + (window.P2Auth?.state ? ':' + window.P2Auth.state.user.id : ''),
    statuses = ["planned", "urgent", "complete", "cancelled"];
  const canWrite = () => !window.P2Auth?.state || (window.P2Auth.scoped && window.P2Auth.can('records.write'));
  const devices = P2EquipmentState.devices;
  const dateKey = (date) =>
    `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  const validDate = (value) => {
    if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
    const d = new Date(`${value}T12:00:00`);
    return (
      Number.isFinite(+d) &&
      d.getFullYear() >= 1900 &&
      d.getFullYear() <= 2100 &&
      dateKey(d) === value
    );
  };
  function validPlan(p) {
    return (
      p &&
      typeof p.id === "string" &&
      p.id.length > 0 &&
      p.id.length <= 80 &&
      typeof p.title === "string" &&
      p.title.trim().length > 0 &&
      p.title.length <= 120 &&
      typeof p.note === "string" &&
      p.note.length <= 1000 &&
      validDate(p.date) &&
      devices.some((d) => d.id === p.deviceId) &&
      statuses.includes(p.status)
    );
  }
  function parsePlans(raw) {
    const rows = JSON.parse(raw || "[]");
    if (
      !Array.isArray(rows) ||
      rows.length > 500 ||
      rows.some((p) => !validPlan(p)) ||
      new Set(rows.map((p) => p.id)).size !== rows.length
    )
      throw Error("Invalid saved plans");
    return rows.map(({ id, title, note, date, deviceId, status }) => ({
      id,
      title,
      note,
      date,
      deviceId,
      status,
    }));
  }
  function monthDays(date) {
    const first = new Date(date.getFullYear(), date.getMonth(), 1, 12);
    const offset = (first.getDay() + 6) % 7;
    return Array.from(
      { length: 42 },
      (_, i) => new Date(first.getFullYear(), first.getMonth(), 1 - offset + i, 12),
    );
  }
  window.P2MaintenanceData = { KEY, validDate, validPlan, parsePlans, monthDays, dateKey };
  if (!document.getElementById("maintenanceView")) return;
  const root = document.getElementById("maintenanceView"),
    $ = (id) => document.getElementById(id);
  const say = (zh, en) => (document.documentElement.lang.startsWith("en") ? en : zh);
  const locale = () => say("zh-CN", "en-GB");
  const deviceName = (id) =>
    say("喷涂设备 ", "Spray unit ") +
    String(devices.find((d) => d.id === id)?.number || "").padStart(2, "0");
  const label = (status) =>
    ({
      planned: say("待维护", "Planned"),
      urgent: say("优先处理", "Priority"),
      complete: say("已完成", "Complete"),
      cancelled: say("已取消", "Cancelled"),
    })[status];
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  let plans = [],
    storageError = "",
    selected = dateKey(new Date()),
    month = new Date(),
    page = 0,
    editId = null,
    filter = "all",
    view = "floor",
    brief = null,
    fromSuggestion = null;
  // Proposals come from P2Briefing; they never enter `plans` until a person saves one.
  const proposals = () => (brief ? P2Briefing.pending(brief) : []);
  const proposalsOn = (key) => proposals().filter((c) => c.date === key);
  try {
    plans = parsePlans(localStorage.getItem(KEY));
  } catch {
    storageError = say(
      "无法读取已保存的维护计划。请检查浏览器存储。",
      "Saved maintenance plans could not be read. Check browser storage.",
    );
  }
  root.innerHTML = `<div class="maintenance-toolbar"><div class="maintenance-month-heading"><h2 id="maintenanceMonth"></h2><p id="maintenanceSummary"></p></div><div class="maintenance-month-controls"><button id="monthPrevious" class="ds-btn ds-btn--icon ds-btn--sm"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14 7-5 5 5 5"/></svg></button><button id="monthToday" class="ds-btn ds-btn--text ds-btn--sm"></button><button id="monthNext" class="ds-btn ds-btn--icon ds-btn--sm"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m10 7 5 5-5 5"/></svg></button></div><button id="suggestionJump" class="suggestion-jump ds-chip" type="button" hidden></button><button id="planAdd" class="plan-primary ds-btn ds-btn--filled"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg><span id="planAddLabel"></span></button></div>
    <p id="planNotice" role="status" hidden></p><div class="maintenance-layout"><section class="maintenance-calendar" aria-labelledby="maintenanceMonth"><div id="calendarWeekdays" class="calendar-weekdays"></div><div id="calendarDays" class="calendar-days"></div><div id="calendarLegend" class="calendar-legend"></div></section>
    <section class="maintenance-agenda" aria-labelledby="agendaDate"><header><button id="calendarBack" class="ds-btn ds-btn--icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 12H5m6-6-6 6 6 6"/></svg></button><div><p class="agenda-kicker" id="agendaKicker"></p><h2 id="agendaDate"></h2><span id="agendaCount"></span></div><select id="planFilter" data-ds-select></select></header><div id="agendaList"></div><footer id="agendaPages"><button id="agendaPrevious" class="ds-btn ds-btn--icon ds-btn--sm"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14 7-5 5 5 5"/></svg></button><span id="agendaPage"></span><button id="agendaNext" class="ds-btn ds-btn--icon ds-btn--sm"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m10 7 5 5-5 5"/></svg></button></footer></section></div>`;
  const dialog = el("dialog", "plan-dialog ds-sheet");
  dialog.id = "planDialog";
  dialog.setAttribute("aria-labelledby", "planDialogTitle");
  dialog.innerHTML = `<form id="planForm"><header><h2 id="planDialogTitle"></h2><button id="planClose" class="ds-btn ds-btn--icon" type="button"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></header><label for="planTitle" id="planTitleLabel"></label><input id="planTitle" maxlength="120" required autocomplete="off"><div class="plan-form-row"><div><label for="planDevice" id="planDeviceLabel"></label><select id="planDevice"></select></div><div><label for="planDate" id="planDateLabel"></label><input id="planDate" type="date" min="1900-01-01" max="2100-12-31" required></div></div><label for="planStatus" id="planStatusLabel"></label><select id="planStatus"></select><label for="planNote" id="planNoteLabel"></label><textarea id="planNote" maxlength="1000" rows="3"></textarea><p id="planFormError" role="alert" hidden></p><footer><button id="planCancel" class="ds-btn ds-btn--text" type="button"></button><button id="planSave" class="plan-primary ds-btn ds-btn--filled" type="submit"></button></footer></form>`;
  document.body.append(dialog);
  function notice(message) {
    $("planNotice").textContent = message;
    $("planNotice").hidden = !message;
  }
  function commit(next) {
    if (!canWrite()) return false;
    try {
      if (storageError) throw Error(storageError);
      if (next.length > 500)
        throw Error(say("最多保存 500 条维护计划。", "Up to 500 maintenance plans can be saved."));
      localStorage.setItem(KEY, JSON.stringify(next));
      plans = next;
      dispatchEvent(new Event("phase2:maintenance"));
      notice("");
      return true;
    } catch (error) {
      notice(
        error.message || say("保存失败，请检查浏览器存储。", "Save failed. Check browser storage."),
      );
      return false;
    }
  }
  function show(next) {
    view = next === "maintenance" ? "maintenance" : "floor";
    $("equipmentFloor").hidden = view !== "floor";
    root.hidden = view !== "maintenance";
    document.querySelectorAll("[data-equipment-tab]").forEach((b) => {
      const active = b.dataset.equipmentTab === view;
      b.setAttribute("aria-selected", String(active));
      b.tabIndex = active ? 0 : -1;
    });
    if (view === "maintenance") render();
  }
  function selectDate(key, focus = false) {
    if (!validDate(key)) return;
    selected = key;
    month = new Date(key + "T12:00:00");
    page = 0;
    render();
    if (focus) root.querySelector(`[data-date="${key}"]`)?.focus({ preventScroll: true });
  }
  function updateDialogText() {
    $("planDialogTitle").textContent = editId
      ? say("编辑维护计划", "Edit maintenance plan")
      : say("安排维护", "Schedule maintenance");
    const texts = {
      planTitleLabel: ["维护事项", "Task"],
      planDeviceLabel: ["设备", "Equipment"],
      planDateLabel: ["日期", "Date"],
      planStatusLabel: ["状态", "Status"],
      planNoteLabel: ["备注（可选）", "Note (optional)"],
      planCancel: ["取消", "Cancel"],
      planSave: ["保存计划", "Save plan"],
    };
    for (const [id, pair] of Object.entries(texts)) $(id).textContent = say(...pair);
    $("planClose").ariaLabel = say("关闭", "Close");
    const oldDevice = $("planDevice").value,
      oldStatus = $("planStatus").value;
    $("planDevice").replaceChildren(
      ...devices.map((d) => {
        const o = el("option", "", deviceName(d.id));
        o.value = d.id;
        return o;
      }),
    );
    $("planStatus").replaceChildren(
      ...statuses.map((s) => {
        const o = el("option", "", label(s));
        o.value = s;
        return o;
      }),
    );
    if (oldDevice) $("planDevice").value = oldDevice;
    if (oldStatus) $("planStatus").value = oldStatus;
  }
  function add(
    deviceId = window.HAportal?.getEquipmentSelection(),
    existing = null,
    proposal = null,
  ) {
    if (!canWrite()) return;
    editId = existing?.id || null;
    fromSuggestion = proposal;
    updateDialogText();
    $("planForm").reset();
    $("planTitle").value = existing?.title || "";
    $("planTitle").setCustomValidity("");
    $("planDevice").value = existing?.deviceId || deviceId || devices[0].id;
    $("planDate").value = existing?.date || selected;
    $("planStatus").value = existing?.status || "planned";
    $("planNote").value = existing?.note || "";
    if (proposal) {
      $("planTitle").value = say(
        "更换喷枪（据电压推断，人工确认）",
        "Gun change (inferred from voltage, confirmed)",
      );
      $("planDate").value = proposal.date;
      $("planStatus").value = "complete";
      $("planNote").value = say(
        `依据：前段稳态截至 ${proposal.before_end.replace("T", " ")}，电压 ${proposal.voltage_before} V；` +
          `后段稳态始于 ${proposal.after_start.replace("T", " ")}，电压 ${proposal.voltage_after} V（${proposal.step_volts} V，电流约 ${proposal.current} A）。稳态边界不是精确启停时间，请核对设备后保存。`,
        `Evidence: preceding steady segment ends ${proposal.before_end.replace("T", " ")} at ${proposal.voltage_before} V; ` +
          `next steady segment starts ${proposal.after_start.replace("T", " ")} at ${proposal.voltage_after} V (${proposal.step_volts} V, about ${proposal.current} A). These are not exact stop/start times; check the unit before saving.`,
      );
      if(proposal.source==='plc'){
        $('planTitle').value=say('更换喷枪（PLC记录，人工核实）','Gun change (PLC evidence, reviewed)');
        $('planNote').value=plcEvidence(proposal);
      }
    }
    $("planFormError").hidden = true;
    dialog.showModal();
    $("planTitle").focus();
  }
  function render() {
    $("planAdd").hidden = !canWrite();
    if ($("equipmentPlan")) $("equipmentPlan").hidden = !canWrite();
    $("maintenanceMonth").textContent = month.toLocaleDateString(locale(), {
      year: "numeric",
      month: "long",
    });
    const monthKey = dateKey(month).slice(0, 7);
    const monthly = plans.filter((p) => p.date.startsWith(monthKey));
    const pending = monthly.filter((p) => ["planned", "urgent"].includes(p.status)).length;
    const completed = monthly.filter((p) => p.status === "complete").length;
    $("maintenanceSummary").textContent = say(
      `本月 ${pending} 项待办 · ${completed} 项已完成`,
      `${pending} planned · ${completed} completed this month`,
    );
    $("agendaKicker").textContent = say("当日安排", "Daily agenda");
    $("monthToday").textContent = say("今天", "Today");
    $("planAddLabel").textContent = say("安排维护", "Schedule");
    $("monthPrevious").ariaLabel = say("上个月", "Previous month");
    $("monthNext").ariaLabel = say("下个月", "Next month");
    $("calendarBack").ariaLabel = say("返回日历", "Back to calendar");
    $("calendarWeekdays").replaceChildren(
      ...say("一 二 三 四 五 六 日", "Mon Tue Wed Thu Fri Sat Sun")
        .split(" ")
        .map((t) => el("span", "", t)),
    );
    const today = dateKey(new Date());
    $("calendarDays").replaceChildren(
      ...monthDays(month).map((day) => {
        const key = dateKey(day),
          rows = plans.filter((p) => p.date === key && p.status !== "cancelled");
        const b = el("button", "calendar-day");
        b.type = "button";
        b.dataset.date = key;
        b.dataset.outside = String(day.getMonth() !== month.getMonth());
        b.dataset.today = String(key === today);
        if (key === today) b.setAttribute("aria-current", "date");
        b.setAttribute("aria-pressed", String(key === selected));
        b.tabIndex = key === selected ? 0 : -1;
        b.ariaLabel =
          day.toLocaleDateString(locale(), { month: "long", day: "numeric", weekday: "long" }) +
          say(`，${rows.length} 条计划`, `, ${rows.length} plans`);
        b.append(el("span", "calendar-number", day.getDate()));
        const markers = el("span", "calendar-markers");
        for (const status of [...new Set(rows.map((p) => p.status))]) {
          const mark = el("i");
          mark.dataset.status = status;
          markers.append(mark);
        }
        const suggested = proposalsOn(key).length;
        if (suggested) {
          const mark = el("i");
          mark.dataset.status = "suggested";
          markers.append(mark);
          b.dataset.suggested = "true";
        }
        b.append(markers);
        if (rows.length) {
          const caption = el("span", "calendar-caption", rows[0].title);
          caption.dataset.status = rows[0].status;
          caption.title = rows[0].title;
          b.append(caption);
          if (rows.length > 1) b.append(el("small", "", `+${rows.length - 1}`));
        } else if (suggested) {
          const plc=proposalsOn(key).some(c=>c.source==='plc');
          b.append(el("span", "calendar-caption is-suggested", plc?say('枪号变化','Gun ID change'):say("疑似换枪", "Gun change?")));
        }
        if (suggested) b.ariaLabel += say("，有换枪线索待核实", ", gun-change evidence to review");
        b.onclick = () => {
          selectDate(key);
          root.dataset.mobilePane = "agenda";
        };
        return b;
      }),
    );
    $("calendarLegend").replaceChildren(
      ...[...statuses.filter((s) => s !== "cancelled"), "suggested"].map((s) => {
        const row = el("span");
        const mark = el("i");
        mark.dataset.status = s;
        row.append(
          mark,
          el(
            "span",
            "",
            s === "suggested" ? say("换枪线索（待核实）", "Gun-change evidence") : label(s),
          ),
        );
        return row;
      }),
    );
    const waiting = proposals();
    $("suggestionJump").hidden = !waiting.length;
    $("suggestionJump").textContent = say(
      `换枪线索 ${waiting.length} 条待核实`,
      `${waiting.length} gun-change records to review`,
    );
    const count = plans.filter((p) => ["planned", "urgent"].includes(p.status)).length;
    $("maintenanceCount").textContent = count;
    $("maintenanceCount").hidden = !count;
    $("agendaDate").textContent = new Date(selected + "T12:00:00").toLocaleDateString(locale(), {
      month: "short",
      day: "numeric",
    });
    $("planFilter").replaceChildren(
      ...[["all", say("全部", "All")], ...statuses.map((s) => [s, label(s)])].map(
        ([value, text]) => {
          const o = el("option", "", text);
          o.value = value;
          return o;
        },
      ),
    );
    $("planFilter").value = filter;
    $("planFilter").ariaLabel = say("筛选维护状态", "Filter plan status");
    const rows = plans
      .filter((p) => p.date === selected && (filter === "all" || p.status === filter))
      .sort((a, b) => statuses.indexOf(a.status) - statuses.indexOf(b.status));
    const size = innerHeight < 740 ? 2 : 3,
      pages = Math.max(1, Math.ceil(rows.length / size));
    page = Math.min(page, pages - 1);
    const weekday = new Date(selected + "T12:00:00").toLocaleDateString(locale(), { weekday: "long" });
    $("agendaCount").textContent = say(`${weekday} · ${rows.length} 项计划`, `${weekday} · ${rows.length} plans`);
    $("agendaList").replaceChildren();
    for (const c of proposalsOn(selected)) $("agendaList").append(proposalCard(c));
    if (!rows.length && !proposalsOn(selected).length) {
      const empty = el("div", "agenda-empty");
      empty.append(el("h3", "", say("当天暂无安排", "No plans for this day")));
      empty.append(el("p", "", say("为设备检查或维护添加一项计划。", "Schedule an inspection or service.")));
      const b = el("button", "ds-btn ds-btn--tonal", say("安排维护", "Schedule maintenance"));
      b.onclick = () => add();
      if (canWrite()) empty.append(b);
      $("agendaList").append(empty);
    }
    for (const p of rows.slice(page * size, (page + 1) * size)) {
      const item = el("article", "agenda-item");
      item.dataset.planId = p.id;
      item.dataset.status = p.status;
      const heading = el("h3", "", p.title);
      heading.title = p.title;
      item.append(
        heading,
        el("p", "agenda-meta", `${deviceName(p.deviceId)} · ${label(p.status)}`),
      );
      if (p.note) {
        const note = el("p", "agenda-note", p.note);
        note.title = p.note;
        item.append(note);
      }
      const actions = el("div", "agenda-actions");
      const edit = el("button", "", say("编辑", "Edit"));
      edit.onclick = () => add(p.deviceId, p);
      actions.append(edit);
      const done = el(
        "button",
        "",
        ["complete", "cancelled"].includes(p.status)
          ? say("恢复待办", "Reopen")
          : say("标记完成", "Complete"),
      );
      done.onclick = () => {
        if (
          commit(
            plans.map((r) =>
              r.id === p.id
                ? {
                    ...r,
                    status: ["complete", "cancelled"].includes(p.status) ? "planned" : "complete",
                  }
                : r,
            ),
          )
        )
          render();
      };
      actions.append(done);
      if (p.status !== "cancelled") {
        const cancel = el("button", "", say("取消计划", "Cancel plan"));
        cancel.onclick = () => {
          if (commit(plans.map((r) => (r.id === p.id ? { ...r, status: "cancelled" } : r))))
            render();
        };
        actions.append(cancel);
      }
      if (canWrite()) item.append(actions);
      $("agendaList").append(item);
    }
    $("agendaPages").hidden = pages <= 1;
    $("agendaPage").textContent = `${page + 1} / ${pages}`;
    $("agendaPrevious").disabled = page === 0;
    $("agendaNext").disabled = page >= pages - 1;
    $("agendaPrevious").ariaLabel = say("上一页计划", "Previous plans");
    $("agendaNext").ariaLabel = say("下一页计划", "Next plans");
    if (storageError) notice(storageError);
    if (dialog.open) updateDialogText();
  }
  function plcEvidence(c){
    const r=c.record,when=t=>t.replace('T',' ').replace(/\.\d+\+08:00$/,'');
    const resets=(r.counter_resets||[]).map(x=>`${when(x.observed_at)} ${x.field}: ${Number(x.before).toLocaleString(undefined,{maximumFractionDigits:3})} → ${x.after}`).join('；');
    const powered=r.first_powered_observation;
    return say(`枪号切换：${when(r.observed_at)}，${r.previous_gun_id} → ${r.gun_id}。${resets?'计数重置：'+resets+'。':''}${powered?'随后首次观测到带电：'+when(powered.observed_at)+'。':''}时间为采集接收时刻，机械更换完成时间需现场核实。`,
      `Gun ID changed ${when(r.observed_at)}: ${r.previous_gun_id} → ${r.gun_id}. ${resets?'Counter resets: '+resets+'. ':''}${powered?'First subsequent powered observation: '+when(powered.observed_at)+'. ':''}These are reception times; confirm the physical replacement time on site.`);
  }
  function proposalCard(c) {
    const item = el("article", "agenda-item agenda-proposal");
    item.dataset.status = "suggested";
    const strength =
      c.strength === "clear"
        ? say("电压下台阶明显", "clear voltage step")
        : say("电压下台阶一般", "moderate voltage step");
    item.append(
      el("p", "proposal-kicker", c.source==='plc'?say('PLC 记录 · 待核实','PLC evidence · to review'):say("Vega 推断 · 待确认", "Vega's proposal · to review")),
      el("h3", "", c.source==='plc'?say('检测到枪号切换','Gun ID change observed'):say("疑似更换喷枪", "Possible gun change")),
      el(
        "p",
        "agenda-meta",
        c.source==='plc'?`${c.record.previous_gun_id} → ${c.record.gun_id}`:say(
          `稳态电压 ${c.voltage_before} → ${c.voltage_after} V（${c.step_volts} V）· ${strength}`,
          `Steady voltage ${c.voltage_before} → ${c.voltage_after} V (${c.step_volts} V) · ${strength}`,
        ),
      ),
      el(
        "p",
        "agenda-note",
        c.source==='plc'?say(`枪号变化 ${c.record.observed_at.slice(11,19)}；机械更换时间待核实。`,`Gun ID changed ${c.record.observed_at.slice(11,19)}; physical replacement time unconfirmed.`):say(
          `前段稳态截至 ${c.before_end.slice(5, 16).replace("T", " ")}，后段稳态始于 ${c.after_start.slice(5, 16).replace("T", " ")}。这不是精确启停时间；换枪仍是推断。`,
          `Previous steady segment ends ${c.before_end.slice(5, 16).replace("T", " ")}; next starts ${c.after_start.slice(5, 16).replace("T", " ")}. These are not exact stop/start times; the replacement remains an inference.`,
        ),
      ),
    );
    if(c.source==='plc'){
      const detail=el('details','plc-evidence');
      detail.append(el('summary','',say('查看 PLC 证据','View PLC evidence')),el('p','',plcEvidence(c)));
      item.append(detail);
    }
    const actions = el("div", "agenda-actions");
    const confirm = el("button", "proposal-confirm ds-btn ds-btn--filled ds-btn--sm", say("确认并记录", "Confirm & record"));
    confirm.onclick = () => add(undefined, null, c);
    const curve = el("button", "", say("查看曲线", "View curve"));
    curve.onclick = () => window.HAportal?.exploreData(c.link.start, c.link.end, c.link.fields);
    const dismiss = el("button", "", say("不是换枪", "Not a change"));
    dismiss.onclick = () => P2Briefing.decide(c, "dismissed");
    if (canWrite()) actions.append(confirm, curve, dismiss);
    else actions.append(curve);
    item.append(actions);
    return item;
  }
  function focusDate(key) {
    show("maintenance");
    selectDate(key);
    root.dataset.mobilePane = "agenda";
  }
  $("suggestionJump").onclick = () => {
    const waiting = proposals();
    if (waiting.length) focusDate(waiting.at(-1).date);
  };
  document.querySelectorAll("[data-equipment-tab]").forEach((b) => {
    b.onclick = () => show(b.dataset.equipmentTab);
    b.onkeydown = (e) => {
      if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) {
        e.preventDefault();
        show(
          e.key === "Home"
            ? "floor"
            : e.key === "End"
              ? "maintenance"
              : view === "floor"
                ? "maintenance"
                : "floor",
        );
        document.querySelector('[data-equipment-tab][aria-selected="true"]').focus();
      }
    };
  });
  $("monthPrevious").onclick = () =>
    selectDate(dateKey(new Date(month.getFullYear(), month.getMonth() - 1, 1, 12)));
  $("monthNext").onclick = () =>
    selectDate(dateKey(new Date(month.getFullYear(), month.getMonth() + 1, 1, 12)));
  $("monthToday").onclick = () => selectDate(dateKey(new Date()));
  $("planAdd").onclick = () => add();
  $("calendarBack").onclick = () => {
    root.dataset.mobilePane = "calendar";
    root.querySelector(`[data-date="${selected}"]`)?.focus();
  };
  $("planFilter").onchange = () => {
    filter = $("planFilter").value;
    page = 0;
    render();
  };
  $("agendaPrevious").onclick = () => {
    page--;
    render();
  };
  $("agendaNext").onclick = () => {
    page++;
    render();
  };
  $("planClose").onclick = $("planCancel").onclick = () => dialog.close();
  dialog.addEventListener("close", () => (fromSuggestion = null));
  $("planTitle").oninput = () => $("planTitle").setCustomValidity("");
  $("planForm").onsubmit = (e) => {
    e.preventDefault();
    const p = {
      id: editId || crypto.randomUUID(),
      title: $("planTitle").value.trim(),
      note: $("planNote").value.trim(),
      date: $("planDate").value,
      deviceId: $("planDevice").value,
      status: $("planStatus").value,
    };
    if (!validPlan(p)) {
      $("planFormError").textContent = say(
        "请输入有效事项、日期和设备。",
        "Enter a valid task, date and equipment.",
      );
      $("planFormError").hidden = false;
      return;
    }
    if (editId && !plans.some((r) => r.id === editId)) {
      $("planFormError").textContent = say(
        "计划已在其他窗口更改，请重新打开。",
        "Plan changed in another window. Reopen it.",
      );
      $("planFormError").hidden = false;
      return;
    }
    if (!commit(editId ? plans.map((r) => (r.id === editId ? p : r)) : [...plans, p])) {
      $("planFormError").textContent = $("planNotice").textContent;
      $("planFormError").hidden = false;
      return;
    }
    if (fromSuggestion) P2Briefing.decide(fromSuggestion, "accepted");
    fromSuggestion = null;
    dialog.close();
    filter = "all";
    selectDate(p.date);
    show("maintenance");
    root.dataset.mobilePane = "agenda";
  };
  $("calendarDays").onkeydown = (e) => {
    const key = e.target.closest("[data-date]")?.dataset.date;
    if (!key) return;
    const d = new Date(key + "T12:00:00"),
      moves = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 };
    if (e.key in moves) d.setDate(d.getDate() + moves[e.key]);
    else if (e.key === "Home") d.setDate(d.getDate() - ((d.getDay() + 6) % 7));
    else if (e.key === "End") d.setDate(d.getDate() + 6 - ((d.getDay() + 6) % 7));
    else if (e.key === "PageUp" || e.key === "PageDown")
      d.setMonth(d.getMonth() + (e.key === "PageUp" ? -1 : 1), 1);
    else return;
    e.preventDefault();
    selectDate(dateKey(d), true);
  };
  addEventListener("storage", (e) => {
    if (e.key !== KEY && e.key !== null) return;
    try {
      plans = parsePlans(localStorage.getItem(KEY));
      storageError = "";
    } catch {
      storageError = say(
        "无法读取维护计划，未覆盖原记录。",
        "Could not read maintenance plans. Stored records were preserved.",
      );
    }
    render();
  });
  addEventListener("resize", () => {
    if (view === "maintenance") render();
  });
  new MutationObserver(render).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["lang"],
  });
  addEventListener("phase2:suggestions", render);
  window.P2Briefing?.load()
    .then((data) => {
      brief = data;
      render();
    })
    .catch(() => {});
  window.P2Maintenance = {
    show,
    add,
    focusDate,
    getPlans: () => plans.map((p) => ({ ...p })),
    getDate: () => selected,
    getView: () => view,
  };
  render();
})();
