/* Whole-dataset navigator: hourly energized time, exceedance marks and a range brush. */
(() => {
  "use strict";
  const SVG = "http://www.w3.org/2000/svg";
  const SECOND = 1000,
    MINUTE = 60 * SECOND,
    HOUR = 60 * MINUTE,
    DAY = 24 * HOUR;
  // The instrument clock has no timezone; UTC is used only for arithmetic.
  const stamp = (value) => Date.parse(String(value).replace(" ", "T").slice(0, 19) + "Z");
  const iso = (millis) => new Date(millis).toISOString().slice(0, 19);
  const pad = (value) => String(value).padStart(2, "0");
  const dayLabel = (millis) => {
    const date = new Date(millis);
    return `${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}`;
  };
  const minuteLabel = (millis) => {
    const date = new Date(millis);
    return `${dayLabel(millis)} ${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}`;
  };

  function node(name, attributes, parent) {
    const element = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
    parent.append(element);
    return element;
  }

  function create(host, { onSelect, labels }) {
    const buckets = new Map();
    let bounds = null,
      selection = null,
      preview = null,
      drag = null,
      hoverX = null,
      geometry = null;
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("class", "timeline-svg");
    svg.setAttribute("aria-hidden", "true");
    const base = node("g", {}, svg),
      overlay = node("g", {}, svg);
    const tip = document.createElement("div");
    tip.className = "timeline-tip";
    tip.hidden = true;
    host.replaceChildren(svg, tip);

    function measure() {
      const width = host.clientWidth,
        height = host.clientHeight,
        left = 6,
        right = 6,
        top = 8,
        bottom = height - 18;
      const d0 = Math.floor(bounds.start / DAY) * DAY,
        d1 = Math.ceil((bounds.end + SECOND) / DAY) * DAY;
      const inner = Math.max(1, width - left - right);
      return {
        width,
        height,
        left,
        top,
        bottom,
        inner,
        d0,
        d1,
        days: Math.round((d1 - d0) / DAY),
        perHour: inner / ((d1 - d0) / HOUR),
        x: (t) => left + ((t - d0) / (d1 - d0)) * inner,
        time: (px) => d0 + ((Math.min(Math.max(px, left), left + inner) - left) / inner) * (d1 - d0),
      };
    }

    function clamp(a, b) {
      const start = Math.min(bounds.end, Math.max(bounds.start, Math.min(a, b))),
        end = Math.max(bounds.start, Math.min(bounds.end, Math.max(a, b)));
      return [start, Math.max(start, end)];
    }

    function render() {
      if (!bounds || host.clientWidth <= 0) return;
      const g = (geometry = measure());
      svg.setAttribute("viewBox", `0 0 ${g.width} ${g.height}`);
      svg.setAttribute("width", g.width);
      svg.setAttribute("height", g.height);
      base.replaceChildren();
      const barTop = g.top + 6,
        barHeight = g.bottom - barTop;
      // Recorded-but-empty stretches read as a wash, not as zero activity.
      const gaps = [];
      let previous = Math.floor(bounds.start / HOUR) * HOUR - HOUR;
      for (const hour of [...buckets.keys(), Math.floor(bounds.end / HOUR) * HOUR + HOUR]) {
        if (hour - previous >= 4 * HOUR) gaps.push([previous + HOUR, hour]);
        previous = hour;
      }
      for (const [a, b] of gaps) {
        const x0 = g.x(a),
          x1 = g.x(b);
        node(
          "rect",
          { class: "timeline-gap", x: x0, y: barTop, width: x1 - x0, height: barHeight, rx: 2 },
          base,
        );
        if (x1 - x0 >= 58)
          node(
            "text",
            { class: "timeline-gap-label", x: (x0 + x1) / 2, y: barTop + barHeight / 2 + 4 },
            base,
          ).textContent = labels().noRecords;
      }
      const grid = [],
        active = [],
        idle = [],
        marks = [[], [], []];
      const perDay = g.inner / g.days;
      if (perDay >= 5)
        for (let i = 1; i < g.days; i++) {
          const x = g.x(g.d0 + i * DAY).toFixed(1);
          grid.push(`M${x} ${barTop}V${g.bottom}`);
        }
      const width = Math.max(1, g.perHour - (g.perHour >= 4 ? 1 : 0)).toFixed(2);
      for (const [hour, item] of buckets) {
        const x = g.x(hour).toFixed(2);
        const fraction = Math.min(1, item.energized / 3600);
        if (fraction > 0) {
          const top = (g.bottom - Math.max(2, fraction * barHeight)).toFixed(2);
          active.push(`M${x} ${top}h${width}V${g.bottom}h-${width}Z`);
        } else if (item.rows) idle.push(`M${x} ${g.bottom - 2}h${width}v2h-${width}Z`);
        if (item.exceedances > 0)
          marks[item.exceedances >= 200 ? 2 : item.exceedances >= 40 ? 1 : 0].push(
            `M${x} ${g.top}h${width}v3h-${width}Z`,
          );
      }
      node("path", { class: "timeline-grid", d: grid.join("") }, base);
      node("path", { class: "timeline-idle", d: idle.join("") }, base);
      node("path", { class: "timeline-active", d: active.join("") }, base);
      marks.forEach((path, level) =>
        node("path", { class: `timeline-mark level-${level}`, d: path.join("") }, base),
      );
      node("path", { class: "timeline-axis", d: `M${g.left} ${g.bottom}h${g.inner}` }, base);
      const step = [1, 2, 3, 7, 14, 28].find((days) => days * perDay >= 46) || 28;
      for (let i = 0; i < g.days; i += step) {
        const x = g.x(g.d0 + i * DAY);
        node("path", { class: "timeline-tick", d: `M${x.toFixed(1)} ${g.bottom}v4` }, base);
        node("text", { class: "timeline-label", x: x + 3, y: g.height - 3 }, base).textContent =
          dayLabel(g.d0 + i * DAY);
      }
      drawOverlay();
    }

    function drawOverlay() {
      if (!geometry) return;
      const g = geometry;
      overlay.replaceChildren();
      const current = preview || selection;
      if (current) {
        let x0 = g.x(Math.max(bounds.start, current[0])),
          x1 = g.x(Math.min(bounds.end, current[1]) + SECOND);
        if (x1 - x0 < 4) {
          const middle = (x0 + x1) / 2;
          x0 = middle - 2;
          x1 = middle + 2;
        }
        const whole = current[0] <= bounds.start && current[1] >= bounds.end;
        if (!whole) {
          node(
            "rect",
            { class: "timeline-dim", x: 0, y: 0, width: Math.max(0, x0), height: g.bottom },
            overlay,
          );
          node(
            "rect",
            {
              class: "timeline-dim",
              x: x1,
              y: 0,
              width: Math.max(0, g.width - x1),
              height: g.bottom,
            },
            overlay,
          );
        }
        node(
          "rect",
          {
            class: "timeline-selection" + (preview ? " is-preview" : ""),
            x: x0,
            y: 1,
            width: x1 - x0,
            height: g.bottom - 1,
            rx: 3,
          },
          overlay,
        );
        if (!whole && x1 - x0 >= 16)
          for (const x of [x0, x1])
            node(
              "rect",
              { class: "timeline-handle", x: x - 2, y: g.bottom / 2 - 8, width: 4, height: 16, rx: 2 },
              overlay,
            );
      }
      if (hoverX != null && !drag)
        node("path", { class: "timeline-hover", d: `M${hoverX} 0V${g.bottom}` }, overlay);
    }

    function describe(t) {
      const text = labels(),
        hour = Math.floor(t / HOUR) * HOUR,
        item = buckets.get(hour),
        date = new Date(hour);
      const head = `${date.getUTCFullYear()}-${dayLabel(hour)} ${text.weekdays[date.getUTCDay()]} ${pad(date.getUTCHours())}:00`;
      if (!item) return [head, text.noRecords];
      const lines = [head, item.energized ? text.energized(item.energized) : text.idle];
      if (item.exceedances) lines.push(text.exceedances(item.exceedances));
      return lines;
    }

    function showTip(px, lines) {
      tip.replaceChildren(
        ...lines.map((line, index) => {
          const span = document.createElement(index ? "span" : "strong");
          span.textContent = line;
          return span;
        }),
      );
      tip.hidden = false;
      const width = tip.offsetWidth;
      tip.style.left = Math.min(Math.max(0, px - width / 2), host.clientWidth - width) + "px";
    }

    function pointer(event) {
      return event.clientX - host.getBoundingClientRect().left;
    }

    function modeAt(px) {
      if (!selection) return "brush";
      const g = geometry,
        x0 = g.x(selection[0]),
        x1 = g.x(selection[1] + SECOND);
        if (selection[0] <= bounds.start && selection[1] >= bounds.end) return "brush";
      if (x1 - x0 >= 16 && Math.abs(px - x0) <= 6) return "left";
      if (x1 - x0 >= 16 && Math.abs(px - x1) <= 6) return "right";
      if (x1 - x0 >= 10 && px > x0 && px < x1) return "move";
      return "brush";
    }

    function commit(range) {
      if (selection && range[0] === selection[0] && range[1] === selection[1]) return;
      selection = range;
      drawOverlay();
      onSelect(iso(range[0]), iso(range[1]));
    }

    host.addEventListener("pointerdown", (event) => {
      if (!bounds || !geometry || event.button !== 0) return;
      const px = pointer(event);
      drag = { mode: modeAt(px), px, t: geometry.time(px), origin: selection && [...selection] };
      host.setPointerCapture(event.pointerId);
      tip.hidden = true;
      event.preventDefault();
    });
    host.addEventListener("pointermove", (event) => {
      if (!bounds || !geometry) return;
      const px = pointer(event),
        g = geometry,
        t = g.time(px);
      if (!drag) {
        hoverX = px;
        host.dataset.cursor = modeAt(px);
        drawOverlay();
        showTip(px, describe(t));
        return;
      }
      if (Math.abs(px - drag.px) < 4 && !preview) return;
      if (drag.mode === "move") {
        const span = drag.origin[1] - drag.origin[0];
        let start = Math.round((drag.origin[0] + t - drag.t) / MINUTE) * MINUTE;
        start = Math.max(bounds.start, Math.min(start, bounds.end - span));
        preview = [start, start + span];
      } else if (drag.mode === "left")
        preview = clamp(Math.min(Math.floor(t / HOUR) * HOUR, drag.origin[1] - MINUTE), drag.origin[1]);
      else if (drag.mode === "right")
        preview = clamp(
          drag.origin[0],
          Math.max(Math.ceil(t / HOUR) * HOUR - SECOND, drag.origin[0] + MINUTE),
        );
      else
        preview = clamp(
          Math.floor(Math.min(t, drag.t) / HOUR) * HOUR,
          Math.ceil(Math.max(t, drag.t) / HOUR) * HOUR - SECOND,
        );
      drawOverlay();
      const hours = (preview[1] - preview[0] + SECOND) / HOUR;
      showTip(px, [
        `${minuteLabel(preview[0])} → ${minuteLabel(preview[1] + SECOND)}`,
        labels().span(hours),
      ]);
    });
    const finish = (event) => {
      if (!drag) return;
      const moved = !!preview,
        current = preview,
        start = drag.t;
      drag = null;
      preview = null;
      if (host.hasPointerCapture?.(event.pointerId)) host.releasePointerCapture(event.pointerId);
      tip.hidden = true;
      if (event.type === "pointercancel") return drawOverlay();
      if (moved) commit(current);
      else {
        const day = Math.floor(start / DAY) * DAY;
        commit(clamp(day, day + DAY - SECOND));
      }
    };
    host.addEventListener("pointerup", finish);
    host.addEventListener("pointercancel", finish);
    host.addEventListener("pointerleave", () => {
      if (drag) return;
      hoverX = null;
      tip.hidden = true;
      drawOverlay();
    });
    new ResizeObserver(() => render()).observe(host);

    return {
      setData(start, end, hours) {
        bounds = { start: stamp(start), end: stamp(end) };
        buckets.clear();
        for (const item of hours) {
          const hour = Math.floor(stamp(item.start) / HOUR) * HOUR;
          if (hour + HOUR <= bounds.start || hour > bounds.end) continue;
          const bucket = buckets.get(hour) || { rows: 0, energized: 0, exceedances: 0 };
          bucket.rows += item.rows || 0;
          bucket.energized += item.energized || 0;
          bucket.exceedances += item.exceedances || 0;
          buckets.set(hour, bucket);
        }
        const ordered = [...buckets].sort((a, b) => a[0] - b[0]);
        buckets.clear();
        for (const [hour, bucket] of ordered) buckets.set(hour, bucket);
        render();
      },
      setRange(start, end) {
        selection = bounds ? [stamp(start), stamp(end)] : null;
        drawOverlay();
      },
      render,
    };
  }
  window.P2RealTimeline = { create };
})();
