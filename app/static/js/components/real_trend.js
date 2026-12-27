/* Pure Plotly layout for instrument trends; values and statistics stay in source units. */
(() => {
  "use strict";
  const escape = (value) =>
    String(value ?? "").replace(
      /[&<>"']/g,
      (character) =>
        ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character],
    );
  const number = (value, locale) =>
    Number.isFinite(value) ? value.toLocaleString(locale, { maximumSignificantDigits: 4 }) : "—";
  const clock = (value) => String(value).replace("T", " ").slice(0, 19);
  const stamp = (value) => Date.parse(String(value).replace(" ", "T").slice(0, 19) + "Z");
  const shift = (value, seconds) =>
    clock(new Date(stamp(value) + seconds * 1000).toISOString().slice(0, 19));
  function alpha(hex, opacity) {
    const match = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(String(hex).trim());
    if (!match) return hex;
    const digits = match[1].length === 3 ? match[1].replace(/./g, "$&$&") : match[1];
    const [r, g, b] = [0, 2, 4].map((i) => parseInt(digits.slice(i, i + 2), 16));
    return `rgba(${r}, ${g}, ${b}, ${opacity})`;
  }
  // Rule zones are shaded only when every plotted sample is in the rule's scope.
  const covers = (scope, ruleScope) =>
    scope === ruleScope || (ruleScope === "energized" && /^feeder[12]$/.test(scope));

  function valueRange(values, limits) {
    let low = Infinity,
      high = -Infinity;
    for (const value of values)
      if (Number.isFinite(value)) {
        if (value < low) low = value;
        if (value > high) high = value;
      }
    if (low > high) return null;
    // Nearby limits stay in view; distant ones would flatten the curve.
    const reach = Math.max((high - low) * 0.6, Math.abs(low + high) * 0.01);
    for (const limit of limits)
      if (limit != null && limit >= low - reach && limit <= high + reach) {
        low = Math.min(low, limit);
        high = Math.max(high, limit);
      }
    const margin = (high - low) * 0.08 || Math.max(Math.abs(high) * 0.05, 0.5);
    return [low - margin, high + margin];
  }

  function build(options) {
    const {
      fields,
      rows,
      rules,
      theme,
      normalized,
      showThresholds,
      scope,
      start,
      end,
      width,
      height,
      gaps = [],
      cursor,
      episode,
      labels,
      locale,
    } = options;
    const compact = width < 720;
    const margin = { l: compact ? 48 : 60, r: 20, t: 36, b: 46 };
    const plotWidth = Math.max(1, width - margin.l - margin.r);
    const panels = normalized ? 1 : fields.length;
    const headingGap = 48,
      statusHeight = 42,
      statusGap = 20;
    const minimum = panels <= 2 ? 130 : panels <= 4 ? 84 : 72;
    const required =
      panels * minimum + (panels - 1) * headingGap + statusGap + statusHeight + margin.t + margin.b;
    const total = Math.round(Math.max(required, Math.min(height, 1080)));
    const plotHeight = total - margin.t - margin.b;
    const panelHeight =
      (plotHeight - statusHeight - statusGap - (panels - 1) * headingGap) / panels;
    const domainOf = (index) => {
      const top = plotHeight - index * (panelHeight + headingGap);
      return [(top - panelHeight) / plotHeight, top / plotHeight];
    };
    const statusTop = statusHeight / plotHeight;
    const statusAxis = "y" + (panels + 1);
    const span = Math.max(1, (stamp(end) - stamp(start)) / 1000 + 1);
    const multiDay = start.slice(0, 10) !== end.slice(0, 10);
    const dateLabel = start.slice(0, 10) + (multiDay ? " — " + end.slice(0, 10) : "");
    const x = rows.map((row) => clock(row.timestamp));
    const layout = {
      height: total,
      margin,
      showlegend: false,
      dragmode: "zoom",
      hovermode: "x unified",
      hoversubplots: "axis",
      spikedistance: -1,
      hoverlabel: {
        bgcolor: theme.panel,
        bordercolor: theme.lineStrong,
        font: { size: 13, color: theme.text },
        namelength: -1,
      },
      shapes: [],
      annotations: [],
      xaxis: {
        type: "date",
        range: [clock(start), clock(end)],
        anchor: statusAxis,
        nticks: plotWidth < 520 ? 4 : 7,
        tickformatstops: multiDay
          ? [
              { dtickrange: [null, 60000], value: "%m-%d %H:%M:%S" },
              { dtickrange: [60000, 86400000], value: "%m-%d %H:%M" },
              { dtickrange: [86400000, null], value: "%m-%d" },
            ]
          : [
              { dtickrange: [null, 60000], value: "%H:%M:%S" },
              { dtickrange: [60000, null], value: "%H:%M" },
            ],
        hoverformat: "%Y-%m-%d %H:%M:%S",
        ticks: "outside",
        ticklen: 5,
        tickcolor: theme.line,
        gridcolor: theme.grid,
        zeroline: false,
        showline: false,
        showspikes: true,
        spikemode: "across",
        spikesnap: "cursor",
        spikethickness: 1,
        spikedash: "solid",
        spikecolor: theme.muted,
        title: {
          text: dateLabel,
          font: { size: 12, color: theme.muted },
          standoff: 8,
        },
      },
    };
    const traces = [];
    const addHeading = (domainTop, text, stats) => {
      layout.annotations.push({
        xref: "paper",
        yref: "paper",
        x: 0,
        xshift: -margin.l + 6,
        y: domainTop,
        yshift: 8,
        xanchor: "left",
        yanchor: "bottom",
        showarrow: false,
        text,
        font: { size: 16, color: theme.text },
      });
      if (stats && !compact)
        layout.annotations.push({
          xref: "paper",
          yref: "paper",
          x: 1,
          y: domainTop,
          yshift: 8,
          xanchor: "right",
          yanchor: "bottom",
          showarrow: false,
          text: stats,
          font: { size: 12, color: theme.muted },
        });
    };
    if (normalized) {
      layout.yaxis = {
        domain: [(statusHeight + statusGap) / plotHeight, 1],
        anchor: "x",
        fixedrange: true,
        nticks: 7,
        tickformat: ".1f",
        gridcolor: theme.grid,
        zeroline: true,
        zerolinecolor: theme.line,
        showline: false,
      };
      addHeading(
        1,
        `<b>${escape(labels.overlay)}</b>`,
      );
      for (const field of fields) {
        const raw = rows.map((row) => (Number.isFinite(row[field.key]) ? row[field.key] : null));
        traces.push({
          type: "scatter",
          mode: "lines",
          x,
          y: raw.map((value) =>
            value == null ? null : (value - (field.mean || 0)) / (field.std || 1),
          ),
          customdata: raw,
          ids: rows.map((row) => row.source_file || ""),
          xaxis: "x",
          yaxis: "y",
          connectgaps: false,
          name: field.name,
          line: { width: 2, color: field.color },
          hovertemplate: `${escape(field.name)}  <b>%{customdata:,.5~g}</b> ${escape(field.unit)}<extra></extra>`,
        });
      }
    } else {
      fields.forEach((field, index) => {
        const axis = index ? "y" + (index + 1) : "y";
        const domain = domainOf(index);
        const rule = showThresholds ? rules.find((item) => item.field === field.key) : null;
        const values = rows.map((row) => (Number.isFinite(row[field.key]) ? row[field.key] : null));
        const range = valueRange(values, rule ? [rule.low, rule.high] : []);
        layout[index ? "yaxis" + (index + 1) : "yaxis"] = {
          domain,
          anchor: "x",
          fixedrange: true,
          ...(range ? { range } : {}),
          nticks: panelHeight < 140 ? 4 : 6,
          tickformat: ",.4~g",
          zeroline: false,
          gridcolor: theme.grid,
          showline: false,
        };
        const limitText = rule
          ? rule.high == null
            ? `≥ ${number(rule.low, locale)}`
            : `${number(rule.low, locale)}–${number(rule.high, locale)}`
          : "";
        addHeading(
          domain[1],
          `<b>${escape(field.name)}</b>  <span style="color:${theme.muted};font-size:13px">${escape(field.displayUnit)}</span>`,
        );
        traces.push({
          type: "scatter",
          mode: "lines",
          x,
          y: values,
          ids: rows.map((row) => row.source_file || ""),
          xaxis: "x",
          yaxis: axis,
          connectgaps: false,
          name: field.name,
          line: { width: 2, color: field.color },
          hovertemplate: `${escape(field.name)}  <b>%{y:,.5~g}</b> ${escape(field.unit)}<extra></extra>`,
        });
        if (!rule) return;
        if (range && covers(scope, rule.scope)) {
          if (rule.low != null && rule.low > range[0])
            layout.shapes.push({
              type: "rect",
              xref: "paper",
              x0: 0,
              x1: 1,
              yref: axis,
              y0: range[0],
              y1: Math.min(rule.low, range[1]),
              fillcolor: alpha(theme.alert, 0.08),
              line: { width: 0 },
              layer: "below",
            });
          if (rule.high != null && rule.high < range[1])
            layout.shapes.push({
              type: "rect",
              xref: "paper",
              x0: 0,
              x1: 1,
              yref: axis,
              y0: Math.max(rule.high, range[0]),
              y1: range[1],
              fillcolor: alpha(theme.alert, 0.08),
              line: { width: 0 },
              layer: "below",
            });
        }
        for (const [value, label, below] of [
          [rule.low, labels.lower, true],
          [rule.high, labels.upper, false],
        ]) {
          if (value == null || !range || value < range[0] || value > range[1]) continue;
          layout.shapes.push({
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            yref: axis,
            y0: value,
            y1: value,
            line: { color: theme.alert, width: 1.2, dash: "dash" },
            opacity: 0.85,
            layer: "below",
          });
          layout.annotations.push({
            xref: "paper",
            x: 1,
            xanchor: "right",
            yref: axis,
            y: value,
            yanchor: below ? "top" : "bottom",
            yshift: below ? -2 : 2,
            showarrow: false,
            text: `${escape(label)} ${number(value, locale)}`,
            font: { size: 12, color: theme.soft },
            bgcolor: alpha(theme.panel, 0.82),
            borderpad: 2,
          });
        }
        // Mark only retained source samples in the rule's eligible operating state.
        const outside = rows.filter(
          (row) =>
            Number.isFinite(row[field.key]) &&
            row[rule.scope] &&
            (row[field.key] < rule.low || (rule.high != null && row[field.key] > rule.high)),
        );
        if (outside.length)
          traces.push({
            type: "scatter",
            mode: "markers",
            x: outside.map((row) => clock(row.timestamp)),
            y: outside.map((row) => row[field.key]),
            ids: outside.map((row) => row.source_file || ""),
            xaxis: "x",
            yaxis: axis,
            name: labels.exceedance,
            marker: { color: theme.alert, size: 7, line: { color: theme.panel, width: 1.5 } },
            hoverinfo: "skip",
            showlegend: false,
          });
      });
    }
    // Operating states share the time axis, so the crosshair reads them too.
    layout["yaxis" + (panels + 1)] = {
      domain: [0, statusTop],
      anchor: "x",
      fixedrange: true,
      range: [2.5, -0.5],
      tickmode: "array",
      tickvals: [0, 1, 2],
      ticktext: labels.states,
      tickfont: { size: 12, color: theme.muted },
      showgrid: false,
      zeroline: false,
      showline: false,
      ticks: "",
    };
    const flag = (name) => rows.map((row) => (row.break ? null : row[name] ? 1 : 0));
    traces.push(
      {
        type: "heatmap",
        x,
        y: [0, 1, 2],
        z: [flag("energized"), flag("feeder1"), flag("feeder2")],
        zmin: 0,
        zmax: 1,
        colorscale: [
          [0, theme.stateOff],
          [0.5, theme.stateOff],
          [0.5, theme.stateOn],
          [1, theme.stateOn],
        ],
        showscale: false,
        xaxis: "x",
        yaxis: statusAxis,
        ygap: 3,
        hoverinfo: "skip",
      },
      {
        type: "scatter",
        mode: "lines",
        x,
        y: rows.map((row) => (row.break ? null : 1)),
        customdata: rows.map((row) =>
          row.break
            ? ""
            : !row.energized
              ? labels.off
              : row.feeder1
                ? labels.feeding(1)
                : row.feeder2
                  ? labels.feeding(2)
                  : labels.energized,
        ),
        xaxis: "x",
        yaxis: statusAxis,
        line: { width: 0, color: "rgba(0,0,0,0)" },
        name: labels.state,
        hovertemplate: `${escape(labels.state)}  %{customdata}<extra></extra>`,
        showlegend: false,
      },
    );
    const wide = gaps
      .map((gap) => ({ ...gap, seconds: (stamp(gap.end) - stamp(gap.start)) / 1000 }))
      .filter((gap) => (gap.seconds / span) * plotWidth >= 3)
      .sort((a, b) => b.seconds - a.seconds)
      .slice(0, 40);
    for (const gap of wide) {
      layout.shapes.push({
        type: "rect",
        xref: "x",
        x0: clock(gap.start),
        x1: clock(gap.end),
        yref: "paper",
        y0: 0,
        y1: 1,
        fillcolor: theme.gap,
        line: { width: 0 },
        layer: "below",
      });
      if ((gap.seconds / span) * plotWidth >= 76)
        layout.annotations.push({
          xref: "x",
          x: shift(gap.start, gap.seconds / 2),
          yref: "paper",
          y: 1,
          yanchor: "top",
          yshift: -4,
          showarrow: false,
          text: `${escape(labels.noRecords)} ${escape(labels.duration(gap.seconds))}`,
          font: { size: 12, color: theme.muted },
        });
    }
    if (episode)
      layout.shapes.push({
        type: "rect",
        xref: "x",
        x0: clock(episode.start),
        x1: shift(episode.end, 1),
        yref: "paper",
        y0: statusTop,
        y1: 1,
        fillcolor: alpha(theme.alert, 0.1),
        line: { color: alpha(theme.alert, 0.55), width: 1, dash: "dot" },
        layer: "below",
      });
    if (cursor)
      layout.shapes.push({
        type: "line",
        xref: "x",
        x0: clock(cursor),
        x1: clock(cursor),
        yref: "paper",
        y0: 0,
        y1: 1,
        line: { color: theme.accent, width: 1.5, dash: "dot" },
      });
    return { traces, layout };
  }
  window.P2RealTrend = { build };
})();
