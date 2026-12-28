/* Presentation for the real-time page: dual working-time outputs (electrode life & feed anomaly). */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const say = (zh, en) => P2.say(zh, en);
  const e = value => P2.escape(String(value ?? ''));
  const text = (id, value) => { const node = $(id); if (node && node.textContent !== value) node.textContent = value; };
  const riskKeys = ['voltage', 'feedrate'];
  const names = { voltage: ['电压（低压）', 'Voltage (low)'], feedrate: ['送粉速率', 'Feed rate'] };
  const riskName = k => say(...names[k]);
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const validScore = v => finite(v) && v >= 0 && v <= 1;
  const hoursStr = v => finite(v) ? P2.fmt(v, 1) + ' h' : '—';
  let last = null, lastReason = '';

  function values(s) {
    const ready = s?.status === 'ok';
    const outputs = ready ? s.outputs : null;
    const board = ready ? s.booth2 : null;
    const vChan = board?.voltage;
    const fChan = board?.feed;
    const vMin = vChan?.processing_eligible && finite(vChan.predicted_remaining_min) ? vChan.predicted_remaining_min : null;
    const fMin = fChan?.processing_eligible && finite(fChan.predicted_remaining_min) ? fChan.predicted_remaining_min : null;
    const vHours = finite(vMin) ? vMin / 60 : (finite(outputs?.rul_hours) ? outputs.rul_hours : null);
    const fHours = finite(fMin) ? fMin / 60 : (finite(outputs?.feed_remaining_min) ? outputs.feed_remaining_min / 60 : null);
    const alarm = k => {
      if (k === 'voltage' && (vChan?.alarm_latched || vChan?.alarm_triggered)) return true;
      if (k === 'feedrate' && (fChan?.alarm_latched || fChan?.alarm_triggered)) return true;
      return validScore(outputs?.risk_by_type?.[k]) && validScore(outputs?.alarm_thresholds?.[k]) && outputs?.alarm_by_type?.[k] === true;
    };
    return {
      ready, outputs, board, vChan, fChan,
      vMin, fMin, vHours, fHours,
      risk: k => outputs?.risk_by_type?.[k],
      threshold: k => outputs?.alarm_thresholds?.[k],
      alarm,
    };
  }

  function decision(v, k) {
    if (v.alarm(k)) return say('已触发预警', 'Alert triggered');
    if (!validScore(v.risk(k))) return v.ready ? say('正常监测', 'Monitoring') : say('暂无预测', 'Unavailable');
    if (!validScore(v.threshold(k))) return say('仅评分', 'Score only');
    return say('未达阈值', 'Below threshold');
  }

  function riskRows(v) {
    return riskKeys.map(k =>
      `<div class="risk-score-row" data-production-risk="${k}"><span>${e(riskName(k))}</span><strong>${validScore(v.risk(k)) ? P2Display.percent(v.risk(k)) : '—'}</strong><small>${e(decision(v, k))}</small></div>`
    ).join('');
  }

  function draw(s, reason = '') {
    last = s; lastReason = reason;
    const v = values(s), alert = riskKeys.some(v.alarm);
    const rulCard = document.querySelector('.rul-card');
    const voltageAlert = v.alarm('voltage');
    if (rulCard) rulCard.dataset.alert = String(voltageAlert);
    const caption = $('rulLabel') || document.querySelector('.rul-readout > span');
    if (caption) caption.textContent = say('电极剩余带电时间', 'Electrode working life');
    const rulAlertState = $('rulAlertState');
    if (rulAlertState) {
      rulAlertState.hidden = !voltageAlert;
      rulAlertState.textContent = voltageAlert ? say('预警已触发', 'Alert active') : '';
    }
    P2Display.readout($('rulValue'), hoursStr(v.vHours));
    if (!finite(v.vHours)) {
      $('gaugeCanvas').innerHTML = '<path d="M40 119A120 120 0 0 1 280 119" fill="none" stroke="var(--ds-outline-variant)" stroke-width="7"/>';
      $('gaugeCanvas').setAttribute('aria-label', say('电极剩余带电时间暂不可用', 'Electrode working life unavailable'));
    }
    text('productionLifeRange', finite(v.vMin)
      ? say(`约 ${P2.fmt(v.vMin, 1)} 分钟（带电）`, `~${P2.fmt(v.vMin, 1)} min energized`)
      : !v.ready ? reason : say('等待电极剩余时间模型预测', 'Awaiting electrode life forecast'));

    text('pressureTimeTitle', say('距送粉异常时间', 'Time to feed anomaly'));
    const feedAlert = v.alarm('feedrate');
    text('pressureTimeState', !v.ready ? say('等待预测', 'Pending')
      : !finite(v.fHours) ? say('暂无估计', 'Unavailable')
      : feedAlert ? say('预警已触发', 'Alert active') : say('模型估计', 'Estimate'));
    text('pressureEtaValue', finite(v.fHours) ? P2.fmt(v.fHours, 1) : '—');
    text('pressureEtaUnit', finite(v.fHours) ? say('小时', 'h') : '');
    text('pressureEtaNote', finite(v.fMin)
      ? say(`约 ${P2.fmt(v.fMin, 1)} 分钟（带电）`, `~${P2.fmt(v.fMin, 1)} min energized`)
      : !v.ready ? (reason || say('等待可用预测', 'Waiting for a prediction')) : say('等待送粉速率异常模型预测', 'Awaiting feed anomaly forecast'));
    document.querySelector('.pressure-time-card').dataset.alert = String(feedAlert);

    const risk = $('riskSummary');
    risk.innerHTML = riskRows(v) + `<div class="production-risk-window">${e(say('双目标监控 · 150 工作分钟预警门槛', 'Dual target · 150 working-min threshold'))}</div>`;
    risk.dataset.tone = alert ? 'alarm' : 'normal';
    const riskCaption = document.querySelector('[data-stage-block="3"] .pipeline-head strong');
    if (riskCaption) { riskCaption.removeAttribute('data-i18n'); riskCaption.textContent = say('风险判断', 'Risk assessment'); }

    const stamp = Date.parse(v.board?.last_processing_at || s?.timestamp);
    const time = Number.isFinite(stamp) ? new Date(stamp).toLocaleTimeString(P2.lang() === 'en' ? 'en-GB' : 'zh-CN', { timeZone: 'Asia/Shanghai', hour12: false }) : '—';
    text('productionPredictionAt', v.ready
      ? say(`更新于 ${time}`, `Updated ${time}`)
      : reason || say('等待可用预测', 'Waiting for a prediction'));
    text('riskBadge', !v.ready ? say('等待预测', 'Awaiting') : alert ? say('风险预警', 'Alert') : say('双输出就绪', 'Dual ready'));
    $('riskBadge').title = v.ready ? say('电极剩余带电时间与距送粉异常时间（带电工作时长）', 'Electrode working life and time to feed anomaly') : reason;
    $('riskBadge').className = 'status-pill ' + (alert ? 'danger' : 'pending');
    const aiDiag = $('realtimeAiDiagnose');
    if (aiDiag) {
      aiDiag.dataset.alert = String(alert);
      aiDiag.textContent = alert ? say('⚡ AI 诊断', '⚡ AI Triage') : say('⚡ 问 Vega', '⚡ Ask Vega');
      aiDiag.onclick = () => {
        const copilot = (window.top && window.top.P2VegaCopilot) || window.P2VegaCopilot;
        if (!copilot) return;
        const ch = voltageAlert && feedAlert ? 'both' : voltageAlert ? 'voltage' : feedAlert ? 'feed' : 'auto';
        const summary = say(
          `实时预测 · 电极 ${hoursStr(v.vHours)} · 送粉 ${hoursStr(v.fHours)}`,
          `Realtime · Electrode ${hoursStr(v.vHours)} · Feed ${hoursStr(v.fHours)}`
        );
        if (alert) copilot.diagnose({ page: 'realtime', channel: ch, alert: true, summary });
        else copilot.open({ page: 'realtime', channel: ch, alert: false, summary });
      };
    }

    document.querySelector('.output-tabs').hidden = false;
    document.querySelector('[data-inspect="risk"]').setAttribute('aria-label', say('查看电压与送粉风险', 'View voltage and feed risks'));
    document.querySelectorAll('[data-output-tab]').forEach(button => {
      button.textContent = button.dataset.outputTab === 'pressure' ? say('送粉异常', 'Feed anomaly') : say('电极时间', 'Electrode life');
    });
    if ($('inspectionModal').open) details(s, document.querySelector('[data-output-tab].active')?.dataset.outputTab || 'life', reason);
  }

  function details(s = last, tab = 'life', reason = lastReason) {
    const v = values(s);
    const tableHead = [say('监控通道', 'Channel'), say('风险分数', 'Score'), say('预警阈值', 'Threshold'), say('状态', 'Status')];
    const row = k => `<div class="risk-decision-row"><span>${e(riskName(k))}</span><strong>${validScore(v.risk(k)) ? P2Display.percent(v.risk(k)) : '—'}</strong><span>${validScore(v.threshold(k)) ? P2Display.percent(v.threshold(k)) : '—'}</span><span>${e(decision(v, k))}</span></div>`;
    $('riskScale').innerHTML = `<p class="risk-detail-note">${e(say('围绕下一件低压产品与下一件送粉越界产品开工的剩余带电工作时长判定预警。', 'Alerts track remaining energized working time until the next low-voltage or out-of-range feed product starts.'))}</p><div class="risk-decision-table"><div class="risk-decision-head">${tableHead.map(t => `<span>${e(t)}</span>`).join('')}</div>${riskKeys.map(row).join('')}</div>`;
    document.querySelector('[data-detail="risk"] h3').textContent = say('单件异常判定口径', 'Product failure definitions');
    $('alertFeed').textContent = say('电压通道：有效喷涂段整件平均电压 < 51 V；送粉通道：活动料斗有效喷涂段平均送粉速率 < 9.1 或 > 11.1 g/min。停机不扣减工作寿命，默认预警门槛 150 工作分钟。',
      'Voltage: effective spray mean < 51 V. Feed: active hopper mean < 9.1 or > 11.1 g/min. Downtime does not consume working life; default warning threshold is 150 working min.');
    $('outputWarningReasons').innerHTML = '';
    if (tab === 'pressure') {
      $('completeOutput').innerHTML =
        P2.kv(say('距送粉异常时间（小时）', 'Time to feed anomaly (h)'), hoursStr(v.fHours)) +
        P2.kv(say('距送粉异常时间（工作分钟）', 'Time to feed anomaly (min)'), finite(v.fMin) ? P2.fmt(v.fMin, 1) + say(' 工作分钟', ' working min') : '—') +
        P2.kv(say('模型版本', 'Model version'), v.fChan?.model_version || '—') +
        `<p class="production-detail-note">${e(say('计至下一件送粉速率越界（< 9.1 或 > 11.1 g/min）产品开工，仅累计带电工作时长，停机不扣减。', 'Measured in energized working time until the next out-of-range feed product (< 9.1 or > 11.1 g/min) starts.'))}</p>`;
    } else {
      $('completeOutput').innerHTML =
        P2.kv(say('电极剩余带电时间（小时）', 'Electrode working life (h)'), hoursStr(v.vHours)) +
        P2.kv(say('电极剩余带电时间（工作分钟）', 'Electrode working life (min)'), finite(v.vMin) ? P2.fmt(v.vMin, 1) + say(' 工作分钟', ' working min') : '—') +
        P2.kv(say('模型版本', 'Model version'), v.vChan?.model_version || '—') +
        `<p class="production-detail-note">${e(say('计至下一件低压（< 51 V）产品开工，仅累计带电工作时长，停机不扣减。', 'Measured in energized working time until the next low-voltage (< 51 V) product starts.'))}</p>`;
    }
  }
  window.P2ProductionOutputs = { draw, details };
})();
