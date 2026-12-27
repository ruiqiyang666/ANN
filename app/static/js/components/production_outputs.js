/* Presentation for the company real-time page. No cross-model fallback or timer-made predictions. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const say = (zh,en) => P2.say(zh,en);
  const e = value => P2.escape(String(value ?? ''));
  const text = (id,value) => { const node=$(id);if(node&&node.textContent!==value)node.textContent=value; };
  const riskKeys=['voltage','hopper_pressure'];
  const names={voltage:['电压','Voltage'],hopper_pressure:['罐压','Hopper pressure']};
  const riskName=k=>say(...names[k]);
  const finite=v=>typeof v==='number'&&Number.isFinite(v);
  const validScore=v=>finite(v)&&v>=0&&v<=1;
  const validRange=v=>Array.isArray(v)&&v.length===2&&v.every(finite)&&v[0]>=0&&v[0]<=v[1];
  const hours=v=>finite(v)?P2.fmt(v,1)+' h':'—';
  let last=null,lastReason='';

  function values(s) {
    const ready=s?.status==='ok';
    const active=s?.model_id==='active';
    const outputs=ready&&active&&s?.model_kind==='real28'&&(s.seq==null||s.outputs?.seq===s.seq)?s.outputs:null;
    const life=ready&&!active&&s?.life?.model_id===s?.model_id&&s.life.status==='ok'?s.life:null;
    const pressureTime=P2PressureTime.read(outputs);
    const alarm=k=>validScore(outputs?.risk_by_type?.[k])&&validScore(outputs?.alarm_thresholds?.[k])&&outputs?.alarm_by_type?.[k]===true;
    return {ready,outputs,life,hours:outputs?.rul_hours,range:outputs?.rul_interval_hours,
      pressureTime,pressureDisplay:P2PressureTime.format(pressureTime,say,(value,places)=>P2.fmt(value,places)),
      risk:k=>outputs?.risk_by_type?.[k],alarm,
      threshold:k=>outputs?.alarm_thresholds?.[k]};
  }

  function pressureStatus(v,reason) {
    if(!v.ready)return reason||say('等待可用预测','Waiting for a prediction');
    return P2PressureTime.describe(v.pressureTime,say);
  }

  function decision(v,k) {
    if (!validScore(v.risk(k))) return say('暂无预测','Unavailable');
    if (!validScore(v.threshold(k))) return say('仅评分','Score only');
    if (typeof v.outputs?.alarm_by_type?.[k] !== 'boolean') return say('待判定','Awaiting decision');
    return v.alarm(k)?say('已触发预警','Alert triggered'):say('未达阈值','Below threshold');
  }

  function riskRows(v) {
    return riskKeys.map(k=>`<div class="risk-score-row" data-production-risk="${k}"><span>${e(riskName(k))}</span><strong>${validScore(v.risk(k))?P2Display.percent(v.risk(k)):'—'}</strong><small>${e(decision(v,k))}</small></div>`).join('');
  }

  function draw(s,reason='') {
    last=s;lastReason=reason;
    const v=values(s),alert=riskKeys.some(v.alarm);
    const caption=document.querySelector('.rul-readout > span');if(caption)caption.textContent=say('电极剩余带电寿命','Remaining energized electrode life');
    P2Display.readout($('rulValue'),hours(v.hours));
    if(!finite(v.hours)){
      $('gaugeCanvas').innerHTML='<path d="M40 119A120 120 0 0 1 280 119" fill="none" stroke="var(--ds-outline-variant)" stroke-width="7"/>';
      $('gaugeCanvas').setAttribute('aria-label',say('电极寿命估计暂不可用','Electrode life estimate unavailable'));
    }
    text('productionLifeRange',validRange(v.range)
      ? `${say('范围','Range')} ${P2.fmt(v.range[0],1)}–${P2.fmt(v.range[1],1)} ${say('带电小时','energized h')}`
      : !v.ready?reason:v.life?say('所选模型仅估计剩余加工时长','This model estimates remaining processing time only'):finite(v.hours)?say('范围暂不可用','Range unavailable'):say('所选模型未提供带电寿命','No energized life from this model'));
    text('pressureTimeTitle',say('距罐压异常的剩余带电时间','Energized time to pressure anomaly'));
    text('pressureTimeState',!v.ready?say('等待预测','Pending'):v.pressureTime.state==='research'?say('试算','Research'):v.pressureTime.hours===null?say('暂无估计','Unavailable'):say('模型估计','Estimate'));
    text('pressureEtaValue',v.pressureDisplay.value);
    text('pressureEtaUnit',v.pressureDisplay.unit);
    text('pressureEtaNote',pressureStatus(v,reason));
    document.querySelector('.pressure-time-card').dataset.alert=String(v.alarm('hopper_pressure'));
    const risk=$('riskSummary');
    risk.innerHTML=riskRows(v)+`<div class="production-risk-window">${e(say('未来 5 分钟 · 风险分数','Next 5 minutes · risk scores'))}</div>`;
    risk.dataset.tone=alert?'alarm':'normal';
    const riskCaption=document.querySelector('[data-stage-block="3"] .pipeline-head strong');if(riskCaption){riskCaption.removeAttribute('data-i18n');riskCaption.textContent=say('风险判断','Risk assessment');}
    const stamp=Date.parse(v.life?.origin || s?.timestamp);
    const time=Number.isFinite(stamp)?new Date(stamp).toLocaleTimeString(P2.lang()==='en'?'en-GB':'zh-CN',{timeZone:'Asia/Shanghai',hour12:false}):'—';
    text('productionPredictionAt',v.ready?say(`预测时刻 ${time} · 新采样到达后更新`,`Predicted at ${time} · updates with new samples`):reason||say('等待可用预测','Waiting for a prediction'));
    text('riskBadge',!v.ready?say('等待预测','Awaiting'):alert?say('风险预警','Alert'):say('实时预测','Live'));
    $('riskBadge').title=v.life?.cycle_start_confirmed===false
      ?say('安装起点未知，使用已观测加工历史','Installation time unknown. Based on observed processing.')
      :v.ready?say('显示所选模型的当前结果','Current results from the selected model'):reason;
    $('riskBadge').className='status-pill '+(alert?'danger':'pending');
    document.querySelector('.output-tabs').hidden=false;
    document.querySelector('[data-inspect="risk"]').setAttribute('aria-label',say('查看电压与罐压风险','View voltage and pressure risks'));
    document.querySelectorAll('[data-output-tab]').forEach(button=>{button.textContent=button.dataset.outputTab==='pressure'?say('罐压异常','Pressure anomaly'):say('电极寿命','Electrode life');});
    if($('inspectionModal').open)details(s,document.querySelector('[data-output-tab].active')?.dataset.outputTab||'life',reason);
  }

  function details(s=last,tab='life',reason=lastReason) {
    const v=values(s);
    const tableHead=[say('风险类别','Risk'),say('当前分数','Score'),say('预警阈值','Threshold'),say('判断','Decision')];
    const row=k=>`<div class="risk-decision-row"><span>${e(riskName(k))}</span><strong>${validScore(v.risk(k))?P2Display.percent(v.risk(k)):'—'}</strong><span>${validScore(v.threshold(k))?P2Display.percent(v.threshold(k)):'—'}</span><span>${e(decision(v,k))}</span></div>`;
    $('riskScale').innerHTML=`<p class="risk-detail-note">${e(say('预测未来 5 分钟内是否开始新的异常产品段。','Risk of a new episode starting in the next 5 minutes.'))}</p><div class="risk-decision-table"><div class="risk-decision-head">${tableHead.map(t=>`<span>${e(t)}</span>`).join('')}</div>${riskKeys.map(row).join('')}</div>`;
    document.querySelector('[data-detail="risk"] h3').textContent=say('判定口径','Event definitions');
    $('alertFeed').textContent=say('按产品喷涂段均值判断。电压低于 51 V，或活动罐压力低于 100 mbar、高于 250 mbar，各自记为异常。仅评分表示该项预警阈值未启用。','Product averages cover active spraying. Voltage below 51 V and active-hopper pressure outside 100–250 mbar define the two events. Score only means the alert threshold is disabled.');
    $('outputWarningReasons').innerHTML='';
    if(tab==='pressure'){
      const validation=v.pressureTime.validation;
      const evidence=validation?say(
        `历史留出 ${validation.episodes} 段异常，按段平均误差 ${P2.fmt(validation.errorHours,1)} 个带电小时。`,
        `Mean error across ${validation.episodes} held-out historical episodes was ${P2.fmt(validation.errorHours,1)} energized hours, giving each episode equal weight.`):'';
      $('completeOutput').innerHTML=P2.kv(say('距罐压异常的剩余带电时间','Energized time to pressure anomaly'),[v.pressureDisplay.value,v.pressureDisplay.unit].filter(Boolean).join(' '))+
        P2.kv(say('罐压风险 · 未来5分钟','Pressure risk · next 5 min'),finite(v.risk('hopper_pressure'))?P2Display.percent(v.risk('hopper_pressure')):'—')+
        `<p class="production-detail-note">${e(pressureStatus(v,reason))}</p><p class="production-detail-note">${e(say('计至下一段罐压异常首件开工。电流超过 100 A 且功率超过 5 kW 时累计，停电暂停，缺采记为未知。','Time to the first product in the next pressure episode. Time accrues above 100 A and 5 kW together. Power-off contributes zero and missing observations are unknown.'))}</p>`+
        (evidence?`<p class="production-detail-note">${e(evidence)}</p>`:'');
    }else{
      $('completeOutput').innerHTML=P2.kv(say('电极剩余带电寿命','Remaining energized electrode life'),hours(v.hours))+
        P2.kv(say('模型估计范围','Model reference range'),validRange(v.range)?`${P2.fmt(v.range[0],1)}–${P2.fmt(v.range[1],1)} h`:'—')+
        `<p class="production-detail-note">${e(v.life?say('该模型估计剩余加工时长。','This model estimates remaining processing time.'):v.outputs?say('按剩余带电时长计。模型从历史低电压及停机恢复记录估计电极末期。','Remaining energized hours. The model estimates the endpoint from historical low-voltage and stop/recovery records.'):reason||say('所选模型暂无电极寿命估计。','No electrode life estimate is available.'))}</p>`;
    }
  }
  window.P2ProductionOutputs={draw,details};
})();
