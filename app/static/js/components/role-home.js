/* Role-specific reading order. All measurements retain their original meaning. */
(() => {
  'use strict';
  const auth=window.P2Auth,root=document.getElementById('roleHome');
  if(!root||!auth?.state)return;
  const role=auth.state.user.role;
  if(!['worker','manager'].includes(role))return;
  let last={},lang='zh',detail=false,remote={},errors={},busy=false,stamp=0,timer;
  const say=(zh,en)=>lang==='en'?en:zh, esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num=v=>Number.isFinite(v)?v.toLocaleString(lang==='en'?'en-US':'zh-CN'):'—';
  const time=v=>v?new Intl.DateTimeFormat(lang==='en'?'en-GB':'zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',timeZone:'Asia/Shanghai',hour12:false}).format(new Date(v)):'—';
  const text=(id,v)=>{const n=root.querySelector('#'+id);if(n&&n.textContent!==String(v??''))n.textContent=v??'';};
  const names={worker:['现场工作台','On-site workspace'],manager:['运行概览','Operations overview'],developer:['开发者总览','Developer overview']};
  const button=(action,zh,en,primary=false)=>`<button class="ds-btn ${primary?'ds-btn--filled':'ds-btn--tonal'}" data-role-action="${action}">${esc(say(zh,en))}<span aria-hidden="true">↗</span></button>`;
  const metric=(id,zh,en)=>`<div><dt>${esc(say(zh,en))}</dt><dd id="${id}">—</dd></div>`;
  function structure(){
    root.dataset.role=role;
    const lead=role==='worker'?say('当前设备','Current equipment'):role==='manager'?say('需要关注','Attention overview'):say('运行链路','Service readiness');
    root.innerHTML=`<div class="role-home-heading"><p>${esc(say('Plasma 2 · 喷涂设备','Plasma 2 · Spray equipment'))}</p><span id="roleDataMode"></span></div>
      <div class="role-home-grid">
        <section class="role-focus"><header><h2>${lead}</h2><span id="roleConnection" class="role-status"></span></header>
          <div class="role-focus-body"><p id="roleSignalLabel"></p><strong id="roleSignal">—</strong><p id="roleSignalNote"></p></div>
          <div id="roleReadings" class="role-readings"><div><span>${say('电压','Voltage')}</span><strong id="roleVoltage">—</strong><small>V</small></div><div><span>${say('有效通道罐压','Active hopper pressure')}</span><strong id="rolePressure">—</strong><small>mbar</small></div></div>
          <div id="roleServicePath" class="role-service-path" hidden><div><span>${say('数据','Data')}</span><strong id="roleDataReady">—</strong></div><span aria-hidden="true">→</span><div><span>${say('模型','Model')}</span><strong id="roleModelReady">—</strong></div><span aria-hidden="true">→</span><div><span>Vega</span><strong id="roleAiReady">—</strong></div></div>
          <footer><span id="roleSample"></span>${button(role==='developer'?'training':'realtime',role==='developer'?'模型工作台':'查看实时预测',role==='developer'?'Model workbench':'View predictions',true)}</footer>
        </section>
        <section class="role-context"><header><h2>${role==='worker'?say('下一步','Next action'):role==='manager'?say('数据与覆盖范围','Data & coverage'):say('预警模型研究','Warning model research')}</h2></header>
          <h3 id="roleContextTitle"></h3><p id="roleContextText"></p>
          <dl class="role-context-facts">${metric('roleFactA',role==='worker'?'当前模型':role==='manager'?'已接入设备':'训练目标',role==='worker'?'Current model':role==='manager'?'Connected equipment':'Training target')}${metric('roleFactB',role==='worker'?'预测状态':role==='manager'?'已索引通知':'发布状态',role==='worker'?'Prediction status':role==='manager'?'Indexed notifications':'Release status')}</dl>
          <div class="role-context-actions">${button(role==='worker'?'ask':role==='manager'?'data':'training',role==='worker'?'向 Vega 查询':role==='manager'?'查看数据中心':'查看模型记录',role==='worker'?'Ask Vega':role==='manager'?'Open data center':'Review models')}</div>
        </section>
        <section class="role-notes"><header><h2>${role==='developer'?say('检查入口','Inspect'):say('工作事项','Work items')}</h2><span>${say('按当前账号展示','For your account')}</span></header>
          <div class="role-action-list">
            <button data-role-action="${role==='worker'?'maintenance':'users'}"><span><strong>${role==='worker'?say('我的维护计划','My maintenance plans'):say('用户与权限','Users & access')}</strong><small id="roleTaskCount"></small></span><span aria-hidden="true">→</span></button>
            <button data-role-action="${role==='worker'?'data':role==='manager'?'sources':'audit'}"><span><strong>${role==='worker'?say('采样与数据追溯','Samples & traceability'):role==='manager'?say('来源与导出','Sources & export'):say('操作记录','Activity')}</strong><small>${role==='worker'?say('查看参数对照和原始通知','Review trends and original notifications'):role==='manager'?say('按授权范围查看、导出历史','Review and export authorized history'):say('核对账号调整与数据导出','Review access changes and data exports')}</small></span><span aria-hidden="true">→</span></button>
          </div>
        </section>
        <section class="role-data-strip"><header><h2>${say('数据状态','Data status')}</h2><button data-role-action="refresh" class="role-refresh">${say('刷新','Refresh')}</button></header><dl>${metric('roleTags','测点','Measurement points')}${metric('roleIndexed','已索引通知','Indexed notifications')}${metric('roleLatest','历史截止','History through')}</dl><p id="roleFetchState" role="status"></p></section>
      </div>`;
    root.querySelector('#roleReadings').hidden=role==='developer';
    root.querySelector('#roleServicePath').hidden=role!=='developer';
  }
  function project(state,language='zh'){
    const item=P2EquipmentState.project(state,language);
    const presentation=P2PortalWarning.present(state.snapshot,language,state.error?'error':state.snapshot?'ready':'loading',state.config,state);
    const available=!!item.snapshot&&!item.stale;
    return {item,presentation,available,alert:available&&['warning','critical','watch'].includes(presentation.etaLevel)};
  }
  function paint(){
    const {item,presentation:p,available,alert}=project(last,lang);
    const index=remote.overview?.index,replay=remote.overview?.sync?.status==='本地历史快照';
    text('roleDataMode',replay?say('历史快照 · 回放运行','Historical snapshot · replay'):item.fieldLive?say('现场采集','Live collection'):say('正在读取数据来源','Reading data source'));
    text('roleConnection',item.statusText);root.querySelector('#roleConnection').dataset.state=item.stale?'error':available?'ready':'waiting';
    root.querySelector('.role-focus').dataset.alert=alert?'true':'false';
    text('roleSignalLabel',role==='developer'?say('应用服务状态','Application status'):say('距罐压异常的剩余带电时间','Energized time to pressure anomaly'));
    text('roleSignal',role==='developer'?(errors.health?say('状态不可用','Status unavailable'):!remote.health?say('检查中','Checking'):remote.health.ready?say('服务就绪','Services ready'):say('服务待就绪','Services not ready')):[p.eta,p.etaUnit].filter(Boolean).join(' '));
    text('roleSignalNote',role==='developer'?say('数据、预测与助手分别核对','Data, prediction and assistant checked separately'):p.etaHint||item.anomaly.text);
    text('roleVoltage',available&&Number.isFinite(item.voltage)?item.voltage.toFixed(2):'—');text('rolePressure',available&&Number.isFinite(item.pressure)?item.pressure.toFixed(2):'—');
    text('roleSample',say('当前采样 ','Current sample ')+(item.snapshot?.timestamp?time(item.snapshot.timestamp):'—'));
    const ready=(data,key)=>!data?say('检查中','Checking'):data[key]?say('就绪','Ready'):say('未就绪','Not ready');
    text('roleDataReady',errors.overview?say('读取失败','Unavailable'):!index?say('检查中','Checking'):index.events>0?say('已索引','Indexed'):say('暂无记录','No records'));
    text('roleModelReady',errors.health?say('读取失败','Unavailable'):ready(remote.health,'model_ready'));
    text('roleAiReady',errors.ai?say('读取失败','Unavailable'):ready(remote.ai,'ready'));
    if(role==='worker'){
      text('roleContextTitle',!available?say('先确认数据连接','Check the data connection'):alert?say('查看预警依据','Review the warning evidence'):say('持续关注当前设备','Monitor the current equipment'));
      text('roleContextText',!available?say('当前读数不可用，恢复连接后再判断设备状态。','Current readings are unavailable. Restore the connection before assessing equipment.'):alert?say('打开实时预测核对触发项；现场处理请遵循既有作业流程。','Open predictions to review the triggers and follow the existing on-site procedure.'):say('查看参数变化和预测状态，需要时记录维护事项。','Review changing parameters and prediction status; record maintenance when needed.'));
      text('roleFactA',p.modelName||last.modelId||'—');text('roleFactB',available?p.etaHint:say('待有效数据','Awaiting valid data'));
    }else if(role==='manager'){
      text('roleContextTitle',say('一台已接入设备','One connected equipment source'));
      text('roleContextText',say('当前覆盖 Plasma 2。预警来自实验模型，未接入设备不计入运行统计。','Coverage is Plasma 2. Warnings are experimental; unconnected placeholders are excluded.'));
      text('roleFactA','1 · Plasma 2');text('roleFactB',errors.overview?'—':num(index?.events));
    }else{
      text('roleContextTitle',say('首件异常前 20 分钟','20 minutes before the first anomaly'));
      text('roleContextText',say('主输出为距预警截止的剩余自然时间。新候选通过独立验证后，再评估是否接入实时预测。','The target is calendar time remaining until the warning deadline. Candidates require independent validation and review before deployment.'));
      text('roleFactA',say('剩余时间回归','Remaining-time regression'));text('roleFactB',say('待验证 · 尚未部署','Pending validation · not deployed'));
    }
    const plans=(window.P2Maintenance?.getPlans()||[]).filter(p=>p.status==='planned'||p.status==='urgent');
    text('roleTaskCount',role==='worker'?say(`${plans.length} 项待处理 · 仅本账号、本浏览器`,`${plans.length} pending · this account and browser`):role==='manager'?say('管理授权设备范围内的现场人员','Manage on-site staff within your equipment scope'):say('三种角色与设备范围','Three roles and equipment scope'));
    text('roleTags',errors.overview?'—':num(index?.tags));text('roleIndexed',errors.overview?'—':num(index?.events));text('roleLatest',errors.overview?'—':time(index?.last_ms));
    text('roleFetchState',Object.keys(errors).length?say('部分状态读取失败，可重试。','Some status requests failed. Retry when ready.'):stamp?say('状态核对于 ','Status checked at ')+time(stamp):say('正在读取状态…','Loading status…'));
    const h=document.querySelector('.equipment-title h1');h.textContent=detail?say('设备总览','Equipment overview'):names[role][lang==='en'?1:0];
    const toggle=document.getElementById('roleDetailToggle');if(toggle)toggle.textContent=detail?say('返回概览','Back to overview'):say('设备详情','Equipment details');
  }
  function render(state,language){last=state||{};const next=language||lang;if(next!==lang||!root.children.length){lang=next;structure();}paint();}
  async function load(){
    if(busy||document.hidden||document.body.dataset.view!=='overview'||detail)return;
    busy=true;
    const paths={overview:'/api/site/status',...(role==='developer'?{health:'/api/health',ai:'/api/agent/readiness'}:{})};
    await Promise.all(Object.entries(paths).map(async([key,path])=>{try{const r=await fetch(path,{signal:AbortSignal.timeout(12000)});if(!r.ok)throw Error(r.status);remote[key]=await r.json();delete errors[key];}catch{errors[key]=true;}}));
    stamp=Date.now();busy=false;paint();
  }
  function showDetail(value){detail=value;root.hidden=value;document.querySelector('#equipmentFloor>.equipment-layout').hidden=!value;paint();if(value)requestAnimationFrame(()=>dispatchEvent(new Event('resize')));else load();}
  root.addEventListener('click',e=>{const action=e.target.closest('[data-role-action]')?.dataset.roleAction;if(!action)return;
    if(action==='realtime')window.HAportal.openRealtime();
    if(action==='training'&&auth.can('workbench.read'))window.HAportal.open('training');
    if(action==='data')window.HAportal.open('data');
    if(action==='sources')window.HAportal.openData('sources');
    if(action==='maintenance')window.P2Maintenance.show('maintenance');
    if(action==='ask')window.P2John?.open(e.target.closest('button'));
    if(['users','audit'].includes(action))location.assign('/account/?tab='+action);
    if(action==='refresh')load();
  });
  document.addEventListener('DOMContentLoaded',()=>{
    const toggle=document.createElement('button');toggle.id='roleDetailToggle';toggle.className='ds-btn ds-btn--tonal ds-btn--sm';toggle.onclick=()=>{window.P2Maintenance?.show('floor');showDetail(!detail);};document.querySelector('.overview-meta').prepend(toggle);
    document.getElementById('floorTab').addEventListener('click',()=>showDetail(false));
    document.querySelector('.equipment-title h1').removeAttribute('data-zh');document.querySelector('.equipment-title h1').removeAttribute('data-en');
    const floor=document.getElementById('floorTab');floor.dataset.zh='工作概览';floor.dataset.en='Workspace';floor.textContent=say('工作概览','Workspace');
    showDetail(false);timer=setInterval(load,10000);
  });
  addEventListener('phase2:maintenance',paint);addEventListener('phase2:view',load);
  addEventListener('pagehide',()=>clearInterval(timer));
  window.P2RoleHome={render,project};render({},document.documentElement.lang.startsWith('en')?'en':'zh');
})();
