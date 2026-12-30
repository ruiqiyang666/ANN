/* Company data provenance beside the original timeline. Poll only this status text. */
(() => {
  const header=document.querySelector('.studio-actions'); if(!header)return;
  const state=document.createElement('span');state.id='siteSyncState';state.className='ds-chip ds-chip--status';state.setAttribute('role','status');state.hidden=true;
  header.prepend(state);
  const nav=document.querySelector('.studio-nav');
  const workspace=document.querySelector('.data-workspace');
  let panel=null,view=null,seedRequest=null;
  function seed(){
    if(!seedRequest)seedRequest=P2.api('/api/site/overview').catch(error=>{seedRequest=null;throw error;});
    return seedRequest;
  }
  function syncPanel(){
    const child=panel?.contentWindow;if(!child?.P2SiteData)return;
    child.__haPortalHidden=!view||!P2.active();
    const theme=document.documentElement.dataset.theme;
    if(child.HAtheme?.get()!==theme)child.HAtheme?.set(theme,{persist:false});
    if(child.HAi18n?.get()!==P2.lang())child.HAi18n?.set(P2.lang()).applyDom();
    if(view==='sources')child.P2SiteData.setContext?.(window.P2RealData?.getState());
    if(view)child.P2SiteData.show(view);
  }
  function selectSite(next,fromChild=false){
    view=next;workspace.hidden=true;
    document.querySelector('.data-studio').classList.add('is-site-view');
    document.querySelector('#dataQuality').hidden=true;
    document.querySelector('#refreshData').hidden=true;
    nav.querySelectorAll('.studio-tab').forEach(button=>{
      const active=button.dataset.siteView===view;button.classList.toggle('is-active',active);button.setAttribute('aria-current',active?'page':'false');
    });
    if(!panel){
      panel=document.createElement('iframe');panel.id='siteDataPanel';panel.className='site-data-panel';
      panel.title=P2.say('现场通知与采集质量','Notifications and collector quality');
      panel.src='/data/site?embedded=1&view='+encodeURIComponent(view)+'&theme='+document.documentElement.dataset.theme;
      panel.addEventListener('load',()=>{
        panel.contentWindow.addEventListener('phase2:site-view',event=>{
          const next=event.detail?.tab;
          if(view&&next!==view&&['overview','quality','sources'].includes(next))selectSite(next,true);
        });
        panel.contentWindow.addEventListener('phase2:site-explore',event=>{
          const range=event.detail;selectReal('trends');window.P2RealData?.explore(range.start,range.end,range.keys);
          if(range.records)window.P2SiteRecords?.open();
        });
        syncPanel();
      });document.querySelector('.data-studio').append(panel);
    }
    panel.hidden=false;if(!fromChild)syncPanel();
  }
  function selectReal(tab='trends'){
    view=null;if(panel)panel.hidden=true;workspace.hidden=false;
    document.querySelector('.data-studio').classList.remove('is-site-view');
    document.querySelector('#dataQuality').hidden=tab==='cycles'||document.querySelector('#realReady').hidden;
    document.querySelector('#refreshData').hidden=false;
    nav.querySelectorAll('.studio-tab').forEach(button=>{
      const active=button.dataset.realTab===tab;button.classList.toggle('is-active',active);button.setAttribute('aria-current',active?'page':'false');
    });syncPanel();window.dispatchEvent(new Event('resize'));window.P2RealData?.ensureReady();
  }
  nav.addEventListener('click',event=>{
    const site=event.target.closest('[data-site-view]');if(site){event.preventDefault();selectSite(site.dataset.siteView);return;}
    const real=event.target.closest('[data-real-tab]');if(!real)return;
    selectReal(real.dataset.realTab);
  },true);
  window.addEventListener('phase2:real-view',event=>selectReal(event.detail?.tab));
  window.P2SiteNavigation={show:selectSite,signals:selectReal,seed};
  new MutationObserver(syncPanel).observe(document.documentElement,{attributes:true,attributeFilter:['lang','data-theme']});
  window.addEventListener('phase2:visible',syncPanel);
  let linked=false,busy=false;
  function link(){
    if(linked)return;linked=true;window.P2RealData?.enableLive();
    for(const [view,zh,en] of [['overview','采集总览','Collection overview'],['quality','采集质量','Collector quality'],['sources','来源与导出','Sources & export']]){
      const button=document.createElement('button');button.type='button';button.className='studio-tab';button.dataset.siteView=view;button.setAttribute('aria-current','false');
      button.dataset.zh=zh;button.dataset.en=en;button.textContent=P2.say(zh,en);if(view==='overview')nav.prepend(button);else nav.append(button);
    }
    const requested=new URLSearchParams(location.search).get('view')||sessionStorage.getItem('phase2DataTab');
    if(!requested||['overview','quality','sources'].includes(requested))selectSite(requested||'overview');
    else selectReal(requested);
    window.P2StudioNav?.reveal(nav);
  }
  async function update(){
    if(busy||document.hidden||window.__haPortalHidden)return;busy=true;
    try{
      const reply=await fetch('/api/site/status');if(!reply.ok)return;
      const data=await reply.json();
      if(data.available===false||!data.sync)return;
      const snapshot=data.sync.status==='本地历史快照';state.hidden=snapshot;
      state.dataset.zh=snapshot?'本地快照':data.sync.status==='caught_up'?'已同步':'同步中';
      state.dataset.en=snapshot?'Local snapshot':data.sync.status==='caught_up'?'In sync':'Syncing';
      state.dataset.tone=snapshot?'snapshot':data.sync.status==='caught_up'?'live':'syncing';
      if(state.textContent!==P2.say(state.dataset.zh,state.dataset.en))state.textContent=P2.say(state.dataset.zh,state.dataset.en);
      state.title=P2.say(`原始通知 ${data.index.events.toLocaleString()} 条 · ${data.zone}`,`${data.index.events.toLocaleString()} raw notifications · ${data.zone}`);
      link();
    }catch{}finally{busy=false;window.P2StudioNav?.reveal(nav);}
  }
  if(document.documentElement.dataset.siteHistory==='true')link();else update();
  setInterval(update,10000);
})();
