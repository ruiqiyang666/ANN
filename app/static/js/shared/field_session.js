/* The company overview consumes live observations; it never creates a replay session. */
(() => {
  if(document.documentElement.dataset.fieldLive!=='true')return;
  const listeners=new Set();
  let snapshot=null,config=null,configRequest=null,error='',busy=false,playing=false,timer,revision=0;
  let modelId=sessionStorage.getItem('phase2FieldModel')||'active';
  const state=()=>({snapshot,config,error,busy,playing,controlBusy:false,modelId,sessionId:null,updatedAt:snapshot?.receivedAt});
  const emit=()=>listeners.forEach(fn=>fn(state()));
  const stamp=value=>new Date(Date.parse(value)+8*3600000).toISOString().slice(0,19)+'+08:00';
  async function poll(){
    if(busy)return;busy=true;
    const started=Date.now(),requestedModel=modelId;
    try{
      modelId=sessionStorage.getItem('phase2FieldModel')||modelId;
      const reply=await fetch('/api/real/field-snapshot?model='+encodeURIComponent(modelId),{signal:AbortSignal.timeout(15000)});
      if(!reply.ok)throw Error('HTTP '+reply.status);
      const data=await reply.json();
      if(requestedModel!==modelId)return;
      if(!data.connected)throw Error(document.documentElement.lang.startsWith('en')?'Collector unavailable':'采集连接暂不可用');
      const inputs=Object.fromEntries(data.values.map(f=>[f.key,f.quality==='good'&&Number.isFinite(f.value)?f.value:null]));
      const timestamp=stamp(data.window?.timestamp||data.generated_at);
      const rows=(data.window?.rows||[]).map(row=>({...row,timestamp:stamp(row.timestamp)}));
      const inference=data.inference||{},seq=++revision;
      snapshot={...inference,seq,model_id:modelId,model_kind:'real28',data_source:'kepware_live',timestamp,receivedAt:Date.now(),
        outputs:inference.status==='ok'&&inference.outputs?{...inference.outputs,seq}:null,
        instrument:{seq,timestamp,inputs,fields:data.values,source:data.source,data_source:'kepware_live',window:{rows}}};
      error='';
    }catch(cause){error=cause.message;}
    finally{busy=false;emit();clearTimeout(timer);if(playing)timer=setTimeout(tick,Math.max(100,1000-(Date.now()-started)));}
  }
  function tick(){if(document.hidden||document.body.dataset.view!=='overview'){timer=setTimeout(tick,1000);return;}poll();}
  async function loadConfig(){
    if(config)return config;
    if(!configRequest)configRequest=fetch('/api/simulation/config',{signal:AbortSignal.timeout(15000)}).then(async r=>{
      if(!r.ok)throw Error('HTTP '+r.status);
      config=await r.json();return config;
    }).finally(()=>{configRequest=null;});
    return configRequest;
  }
  async function start(){
    playing=true;
    if(!config)try{await loadConfig();}catch{}
    if(!snapshot||error)await poll();else if(!timer)timer=setTimeout(tick,1000);
    return state();
  }
  window.P2LiveSession={getState:state,start,resume:start,reset:poll,loadConfig,
    configure(next){config=next;},pause(){playing=false;clearTimeout(timer);timer=null;emit();},
    subscribe(fn){listeners.add(fn);fn(state());return()=>listeners.delete(fn);},
    selectModel(id){modelId=id;sessionStorage.setItem('phase2FieldModel',id);return poll();}};
  addEventListener('pagehide',()=>{playing=false;clearTimeout(timer);listeners.clear();});
})();
