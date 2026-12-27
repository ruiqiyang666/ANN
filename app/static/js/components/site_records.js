/* Raw notifications for the exact parameters and time range shown by the analytical chart. */
(() => {
  const say=(zh,en)=>P2.say(zh,en),e=P2.escape;
  const drawer=document.createElement('dialog');drawer.id='recordsDrawer';drawer.className='records-drawer';
  drawer.setAttribute('aria-labelledby','recordsTitle');
  drawer.innerHTML='<header class="records-head"><div><h2 id="recordsTitle"></h2><p id="recordsRange"></p></div><button id="recordsClose" type="button"></button></header><p class="records-note" id="recordsNote"></p><div class="records-toolbar"><span id="recordsCount" role="status"></span><button id="recordsExport" type="button"></button></div><div class="records-scroll"><table><thead id="recordsColumns"></thead><tbody id="recordsRows"></tbody></table><p id="recordsEmpty" hidden></p></div><footer><button id="recordsMore" type="button" hidden></button></footer>';
  document.body.append(drawer);
  const $=id=>document.getElementById(id);
  let tags=null,params=null,rows=[],next=null,total=0,loading=false,token=0;
  const number=value=>Number(value).toLocaleString(P2.lang()==='en'?'en-US':'zh-CN');
  const stamp=ms=>new Date(ms+8*3600000).toISOString().replace('T',' ').slice(0,23);
  let sourceTag = null;
  function labels(){
    $('recordsTitle').textContent=say('原始通知','Raw notifications');
    $('recordsClose').textContent=say('关闭','Close');$('recordsMore').textContent=say('载入更多','Load more');
    $('recordsExport').textContent=say('导出 CSV','Export CSV');
    $('recordsNote').textContent=say('每行是一项参数的一次上报。与当前曲线共用时间范围和参数；历史 CSV 时段没有现场原始通知。','Each row is one reported parameter value. Uses the chart’s window and parameters; archived CSV periods have no collector notifications.');
    if(sourceTag) $('recordsNote').textContent=say('截至该测点最后一次上报的原始通知。','Raw notifications through this tag’s last report.');
    $('recordsColumns').innerHTML='<tr>'+[say('接收时间','Received'),say('参数','Parameter'),say('值','Value'),say('质量','Quality'),say('入库延迟','Storage delay'),say('编号','ID')].map(t=>'<th>'+t+'</th>').join('')+'</tr>';
  }
  function paint(append=false){
    labels();
    $('recordsCount').textContent=say(`共 ${number(total)} 条 · 已载入 ${number(rows.length)} 条`,`${number(total)} records · ${number(rows.length)} loaded`);
    $('recordsEmpty').hidden=rows.length>0;$('recordsEmpty').textContent=say('这段时间、这些参数没有现场原始通知。','No collector notifications for these parameters in this window.');
    $('recordsMore').hidden=!next;$('recordsMore').disabled=loading;
    const host=$('recordsRows'),from=append?host.children.length:0;
    if(!append)host.replaceChildren();
    for(const r of rows.slice(from)){
      const tag=tags.find(t=>t.tag_id===r.tag_id),delay=r.ingested_ms==null?null:r.ingested_ms-r.received_ms;
      const value=typeof r.value==='number'?r.value.toLocaleString(P2.lang()==='en'?'en-US':'zh-CN',{maximumFractionDigits:4}):String(r.value??'—');
      const tr=document.createElement('tr');tr.innerHTML=[stamp(r.received_ms),P2.lang()==='en'?tag?.name:tag?.display_name,value+' '+(tag?.unit||''),r.quality,delay==null?'—':delay<0?say('时钟偏差','Clock offset'):number(delay)+' ms',number(r.history_id)].map((v,i)=>`<td${i===4&&delay<0?' title="'+e(say(`两端时间未对齐，原始差值 ${delay} ms，不能作为耗时`,`Clocks differ: raw delta ${delay} ms is not elapsed time`))+'"':''}>${e(v??'—')}</td>`).join('');host.append(tr);
    }
  }
  async function load(more=false){
    if(loading||!params)return;const mine=token;loading=true;$('recordsMore').disabled=true;
    try{
      const data=await P2.api('/api/site/events?'+params.toString()+'&limit=100'+(more&&next?'&after='+encodeURIComponent(next):''));
      if(mine!==token)return;rows=more?rows.concat(data.rows):data.rows;next=data.next;total=data.total??rows.length;paint(more);
    }catch{if(mine===token)$('recordsCount').textContent=say('读取失败，请关闭后重试。','Could not load records. Close and retry.');}
    finally{if(mine===token){loading=false;$('recordsMore').disabled=false;}}
  }
  async function open(range){
    if(drawer.open)return;
    sourceTag=range?.tagId ?? null;
    labels();drawer.showModal();$('recordsClose').focus();$('recordsCount').textContent=say('正在读取…','Loading…');
    const mine=++token,state=range ?? window.P2RealData.getState();
    rows=[];next=null;params=null;loading=false;$('recordsRows').replaceChildren();$('recordsEmpty').hidden=true;$('recordsMore').hidden=true;$('recordsExport').disabled=true;
    try{
      if(!tags)tags=(await P2.api('/api/site/sources')).tags;
      if(!drawer.open||mine!==token)return;
      const ids=tags.filter(t=>sourceTag ? t.tag_id===sourceTag : state.selected.includes(t.key)).map(t=>t.tag_id);
      $('recordsRange').textContent=state.start.replace('T',' ')+' — '+state.end.replace('T',' ');
      if(!ids.length){$('recordsCount').textContent=say('所选参数没有对应的现场测点','Selected parameters have no collector tags');return;}
      const exclusive=new Date(Date.parse(state.end+'Z')+1000).toISOString().slice(0,19);
      params=new URLSearchParams({tags:ids.join(','),start:state.start+'+08:00',end:exclusive+'+08:00'});
      $('recordsExport').disabled=false;await load();
    }catch{if(mine===token)$('recordsCount').textContent=say('读取失败，请关闭后重试。','Could not load records. Close and retry.');}
  }
  $('siteRecordsOpen').onclick=()=>open();$('recordsClose').onclick=()=>drawer.close();$('recordsMore').onclick=()=>load(true);
  drawer.addEventListener('close',()=>{
    if(drawer.open)return;token++;loading=false;
    const trigger=sourceTag ? $('siteDataPanel')?.contentDocument?.querySelector(`[data-open-tag="${sourceTag}"]`) : $('siteRecordsOpen');
    sourceTag=null;trigger?.focus({preventScroll:true});
  });
  drawer.addEventListener('click',ev=>{if(ev.target===drawer){const r=drawer.getBoundingClientRect();if(ev.clientX<r.left||ev.clientX>r.right)drawer.close();}});
  $('recordsExport').onclick=async()=>{
    if(!params)return;$('recordsExport').disabled=true;
    try{
      const response=await fetch('/api/site/export?'+params.toString());
      if(!response.ok){const body=await response.json();$('recordsCount').textContent=body.detail||'HTTP '+response.status;return;}
      const url=URL.createObjectURL(await response.blob()),a=document.createElement('a');a.href=url;a.download='plasma2-notifications.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    }finally{$('recordsExport').disabled=false;}
  };
  window.P2SiteRecords={open:()=>open(),openTag:(tagId,start,end)=>open({tagId,start,end})};
})();
