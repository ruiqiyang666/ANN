import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve,join,extname,sep} from 'node:path';
import {fileURLToPath} from 'node:url';
import {Browser} from 'file:///C:/Users/Frank/.agents/skills/design-taste-frontend/scripts/lib/cdp.mjs';
const here=dirname(fileURLToPath(import.meta.url)),root=resolve(here,'candidate');
const data=JSON.parse(readFileSync(resolve(here,'../company-energized-pressure-20261209/preview-data.json')));
const payload=JSON.parse(readFileSync(resolve(here,'booth2-board-replay.json')));
const mime={'.js':'text/javascript','.css':'text/css','.woff2':'font/woff2','.jpg':'image/jpeg','.svg':'image/svg+xml','.html':'text/html; charset=utf-8'};
const paused=JSON.parse(readFileSync(resolve(here,'../company-booth2-display-20261211/package/examples/board_paused.json')));
let mode='live';
const server=createServer((req,res)=>{
  const url=new URL(req.url,'http://localhost');
  function json(body){res.writeHead(200,{'content-type':'application/json; charset=utf-8','cache-control':'no-store'});res.end(JSON.stringify(body));}
  if(url.pathname==='/api/simulation/config')return json({...data.config,booth2_display:true});
  if(url.pathname==='/api/real/field-snapshot'){
    const selected=url.searchParams.get('model'),sample=structuredClone(data.samples[0]);
    if(selected==='booth2_display'){
      const out={...structuredClone(payload),model_id:selected,status:mode==='stale'?'paused_stale':mode==='off'?'unpowered':mode==='cycle'?'waiting_cycle':'ok'};
      if(['heldOff','stale'].includes(mode)){
        out.booth2={...structuredClone(paused),data_mode:'external_inputs'};
        out.status=mode==='heldOff'?'unpowered':'paused_stale';
      }
      if(mode==='noValue'){out.booth2.feed.predicted_remaining_min=null;out.booth2.feed.predicted_alarm_offset_min=null;out.booth2.feed.processing_eligible=false;}
      if(mode==='first'){out.booth2.feed.alarm_triggered=true;out.booth2.feed.predicted_alarm_offset_min=0;}
      if(mode==='wrongModel')out.model_id='active';
      if(mode==='demo')out.booth2.data_mode='historical_demo';
      if(mode==='off'||mode==='cycle')delete out.booth2;
      sample.inference=out;
    }
    return json({...sample,model_id:selected});
  }
  if(url.pathname.startsWith('/api/'))return json({});
  const file=url.pathname==='/workbench/realtime-ann'?resolve(root,'static/field-realtime.html'):resolve(root,'.'+url.pathname);
  try{
    if(!file.startsWith(root+sep))throw Error('outside');
    let body=readFileSync(file);
    if(file.endsWith('field-realtime.html'))body=body.toString().replace('<head>',`<head><script>window.qaErrors=[];addEventListener('error',e=>qaErrors.push(e.message));addEventListener('unhandledrejection',e=>qaErrors.push(String(e.reason)));window.P2Auth={state:{user:{role:'developer'}},scoped:true,can:()=>true};</script>`);
    res.writeHead(200,{'Content-Type':mime[extname(file)]||'application/octet-stream'});res.end(body);
  } catch {res.writeHead(404);res.end();}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
process.env.CHROME_PATH=join(process.env.LOCALAPPDATA,'ms-playwright/chromium-1228/chrome-win64/chrome.exe');
const browser=await Browser.launch(),results=[];
const delay=ms=>new Promise(r=>setTimeout(r,ms));
async function until(page,check){for(let i=0;i<80;i++){if(await page.eval(check))return;await delay(100);}throw Error('Browser assertion timed out: '+String(check)+' '+JSON.stringify(await page.eval(()=>({errors:qaErrors,menu:[...document.querySelectorAll('#modelSelect option')].map(o=>o.value),text:document.getElementById('booth2Results').innerText,phase:document.getElementById('phase2Error').textContent}))));}
try {
  for(const [width,height,lang] of [[1440,900,'zh'],[390,844,'en']]){
    mode='live';
    const page=await browser.newPage({width,height});
    const path='http://127.0.0.1:'+server.address().port+'/workbench/realtime-ann';
    await page.goto(path);await until(page,()=>!!document.querySelector('#modelSelect option[value="booth2_display"]')&&!document.getElementById('modelSelect').disabled);
    if(lang==='en')await page.eval(()=>{if(P2.lang()!=='en')document.getElementById('languageToggle')?.click()||document.getElementById('langToggle')?.click();});
    await page.eval(()=>{
      const select=document.getElementById('modelSelect'),button=select.parentElement.querySelector('button[aria-haspopup]');
      if(!button)throw Error('Visible model menu missing');
      button.click();
      const row=[...document.querySelectorAll('.ds-menu__item')].find(e=>e.textContent.includes('Booth2'));
      if(!row)throw Error('Selectable Booth2 menu item missing');row.click();
    });
    await until(page,()=>document.querySelector('[data-forecast=voltage] strong').textContent.includes('376.4')&&document.querySelector('[data-forecast=feed] strong').textContent.includes('153.4'));
    assert(await page.eval(()=>getComputedStyle(document.querySelector('.pressure-time-card')).display==='none'));
    const initial=await page.eval(()=>({lang:P2.lang(),model:document.getElementById('modelSelect').value,overflow:document.documentElement.scrollWidth>innerWidth}));
    assert.equal(initial.model,'booth2_display');assert.equal(initial.lang,lang);assert(!initial.overflow);
    await page.goto(path);await until(page,()=>document.getElementById('modelSelect').value==='booth2_display'&&document.querySelector('[data-forecast=feed] strong').textContent.includes('153.4'));
    const forecasts = await page.eval(()=>[...document.querySelectorAll('#booth2Results [data-forecast]')].map(e=>e.textContent));
    assert(forecasts[0].includes('12:12:15')&&forecasts[1].includes('08:29:15'),'Suggested notice times from both delivered channels are missing');
    const fields=await page.eval(()=>Object.fromEntries(['voltage','feed'].map(k=>[k,Object.fromEntries([...document.querySelectorAll('[data-forecast='+k+'] [data-value]')].map(e=>[e.dataset.value,e.textContent]))])));
    for(const key of ['voltage','feed']){
      const out=payload.booth2[key],values=fields[key];
      assert(values.notification_id.includes(out.notification_id));assert(values.model_id.includes(out.model_id));
      assert(values.predicted_alarm_offset_min.includes(key==='voltage'?'+226.4':'+3.4'));
      assert.equal(values.published_failures,String(out.published_failures));
      assert.equal(values.alarm_triggered,lang==='zh'?'否':'No');assert.equal(values.alarm_latched,lang==='zh'?'是':'Yes');
      assert.equal(values.processing_eligible,lang==='zh'?'是':'Yes');
    }
    for(const status of ['heldOff','stale']){
      mode=status;
      await until(page,()=>document.querySelector('[data-forecast=voltage] strong').textContent.includes('463.1')&&document.querySelector('[data-forecast=feed] strong').textContent.includes('149.7'));
      const last=await page.eval(()=>({text:document.getElementById('booth2Results').textContent,offset:document.querySelector('[data-forecast=feed] [data-value=predicted_alarm_offset_min]').textContent}));
      assert(last.text.includes('10:20:00')&&last.text.includes('10:19:40')&&last.text.includes('7200'));
      assert(last.text.includes(lang==='zh'?'上次加工预测':'Last processing prediction'));
      assert(last.text.includes(lang==='zh'?'已过期':'stale'),'A retained prediction past 30 seconds must explicitly say it is stale');
      assert(/[-−]0\.3/.test(last.offset));
      mode='live';await until(page,()=>document.querySelector('[data-forecast=voltage] strong').textContent.includes('376.4'));
    }
    mode='first';await until(page,()=>['是','Yes'].includes(document.querySelector('[data-forecast=feed] [data-value=alarm_triggered]').textContent));
    assert((await page.eval(()=>document.querySelector('[data-forecast=feed] [data-value=predicted_alarm_offset_min]').textContent)).includes('0.0'));
    mode='noValue';await until(page,()=>document.querySelector('[data-forecast=feed] strong').textContent==='—');
    assert.equal(await page.eval(()=>document.querySelector('[data-forecast=feed] [data-value=predicted_alarm_offset_min]').textContent),'—');
    for(const status of ['off','cycle','demo','wrongModel']){
      mode=status;
      await until(page,()=>[...document.querySelectorAll('#booth2Results section strong')].every(e=>e.textContent==='—'));
      mode='live';await until(page,()=>document.querySelector('[data-forecast=voltage] strong').textContent.includes('376.4'));
    }
    await page.eval(()=>{const n=document.getElementById('modelSelect');n.value='active';n.dispatchEvent(new Event('change',{bubbles:true}));});
    await until(page,()=>document.getElementById('booth2Results').hidden && getComputedStyle(document.querySelector('.pressure-time-card')).display!=='none');
    assert.deepEqual(await page.eval(()=>qaErrors),[]);results.push({width,height,lang,visible_menu:true,two_predictions:true,contract_fields:true,signed_offsets:true,cold_or_stale_display:true,persisted:true,waiting_states:4,default_restored:true});await page.close();
  }
  writeFileSync(resolve(here,'browser-verification.json'),JSON.stringify({passed:true,results},null,2));
  console.log(JSON.stringify(results));
} finally {await browser.close();server.closeAllConnections();await new Promise(r=>server.close(r));}
