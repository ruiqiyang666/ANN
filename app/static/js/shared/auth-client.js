/* Instance-scoped session bridge. The server remains the authorization authority. */
(() => {
  'use strict';
  const state = JSON.parse(document.getElementById('auth-state')?.textContent || 'null');
  const original = window.fetch.bind(window);
  const allowed = p => !!state && (state.user.permissions.includes('*') || state.user.permissions.includes(p));
  const scope = !!state && (state.user.scopes.includes('*') || state.user.scopes.includes('booth2-plasma2'));
  const channel = typeof BroadcastChannel === 'function' ? new BroadcastChannel('phase2-accounts') : null;
  function exit(reason='expired') { window.top.location.replace('/login/?reason='+encodeURIComponent(reason)); }
  window.P2Auth = {state, can:allowed, scoped:scope, async logout() {
    const r = await window.fetch('/api/auth/logout', {method:'POST'});
    if (r.ok) { channel?.postMessage('logout'); exit('logout'); }
  }};
  if (!state) return;
  window.fetch = async (input, init={}) => {
    const request = input instanceof Request;
    const url = new URL(request ? input.url : input, location.href);
    const method = String(init.method || (request ? input.method : 'GET')).toUpperCase();
    const headers = new Headers(request ? input.headers : undefined);
    new Headers(init.headers).forEach((v,k)=>headers.set(k,v));
    if (url.origin===location.origin && !['GET','HEAD','OPTIONS'].includes(method)) {
      headers.set('X-Phase2-Request','1'); headers.set('X-Phase2-CSRF',state.csrf);
    }
    const response = await original(input,{...init,headers});
    if (url.origin===location.origin && response.status===401) exit();
    return response;
  };
  channel?.addEventListener('message',e=>{if(e.data==='logout')exit('logout');else if(e.data?.login && e.data.login!==state.user.id)location.reload();});
  const lang = () => (document.documentElement.lang || localStorage.getItem('haLang')).startsWith('en') ? 'en' : 'zh';
  const roleNames={worker:['现场人员','On-site staff'],manager:['管理者','Manager'],developer:['开发者','Developer']};
  function decorate() {
    document.documentElement.dataset.authExport = allowed('data.export') ? 'allowed' : 'denied';
    const nav=document.querySelector('.nav-item[data-view="training"]');
    if(nav)nav.hidden=!allowed('workbench.read');
    const host=document.querySelector('#sidebar .nav-footer');
    if(host && !document.getElementById('accountEntry')) {
      const a=document.createElement('a');a.id='accountEntry';a.href='/account/';a.className='auth-account-entry';
      const icon=document.createElementNS('http://www.w3.org/2000/svg','svg');icon.setAttribute('viewBox','0 0 24 24');
      icon.innerHTML='<circle cx="12" cy="8" r="3.5"/><path d="M5 21v-2a7 7 0 0 1 14 0v2"/>';
      const label=document.createElement('span');label.className='auth-account-copy';
      const name=document.createElement('span');name.textContent=state.user.name;
      const role=document.createElement('small');role.className='auth-account-role';
      label.append(name,role);a.append(icon,label);host.prepend(a);
    }
    const a=document.getElementById('accountEntry');
    if(a){const role=(roleNames[state.user.role]||[state.user.role,state.user.role])[lang()==='en'?1:0];a.querySelector('.auth-account-role').textContent=role;a.title=(lang()==='en'?'Account and access':'账号与权限')+' · '+role;a.setAttribute('aria-label',a.title);}
  }
  document.addEventListener('DOMContentLoaded',()=>{
    decorate();
    new MutationObserver(decorate).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
    document.addEventListener('click',e=>{
      const a=e.target.closest('a[href]');
      if(a && /\/api\/(?:real\/export|site\/export|download\/)/.test(a.getAttribute('href')) && !allowed('data.export')){
        e.preventDefault();window.top.location.assign('/account/?access=denied');
      }
    },true);
    setInterval(async()=>{if(!document.hidden)await window.fetch('/api/auth/me').then(async r=>{if(r.ok && (await r.json()).user.id!==state.user.id)location.reload();}).catch(()=>{});},60000);
  });
  window.addEventListener('pageshow',e=>{if(e.persisted)location.reload();});
})();
