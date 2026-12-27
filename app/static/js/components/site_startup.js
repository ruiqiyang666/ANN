/* Mount the existing launch scene unchanged; bridge it to the field stream and overview. */
(() => {
  'use strict';
  const root = document.documentElement;
  if (root.dataset.fieldLive !== 'true') return;
  let mounted = false;
  const say = (zh, en) => root.lang.startsWith('en') ? en : zh;
  const read = async path => {
    const r = await fetch(path, {signal:AbortSignal.timeout(15000)});
    if (!r.ok) throw Error('HTTP '+r.status);
    return r;
  };
  window.P2SiteStartup = { async open() {
    if (mounted) return;
    mounted = true;
    try {
      root.dataset.demo = 'true';
      if (!document.getElementById('modelLaunch')) {
        const html = await (await read('/static/model-launch.html')).text();
        const template = document.createElement('template');template.innerHTML = html;
        document.body.append(template.content);
      }
      if (!window.P2Launch) await new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = '/static/js/components/model_launch.js?v=20261203-glass';
        script.onload = resolve;script.onerror = () => reject(Error(say('启动动画加载失败', 'Launch animation failed to load')));
        document.body.append(script);
      });
      document.getElementById('launchTheme').onclick = () => document.getElementById('theme-toggle').click();
      document.getElementById('launchLanguage').onclick = () => document.getElementById('lang-toggle').click();
      const stream = window.P2LiveSession;
      const config = await stream.loadConfig();
      const name = () => {
        const id = stream.getState().modelId;
        const model = config.life_models?.find(m => m.id === id);
        return model ? (root.lang.startsWith('en') ? model.name_en : model.name) : id === 'electrode'
          ? say('GRU 电极末期预警', 'GRU electrode end-of-life warning')
          : say(config.neural?.name || '28 参数神经网络', '28-input neural network');
      };
      window.P2Launch.ready({
        config: {...config, input_mode:'kepware_live'},
        modelName:name, getState:stream.getState, pause:stream.pause,
        start: async () => {
          await stream.start();
          // Wait for actual observations, never fill a fake 60-second window.
          return new Promise((resolve, reject) => {
            let unsubscribe = () => {}, timer;
            const finish = (state, error) => { clearTimeout(timer);unsubscribe();error ? reject(Error(error)) : resolve(state); };
            const inspect = state => {
              if (state.error) finish(null, state.error);
              else if ((state.snapshot?.instrument?.window?.rows?.length || 0) >= 2) finish(state);
            };
            timer = setTimeout(() => finish(null, say('等待现场采样超时，请重试。', 'Live samples timed out. Please retry.')), 15000);
            const state = stream.getState();
            if (state.error || (state.snapshot?.instrument?.window?.rows?.length || 0) >= 2) inspect(state);
            else unsubscribe = stream.subscribe(inspect);
          });
        },
        onEnter: () => {
          delete root.dataset.demo;
          window.HAportal.open('overview');
          document.querySelector('.nav-item[data-view="overview"]')?.focus({preventScroll:true});
        },
        onReplay: () => { root.dataset.demo = 'true';window.HAportal.open('overview'); },
      });
    } catch (error) {
      if (window.P2Launch) window.P2Launch.fail(error);
      else {
        document.getElementById('modelLaunch')?.remove();
        document.getElementById('demoTour')?.remove();
        delete root.dataset.demo;
        const notice = document.getElementById('overviewError');
        notice.hidden = false;notice.textContent = say('启动动画加载失败，请刷新重试。', 'Launch animation could not load. Refresh to retry.');
      }
    }
  }};
})();
