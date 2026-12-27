/* Display conventions only; raw samples, probabilities and model inputs stay untouched. */
(() => {
  "use strict";
  const en = () => document.documentElement.lang.startsWith("en"), say = (zh, english) => en() ? english : zh;
  const number = (value, digits = 2) => {
    if (value == null || value === "" || !Number.isFinite(Number(value))) return "—";
    const n = Number(value), rounded = Math.abs(n) < .5 * 10 ** -digits ? 0 : n;
    return rounded.toLocaleString(en() ? "en-US" : "zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  };
  const percent = value => value == null || !Number.isFinite(value) ? "—" : value > 0 && value < .001 ? "<0.1%" : number(value * 100, 1) + "%";
  function readout(node, text) {
    if (!node) return;
    const match = String(text).match(/^([\d,.-]+)\s+(h)$/);
    node.dataset.unit = match?.[2] || "";
    const value = match ? match[1] : String(text);
    if (node.textContent !== value) node.textContent = value;
    node.setAttribute("aria-label", String(text));
  }
  window.P2Display = { number, percent, readout, time: value => String(value || "").replace("T", " ").slice(0, 19) };

  const pointers = new WeakMap();
  function probe(plot) {
    if (!plot || pointers.has(plot)) return;
    const state = { at:null, touch:false };pointers.set(plot,state);
    plot.tabIndex = 0;
    const show = clientX => {
      const axis = plot._fullLayout?.xaxis, box = plot.getBoundingClientRect();if (!axis) return;
      const px = clientX - box.left - axis._offset;
      if (px < 0 || px > axis._length) return;
      state.at = axis.p2d(px);window.Plotly.Fx.hover(plot,{xval:axis.d2l(state.at)},plot._fullLayout._subplots.cartesian);
    };
    plot.addEventListener("pointerdown",e=>{if(e.pointerType!=="mouse"){state.touch=true;show(e.clientX);}});
    plot.addEventListener("pointermove",e=>{if(e.pointerType!=="mouse"&&e.buttons)show(e.clientX);});
    plot.addEventListener("keydown",e=>{
      if(e.key==='Escape'){state.at=null;window.Plotly.Fx.unhover(plot);return;}
      if(!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
      const axis=plot._fullLayout?.xaxis;if(!axis)return;
      const values=[...new Set((plot.data||[]).filter(t=>t.visible!==false).flatMap(t=>t.x||[]).map(x=>axis.d2l(x)).filter(Number.isFinite))].sort((a,b)=>a-b);if(!values.length)return;
      e.preventDefault();const at=state.at==null?values.at(-1):axis.d2l(state.at);let i=values.findIndex(v=>v>=at);if(i<0)i=values.length-1;
      i=e.key==='Home'?0:e.key==='End'?values.length-1:Math.max(0,Math.min(values.length-1,i+(e.key==='ArrowLeft'?-1:1)));
      state.at=axis.l2d(values[i]);window.Plotly.Fx.hover(plot,{xval:values[i]},plot._fullLayout._subplots.cartesian);
    });
    plot.addEventListener('focus',()=>plot.setAttribute('aria-label',say('趋势图，左右键查看采样值，Esc清除读数','Trend chart. Arrow keys inspect samples; Escape clears readings.')));
  }
  window.P2Charts = { probe };
})();
