/* DS System behaviour (window.DS). Pairs with /static/css/ds-system.css.
 *
 * Declarative hooks, picked up by DS.scan() on load:
 *   data-ds-ripple            press ripple on any element (system components get it already)
 *   data-ds-ripple-all        press ripple on every button inside (pages built by older scripts)
 *   data-ds-tip               tooltip text; data-ds-tip-side = top | bottom | right
 *   data-ds-tween             the element's number glides to each new value its owner writes
 *   select[data-ds-select]    shown as a menu button; the native select stays the source of truth
 *   data-ds-slide             segmented control or tab row whose thumb travels between options
 *   dialog.ds-sheet           backdrop dismiss and swipe down on phones (enter/exit are CSS)
 * Calls:
 *   DS.scan(root)  DS.select(select)  DS.slide(container)  DS.sheet(dialog)  DS.tween(el)
 *   DS.spark(svg, values, {min, max})  DS.trail(key, value, limit) -> values
 *   DS.snackbar(text, {action, onAction, timeout})  DS.icon(name) -> svg markup
 * Every effect is skipped when the reader asks for reduced motion.
 */
(() => {
  "use strict";
  if (window.DS) return;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const reduced = () => motion.matches;
  const svg = (body) => `<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">${body}</svg>`;
  const ICONS = {
    check: svg('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
    close: svg('<path d="M6 6l12 12M18 6 6 18"/>'),
    menu: svg('<path d="M4 7h16M4 12h16M4 17h16"/>'),
    back: svg('<path d="M19 12H5m6-6-6 6 6 6"/>'),
    forward: svg('<path d="M5 12h14m-6-6 6 6-6 6"/>'),
    expand: svg('<path d="M14 5h5v5M10 19H5v-5M19 5l-6 6M5 19l6-6"/>'),
    chevron: svg('<path d="m7 10 5 5 5-5"/>'),
    pause: svg('<path d="M9 6v12M15 6v12"/>'),
    play: svg('<path d="M8 5.5v13l10.5-6.5z"/>'),
    refresh: svg('<path d="M19 12a7 7 0 1 1-2.2-5.1M19 5v4h-4"/>'),
    sun: svg('<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6 7 7M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4"/>'),
    moon: svg('<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>'),
    language: svg('<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c2.6 2.6 3.6 5.6 3.6 9s-1 6.400-3.6 9c-2.6-2.600-3.600-5.600-3.600-9s1-6.400 3.600-9z"/>'),
    add: svg('<path d="M12 5v14M5 12h14"/>'),
    more: svg('<circle cx="5" cy="12" r="1.2"/><circle cx="12" cy="12" r="1.2"/><circle cx="19" cy="12" r="1.2"/>'),
    tune: svg('<path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/>'),
    calendar: svg('<rect x="4" y="5" width="16" height="15" rx="3"/><path d="M4 10h16M8 3v4M16 3v4"/>'),
    spark: svg('<path d="M12 3l1.900 5.100L19 10l-5.100 1.900L12 17l-1.900-5.100L5 10l5.100-1.900z"/><path d="M19 16v4M17 18h4"/>'),
    model: svg('<circle cx="6" cy="7" r="2"/><circle cx="6" cy="17" r="2"/><circle cx="18" cy="12" r="2"/><path d="M8 7.600 16 11.400M8 16.400l8-3.800"/>'),
    alert: svg('<path d="M12 4 3 19h18z"/><path d="M12 10v4M12 16.500v.500"/>'),
    fullscreen: svg('<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/>'),
    send: svg('<path d="M12 19V5M6 11l6-6 6 6"/>'),
  };

  // ----- Ripple -------------------------------------------------------------
  const PRESSABLE =
    ".ds-btn, .ds-chip:not(.ds-chip--status), .ds-fab, .ds-nav__item, .ds-menu__item, .ds-select__button, button.ds-list__item, a.ds-list__item, .ds-segmented > button, .ds-tabs > button, [data-ds-ripple], [data-ds-ripple-all] button";
  function ripple(event) {
    if (reduced() || event.button > 0) return;
    const el = event.target.closest?.(PRESSABLE);
    if (!el || el.disabled || el.getAttribute("aria-disabled") === "true") return;
    const box = el.getBoundingClientRect();
    const size = Math.hypot(box.width, box.height) * 2;
    const host = document.createElement("span");
    host.className = "ds-ripple-host";
    host.setAttribute("aria-hidden", "true");
    const wave = document.createElement("span");
    wave.className = "ds-ripple";
    wave.style.cssText = `width:${size}px;height:${size}px;left:${event.clientX - box.left - size / 2}px;top:${event.clientY - box.top - size / 2}px`;
    host.append(wave);
    el.append(host);
    const done = () => host.remove();
    wave.addEventListener("animationend", done, { once: true });
    setTimeout(done, 900);
  }

  // ----- Number tween -------------------------------------------------------
  // The owner keeps writing plain text; each change is replayed as a short glide.
  const NUMBER = /-?\d+(?:\.\d+)?/;
  const tweens = new WeakMap();
  function tween(el) {
    if (tweens.has(el)) return;
    const context = () => el.closest("[data-model-id]")?.dataset.modelId || "";
    const state = { shown: el.textContent, expect: null, raf: 0, context: context() };
    tweens.set(el, state);
    new MutationObserver(() => {
      const next = el.textContent;
      const model = context(), changedModel = model !== state.context;
      if (next === state.expect && !changedModel) return; // one of our own frames
      cancelAnimationFrame(state.raf);
      state.expect = null;
      const before = state.shown.match(NUMBER);
      const after = next.match(NUMBER);
      state.shown = next;
      state.context = model;
      // A different model may report a different quantity (hours versus a bounded score).
      // Show its actual value immediately; tween only measurements within one model.
      if (changedModel || reduced() || document.hidden || el.children.length || !before || !after) return;
      const from = parseFloat(before[0]);
      const to = parseFloat(after[0]);
      if (from === to || !Number.isFinite(from) || !Number.isFinite(to)) return;
      const decimals = (after[0].split(".")[1] || "").length;
      const head = next.slice(0, after.index);
      const tail = next.slice(after.index + after[0].length);
      const started = performance.now();
      const frame = (now) => {
        const t = Math.min(1, (now - started) / 420);
        const eased = 1 - (1 - t) ** 3;
        state.expect = t === 1 ? next : head + (from + (to - from) * eased).toFixed(decimals) + tail;
        el.textContent = state.expect;
        if (t < 1) state.raf = requestAnimationFrame(frame);
      };
      state.raf = requestAnimationFrame(frame);
    }).observe(el, { childList: true, characterData: true, subtree: true });
  }

  // ----- Travelling thumb for segmented controls and tab rows ---------------
  const ACTIVE = '[aria-pressed="true"], [aria-selected="true"], [aria-current="page"], .active, .is-active';
  // Where the thumb of a control with an id last sat. A page that rebuilds the whole control
  // gets a thumb that still travels from the old option to the new one.
  const spots = new Map();
  function slide(container) {
    if (container.__dsSlide) return container.__dsSlide;
    const thumb = document.createElement("span");
    thumb.className = "ds-indicator";
    thumb.setAttribute("aria-hidden", "true");
    thumb.dataset.instant = "";
    let shown = null;
    let selected = null;
    let raf = 0;
    const place = (instant = false) => {
      if (!container.isConnected) return;
      if (thumb.parentNode !== container) container.prepend(thumb);
      const active = [...container.children].find((child) => child !== thumb && child.matches(ACTIVE));
      if (!active || !active.offsetWidth) {
        thumb.style.opacity = "0";
        shown = null;
        return;
      }
      let x = active.offsetLeft, y = active.offsetTop, w = active.offsetWidth, h = active.offsetHeight;
      if (container.dataset.dsNav === "main") {
        const mode = document.body.dataset.nav;
        if (mode === "bar") { w = Math.min(64, w); x += (active.offsetWidth-w)/2; y += 4; h = 32; }
        else if (mode === "rail") { y += (h-32)/2; h = 32; }
      }
      const spot = [x, x+w, y, y+h];
      if (!instant && selected === active && shown?.every((edge, i) => edge === spot[i])) return;
      const put = (edges) => {
        ["l", "r", "t", "b"].forEach((edge, i) => thumb.style.setProperty(`--ds-slide-${edge}`, `${edges[i]}px`));
      };
      const from = shown || (container.id ? spots.get(container.id) : null);
      thumb.style.opacity = "1";
      if (!shown && from && !instant && !reduced()) {
        thumb.dataset.instant = "";
        put(from);
        void thumb.offsetWidth;
      }
      const moving = from && !instant && !reduced() && !document.hidden;
      if (moving) {
        const vertical = Math.abs(spot[2]-from[2]) > Math.abs(spot[0]-from[0]);
        thumb.dataset.axis = vertical ? "y" : "x";
        thumb.dataset.dir = spot[vertical ? 2 : 0] >= from[vertical ? 2 : 0] ? "forward" : "back";
        delete thumb.dataset.instant;
      }
      else thumb.dataset.instant = "";
      put(spot);
      if (container.id) spots.set(container.id, spot);
      if (selected && selected !== active && container.dataset.dsStage && moving) {
        const stage = document.querySelector(container.dataset.dsStage);
        stage?.getAnimations().filter(a => a.id === "ds-stage-arrival").forEach(a => a.cancel());
        if (stage?.offsetWidth) {
          const a = stage.animate([{opacity:.65,transform:"translateY(6px)"},{opacity:1,transform:"none"}],{duration:260,easing:"cubic-bezier(.05,.7,.1,1)"});
          a.id = "ds-stage-arrival";
        }
      }
      shown = spot; selected = active;
    };
    container.setAttribute("data-ds-sliding", "");
    if (getComputedStyle(container).position === "static") container.style.position = "relative";
    const schedule = () => { if (!raf) raf = requestAnimationFrame(() => { raf=0; place(); }); };
    new MutationObserver((records) => {
      if (records.some(r => r.target !== thumb)) schedule();
    }).observe(container, {
      attributes: true,
      subtree: true,
      childList: true,
      attributeFilter: ["aria-pressed", "aria-selected", "aria-current", "class", "hidden"],
    });
    new ResizeObserver(() => place(true)).observe(container);
    motion.addEventListener("change", () => place(true));
    container.__dsSlide = { place };
    place(true);
    return container.__dsSlide;
  }

  // Exact counts remain real text; only changed visual digits travel one row.
  // CSS glyphs are aria-hidden, so copied text and screen readers see one complete value.
  const numbers = new WeakMap();
  function rollNumber(el, value, options = {}) {
    const text = String(value), previous = numbers.get(el);
    if (previous?.text === text && previous.label.isConnected) return;
    if (!/^[\d,\s.]+$/.test(text)) { el.textContent=text; numbers.delete(el); return; }
    let state = previous;
    if (!state || !state.label.isConnected) {
      const label=document.createElement("span"),visual=document.createElement("span");
      label.className="ds-number-text";visual.className="ds-number-visual";visual.setAttribute("aria-hidden","true");
      state={text:el.textContent,label,visual};el.replaceChildren(label,visual);numbers.set(el,state);
    }
    const before=state.text, old=[...state.visual.children], chars=[...text];
    const animate=options.animate !== false && !!previous && !reduced() && !document.hidden;
    const down=Number(text.replace(/[^\d.]/g,"")) < Number(before.replace(/[^\d.]/g,""));
    const offset=old.length-chars.length;
    const nodes=chars.map((c,i)=>{
      const prior=old[i+offset], digit=/\d/.test(c), from=prior?.dataset.digit;
      if (prior && from===c) return prior;
      const node=document.createElement("span"),ink=document.createElement("i");
      node.className=digit?"ds-number-digit":"ds-number-separator";node.dataset.digit=c;
      ink.dataset.digit=c;ink.dataset.old=from || c;ink.style.setProperty("--ds-old-y",down?"100%":"-100%");node.append(ink);
      if(animate && digit && /\d/.test(from || "")) {
        const a=ink.animate([{transform:`translateY(${down?'-':''}100%)`},{transform:"translateY(0)"}],{duration:380,easing:"cubic-bezier(.05,.7,.1,1)"});
        a.id="ds-number-roll";
      }
      return node;
    });
    old.forEach(n=>{if(!nodes.includes(n)){n.getAnimations({subtree:true}).forEach(a=>a.cancel());n.remove();}});
    nodes.forEach((node,i)=>{if(state.visual.children[i]!==node)state.visual.insertBefore(node,state.visual.children[i]||null);});
    state.label.textContent=text;state.text=text;
  }


  // Ease only toward a count already confirmed by the API. Never predict arrivals.
  // Accessible/copied text remains the confirmed total while visual digits catch up.
  const counts = new WeakMap(), activeCounts = new Set();
  const countFormat = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
  function drawCount(el, state, value) {
    state.current = value;
    rollNumber(el, countFormat.format(Math.floor(value)), { animate: false });
    numbers.get(el).label.textContent = state.text;
  }
  function finishCount(el) {
    const state = counts.get(el);
    if (!state) return;
    cancelAnimationFrame(state.frame); state.frame = 0; activeCounts.delete(el);
    drawCount(el, state, state.target);
  }
  function countNumber(el, value) {
    const text = String(value), total = Number(text.replace(/[,\s]/g, ''));
    let state = counts.get(el);
    if (!/^\d[\d,\s]*$/.test(text) || !Number.isSafeInteger(total) || total < 0) {
      if (state) finishCount(el);
      counts.delete(el); rollNumber(el, text, { animate: false }); return;
    }
    if (!state || !numbers.get(el)?.label.isConnected) {
      state = { target: total, current: total, text, frame: 0 };
      counts.set(el, state); drawCount(el, state, total); return;
    }
    if (total === state.target) {
      state.text = text; numbers.get(el).label.textContent = text;
      if (reduced() || document.hidden) finishCount(el);
      return; // repeated status/DOM refreshes must not restart the same animation
    }
    cancelAnimationFrame(state.frame);
    state.target = total; state.text = text;
    numbers.get(el).label.textContent = text;
    if (total <= state.current || reduced() || document.hidden) { finishCount(el); return; }
    const from = state.current, start = performance.now();
    activeCounts.add(el);
    const tick = now => {
      if (!el.isConnected) { state.frame = 0; activeCounts.delete(el); return; }
      if (document.hidden || reduced()) { finishCount(el); return; }
      const progress = Math.min(1, Math.max(0, (now - start) / 1000));
      drawCount(el, state, from + (total - from) * progress);
      if (progress < 1) state.frame = requestAnimationFrame(tick);
      else { state.frame = 0; activeCounts.delete(el); }
    };
    state.frame = requestAnimationFrame(tick);
  }
  const finishCounts = () => [...activeCounts].forEach(finishCount);
  document.addEventListener('visibilitychange', () => { if (document.hidden) finishCounts(); });
  addEventListener('pagehide', finishCounts);
  motion.addEventListener('change', () => { if (reduced()) finishCounts(); });

  const flashes = new WeakMap();
  motion.addEventListener("change", () => {
    if (reduced()) document.getAnimations().filter(a => ["ds-number-roll", "ds-reading-change", "ds-stage-arrival"].includes(a.id)).forEach(a => a.cancel());
  });
  function flashRow(row) {
    if (!row || reduced() || document.hidden) return;
    flashes.get(row)?.cancel();
    const css=getComputedStyle(row),ink=css.getPropertyValue('--ds-secondary').trim();
    const a=row.animate([{boxShadow:`inset 0 0 0 100vmax color-mix(in srgb, ${ink} 18%, transparent)`},{boxShadow:`inset 0 0 0 100vmax transparent`}],{duration:900,easing:'ease-out'});
    a.id='ds-reading-change';flashes.set(row,a);
  }

  // ----- Dialog / bottom sheet ----------------------------------------------
  // Enter and exit are CSS transitions; this only adds the gestures a sheet needs.
  function sheet(dialog) {
    if (dialog.__dsSheet) return;
    dialog.__dsSheet = true;
    // A press on the backdrop dismisses it (the dialog element itself is the backdrop target).
    let pressedBackdrop = false;
    dialog.addEventListener("pointerdown", (event) => {
      pressedBackdrop = event.target === dialog && outside(dialog, event);
    });
    dialog.addEventListener("click", (event) => {
      if (pressedBackdrop && event.target === dialog && outside(dialog, event) && !dialog.hasAttribute("data-ds-modal")) dialog.close();
      pressedBackdrop = false;
    });
    // Phones: drag the top of the sheet down to dismiss it.
    let startY = null;
    let moved = 0;
    dialog.addEventListener("pointerdown", (event) => {
      if (innerWidth > 700 || event.pointerType === "mouse") return;
      if (event.clientY - dialog.getBoundingClientRect().top > 64) return;
      startY = event.clientY;
      moved = 0;
      dialog.classList.add("is-dragging");
    });
    dialog.addEventListener("pointermove", (event) => {
      if (startY === null) return;
      moved = Math.max(0, event.clientY - startY);
      dialog.style.transform = moved ? `translateY(${moved}px)` : "";
    });
    const release = () => {
      if (startY === null) return;
      startY = null;
      dialog.classList.remove("is-dragging");
      dialog.style.transform = "";
      if (moved > 96) dialog.close();
    };
    dialog.addEventListener("pointerup", release);
    dialog.addEventListener("pointercancel", release);
  }
  function outside(dialog, event) {
    const box = dialog.getBoundingClientRect();
    return event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  }

  // ----- Select shown as a menu button --------------------------------------
  function select(native) {
    if (native.__dsSelect) return native.__dsSelect;
    const wrap = document.createElement("span");
    wrap.className = "ds-select";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "ds-select__button";
    button.setAttribute("aria-haspopup", "listbox");
    button.setAttribute("aria-expanded", "false");
    const label = document.createElement("span");
    label.className = "ds-select__label";
    const busy = document.createElement("span");
    busy.className = "ds-spinner";
    busy.setAttribute("aria-hidden", "true");
    busy.style.display = "none";
    button.append(label, busy);
    const menu = document.createElement("div");
    menu.className = "ds-menu";
    menu.dataset.dsSlide = "";
    menu.dataset.dsAccent = "";
    menu.setAttribute("role", "listbox");
    menu.hidden = true;
    const scrim = document.createElement("div");
    scrim.className = "ds-menu-scrim";
    scrim.hidden = true;
    wrap.append(button);
    native.after(wrap);
    native.classList.add("ds-visually-hidden");
    native.tabIndex = -1;
    native.setAttribute("aria-hidden", "true");
    let menuSignature = "";
    let choiceTimer = 0;

    const sync = () => {
      const current = native.selectedOptions[0];
      const switching = native.hasAttribute("data-ds-loading");
      button.setAttribute("aria-busy", String(switching));
      busy.style.display = switching ? "" : "none";
      const text = switching ? document.documentElement.lang.startsWith("en") ? "Switching…" : "正在切换…" : current?.textContent.trim() || "";
      if (label.textContent !== text) {
        const before=label.textContent;label.textContent = text;
        if(before && !reduced() && !document.hidden) {
          label.getAnimations().forEach(a=>a.cancel());
          label.animate([{opacity:.3,transform:"translateY(5px)"},{opacity:1,transform:"none"}],{duration:260,easing:"cubic-bezier(.05,.7,.1,1)"});
        }
      }
      const name = native.getAttribute("aria-label");
      if (name) button.setAttribute("aria-label", `${name}: ${switching ? native.dataset.pendingLabel || text : text}`);
      button.disabled = native.disabled;
      wrap.hidden = native.hidden;
      wrap.dataset.count = String(native.options.length);
      if (!menu.hidden) render();
    };
    const render = () => {
      const signature = JSON.stringify([...native.options].map((o) =>
        [o.value, o.textContent, o.hidden, o.disabled, o.dataset.group, o.dataset.desc, o.dataset.note]));
      // Live samples keep assigning the current value while this menu is open. Selection
      // updates must preserve its rows, scroll position and keyboard focus.
      if (signature === menuSignature) {
        menu.querySelectorAll(".ds-menu__item").forEach((item) => {
          item.setAttribute("aria-selected", String(!!native.options[Number(item.dataset.index)]?.selected));
        });
        return;
      }
      // <option data-group="…">: a heading above the first option of each run with the same group.
      let group = "";
      menu.replaceChildren(
        ...[...native.options].filter((option) => !option.hidden).flatMap((option) => {
          const nodes = [];
          if ((option.dataset.group || "") !== group) {
            group = option.dataset.group || "";
            if (group) {
              const head = document.createElement("div");
              head.className = "ds-menu__group";
              head.setAttribute("role", "presentation");
              head.textContent = group;
              nodes.push(head);
            }
          }
          const item = document.createElement("button");
          item.type = "button";
          item.className = "ds-menu__item";
          item.setAttribute("role", "option");
          item.setAttribute("aria-selected", String(option.selected));
          item.dataset.value = option.value;
          item.dataset.index = String(option.index);
          item.disabled = option.disabled;
          const text = document.createElement("span");
          text.className = "ds-menu__text";
          const title = document.createElement("span");
          title.textContent = option.textContent.trim();
          text.append(title);
          // A one-line descriptor under the name: <option data-desc="…">.
          const desc = option.dataset.desc || option.dataset.note;
          if (desc) {
            const note = document.createElement("span");
            note.className = "ds-menu__note";
            note.textContent = desc;
            text.append(note);
          }
          item.innerHTML = ICONS.check;
          item.append(text);
          nodes.push(item);
          return nodes;
        }),
      );
      menuSignature = signature;
    };
    const place = () => {
      if (innerWidth <= 700) return menu.style.removeProperty("top"), menu.style.removeProperty("left"), undefined;
      const box = button.getBoundingClientRect();
      const width = Math.max(menu.offsetWidth, box.width);
      menu.style.minWidth = `${Math.round(box.width)}px`;
      menu.style.left = `${Math.max(8, Math.min(box.left, innerWidth - width - 8))}px`;
      const below = innerHeight - box.bottom - 12;
      const up = below < Math.min(menu.scrollHeight, 240) && box.top > below;
      menu.style.top = up ? `${Math.max(8, box.top - menu.offsetHeight - 6)}px` : `${box.bottom + 6}px`;
      menu.style.maxHeight = `${Math.max(160, up ? box.top - 16 : below)}px`;
      menu.style.transformOrigin = up ? "bottom left" : "top left";
    };
    const open = () => {
      if (!menu.hidden || button.disabled) return;
      render();
      document.body.append(scrim, menu);
      scrim.hidden = false;
      menu.hidden = false;
      button.setAttribute("aria-expanded", "true");
      place();
      slide(menu).place(true);
      const chosen = menu.querySelector('[aria-selected="true"]') || menu.querySelector(".ds-menu__item");
      chosen?.focus({ preventScroll: true });
      chosen?.scrollIntoView({ block: "nearest" });
    };
    const shut = (focus = true) => {
      clearTimeout(choiceTimer);
      if (menu.hidden) return;
      menu.hidden = true;
      scrim.hidden = true;
      menu.remove();
      scrim.remove();
      button.setAttribute("aria-expanded", "false");
      if (focus) button.focus({ preventScroll: true });
    };
    const choose = (value) => {
      if (native.value === value) return shut();
      clearTimeout(choiceTimer);
      native.value = value;
      render();slide(menu).place();
      native.dispatchEvent(new Event("change", { bubbles: true }));
      if(reduced())shut();else choiceTimer=setTimeout(shut,240);
    };
    button.addEventListener("click", () => (menu.hidden ? open() : shut()));
    button.addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        open();
      }
    });
    scrim.addEventListener("pointerdown", () => shut(false));
    menu.addEventListener("click", (event) => {
      const item = event.target.closest(".ds-menu__item");
      if (item && !item.disabled) choose(item.dataset.value);
    });
    menu.addEventListener("keydown", (event) => {
      const items = [...menu.querySelectorAll(".ds-menu__item:not(:disabled)")];
      const at = items.indexOf(document.activeElement);
      if (event.key === "Escape" || event.key === "Tab") {
        event.preventDefault();
        shut();
      } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        items[(at + (event.key === "ArrowDown" ? 1 : items.length - 1)) % items.length]?.focus();
      } else if (event.key === "Home" || event.key === "End") {
        event.preventDefault();
        items[event.key === "Home" ? 0 : items.length - 1]?.focus();
      }
    });
    addEventListener("resize", () => shut(false));
    addEventListener("blur", () => shut(false));
    // Scripts assign select.value directly; follow those writes as well as DOM changes.
    for (const key of ["value", "selectedIndex"]) {
      const inherited = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, key);
      Object.defineProperty(native, key, {
        configurable: true,
        get: () => inherited.get.call(native),
        set: (next) => {
          const previous = inherited.get.call(native);
          inherited.set.call(native, next);
          if (inherited.get.call(native) !== previous) queueMicrotask(sync);
        },
      });
    }
    native.addEventListener("change", sync);
    new MutationObserver(sync).observe(native, { childList: true, subtree: true, characterData: true, attributes: true });
    sync();
    native.__dsSelect = { button, menu, open, close: shut, sync };
    return native.__dsSelect;
  }

  // ----- Sparkline ----------------------------------------------------------
  const trails = new Map();
  function trail(key, value, limit = 40) {
    const list = trails.get(key) || [];
    if (Number.isFinite(value)) {
      list.push(value);
      if (list.length > limit) list.shift();
    }
    trails.set(key, list);
    return list;
  }
  function spark(host, values, { min, max } = {}) {
    const points = values.filter(Number.isFinite);
    const width = host.clientWidth || 120;
    const height = host.clientHeight || 36;
    if (points.length < 2) return host.replaceChildren();
    const low = min ?? Math.min(...points);
    const high = max ?? Math.max(...points);
    const span = high - low;
    // A constant series is a level line through the middle, not along the floor.
    const xy = points.map((value, index) => [
      2 + (index / (points.length - 1)) * (width - 6),
      span ? height - 4 - ((value - low) / span) * (height - 8) : height / 2,
    ]);
    const fresh = !host.firstElementChild;
    host.setAttribute("viewBox", `0 0 ${width} ${height}`);
    host.innerHTML =
      `<path pathLength="1" d="${xy.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join("")}"/>` +
      `<circle cx="${xy.at(-1)[0].toFixed(1)}" cy="${xy.at(-1)[1].toFixed(1)}" r="3"/>`;
    if (fresh && !reduced()) host.firstElementChild.classList.add("ds-draw");
  }

  // ----- Tooltip ------------------------------------------------------------
  // One floating element for every [data-ds-tip]; nothing is clipped by a scrolling parent.
  let tip = null;
  let tipFor = null;
  let tipTimer = 0;
  function showTip(el) {
    const text = el.dataset.dsTip;
    if (!text) return;
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "ds-tooltip";
      tip.setAttribute("role", "tooltip");
      document.body.append(tip);
    }
    tip.textContent = text;
    const box = el.getBoundingClientRect();
    const side = el.dataset.dsTipSide || "top";
    const w = tip.offsetWidth;
    const h = tip.offsetHeight;
    let x = box.left + box.width / 2 - w / 2;
    let y = box.top - h - 8;
    if (side === "bottom" || (side === "top" && y < 4)) y = box.bottom + 8;
    if (side === "right") {
      x = box.right + 8;
      y = box.top + box.height / 2 - h / 2;
    }
    tip.style.transform = `translate(${Math.round(Math.max(4, Math.min(x, innerWidth - w - 4)))}px, ${Math.round(Math.max(4, Math.min(y, innerHeight - h - 4)))}px)`;
    tip.classList.add("is-shown");
  }
  function hideTip() {
    clearTimeout(tipTimer);
    tipFor = null;
    tip?.classList.remove("is-shown");
  }
  function overTip(event) {
    const el = event.target.closest?.("[data-ds-tip]");
    if (el === tipFor) return;
    hideTip();
    if (!el || (event.type === "pointerover" && event.pointerType === "touch")) return;
    tipFor = el;
    tipTimer = setTimeout(() => tipFor === el && el.isConnected && showTip(el), event.type === "focusin" ? 0 : 350);
  }

  // ----- Snackbar -----------------------------------------------------------
  let snack = null;
  function snackbar(text, { action, onAction, timeout = 4200 } = {}) {
    snack?.remove();
    const bar = (snack = document.createElement("div"));
    bar.className = "ds-snackbar";
    bar.setAttribute("role", "status");
    const copy = document.createElement("span");
    copy.textContent = text;
    bar.append(copy);
    const leave = () => {
      bar.classList.add("is-leaving");
      setTimeout(() => bar.remove(), 160);
    };
    if (action) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = action;
      button.onclick = () => {
        leave();
        onAction?.();
      };
      bar.append(button);
    }
    document.body.append(bar);
    if (timeout) setTimeout(leave, timeout);
    return bar;
  }

  function scan(root = document) {
    root.querySelectorAll("[data-ds-tween]").forEach(tween);
    root.querySelectorAll("select[data-ds-select]").forEach(select);
    root.querySelectorAll("[data-ds-slide]").forEach(slide);
    root.querySelectorAll("[data-ds-number]").forEach(el=>(el.dataset.dsNumber === "count" ? countNumber : rollNumber)(el,el.textContent));
    root.querySelectorAll("dialog.ds-sheet").forEach(sheet);
  }
  window.DS = { reduced, icon: (name) => ICONS[name] || "", scan, tween, slide, rollNumber, countNumber, finishCount, flashRow, sheet, select, spark, trail, snackbar };
  document.addEventListener("pointerdown", ripple, { passive: true });
  document.addEventListener("pointerover", overTip, { passive: true });
  document.addEventListener("focusin", (event) => event.target.matches?.(":focus-visible") && overTip(event));
  for (const type of ["pointerdown", "focusout", "scroll"]) document.addEventListener(type, hideTip, { passive: true, capture: true });
  document.addEventListener("pointerleave", hideTip);
  // Pages that render later, or render again, bring new controls: pick those up as they appear.
  let pending = 0;
  const late = () => {
    pending = 0;
    document.querySelectorAll("[data-ds-slide]:not([data-ds-sliding])").forEach(slide);
  };
  const watch = () => new MutationObserver(() => { pending ||= requestAnimationFrame(late); }).observe(document.body, { childList: true, subtree: true });
  if (document.body) watch(); else document.addEventListener("DOMContentLoaded", watch);
  // Deferred page scripts build their markup after this file runs, so scan again once they have.
  scan();
  document.addEventListener("DOMContentLoaded", () => scan());
  addEventListener("load", () => scan());
})();
