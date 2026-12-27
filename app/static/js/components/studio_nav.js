/* Motion for a page header's view switcher: <nav class="studio-nav" data-studio-nav>.
 * Pairs with the "View switcher" block of /static/css/studio-header.css.
 *
 * The page keeps owning its tabs: it marks the selected one with .is-active or
 * aria-current="page", and may add, remove, rename or rebuild tabs at any time. This file only
 * watches, and adds:
 *   - one thumb that travels to the selected tab, leading edge first
 *   - a soft highlight that follows the pointer from tab to tab
 *   - an arrival: with data-studio-defer the row stays hidden until P2StudioNav.reveal(), so
 *     tabs that depend on a first request do not pop in one by one
 *   - a short directional fade of the content that the new tab shows
 *     (data-studio-stage="<selector>": the candidates; the visible one is animated)
 *   - on a row that scrolls sideways, the selected tab is brought to the middle
 * Reduced motion: placements are instant and nothing fades.
 *
 * window.P2StudioNav = { mount(nav), reveal(nav?) }
 */
(() => {
  "use strict";
  if (window.P2StudioNav) return;
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const ACTIVE = '.is-active, [aria-current="page"]';
  const EASE_OUT = "cubic-bezier(0.05, 0.7, 0.1, 1)";
  const navs = new Set();

  function layer(name) {
    const node = document.createElement("span");
    node.className = name;
    node.setAttribute("aria-hidden", "true");
    return node;
  }
  // Write both edges; with `instant` the change is not animated (first placement, resize).
  function span(node, edges, instant) {
    if (instant) node.dataset.instant = "";
    node.style.setProperty("--studio-l", `${edges[0]}px`);
    node.style.setProperty("--studio-r", `${edges[1]}px`);
    if (instant) {
      void node.offsetWidth; // commit the jump before transitions are allowed again
      delete node.dataset.instant;
    }
  }

  function mount(nav) {
    if (nav.__studioNav) return nav.__studioNav;
    const thumb = layer("studio-nav__thumb");
    const hover = layer("studio-nav__hover");
    let shown = null; // edges the thumb was last sent to
    let selected = null; // the tab it belongs to
    let order = -1;
    let hovered = null;
    let raf = 0;
    let waiting = nav.hasAttribute("data-studio-defer");
    if (waiting) nav.setAttribute("data-studio-pending", "");

    const tabs = () => [...nav.children].filter((node) => node.classList.contains("studio-tab") && !node.hidden);
    const edges = (tab) => [tab.offsetLeft, tab.offsetLeft + tab.offsetWidth];

    function place(animate) {
      if (!nav.isConnected) return;
      // A page that rebuilds the row from a string drops our layers; put them back where
      // they were, so the thumb still travels from the old tab to the new one.
      if (thumb.parentNode !== nav) {
        nav.prepend(hover, thumb);
        if (shown) span(thumb, shown, true);
      }
      const list = tabs();
      const active = list.find((tab) => tab.matches(ACTIVE));
      if (!active || !active.offsetWidth) {
        thumb.style.opacity = "0";
        shown = null;
        return;
      }
      const next = edges(active);
      const index = list.indexOf(active);
      if (animate && active === selected && shown?.every((edge, i) => edge === next[i])) return;
      const changed = active !== selected && !(selected && !selected.isConnected && index === order);
      const glide = animate && shown && !motion.matches && !waiting;
      if (glide && shown[0] !== next[0]) thumb.dataset.dir = next[0] > shown[0] ? "forward" : "back";
      thumb.style.opacity = "1";
      span(thumb, next, !glide);
      if (changed && selected !== null && !waiting) arrive(active, index > order ? 1 : -1);
      shown = next;
      selected = active;
      order = index;
      nav.setAttribute("data-studio-live", "");
    }

    // The selected tab changed: bring it into view and let its content settle in.
    function arrive(active, direction) {
      if (nav.scrollWidth > nav.clientWidth + 1) {
        nav.scrollTo({ left: active.offsetLeft - (nav.clientWidth - active.offsetWidth) / 2, behavior: motion.matches ? "auto" : "smooth" });
      }
      const selector = nav.dataset.studioStage;
      if (!selector || motion.matches || document.hidden) return;
      // The page shows the new content in the same task; look once it has.
      requestAnimationFrame(() => {
        const stage = [...document.querySelectorAll(selector)].find((node) => !node.hidden && node.offsetWidth);
        if (!stage) return;
        const play = () => stage.animate(
          [{ opacity: 0, transform: `translateX(${direction * 16}px)` }, { opacity: 1, transform: "none" }],
          { duration: 300, easing: EASE_OUT },
        );
        // A frame that was just created still holds its blank first document.
        const loading = stage.tagName === "IFRAME" && (stage.contentDocument?.readyState !== "complete" || stage.contentWindow.location.href === "about:blank");
        if (!loading) return void play();
        stage.style.opacity = "0";
        stage.addEventListener("load", () => { stage.style.opacity = ""; play(); }, { once: true });
      });
    }

    function reveal() {
      if (!waiting) return;
      waiting = false;
      nav.removeAttribute("data-studio-pending");
      tabs().forEach((tab, index) => tab.style.setProperty("--studio-i", String(index)));
      place(false);
      if (motion.matches) return;
      nav.setAttribute("data-studio-entering", "");
      setTimeout(() => nav.removeAttribute("data-studio-entering"), 900);
    }

    function point(event) {
      const tab = event.target.closest?.(".studio-tab");
      if (!tab || tab.parentNode !== nav || tab === hovered) return;
      span(hover, edges(tab), !hovered);
      hovered = tab;
      nav.setAttribute("data-studio-hover", "");
    }
    function leave() {
      hovered = null;
      nav.removeAttribute("data-studio-hover");
    }
    nav.addEventListener("pointerover", (event) => event.pointerType !== "touch" && point(event));
    nav.addEventListener("pointerleave", leave);
    nav.addEventListener("focusin", (event) => event.target.matches?.(":focus-visible") && point(event));
    nav.addEventListener("focusout", (event) => !nav.contains(event.relatedTarget) && leave());

    new MutationObserver((records) => {
      // Our own layers and inline styles are not news.
      if (records.every((r) => r.target === thumb || r.target === hover)) return;
      if (hovered && !hovered.isConnected) leave();
      if (!raf) raf = requestAnimationFrame(() => { raf = 0; place(true); });
    }).observe(nav, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["class", "aria-current", "hidden"] });
    // A new width (window, language, late font) is a correction, not a journey.
    new ResizeObserver(() => { shown = null; place(false); if (hovered) span(hover, edges(hovered), true); }).observe(nav);
    document.fonts?.ready.then(() => { shown = null; place(false); });
    motion.addEventListener("change", () => { if (nav.isConnected) place(false); });
    if (waiting) setTimeout(reveal, 1500); // never leave the row hidden if nobody calls back
    place(false);
    navs.add(nav);
    return (nav.__studioNav = { place, reveal });
  }

  function scan() {
    document.querySelectorAll(".studio-nav[data-studio-nav]").forEach(mount);
  }
  window.P2StudioNav = {
    mount,
    reveal(nav) {
      scan();
      (nav ? [nav] : [...navs]).forEach((node) => node.__studioNav?.reveal());
    },
  };
  scan();
  document.addEventListener("DOMContentLoaded", scan);
})();
