/* Patch text/attributes in place during polling; keep focus, scroll and CSS animation state. */
window.P2StableDOM = (host, html) => {
  const template = document.createElement('template'); template.innerHTML = html;
  function patch(target, fresh) {
    if (target.nodeType !== fresh.nodeType || target.nodeName !== fresh.nodeName) {
      target.replaceWith(fresh.cloneNode(true)); return;
    }
    if (target.nodeType === Node.TEXT_NODE || target.nodeType === Node.COMMENT_NODE) {
      if (target.nodeValue !== fresh.nodeValue) target.nodeValue = fresh.nodeValue;
      return;
    }
    if (fresh.hasAttribute('data-ds-number') && window.DS?.rollNumber) {
      const mode = fresh.getAttribute('data-ds-number');
      target.setAttribute('data-ds-number',mode);
      (mode === 'count' && DS.countNumber ? DS.countNumber : DS.rollNumber)(target,fresh.textContent);return;
    }
    const owned = ['data-ds-sliding','data-studio-live','data-studio-pending','data-studio-entering','data-studio-hover'];
    for (const a of [...target.attributes]) if (!fresh.hasAttribute(a.name) && !owned.includes(a.name)) target.removeAttribute(a.name);
    for (const a of fresh.attributes) if (target.getAttribute(a.name) !== a.value) target.setAttribute(a.name,a.value);
    // This canvas is drawn separately from the surrounding template.
    if (target.id === 'sdActivity' && !fresh.childNodes.length) return;
    // The travelling thumb of a segmented control belongs to ds-motion.js, not to the template.
    const old = [...target.childNodes].filter(n => !n.matches?.('.ds-indicator,.studio-nav__thumb,.studio-nav__hover')), next = [...fresh.childNodes];
    for (let i=0;i<Math.max(old.length,next.length);i++) {
      if (!next[i]) old[i].remove();
      else if (!old[i]) target.append(next[i].cloneNode(true));
      else patch(old[i],next[i]);
    }
  }
  const wrapper=host.cloneNode(false); wrapper.append(template.content);
  patch(host,wrapper);
};
