// Small, dependency-free controls the pages share: a resilient switch, a
// select filled from choices, status pills, toasts, a JSON highlighter,
// and compare-before-write DOM setters (a repaint that changes nothing
// must not touch the DOM: no flicker, no lost focus, no layout).
(function () {
  const esc = (t) => String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');

  // ---- compare-before-write setters ----
  const lastHtml = new WeakMap();
  function setText(el, s) { s = s == null ? '' : String(s); if (el.textContent !== s) el.textContent = s; return el; }
  // innerHTML is normalised by the browser, so the last string written is remembered per element.
  function setHTML(el, html) { html = html == null ? '' : String(html); if (lastHtml.get(el) !== html) { lastHtml.set(el, html); el.innerHTML = html; } return el; }
  function setClass(el, cls) { cls = String(cls || '').trim(); if (el.className !== cls) el.className = cls; return el; }
  function setAttr(el, name, v) {
    if (v == null || v === false) { if (el.hasAttribute(name)) el.removeAttribute(name); }
    else if (el.getAttribute(name) !== String(v)) el.setAttribute(name, String(v));
    return el;
  }
  // A form value: never while the user is in the field, only when different.
  function setValue(el, v) { if (el === document.activeElement) return el; v = v == null ? '' : String(v); if (el.value !== v) el.value = v; return el; }

  // A switch that shows "pending" while its async handler runs, and goes
  // back to the previous state when the handler throws (the error goes to
  // a toast). It never lies about the state it is in, and ignores `set`
  // from a repaint while its own write is in flight.
  function Switch(el, opts) {
    opts = opts || {};
    el.classList.add('switch');
    el.setAttribute('role', 'switch');
    el.setAttribute('aria-checked', String(!!opts.on));
    let on = !!opts.on, pending = false;
    const paint = () => { setAttr(el, 'aria-checked', String(on)); if (el.dataset.pending !== String(pending)) el.dataset.pending = String(pending); };
    el.onclick = async () => {
      if (pending || el.disabled) return;
      const was = on;
      on = !on; pending = true; paint();
      try { const r = await (opts.onChange ? opts.onChange(on) : true); if (r === false) on = was; }
      catch (e) { on = was; toast(String(e), 'err'); }
      pending = false; paint();
    };
    paint();
    return {
      set(v) { if (pending) return; v = !!v; if (v !== on) { on = v; paint(); } },
      get() { return on; },
      pending() { return pending; },
      disable(v) { el.disabled = !!v; },
    };
  }

  // The identity of an option list: same signature, same <option>s.
  function optionsSig(choices, opts) {
    opts = opts || {};
    return JSON.stringify([opts.none || '', (choices || []).map((c) => [c.id, c.label, c.available === false, c.reason || ''])]);
  }

  // <select class="select"> filled from [{id, label, available, reason}].
  // The options are rebuilt only when they changed, the value is written
  // only when different, and the focused element is never touched.
  function fillSelect(sel, choices, value, opts) {
    opts = opts || {};
    choices = choices || [];
    const sig = optionsSig(choices, opts);
    if (sel.dataset.sig !== sig) {
      sel.dataset.sig = sig;
      sel.innerHTML = (opts.none ? `<option value="">${esc(opts.none)}</option>` : '') + choices.map((c) => {
        const off = c.available === false;
        return `<option value="${esc(c.id)}" ${off ? 'disabled' : ''}>${esc(c.label)}${off && c.reason ? ' — ' + esc(c.reason) : ''}</option>`;
      }).join('');
    }
    const want = value == null ? '' : String(value);
    if (want && ![...sel.options].some((o) => o.value === want)) {
      sel.insertAdjacentHTML('beforeend', `<option value="${esc(want)}">${esc(want)}</option>`);
    }
    if (sel !== document.activeElement && sel.value !== want) sel.value = want;
  }

  // A pill is <i></i> plus a text node; a new word changes the text node's
  // data (no node is replaced, no node churn under a MutationObserver).
  function pill(el, state, text) {
    setClass(el, 'pill ' + (state || ''));
    text = text == null ? '' : String(text);
    const dot = el.firstChild;
    if (!dot || dot.nodeName !== 'I' || el.childNodes.length > 2) { el.innerHTML = '<i></i>'; el.appendChild(document.createTextNode(text)); return; }
    if (!dot.nextSibling) el.appendChild(document.createTextNode(text));
    else if (dot.nextSibling.data !== text) dot.nextSibling.data = text;
  }

  function toast(text, kind) {
    let box = document.getElementById('toasts');
    if (!box) { box = document.createElement('div'); box.id = 'toasts'; document.body.appendChild(box); }
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || '');
    t.textContent = text;
    box.appendChild(t);
    setTimeout(() => { t.style.opacity = '0'; t.style.transition = 'opacity .3s'; setTimeout(() => t.remove(), 300); }, kind === 'err' ? 6000 : 2800);
  }

  function highlight(json) {
    return esc(json).replace(/(&quot;(?:\\.|[^&])*?&quot;)(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:e[+-]?\d+)?/gi, (m, str, colon, kw) => {
      if (str) return colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`;
      if (kw) return `<span class="b">${kw}</span>`;
      return `<span class="n">${m}</span>`;
    });
  }

  // The phase of a supervised process, as a pill state and a short word.
  function phaseView(p) {
    if (!p) return { state: '', text: 'off' };
    const map = { running: ['ok', p.adopted ? 'running (external)' : 'running'], starting: ['info busy', 'starting'], degraded: ['warn', 'degraded'], stopping: ['info busy', 'stopping'], failed: ['err', 'failed'], stopped: ['', p.hint && p.hint.includes('restarting') ? 'restarting' : 'stopped'] };
    const [state, text] = map[p.phase] || ['', p.phase];
    return { state, text };
  }

  // The server's settings merged into the page's own object (same identity,
  // so bound controls keep it): a top-level section named in `pending` (a
  // write of it is in flight) is left alone. Returns true when anything changed.
  const isObj = (v) => v && typeof v === 'object' && !Array.isArray(v);
  function mergeSettings(local, server, pending) {
    pending = pending || new Set();
    let changed = false;
    for (const k of Object.keys(server || {})) {
      if (pending.has(k)) continue;
      if (isObj(server[k]) && isObj(local[k])) {
        if (mergeSettings(local[k], server[k], new Set())) changed = true;
      } else if (JSON.stringify(local[k]) !== JSON.stringify(server[k])) {
        local[k] = isObj(server[k]) ? JSON.parse(JSON.stringify(server[k])) : server[k];
        changed = true;
      }
    }
    return changed;
  }

  const UI = { Switch, fillSelect, optionsSig, pill, toast, highlight, esc, phaseView, setText, setHTML, setClass, setAttr, setValue, mergeSettings };
  if (typeof window !== 'undefined') window.UI = UI;
  if (typeof module !== 'undefined' && module.exports) module.exports = UI;
})();
