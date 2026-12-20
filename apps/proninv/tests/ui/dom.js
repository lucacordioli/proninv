// A page small enough to read: the part of the DOM ui/card.js uses, for the
// tests that need what the card builds and not only its pure helpers (node
// has no DOM and the app has no bundler to bring one). It parses the HTML
// the card writes (double-quoted attributes, void <input> and <br>), answers
// the selectors the card asks (tag, .class, [attr], [attr="v"], descendants,
// commas) and writes the tree back out. Not a browser: no events, no layout.
const VOID = new Set(['input', 'br']);
const unesc = (t) => String(t).replace(/&lt;/g, '<').replace(/&quot;/g, '"').replace(/&amp;/g, '&');

class El {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.onclick = null; }
  // -- the tree --
  appendChild(node) { if (node.parent) node.remove(); node.parent = this; this.children.push(node); return node; }
  insertBefore(node, ref) { if (node.parent) node.remove(); node.parent = this; this.children.splice(this.children.indexOf(ref), 0, node); return node; }
  remove() { if (!this.parent) return; this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; }
  get all() { return this.children.filter((c) => c instanceof El).flatMap((c) => [c, ...c.all]); }
  // -- html in and out --
  set innerHTML(html) { this.children = []; parse(String(html), this); }
  get innerHTML() { return this.children.map((c) => (c instanceof El ? c.outerHTML : c)).join(''); }
  get outerHTML() {
    const attrs = Object.entries(this.attrs).map(([k, v]) => (v === true ? ` ${k}` : ` ${k}="${v}"`)).join('');
    return VOID.has(this.tag) ? `<${this.tag}${attrs}>` : `<${this.tag}${attrs}>${this.innerHTML}</${this.tag}>`;
  }
  insertAdjacentHTML(where, html) {
    const box = new El('div'); box.innerHTML = html;
    const nodes = box.children.slice();
    nodes.forEach((n) => { if (n instanceof El) n.parent = this; });
    if (where === 'afterbegin') this.children.unshift(...nodes); else this.children.push(...nodes);
  }
  set textContent(t) { this.children = [String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;')]; }
  get textContent() { return unesc(this.children.map((c) => (c instanceof El ? c.textContent : c)).join('')); }
  // -- attributes --
  getAttribute(k) { return k in this.attrs ? (this.attrs[k] === true ? '' : unesc(this.attrs[k])) : null; }
  setAttribute(k, v) { this.attrs[k] = v === '' ? true : String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  get className() { return this.getAttribute('class') || ''; }
  set className(v) { this.attrs.class = String(v); }
  get classList() {
    const el = this, list = () => el.className.split(/\s+/).filter(Boolean);
    return {
      contains: (c) => list().includes(c),
      add: (c) => { if (!list().includes(c)) el.className = [...list(), c].join(' '); },
      remove: (c) => { el.className = list().filter((x) => x !== c).join(' '); },
      toggle: (c, on) => { const want = on === undefined ? !list().includes(c) : on; if (want) el.classList.add(c); else el.classList.remove(c); },
    };
  }
  get dataset() {
    return new Proxy({}, { get: (_, k) => { const v = this.getAttribute('data-' + String(k).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase())); return v == null ? undefined : v; } });
  }
  get value() { return this.tag === 'textarea' ? this.textContent : (this.getAttribute('value') || ''); }
  set value(v) { if (this.tag === 'textarea') this.textContent = v; else this.attrs.value = String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;'); }
  get checked() { return 'checked' in this.attrs; }
  set checked(on) { if (on) this.attrs.checked = true; else delete this.attrs.checked; }
  get disabled() { return 'disabled' in this.attrs; }
  set disabled(on) { if (on) this.attrs.disabled = true; else delete this.attrs.disabled; }
  // -- selectors --
  matches(selector) { return selector.split(',').some((s) => matchChain(this, s.trim().split(/\s+/).filter((p) => p !== '>'))); }
  querySelectorAll(selector) { return this.all.filter((e) => e.matches(selector)); }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  closest(selector) { for (let e = this; e; e = e.parent) if (e.matches(selector)) return e; return null; }
}

function matchOne(el, simple) {
  const tag = (simple.match(/^[a-zA-Z0-9]+/) || [''])[0];
  if (tag && tag !== el.tag) return false;
  for (const [, c] of simple.matchAll(/\.([\w-]+)/g)) if (!el.classList.contains(c)) return false;
  for (const [, k, , v] of simple.matchAll(/\[([\w-]+)(="([^"]*)")?\]/g)) { if (!(k in el.attrs)) return false; if (v !== undefined && el.getAttribute(k) !== v) return false; }
  return true;
}
function matchChain(el, parts) {
  if (!matchOne(el, parts[parts.length - 1])) return false;
  if (parts.length === 1) return true;
  for (let up = el.parent; up; up = up.parent) if (matchChain(up, parts.slice(0, -1))) return true;
  return false;
}

function parse(html, root) {
  let at = root, i = 0;
  const tagRe = /<(\/?)([a-zA-Z0-9]+)((?:\s+[^\s=>]+(?:="[^"]*")?)*)\s*>/g;
  for (let m; (m = tagRe.exec(html));) {
    if (m.index > i) at.children.push(html.slice(i, m.index));
    i = tagRe.lastIndex;
    if (m[1]) { at = at.parent || root; continue; }
    const el = new El(m[2].toLowerCase());
    for (const [, k, , v] of m[3].matchAll(/([^\s=>]+)(="([^"]*)")?/g)) el.attrs[k] = v === undefined ? true : v;
    el.parent = at; at.children.push(el);
    if (el.tag === 'textarea') {
      const end = html.indexOf('</textarea>', i);
      el.children.push(html.slice(i, end)); i = tagRe.lastIndex = end + '</textarea>'.length;
    } else if (!VOID.has(el.tag)) at = el;
  }
  if (i < html.length) at.children.push(html.slice(i));
}

const createElement = (tag) => new El(tag);
// A page: <body> with one element in it to render into.
function page() {
  const body = createElement('body');
  const el = body.appendChild(createElement('div'));
  return { body, el };
}

module.exports = { El, createElement, page, document: { createElement } };
