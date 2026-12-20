// The card, as the user sees it: built from the layout blocks (text,
// bullets, quote, kv, emphasis, tone, follow-up, source) or, without a
// layout, from the fixed form. Shared by the main window and the banner.
// `CardUI.render(el, response, opts)`; opts.onDecided(result) after
// Confirm / Reject.
//
// opts.compact is the NOTIFICATION render (2026-09-23). The banner is
// glanced at, not worked in: a couple of header fields shaped like a mail
// alert, the prose clamped, one Confirm. The editable form, Reject and the
// full layout stay in the window. Until today this flag was documented
// here and read nowhere.
//
// opts.rate (study mode, 2026-10-11): three one-tap ratings on the card --
// needed, correct, could you have done it without -- answered before the
// card can be closed, decided or asked again. The buttons card.js makes are
// held back until all three are given; the caller marks its own buttons
// `data-gated` (within opts.gateScope) and they are released with them.
//
// The presentation contract (2026-11-15). What a draft's fields are called,
// how each is edited, which lead the banner and what its button says is the
// capability's own description, served by the assistant (GET /capabilities)
// and asked through the app; nothing here names a component. Another way to
// show a card is a view (ui/adapters/, see `views` below).
(function () {
  const { invoke } = window.__TAURI__.core;

  // ---- the description ----
  // Asked once when the page loads and kept; asked again when a card names a
  // component it does not hold (`render`). Without one a draft is still
  // shown: plain text fields under their own keys, "Confirm" on the button.
  let DESC = { capabilities: [], cards: {} }, settled = false;
  // Said once in the app's log: a failed view, a reply that is no description.
  const logged = new Set();
  const logOnce = (key, line) => { if (!logged.has(key)) { logged.add(key); Promise.resolve().then(() => invoke('log_line', { line })).catch(() => {}); } };
  const refresh = () => invoke('capabilities').then((d) => d, (e) => ({ error: String(e) })).then((d) => {
    settled = true;
    if (d && Array.isArray(d.capabilities)) { DESC = { cards: {}, ...d }; return true; }
    logOnce('capabilities', `capabilities: the assistant did not describe them (${JSON.stringify(d).slice(0, 200)}); drafts are shown as plain fields until it does`);
    return false;
  });
  let asked = refresh();
  const undescribed = new Set();   // components the assistant was asked about and does not describe
  const describe = (c) => DESC.capabilities.find((d) => d.component === c.component) || null;
  const fieldOf = (d, key) => (d && (d.fields || []).find((f) => f.key === key)) || {};
  const labelOf = (d, key) => fieldOf(d, key).label || key;
  const kindOf = (d, key) => fieldOf(d, key).kind || 'text';
  // A card nobody decides (an answer): its kind says so; undescribed, a card that carries no draft.
  const isAnswer = (c) => { const k = DESC.cards[c.kind]; return k ? k.decides === false : c.content == null; };
  // A value as a person reads it: a list joined with commas, an item of a
  // nested list as its values with the flags that are set after them (the
  // same reading as `as_text` in the assistant's action/skills/base.py).
  const flat = (v) => {
    if (Array.isArray(v)) return v.map(flat).join(', ');
    if (!v || typeof v !== 'object') return v == null ? '' : String(v);
    const flags = Object.keys(v).filter((k) => v[k] === true);
    return Object.values(v).filter((x) => typeof x !== 'boolean' && x != null && x !== '').map(flat).join(' ') + (flags.length ? ` (${flags.join(', ')})` : '');
  };

  // ---- views ----
  // A view is another way to show a card: one file in ui/adapters/ that calls
  // `CardUI.views.register({ name, applies(ctx), render(el, ctx) })`, and its
  // line in ui/adapters/index.js. ctx is the card, its layout, whether this is
  // the banner (`compact`), the description (`capability` for this card,
  // `capabilities` whole) and `decide(card, overrides, approved)`: the card's
  // own decision path below, the only one a view is given. The first
  // registered view that applies shows the card; when none does, or it
  // throws, the card is shown as ever and the failure is logged once. A view
  // that fails later (its `render` returns a promise that is rejected) falls
  // back the same way, unless another card has been put in the element since.
  const VIEWS = [];
  const SHOWN = new WeakMap();   // element -> the response it shows now
  const views = {
    register(view) { if (!view || !view.name || typeof view.render !== 'function') throw new Error('a view is { name, render(el, ctx) }'); VIEWS.push(view); },
    // ui/adapters/index.js names the files; each is loaded beside it.
    load(files) { files.forEach((f) => { const s = document.createElement('script'); s.src = `adapters/${f}`; document.head.appendChild(s); }); },
    names: () => VIEWS.map((v) => v.name),
  };
  function shownByView(el, c, L, opts, failed, current, fallBack) {
    const ctx = { card: c, layout: L, compact: !!opts.compact, capability: describe(c), capabilities: DESC, decide: (card, overrides, approved) => decide(card, overrides || {}, approved, {}, [], opts) };
    const fail = (view, e, keep) => {
      if (!keep) el.innerHTML = '';
      logOnce(`view:${view.name}`, `view ${view.name} failed, the card is shown instead: ${e && e.stack ? e.stack : e}`);
    };
    // A view may also go with the card instead of showing it (a voice): its `beside(ctx)` is told of every card shown, whichever view shows it, and is handed no element. One that fails is logged once and the card stays.
    if (!failed.length) VIEWS.forEach((view) => { if (typeof view.beside === 'function') Promise.resolve().then(() => view.beside(ctx)).catch((e) => fail(view, e, true)); });
    for (const view of VIEWS) {
      if (failed.includes(view)) continue;
      try {
        if (!view.applies || view.applies(ctx)) {
          const later = view.render(el, ctx);
          if (later && typeof later.then === 'function') later.then(null, (e) => { const mine = current(); fail(view, e, !mine); if (mine) fallBack([...failed, view]); });
          return true;
        }
      } catch (e) { fail(view, e); }
    }
    return false;
  }
  const esc = (t) => String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  // The wiki writes [[wikilinks]] into page text and the composer quotes
  // them back ("...around 65 bps. [[bandwidth]]", 2026-09-27). A card is
  // prose: a trailing link is a citation the source line already carries
  // and goes; one inside a sentence keeps its words.
  const plainText = (t) => String(t == null ? '' : t)
    .replace(/([.!?])\s*\[\[[^\]|]+\]\]\s*$/, '$1')
    .replace(/\[\[([^\]|]+)\|([^\]]+)\]\]/g, '$2')
    .replace(/\[\[([^\]]+)\]\]/g, '$1')
    .trim();
  // A card never announces its kind (2026-09-27: no "Recall:" or
  // "Action:" in front of the title or the content). The layout model
  // likes to write one; it goes wherever a title or a block is shown.
  const noKind = (t) => String(t == null ? '' : t).replace(/^\s*(recall|action|card|proposal|answer)(\s+card|\s+proposal)?\s*[:\-\u2013\u2014]\s*/i, '').trim();

  function render(el, r, opts, again, failed) {
    // A draft of a component the description does not hold: ask (or wait for
    // the first answer), then show it either way, once.
    const component = r && r.card && r.card.component;
    if (component && !again && !describe(r.card) && !undescribed.has(component)) {
      if (settled) asked = refresh();
      return asked.then((ok) => { if (ok && !describe(r.card)) undescribed.add(component); render(el, r, opts, true); });
    }
    // `failed`: the views that were given this card and failed after they returned; the response is as it was cleaned then.
    if (!failed && r && r.card && typeof r.card.text === 'string') r = { ...r, card: { ...r.card, text: noKind(plainText(r.card.text)) } };
    if (!failed && r && r.layout) r = { ...r, layout: { ...r.layout, title: noKind(r.layout.title), blocks: (r.layout.blocks || []).map((b) => ({ ...b, content: (b.content || []).map(noKind) })) } };
    opts = opts || {};
    const c = r.card, L = r.layout;
    SHOWN.set(el, r);
    if (!c) { el.innerHTML = `<div class="placeholder">${esc((r.trace && r.trace.reason) || 'no card')}</div>`; return; }
    if (shownByView(el, c, L, opts, failed || [], () => SHOWN.get(el) === r, (now) => render(el, r, opts, true, now))) return;
    const d = describe(c);
    if (opts.compact) return renderCompact(el, c, L, opts);
    // No caption naming the kind ("VALUE", "ACTION · EMAILDRAFT"): the card
    // is what it shows, and the button says what Confirm does (2026-09-27).
    let html = `<div class="ucard ${L && L.tone ? L.tone : ''}">`;
    if (L) {
      html += `<h3>${esc(L.title || '')}</h3>`;
      (L.blocks || []).forEach((b, i) => {
        const em = L.emphasis === i ? ' em' : '';
        if (b.type === 'bullets') html += `<div class="blk${em}"><ul>${b.content.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>`;
        else if (b.type === 'quote') html += `<div class="blk${em}"><blockquote>${b.content.map(esc).join('<br>')}</blockquote></div>`;
        else if (b.type === 'kv') html += `<div class="blk${em} kv">${b.content.map((x) => { const [k, ...v] = x.split(':'); return `<b>${esc(k)}</b><span>${esc(v.join(':').trim())}</span>`; }).join('')}</div>`;
        else html += `<div class="blk${em}">${b.content.map(esc).join('<br>')}</div>`;
      });
      if (L.followup) html += `<div class="follow">${esc(L.followup)}</div>`;
    } else if (isAnswer(c)) {
      html += `<div class="blk em">${esc(c.text || '')}</div>`;
    } else {
      // The proposal as it will be executed: only the filled fields, in
      // plain words; everything is editable below.
      // A field nothing filled is a marked blank, and it is marked here too:
      // a stand-in that reads like a value is the failure this guards against.
      html += summaryFields(c.content || {}, c.placeholders, d).map(([label, value, isStandIn]) => `<div class="field"><b>${esc(label)}</b><span class="${isStandIn ? 'standin' : ''}">${esc(value)}</span></div>`).join('');
      if ((c.placeholders || []).length) html += `<div class="follow warn">nothing filled ${c.placeholders.map((k) => esc(labelOf(d, k))).join(', ')} — edit below before you confirm</div>`;
      if (c.memory_uplift) html += `<div class="follow">from memory: ${esc(c.memory_uplift)}</div>`;
    }
    if (c.source_summary && (!L || L.show_source !== false)) html += `<div class="src">source: ${esc(c.source_summary)}</div>`;
    if (!isAnswer(c)) html += `<div class="decide"></div>`;
    el.innerHTML = html + '</div>';
    if (opts.rate) ratingRow(el, c, opts);
    if (!isAnswer(c)) decideBox(el.querySelector('.decide'), c, opts);
  }

  // ---- the ratings (study mode) ----
  // Cards rated on this page: a card built again (its layout arriving a
  // second later, a parked card restored) is not asked twice.
  const RATED = new Set();
  const rated = (id) => RATED.has(String(id));
  const QUESTIONS = [['needed', 'Did you need this?'], ['correct', 'Was it correct?'], ['without', 'Could you have done it without?']];
  // A button that waits for the ratings: disabled and marked, released by
  // `release` once the three answers are in.
  const gateAttr = (c, opts) => (opts.rate && !rated(c.id) ? ' disabled data-gated' : '');
  function release(scope) {
    scope.querySelectorAll('[data-gated]').forEach((b) => { b.disabled = false; b.removeAttribute('data-gated'); });
  }
  function ratingRow(el, c, opts) {
    const card = el.querySelector('.ucard');
    if (!card) return;
    const box = document.createElement('div');
    box.className = 'rate' + (rated(c.id) ? ' done' : '');
    box.innerHTML = QUESTIONS.map(([k, q]) => `<div class="q" data-q="${k}"><span>${q}</span><button type="button" data-v="1">Yes</button><button type="button" data-v="0">No</button></div>`).join('');
    const answers = {};
    box.querySelectorAll('button').forEach((b) => {
      b.onclick = async () => {
        if (rated(c.id)) return;
        const q = b.closest('.q');
        answers[q.dataset.q] = b.dataset.v === '1';
        q.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
        if (Object.keys(answers).length < QUESTIONS.length) return;
        RATED.add(String(c.id));
        box.classList.add('done');
        release(opts.gateScope || el);
        // Logged by the assistant (ids and booleans, no content). A log that
        // cannot be written must not keep the card from closing.
        try { await invoke('rate', { cardId: String(c.id), needed: answers.needed, correct: answers.correct, without: answers.without }); } catch (e) {}
        if (opts.onRated) opts.onRated(answers);
      };
    });
    // Above Confirm / Reject in the window; the banner keeps its buttons outside the card.
    const decide = card.querySelector('.decide');
    if (decide) card.insertBefore(box, decide); else card.appendChild(box);
  }

  // The notification. Which fields lead depends on the component -- a mail
  // alert shows who and what, not every slot the skill can take. Anything
  // not here is a reason to open the window, not to grow the banner.
  // An invite shows who it is for (2026-09-29: the invitee was lost and the
  // banner could not show it). The capability says which (`head`).

  function renderCompact(el, c, L, opts) {
    const d = describe(c);
    let html = `<div class="ucard compact">`;
    if (isAnswer(c)) {
      // Folded to four lines with a "Show more" under it when longer
      // (2026-09-28: the text was cut with an ellipsis and there was
      // no way to read the rest). The banner wires the toggle.
      if (L && L.title) html += `<h3>${esc(L.title)}</h3>`;
      // Points stay points (2026-09-28: a day's summary is a list; joined
      // into one run-on paragraph it read as noise).
      const bullets = L ? (L.blocks || []).filter((b) => b.type === 'bullets').flatMap((b) => b.content) : [];
      if (bullets.length) {
        html += `<ul class="blk fold pts">${bullets.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>`;
      } else {
        const body = L ? (L.blocks || []).flatMap((b) => b.content).join(' ') : (c.text || '');
        html += `<div class="blk fold">${esc(body)}</div>`;
      }
    } else {
      const content = c.content || {};
      const stand_in = c.placeholders || [];
      (d && d.head && d.head.length ? d.head : Object.keys(content).slice(0, 2)).forEach((k) => {
        const v = content[k];
        if (v == null || v === '' || v === false || (Array.isArray(v) && !v.length)) return;
        const shown = kindOf(d, k) === 'time' ? whenText(v) : flat(v);
        html += `<div class="field" data-k="${esc(k)}"><b>${esc(labelOf(d, k))}</b><span class="one ${stand_in.includes(k) ? 'standin' : ''}">${esc(shown)}</span></div>`;
      });
      const long = Object.keys(content).find((k) => kindOf(d, k) === 'long' && content[k]);
      if (long) html += `<div class="blk fold">${esc(content[long])}</div>`;
    }
    if (c.source_summary) html += `<div class="src one">${esc(c.source_summary)}</div>`;
    // opts.decideInto lets the banner put Confirm in its own footer, beside
    // Next, rather than in a second row inside the card.
    const into = opts.decideInto || null;
    if (!isAnswer(c) && !into) html += `<div class="decide"></div>`;
    el.innerHTML = html + '</div>';
    if (opts.rate) ratingRow(el, c, opts);
    if (!isAnswer(c)) compactDecide(into || el.querySelector('.decide'), c, opts);
  }

  // What the primary button DOES, per component, in the user's words, is the
  // capability's `confirm`. Deliberately not "Send": mail.rs opens a visible
  // draft and the person presses Send in Mail themselves, which is the one
  // step this system does not take for you.

  // There is ALWAYS a primary button (2026-09-23). Until today a proposal
  // missing a required field rendered no button at all, just the sentence
  // "needs To (address) — open proninv to fill it in" — a notification
  // whose only content was an instruction to go and use a different
  // window. The missing field now gets one input, right here, and the
  // button does the thing.
  async function compactDecide(box, c, opts) {
    let needed = [];
    try { needed = await invoke('needed', { component: c.component, content: c.content || {} }); } catch (e) { needed = []; }
    if (needed.length) {
      // The same field must not appear twice. It is already a header row
      // showing the spoken name; the input below is the one that counts.
      const card = box.closest('.banner, body')?.querySelector('.ucard.compact');
      needed.forEach((n) => card?.querySelector(`.field[data-k="${n.field}"]`)?.remove());
      box.insertAdjacentHTML('afterbegin', `<div class="need">${needed.map((n) => `<div class="field"><b>${esc(n.label)}</b><input data-need="${esc(n.field)}" type="${n.kind === 'email' ? 'email' : 'text'}" value="${esc(n.default || '')}" placeholder="${esc(n.label)}"></div>`).join('')}</div>`);
    }
    const d = describe(c);
    const label = (d && d.confirm) || 'Confirm';
    box.insertAdjacentHTML('beforeend', `<div class="row grow"><button class="primary confirm"${gateAttr(c, opts)}>${esc(label)}</button><span class="src outcome"></span></div>`);
    const confirm = box.querySelector('.confirm'), outcome = box.querySelector('.outcome');
    confirm.onclick = () => {
      // Only what was typed here travels as an override, so an untouched
      // proposal is still recorded as "approved" rather than "edited".
      const overrides = {};
      box.querySelectorAll('[data-need]').forEach((el) => {
        const v = el.value.trim();
        if (!v) return;
        overrides[el.dataset.need] = kindOf(d, el.dataset.need) === 'list' ? v.split(',').map((x) => x.trim()).filter(Boolean) : v;
      });
      return decide(c, overrides, true, outcome, [confirm], opts);
    };
  }

  // The one place `execute` is called from, so the window and the banner
  // cannot drift on what a decision means.
  async function decide(c, overrides, approved, outcome, buttons, opts) {
    // The banner goes at the click, not when the app answers, and nothing on
    // the card changes on the way out (2026-09-29, measured in a harness: the
    // "executing…" line and the rewrapped buttons grew the card from 183 to
    // 242 px in the instant it began to fade, inside a window still 189 px
    // tall -- the footer slid into the fields and was cut). A failure comes
    // back through onDecided. The window keeps its status line.
    if (opts.onDeciding) opts.onDeciding({ approved });
    else {
      buttons.forEach((b) => { b.disabled = true; });
      outcome.textContent = approved ? 'executing…' : 'rejecting…';
    }
    try {
      // The candidate and revision this card is: the assistant runs nothing
      // for a card revised or closed since, and says why (shown below as r.error).
      const r = await invoke('execute', { proposalId: String(c.id), candidateId: c.candidate_id || null, revision: c.revision || null, component: c.component, content: c.content || {}, overrides, approved });
      outcome.textContent = r.error ? r.error : (r.outcome ? r.outcome.summary : `recorded: ${(r.confirm.outcome || {}).outcome || 'done'}`);
      if (opts.onDecided) opts.onDecided({ approved, result: r });
      return r;
    } catch (e) {
      if (opts.onDecided) opts.onDecided({ approved, result: { error: String(e) } });
      else { outcome.textContent = String(e); buttons.forEach((b) => { b.disabled = false; }); }
      return { error: String(e) };
    }
  }

  const whenText = (iso) => { const d = new Date(iso); return isNaN(d) ? String(iso) : d.toLocaleString([], { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false }); };
  function summaryFields(content, placeholders, d) {
    const out = [];
    const skip = new Set();
    const stand_in = new Set(placeholders || []);
    // The fields the capability says are one moment (`when`) read as one line.
    const w = (d && d.when) || {};
    if (content[w.start]) {
      const start = content[w.start], end = content[w.end], allDay = content[w.all_day];
      const startD = new Date(start), endD = end ? new Date(end) : null;
      let when = allDay ? startD.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' }) + ' · all day' : whenText(start);
      if (endD && !allDay) when += ` – ${endD.toDateString() === startD.toDateString() ? endD.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false }) : whenText(end)}`;
      out.push([w.label, when]); [w.start, w.end, w.all_day].forEach((k) => skip.add(k));
    }
    for (const [k, v] of Object.entries(content)) {
      if (skip.has(k) || v == null || v === '' || v === false || (Array.isArray(v) && !v.length)) continue;
      out.push([labelOf(d, k), typeof v === 'boolean' ? 'yes' : flat(v), stand_in.has(k)]);
    }
    return out;
  }

  // Confirm-first: every field of the proposal, prefilled and editable (the
  // fields the host skill still needs get their defaults), then Confirm runs
  // the host skill on this Mac after the assistant has recorded the decision;
  // Reject records a rejection and runs nothing.
  // What each field is called and how it is edited (text, long, time, bool,
  // list, email, items) is the capability's description (`fields`).
  const pad = (n) => String(n).padStart(2, '0');
  // ISO with offset -> the local wall clock a datetime-local input shows.
  const toLocalInput = (iso) => { if (!iso) return ''; const d = new Date(iso); if (isNaN(d)) return String(iso).slice(0, 16); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`; };
  // datetime-local -> ISO with this Mac's offset, so the assistant and the skill agree on the instant.
  const fromLocalInput = (v) => { if (!v) return null; const d = new Date(v); if (isNaN(d)) return v; const off = -d.getTimezoneOffset(); const sign = off >= 0 ? '+' : '-'; return `${v.length === 16 ? v + ':00' : v}${sign}${pad(Math.floor(Math.abs(off) / 60))}:${pad(Math.abs(off) % 60)}`; };
  const same = (a, b) => JSON.stringify(a == null ? null : a) === JSON.stringify(b == null ? null : b);

  // A nested list (kind "items": a list of objects, each with its own
  // fields): one row per item, a button that takes the row out and one that
  // adds an empty row. Undescribed, the fields are the first item's keys.
  const att = (t) => esc(t).replace(/"/g, '&quot;');
  const isItems = (kind, value) => kind === 'items' || (Array.isArray(value) && value.some((x) => x && typeof x === 'object'));
  const itemFields = (d, key, value) => fieldOf(d, key).fields || Object.entries((value || []).find(Boolean) || {}).map(([k, v]) => ({ key: k, label: k, kind: typeof v === 'boolean' ? 'bool' : 'text' }));
  const itemRow = (fields, item) => `<div class="item">${fields.map((f) => {
    const v = (item || {})[f.key], at = `data-item="${att(f.key)}"`;
    if (f.kind === 'bool') return `<input ${at} data-kind="bool" type="checkbox" ${v ? 'checked' : ''}>`;
    if (f.kind === 'time') return `<input ${at} data-kind="time" type="datetime-local" value="${att(toLocalInput(v || ''))}">`;
    return `<input ${at} data-kind="${f.kind === 'list' ? 'list' : 'text'}" type="text" placeholder="${att(f.label)}" value="${att(v == null ? '' : flat(v))}">`;
  }).join('')}<button type="button" class="del">−</button></div>`;

  function fieldInput(key, value, needed, placeholders, d) {
    const label = labelOf(d, key), kind = kindOf(d, key);
    const need = needed.find((n) => n.field === key);
    const hint = need ? ' <span class="muted">(needed)</span>' : (placeholders || []).includes(key) ? ' <span class="muted">(nothing filled this)</span>' : '';
    if (typeof value === 'boolean') return `<div class="field"><b>${esc(label)}</b><label><input data-field="${esc(key)}" data-kind="bool" type="checkbox" ${value ? 'checked' : ''}></label></div>`;
    if (isItems(kind, value)) return `<div class="field"><b>${esc(label)}${hint}</b><div class="items" data-field="${esc(key)}" data-kind="items"><div class="rows">${(Array.isArray(value) ? value : []).map((item) => itemRow(itemFields(d, key, value), item)).join('')}</div><button type="button" class="add">+</button></div></div>`;
    if (kind === 'time') return `<div class="field"><b>${esc(label)}${hint}</b><input data-field="${esc(key)}" data-kind="time" type="datetime-local" value="${esc(toLocalInput(value || (need && need.default) || ''))}"></div>`;
    if (kind === 'list' || Array.isArray(value)) return `<div class="field"><b>${esc(label)}${hint}</b><input data-field="${esc(key)}" data-kind="list" type="text" placeholder="comma separated" value="${esc((Array.isArray(value) ? value : value ? [value] : []).join(', ') || (need && need.default) || '')}"></div>`;
    if (kind === 'long') return `<div class="field"><b>${esc(label)}</b><textarea data-field="${esc(key)}" data-kind="text" rows="3">${esc(value == null ? '' : value)}</textarea></div>`;
    return `<div class="field"><b>${esc(label)}${hint}</b><input data-field="${esc(key)}" data-kind="text" type="${(need && need.kind === 'email') || kind === 'email' ? 'email' : 'text'}" value="${esc(value == null ? '' : value) || esc((need && need.default) || '')}"></div>`;
  }

  function readInput(el) {
    const kind = el.dataset.kind;
    if (kind === 'bool') return el.checked;
    if (kind === 'time') return fromLocalInput(el.value.trim());
    if (kind === 'list') return el.value.split(',').map((x) => x.trim()).filter(Boolean);
    // Every row as an object in the fields' order; a row with nothing written in it is left out.
    if (kind === 'items') return [...el.querySelectorAll('.item')].map((row) => Object.fromEntries([...row.querySelectorAll('[data-item]')].map((i) => [i.dataset.item, readInput(i)]))).filter((item) => Object.values(item).some((v) => typeof v !== 'boolean' && v != null && !(Array.isArray(v) && !v.length)));
    const v = el.value.trim();
    return v === '' ? null : v;
  }

  async function decideBox(box, c, opts) {
    let needed = [];
    try { needed = await invoke('needed', { component: c.component, content: c.content || {} }); } catch (e) { box.innerHTML = `<div class="src">${esc(String(e))}</div>`; return; }
    const content = c.content || {}, d = describe(c);
    const keys = Object.keys(content);
    needed.forEach((n) => { if (!keys.includes(n.field)) keys.push(n.field); });
    const stand_ins = c.placeholders || [];
    box.innerHTML = `<details class="disclosure edit" ${needed.length || stand_ins.length ? 'open' : ''}><summary>edit the fields</summary><div class="fields">${keys.map((k) => fieldInput(k, content[k], needed, stand_ins, d)).join('')}</div></details>`
      + `<div class="row" style="margin-top:10px"><button class="primary confirm"${gateAttr(c, opts)}>Confirm</button><button class="reject"${gateAttr(c, opts)}>Reject</button><span class="src outcome"></span></div>`;
    const confirm = box.querySelector('.confirm'), reject = box.querySelector('.reject'), outcome = box.querySelector('.outcome');
    box.querySelectorAll('[data-kind="items"]').forEach((list) => {
      const rows = list.querySelector('.rows'), fields = itemFields(d, list.dataset.field, content[list.dataset.field]);
      const wire = (row) => { row.querySelector('.del').onclick = () => row.remove(); };
      list.querySelectorAll('.item').forEach(wire);
      list.querySelector('.add').onclick = () => { rows.insertAdjacentHTML('beforeend', itemRow(fields, {})); wire([...rows.querySelectorAll('.item')].pop()); };
    });
    const run = (approved) => {
      // Only what the user changed travels as an override; an untouched proposal stays "approved", an edited one "edited".
      const overrides = {};
      box.querySelectorAll('[data-field]').forEach((el) => { const v = readInput(el); const before = content[el.dataset.field]; if (!same(v, before === undefined ? null : before) && !(v == null && (before == null || before === ''))) overrides[el.dataset.field] = v; });
      return decide(c, overrides, approved, outcome, [confirm, reject], opts);
    };
    confirm.onclick = () => run(true);
    reject.onclick = () => run(false);
  }

  // `decide`: the same decision path for a page's own button (the banner's Close).
  window.CardUI = { render, esc, plainText, noKind, rated, views, ready: () => asked, decide: (card, overrides, approved, opts) => decide(card, overrides || {}, approved, {}, [], opts || {}) };
})();
