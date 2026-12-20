// The view contract: one suite, run on the default card and on every view
// listed in ui/adapters/index.js (ui/card.js, "views"). Every view passes the
// same assertions unmodified, and a new view gets none of its own here: the
// pattern of services/memory/tests/test_store_contract.py. Part of the frozen
// core: a view does not edit the suite it has to pass.
//
//   apps/proninv/scripts/check-ui.sh          (runs this with the other UI tests)
//
// What a view must do, to pass:
//  - show: every capability the assistant describes (capabilities.fixture.json,
//    written by services/assistant/scripts/export-capabilities.py -- export it
//    again after adding a capability), an answer and an undescribed draft, in
//    the window and in the banner, without failing;
//  - decide through the one path: showing a card decides nothing; the control
//    that approves is `.confirm`, the one that rejects `.reject`, an editable
//    field `[data-field="<key>"]` (the default card's own hooks, so the suite
//    can press them); whatever they do reaches the app's `execute` once, with
//    the card's id, candidate id and revision. A view with no `.confirm` shows
//    and leaves the decision to another view;
//  - keep out: a card it says it does not apply to is exactly the default card.
//
// The DOM is tests/ui/dom.js (not a browser). A control is pressed through its
// `onclick` or a `click` listener.
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { El, page, document } = require('../dom.js');

const UI = path.join(__dirname, '..', '..', '..', 'ui');
const DESCRIBED = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'capabilities.fixture.json'), 'utf8'));

// What dom.js leaves out and a view may use: listeners, and pressing a control.
if (!El.prototype.addEventListener) El.prototype.addEventListener = function (type, fn) { ((this.listeners = this.listeners || {})[type] = this.listeners[type] || []).push(fn); };
const press = async (el) => { for (const fn of [el.onclick, ...((el.listeners || {}).click || [])]) if (fn) await fn.call(el, { target: el, preventDefault() {}, stopPropagation() {} }); };

// The bridge to the app, recorded.
let calls = [];
const asked = (cmd) => calls.filter(([c]) => c === cmd).map(([, args]) => args);
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  calls.push([cmd, args]);
  if (cmd === 'capabilities') return JSON.parse(JSON.stringify(DESCRIBED));
  if (cmd === 'needed') return [];
  if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: 'done on this Mac' } : null, error: null };
  return {};
} } } };
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };

// A card of its own, each time: ui/card.js as the page loads it, with the given views and no other.
async function cardUI(views) {
  delete require.cache[require.resolve(path.join(UI, 'card.js'))];
  require(path.join(UI, 'card.js'));
  global.CardUI = global.window.CardUI;
  views.forEach((v) => global.CardUI.views.register(v));
  await global.CardUI.ready();
  return global.CardUI;
}

// The views ui/adapters/index.js names, loaded as the page loads them.
const VIEWS = [];
{
  delete require.cache[require.resolve(path.join(UI, 'card.js'))];
  require(path.join(UI, 'card.js'));
  global.CardUI = global.window.CardUI;
  const register = global.CardUI.views.register;
  global.CardUI.views.register = (view) => { register(view); VIEWS.push(view); };
  global.CardUI.views.load = (files) => files.forEach((f) => require(path.join(UI, 'adapters', f)));
  require(path.join(UI, 'adapters', 'index.js'));
}

// ---- the cards every view is shown ----
const valueOf = (f) => ({ time: '2026-11-18T17:00:00+01:00', bool: true, list: [`${f.key} one`, `${f.key} two`], email: 'mirna@example.org',
  items: [Object.fromEntries((f.fields || []).map((g) => [g.key, valueOf(g)]))] }[f.kind] ?? `the ${f.label.toLowerCase()}`);
const draftOf = (capability) => ({ id: `p-${capability.name}`, kind: 'action_proposal', candidate_id: `c-${capability.name}`, revision: 3, skill: capability.name,
  component: capability.component, content: Object.fromEntries(capability.fields.map((f) => [f.key, valueOf(f)])), placeholders: [], source_summary: 'the call, 10:42' });
const CARDS = [
  ...DESCRIBED.capabilities.map((c) => [`a ${c.name} draft`, draftOf(c)]),
  ['a draft nobody described', { id: 'p-u', kind: 'action_proposal', candidate_id: 'c-u', revision: 3, skill: 'receipt', component: 'Receipt', content: { shop: 'Esselunga', paid: true }, placeholders: [] }],
  ['an answer', { id: 'a-1', kind: 'recall_card', candidate_id: 'c-a', revision: 1, text: 'speech is 39 bps, and reading is around 65 bps', source_summary: 'the lecture, 10:42' }],
];
const decides = (card) => (DESCRIBED.cards[card.kind] || {}).decides !== false;
const PLACES = [['the window', {}], ['the banner', { compact: true }]];

// A view under contract, watched: whether it said it applies, and what it was handed.
function watched(view) {
  const seen = { applied: [], rendered: [] };
  const proxy = { name: view.name, applies: (ctx) => { const yes = !view.applies || !!view.applies(ctx); seen.applied.push(yes); return yes; }, render: (el, ctx) => { seen.rendered.push(ctx); return view.render(el, ctx); } };
  return [proxy, seen];
}

async function shown(ui, card, opts) {
  const { body, el } = page();
  calls = [];
  ui.render(el, { card: JSON.parse(JSON.stringify(card)), layout: null }, { ...opts });
  await settle();
  return body;
}

const SUBJECTS = [['the default card', null], ...VIEWS.map((v) => [`the view "${v.name}"`, v])];

for (const [name, view] of SUBJECTS) {
  const subject = async () => { const [proxy, seen] = view ? watched(view) : [null, { applied: [], rendered: [] }]; return [await cardUI(proxy ? [proxy] : []), seen]; };

  test(`${name} shows every capability, an answer and an undescribed draft without failing`, async () => {
    const [ui] = await subject();
    for (const [what, card] of CARDS) for (const [where, opts] of PLACES) {
      const body = await shown(ui, card, opts);
      assert.deepEqual(asked('log_line'), [], `${what} in ${where}: nothing failed`);
      assert.ok(body.innerHTML.trim(), `${what} in ${where}: something is shown`);
      assert.ok(!body.innerHTML.includes('[object Object]') && !body.innerHTML.includes('undefined'), `${what} in ${where}: every value is read`);
      assert.deepEqual(asked('execute'), [], `${what} in ${where}: showing a card decides nothing`);
    }
  });

  test(`${name} decides through the one path, with the card's candidate and revision`, async () => {
    const [ui] = await subject();
    for (const [what, card] of CARDS.filter(([, c]) => decides(c))) for (const [where, opts] of PLACES) {
      const named = (sent, approved) => assert.deepEqual([sent.length, sent[0].proposalId, sent[0].candidateId, sent[0].revision, sent[0].component, sent[0].approved],
        [1, card.id, card.candidate_id, card.revision, card.component, approved], `${what} in ${where}: one decision, of this card at this revision`);
      // approve, untouched
      let body = await shown(ui, card, opts);
      const confirm = body.querySelector('.confirm');
      if (!confirm) { assert.equal(body.querySelector('.reject'), null, `${what} in ${where}: no way to approve, so none to reject`); continue; }
      await press(confirm); await settle();
      named(asked('execute'), true);
      assert.deepEqual(asked('execute')[0].overrides, {}, `${what} in ${where}: untouched, nothing travels as an edit`);
      assert.deepEqual(asked('execute')[0].content, card.content, `${what} in ${where}: the card's own content`);
      // edit a field, then approve: the edit travels with the same decision
      body = await shown(ui, card, opts);
      const field = body.querySelectorAll('[data-field]').find((f) => f.dataset.kind === 'text' || (f.tag === 'input' && (f.getAttribute('type') || 'text') === 'text' && !f.dataset.kind));
      if (field) {
        field.value = 'changed by the person';
        await press(body.querySelector('.confirm')); await settle();
        named(asked('execute'), true);
        assert.deepEqual(asked('execute')[0].overrides, { [field.dataset.field]: 'changed by the person' }, `${what} in ${where}: the edit, and only the edit`);
      }
      // reject
      body = await shown(ui, card, opts);
      const reject = body.querySelector('.reject');
      if (reject) { await press(reject); await settle(); named(asked('execute'), false); }
    }
  });

  test(`${name} leaves a card it does not apply to exactly as the default card shows it`, async () => {
    const [ui, seen] = await subject();
    const plain = await cardUI([]);
    for (const [what, card] of CARDS) for (const [where, opts] of PLACES) {
      seen.applied.length = 0; seen.rendered.length = 0;
      global.CardUI = ui;
      const body = await shown(ui, card, opts);
      if (!view || seen.applied.every(Boolean)) continue;
      assert.equal(seen.rendered.length, 0, `${what} in ${where}: not handed a card it does not apply to`);
      global.CardUI = plain;
      assert.equal(body.innerHTML, (await shown(plain, card, opts)).innerHTML, `${what} in ${where}: the default card, untouched`);
    }
    global.CardUI = ui;
  });
}
