// What the app's halves of the two compositions share (X1 = C1 x P1 x A1,
// X2 = C2 x P2 x A2 of services/assistant/validation/SCENARIOS.md): the page
// (ui/card.js with the views of ui/adapters/, on tests/ui/dom.js), the bridge
// to the app, and the files that join this half to the assistant's.
//
// The join is services/assistant/validation/compositions/joined/ (its
// joined.py says why and how): this half READS the card the assistant
// released (x1.released.json, x2.released.json: the routes' own JSON, written
// by export_released.py) and WRITES the POST /confirm body the page makes of
// an approval (x1.confirm.json), which the assistant's test then posts.
// Nothing there is written by hand.
//
// What is not run here is the app itself: between the page's `execute` call
// and POST /confirm stands src/press.rs (Rust; not built for a test).
// `confirmBody` below does what its `execute` and `confirm_body` do to the
// call, line for line, and nothing else of it (no host skill, no check).
const fs = require('node:fs');
const path = require('node:path');
const { page, document } = require('../dom.js');

const UI = path.join(__dirname, '..', '..', '..', 'ui');
const JOINED = path.join(__dirname, '..', '..', '..', '..', '..', 'services', 'assistant', 'validation', 'compositions', 'joined');
const WRITE = process.env.X_JOIN_WRITE === '1';
const readJoined = (name) => JSON.parse(fs.readFileSync(path.join(JOINED, name), 'utf8'));
const writeJoined = (name, value) => fs.writeFileSync(path.join(JOINED, name), `${JSON.stringify(value, null, 1)}\n`);

// src/press.rs, `execute`: `merged` is the card's content with the overrides
// laid over it, key by key; `confirm_body(proposal_id, candidate_id, revision,
// approved, if approved { Some(&merged) } else { None })`.
function confirmBody(args) {
  const merged = { ...args.content, ...args.overrides };
  const body = { proposal_id: args.proposalId, approved: args.approved, edited_content: args.approved ? merged : null };
  if (args.candidateId != null) body.candidate_id = args.candidateId;
  if (args.revision != null) body.revision = args.revision;
  return body;
}

// The page: its bridge (recorded), its voice (a stub that records and says
// nothing), its storage. `described` is what the assistant's GET /capabilities
// answered in the same run the card came from.
function thePage(described) {
  const state = { calls: [], said: [], storage: new Map() };
  global.document = document;
  global.window = {
    __TAURI__: { core: { invoke: async (cmd, args) => {
      state.calls.push([cmd, args]);
      if (cmd === 'capabilities') return JSON.parse(JSON.stringify(described));
      if (cmd === 'needed') return [];
      // The app's answer after the assistant recorded the decision: a stand-in (the host skill is not run).
      if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'edited' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: 'done on this Mac' } : null, error: null };
      return {};
    } } },
    speechSynthesis: { speak: (utterance) => state.said.push(utterance.text) },
    SpeechSynthesisUtterance: function (text) { this.text = text; },
    localStorage: { getItem: (k) => (state.storage.has(k) ? state.storage.get(k) : null), setItem: (k, v) => state.storage.set(k, String(v)) },
  };
  state.asked = (cmd) => state.calls.filter(([c]) => c === cmd).map(([, a]) => a);
  state.fresh = () => { state.calls.length = 0; state.said.length = 0; state.storage.clear(); };
  return state;
}

// ui/adapters/index.js as the page reads it: the files it names, in its order.
function listedViews() {
  const named = [];
  const sandbox = { CardUI: { views: { load: (files) => named.push(...files) } } };
  new Function('CardUI', fs.readFileSync(path.join(UI, 'adapters', 'index.js'), 'utf8'))(sandbox.CardUI);
  return named;
}

// The card as a page loads it, with these view files in this order (a page loaded again: the same call).
function cardUI(files) {
  for (const f of ['card.js', ...files.map((v) => path.join('adapters', v))]) delete require.cache[require.resolve(path.join(UI, f))];
  require(path.join(UI, 'card.js'));
  global.CardUI = global.window.CardUI;
  files.forEach((v) => require(path.join(UI, 'adapters', v)));
  return global.CardUI;
}

const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };
async function shown(ui, released, opts) {
  const { body, el } = page();
  global.CardUI = ui;
  await ui.ready();
  ui.render(el, { card: JSON.parse(JSON.stringify(released.card)), layout: released.layout ? JSON.parse(JSON.stringify(released.layout)) : null }, { ...opts });
  await settle();
  return body;
}
const press = async (button) => { await button.onclick(); await settle(); };
const orders = (xs) => (xs.length < 2 ? [xs] : xs.flatMap((x, i) => orders([...xs.slice(0, i), ...xs.slice(i + 1)]).map((rest) => [x, ...rest])));

module.exports = { UI, JOINED, WRITE, readJoined, writeJoined, confirmBody, thePage, listedViews, cardUI, shown, press, settle, orders };
