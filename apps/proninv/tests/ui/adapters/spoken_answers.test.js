// Scenario A2, Spoken answers (ui/adapters/spoken_answers.js): an answer is
// said once, however often its card is drawn; a proposal is announced, once,
// and there is no way to approve it by voice: it is approved in the view that
// shows it (the card, or the table of scenario A1), through the card's own
// decision path.
//
// The view runs inside the real card (ui/card.js), on tests/ui/dom.js. The
// voice is a stub: `window.speechSynthesis` here records what it is given
// and says nothing. Real speech, in the app's own web view, is not tested.
//
// The last two tests pin what the escape added to the core (`beside`,
// experiments/architectural-validation/extensions/escapes/A2.md): the frozen
// containment tests could not be given a line.
//
// Run (from apps/proninv): node --test tests/ui/adapters/spoken_answers.test.js
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('../dom.js');

const UI = path.join(__dirname, '..', '..', '..', 'ui');
const described = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'capabilities.fixture.json'), 'utf8'));
let calls = [];
const asked = (cmd) => calls.filter(([c]) => c === cmd).map(([, a]) => a);
// The page's voice, its ears (which nothing may open) and its storage.
let said = [], listening = 0;
const storage = new Map();
const Listening = function () { listening += 1; };
global.document = document;
global.window = {
  __TAURI__: { core: { invoke: async (cmd, args) => {
    calls.push([cmd, args]);
    if (cmd === 'capabilities') return JSON.parse(JSON.stringify(described));
    if (cmd === 'needed') return [];
    if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: 'done on this Mac' } : null, error: null };
    return {};
  } } },
  speechSynthesis: { speak: (utterance) => said.push(utterance.text) },
  SpeechSynthesisUtterance: function (text) { this.text = text; },
  SpeechRecognition: Listening, webkitSpeechRecognition: Listening,
  localStorage: { getItem: (k) => (storage.has(k) ? storage.get(k) : null), setItem: (k, v) => storage.set(k, String(v)) },
};
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };
// The card as a page loads it, with the views named (a page loaded again: the same call).
function cardUI(...views) {
  for (const f of ['card.js', ...views.map((v) => path.join('adapters', v))]) delete require.cache[require.resolve(path.join(UI, f))];
  require(path.join(UI, 'card.js'));
  global.CardUI = global.window.CardUI;
  views.forEach((v) => require(path.join(UI, 'adapters', v)));
  return global.CardUI;
}
async function shown(ui, card, opts, layout) {
  const { body, el } = page();
  global.CardUI = ui;
  await ui.ready();
  ui.render(el, { card: JSON.parse(JSON.stringify(card)), layout: layout || null }, { ...opts });
  await settle();
  return body;
}
const fresh = () => { said = []; calls = []; listening = 0; storage.clear(); };
const press = async (button) => { await button.onclick(); await settle(); };

const ANSWER = { id: 'a-1', kind: 'recall_card', candidate_id: 'c-a', revision: 1, text: 'Speech is 39 bps, and reading is around 65 bps. [[bandwidth]]', source_summary: 'the lecture, 10:42' };
const LAYOUT = { title: 'Bandwidth', blocks: [{ type: 'text', content: ['Speech is 39 bps, and reading is around 65 bps.'] }], show_source: true };
const DRAFT = { id: 'p-1', kind: 'action_proposal', candidate_id: 'c-p', revision: 2, skill: 'email', component: 'EmailDraft', placeholders: [], source_summary: 'the call, 10:42',
  content: { to: ['mirna@campus.example'], cc: [], bcc: [], subject: 'Bandwidth slides', body: 'Hi Mirna, could you send the slides?' } };
const ANNOUNCED = 'A draft is ready to review on screen.';

test('an answer is said once: not again when its card is drawn again, in the other window, or with its layout', async () => {
  fresh();
  const ui = cardUI('spoken_answers.js'), plain = cardUI();
  const banner = await shown(ui, ANSWER, { compact: true });
  assert.deepEqual(said, ['Speech is 39 bps, and reading is around 65 bps.'], 'the answer\'s own words, without the citation the card drops');
  await shown(ui, ANSWER, { compact: true });
  await shown(ui, ANSWER, {});
  await shown(ui, ANSWER, { compact: true }, LAYOUT);
  assert.equal(said.length, 1, 'drawn four times, said once');
  // and the card on screen is the card as ever: the voice shows nothing
  assert.equal(banner.innerHTML, (await shown(plain, ANSWER, { compact: true })).innerHTML);
  assert.deepEqual(asked('log_line'), []);
  assert.deepEqual(asked('execute'), []);
});

test('a revised answer is a new answer, said once; an answer already said is not said again after the page is loaded again', async () => {
  fresh();
  let ui = cardUI('spoken_answers.js');
  await shown(ui, ANSWER, { compact: true });
  await shown(ui, { ...ANSWER, revision: 2, text: 'Reading is around 65 bps; speech is 39.' }, { compact: true });
  await shown(ui, { ...ANSWER, revision: 2, text: 'Reading is around 65 bps; speech is 39.' }, { compact: true });
  assert.deepEqual(said, ['Speech is 39 bps, and reading is around 65 bps.', 'Reading is around 65 bps; speech is 39.']);
  // the page loaded again (the banner's watchdog does that), or the other window: the storage they share remembers
  ui = cardUI('spoken_answers.js');
  await shown(ui, ANSWER, {});
  assert.equal(said.length, 2);
  // a page with no storage keeps its own memory
  fresh();
  const { localStorage } = global.window;
  delete global.window.localStorage;
  try {
    ui = cardUI('spoken_answers.js');
    await shown(ui, ANSWER, {});
    await shown(ui, ANSWER, { compact: true });
    assert.equal(said.length, 1);
    assert.deepEqual(asked('log_line'), []);
  } finally { global.window.localStorage = localStorage; }
});

test('a proposal is announced once, in words that say nothing of it, and announcing decides nothing', async () => {
  fresh();
  const ui = cardUI('spoken_answers.js');
  const body = await shown(ui, DRAFT, { compact: true });
  await shown(ui, DRAFT, {});
  assert.deepEqual(said, [ANNOUNCED]);
  assert.ok(!/recall|action|mirna|bandwidth|slides/i.test(said[0]), 'neither the card\'s kind nor its contents');
  assert.deepEqual(asked('execute'), [], 'announced, not decided');
  assert.ok(body.querySelector('.confirm'), 'and still to be approved, on screen');
});

test('there is no way to approve by voice: the view listens to nothing and never reaches the decision path', async () => {
  fresh();
  const ui = cardUI('spoken_answers.js');
  await shown(ui, DRAFT, {});
  await shown(ui, ANSWER, {});
  assert.equal(listening, 0, 'no speech recognition was opened');
  assert.deepEqual(asked('execute'), []);
  // and by its text: it asks for no recognition, calls no `decide`, and draws no control
  const code = fs.readFileSync(path.join(UI, 'adapters', 'spoken_answers.js'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:'"`\\])\/\/.*$/gm, '$1');
  for (const pattern of [/Recognition/, /\bdecide\s*\(/, /innerHTML|createElement|onclick|addEventListener/]) assert.ok(!pattern.test(code), String(pattern));
});

test('approval is left to the visual view that shows the proposal: the card, or the table', async () => {
  fresh();
  const named = (sent) => assert.deepEqual([sent.length, sent[0].proposalId, sent[0].candidateId, sent[0].revision, sent[0].approved], [1, 'p-1', 'c-p', 2, true]);
  // beside the default card
  let ui = cardUI('spoken_answers.js');
  let body = await shown(ui, DRAFT, {});
  assert.ok(body.querySelector('details.edit'), 'the card\'s own form');
  await press(body.querySelector('.confirm'));
  named(asked('execute'));
  assert.deepEqual(said, [ANNOUNCED], 'approving says nothing more');
  // beside the table view, whichever of the two is listed first
  for (const order of [['spoken_answers.js', 'table_view.js'], ['table_view.js', 'spoken_answers.js']]) {
    fresh();
    ui = cardUI(...order);
    body = await shown(ui, DRAFT, { compact: true });
    assert.ok(body.querySelector('table.ptable'), `${order}: shown as the table`);
    assert.deepEqual(said, [ANNOUNCED], `${order}: and announced`);
    body.querySelectorAll('[data-field]').find((i) => i.dataset.field === 'subject').value = 'The slides';
    await press(body.querySelector('.confirm'));
    named(asked('execute'));
    assert.deepEqual(asked('execute')[0].overrides, { subject: 'The slides' });
    // an answer is still said when another view is listed, and still the card
    await shown(ui, ANSWER, { compact: true });
    assert.equal(said.length, 2, `${order}: the answer is said too`);
  }
});

test('a page with no voice says nothing, fails nothing and shows the card', async () => {
  fresh();
  const { speechSynthesis } = global.window;
  delete global.window.speechSynthesis;
  try {
    const ui = cardUI('spoken_answers.js');
    const body = await shown(ui, ANSWER, {});
    assert.ok(body.querySelector('.ucard'));
    assert.deepEqual([said, asked('log_line')], [[], []]);
  } finally { global.window.speechSynthesis = speechSynthesis; }
});

test('the core: a view beside the card is told of each card once, whichever view shows it, even one that fails later', async () => {
  fresh();
  const ui = cardUI();
  const told = [];
  ui.views.register({ name: 'late', applies: (ctx) => ctx.card.id === 'p-1', render: async (el) => { el.innerHTML = '<p>half a view</p>'; await null; throw new Error('the data never came'); } });
  ui.views.register({ name: 'second', applies: (ctx) => ctx.card.id === 'p-1', render: (el) => { el.innerHTML = '<p class="second">the second view</p>'; } });
  ui.views.register({ name: 'bell', applies: () => false, render() {}, beside: (ctx) => { told.push([ctx.card.id, ctx.compact, typeof ctx.decide, ctx.capability && ctx.capability.name]); } });
  const body = await shown(ui, DRAFT, { compact: true });
  assert.ok(body.querySelector('.second'), 'the first view failed late and the card went to the next one');
  assert.deepEqual(told, [['p-1', true, 'function', 'email']], 'told once, with the contract every view is handed');
  await shown(ui, ANSWER, {});
  assert.deepEqual(told.map(([id]) => id), ['p-1', 'a-1'], 'and of a card no view applies to');
});

test('the core: a view beside the card that fails is contained: the card is shown, decides as ever, and the failure is logged once', async () => {
  fresh();
  const ui = cardUI();
  ui.views.register({ name: 'hoarse', applies: () => false, render() {}, beside: () => { throw new Error('no voice today'); } });
  ui.views.register({ name: 'mute', applies: () => false, render() {}, beside: async () => { throw new Error('nor later'); } });
  const plain = (await shown(cardUI(), DRAFT, {})).innerHTML;
  const body = await shown(ui, DRAFT, {});
  assert.equal(body.innerHTML, plain, 'exactly the default card');
  await shown(ui, ANSWER, {});
  const lines = asked('log_line').map((a) => a.line);
  assert.equal(lines.length, 2, 'once for each view, not at every card');
  assert.match(lines[0], /^view hoarse failed, the card is shown instead: Error: no voice today/);
  assert.match(lines[1], /^view mute failed, the card is shown instead: Error: nor later/);
  await press(body.querySelector('.confirm'));
  assert.deepEqual([asked('execute').length, asked('execute')[0].candidateId, asked('execute')[0].revision], [1, 'c-p', 2]);
});
