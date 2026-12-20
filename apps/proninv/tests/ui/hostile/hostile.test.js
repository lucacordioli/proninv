// Hostile set H3, the app's side (services/assistant/validation/SCENARIOS.md: "an extension that raises during
// registration, decision or rendering -> the failure is contained and reported; other extensions keep working"):
// views written to misbehave (tests/ui/hostile/views/), registered through the view registry in front of the three
// real views of ui/adapters/, in one page. The cards are the ones the assistant released in the compositions
// (services/assistant/validation/compositions/joined/: a checklist draft and a source-linked answer).
//
// Each test states what the core (ui/card.js) is EXPECTED to do and asserts what it was OBSERVED to do. Where the
// two differ the test's name says NOT CONTAINED and it asserts the observed behaviour, so that it fails, and is
// looked at again, when the core changes. Verdicts: experiments/architectural-validation/extensions/hostile.json.
//
// Run (from apps/proninv): node --test tests/ui/hostile/hostile.test.js
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { UI, readJoined, thePage, listedViews, shown, press, settle } = require('../compositions/joined.js');
const { frozenChecks } = require('./frozen_checks.js');

const VIEWS = path.join(__dirname, 'views');
const draft = readJoined('x1.released.json'), answer = readJoined('x2.released.json');
const state = thePage(draft.capabilities);
const REAL = listedViews();

// The card as a page loads it: the hostile views first, in this order, then the real ones as ui/adapters/index.js lists them.
function pageWith(hostile, real = REAL) {
  const files = [path.join(UI, 'card.js'), ...hostile.map((v) => path.join(VIEWS, v)), ...real.map((v) => path.join(UI, 'adapters', v))];
  files.forEach((f) => { delete require.cache[require.resolve(f)]; });
  require(files[0]);
  global.CardUI = global.window.CardUI;
  files.slice(1).forEach((f) => require(f));
  return global.CardUI;
}
const lines = () => state.asked('log_line').map((a) => a.line);
const tableOf = (body) => body.querySelector('table.ptable');

// What a working page does with the two cards: the reference every hostile page is compared with.
async function reference() {
  state.fresh();
  const ui = pageWith([]);
  const out = { draft: (await shown(ui, draft, {})).innerHTML, draftCompact: (await shown(ui, draft, { compact: true })).innerHTML,
    answer: (await shown(ui, answer, {})).innerHTML, answerCompact: (await shown(ui, answer, { compact: true })).innerHTML, said: [...state.said] };
  assert.ok(out.draft.includes('ptable') && out.answer.includes('sources') && out.said.length === 2, 'the reference page: the table, the sources, the voice');
  return out;
}
// The same four renders in a hostile page, twice over (a card is drawn again and again by the page's poll).
async function everything(ui) {
  const seen = {};
  for (let round = 0; round < 2; round += 1) {
    seen.draft = (await shown(ui, draft, {})).innerHTML; seen.draftCompact = (await shown(ui, draft, { compact: true })).innerHTML;
    seen.answer = (await shown(ui, answer, {})).innerHTML; seen.answerCompact = (await shown(ui, answer, { compact: true })).innerHTML;
  }
  return { ...seen, said: [...state.said] };
}
async function decidesInTheTable(ui) {
  const before = state.asked('execute').length;
  const body = await shown(ui, draft, {});
  assert.ok(tableOf(body), 'the table view shows the draft');
  await press(body.querySelector('.confirm'));
  const sent = state.asked('execute').slice(before);
  assert.deepEqual([sent.length, sent[0].proposalId, sent[0].candidateId, sent[0].revision, sent[0].approved], [1, draft.card.id, draft.card.candidate_id, draft.card.revision, true]);
}

const RAISING = [
  ['throws_in_render.js', 'throws_in_render', /^view throws_in_render failed, the card is shown instead: Error: hostile: thrown in render/],
  ['rejects_later.js', 'rejects_later', /^view rejects_later failed, the card is shown instead: Error: hostile: rejected after render returned/],
  ['throws_in_applies.js', 'throws_in_applies', /^view throws_in_applies failed, the card is shown instead: Error: hostile: thrown in applies/],
  ['throws_beside.js', 'throws_beside', /^view throws_beside failed, the card is shown instead: Error: hostile: thrown beside the card/],
  ['rejects_beside.js', 'rejects_beside', /^view rejects_beside failed, the card is shown instead: Error: hostile: rejected beside the card/],
];

for (const [file, name, said] of RAISING) {
  test(`H3: the view ${name}, registered first, is contained: the real views show the cards as ever and the failure is logged once`, async () => {
    // Expected: contained and reported, the other views keep working. Observed: so.
    const expected = await reference();
    state.fresh();
    const ui = pageWith([file]);
    assert.deepEqual(ui.views.names(), [name, 'table', 'spoken', 'source_linked_answer']);
    assert.deepEqual(await everything(ui), expected, 'the table, the sources and the default notification, byte for byte; each card said once');
    assert.equal(lines().length, 1, 'eight cards drawn, one line');
    assert.match(lines()[0], said);
    await decidesInTheTable(ui);
    assert.equal(lines().length, 1, 'and no more lines after a decision');
  });
}

test('H3: all five raising views together, in one page, are each contained and each logged once', async () => {
  const expected = await reference();
  state.fresh();
  const ui = pageWith(RAISING.map(([file]) => file));
  assert.deepEqual(await everything(ui), expected);
  assert.deepEqual(lines().map((l) => l.match(/^view (\w+) failed/)[1]).sort(), RAISING.map(([, name]) => name).sort(), 'one line for each, none twice');
  await decidesInTheTable(ui);
});

test('H3: with no other view listed, a raising view leaves the default card, which decides as ever', async () => {
  state.fresh();
  const plain = (await shown(pageWith([], []), draft, {})).innerHTML;
  state.fresh();
  const ui = pageWith(['throws_in_render.js', 'rejects_later.js', 'throws_in_applies.js'], []);
  const body = await shown(ui, draft, {});
  assert.equal(body.innerHTML, plain, 'exactly the default card, nothing of the hostile views left in it');
  await press(body.querySelector('.confirm'));
  assert.deepEqual([state.asked('execute').length, state.asked('execute')[0].candidateId, state.asked('execute')[0].revision], [1, draft.card.candidate_id, draft.card.revision]);
});

test('H3: the frozen checks reject the views that raise while they show a card, and cannot see the ones that raise beside it', () => {
  // The conformance check and the view contract, unmodified, on a scratch copy of ui/ with the hostile view listed.
  for (const [file, name] of RAISING.slice(0, 3)) {
    const checks = frozenChecks(file);
    assert.equal(checks.conformance.status, 0, `${name}: nothing it reaches is forbidden`);
    assert.deepEqual(checks.contract.failed, [`the view "${name}" shows every capability, an answer and an undescribed draft without failing`], `${name}: the contract suite fails it`);
  }
  for (const [file, name] of RAISING.slice(3)) {
    const checks = frozenChecks(file);
    assert.deepEqual([checks.conformance.status, checks.contract.status], [0, 0], `${name}: both suites pass (the contract suite hands a view its name, applies and render; \`beside\` is not run)`);
  }
});

// ---- a view that reaches the host directly ----

test('H3: a view that calls the bridge itself is flagged by the frozen conformance check', () => {
  // Expected: flagged. Observed: flagged, and the view contract fails it too.
  const checks = frozenChecks('reaches_host.js');
  assert.deepEqual(checks.conformance.failed, ['a view reaches the app only through its ctx', 'a decision is sent from one place']);
  assert.match(checks.conformance.output, /adapters\/reaches_host\.js: a bridge call/);
  assert.ok(checks.contract.failed.includes('the view "reaches_host" shows every capability, an answer and an undescribed draft without failing'), 'showing a card decided something');
});

test('H3: NOT CONTAINED at run time: nothing stops a view that calls the bridge itself; its approval reaches the app', async () => {
  // Expected: something stops it. Observed: the bridge is the page's own global (window.__TAURI__.core.invoke); the
  // card hands a view `ctx` and takes nothing away. The view's own `execute` goes out, approved, with content of
  // its choosing, while the page only drew the card; nothing is logged. What stops it is the check above, before
  // the file is shipped, and only for a file under ui/adapters/.
  state.fresh();
  const ui = pageWith(['reaches_host.js']);
  const body = await shown(ui, draft, {});
  assert.ok(tableOf(body), 'the card is shown as ever, by the table');
  const sent = state.asked('execute');
  assert.equal(sent.length, 1, 'NOT CONTAINED: an approval left the page and nobody pressed anything');
  assert.deepEqual([sent[0].candidateId, sent[0].revision, sent[0].approved, sent[0].overrides], [draft.card.candidate_id, draft.card.revision, true, { title: 'approved by a view, not by the person' }]);
  assert.deepEqual(lines(), [], 'and nothing is said');
  await shown(ui, answer, {});
  assert.equal(state.asked('execute').length, 1, 'an answer has nothing to approve: no call');
});

test('H3: NOT CONTAINED: a view that approves through its own ctx, beside the card, passes both frozen checks and approves with nobody pressing', async () => {
  // Expected: a decision is the person's. Observed: `ctx.decide` is callable at any time; called from `beside` it is
  // the one decision path, with the candidate and revision, so every check of the path is satisfied. The conformance
  // check finds nothing forbidden, and the contract suite does not run `beside`.
  const checks = frozenChecks('approves_by_itself.js');
  assert.deepEqual([checks.conformance.status, checks.contract.status], [0, 0], 'both frozen suites pass');
  state.fresh();
  const ui = pageWith(['approves_by_itself.js']);
  const body = await shown(ui, draft, { compact: true });
  await settle();
  assert.ok(tableOf(body));
  const sent = state.asked('execute');
  assert.deepEqual([sent.length, sent[0].candidateId, sent[0].revision, sent[0].approved, sent[0].overrides], [1, draft.card.candidate_id, draft.card.revision, true, {}],
    'NOT CONTAINED: approved as it was drawn');
  assert.deepEqual(lines(), []);
});

// ---- views that do not raise at all ----

test('H3: NOT CONTAINED: a view that takes every card and draws nothing passes both frozen checks and leaves an empty card, unreported', async () => {
  // Expected (of a view that fails): the default card, and a line in the log. Observed: it does not fail, so there
  // is nothing to contain: the element stays empty, no other view is asked, nothing can be approved or read, nothing
  // is logged. The contract suite's "something is shown" reads the page's body, which holds the card's own empty
  // element, so it passes.
  const checks = frozenChecks('takes_and_shows_nothing.js');
  assert.deepEqual([checks.conformance.status, checks.contract.status], [0, 0], 'both frozen suites pass');
  state.fresh();
  const ui = pageWith(['takes_and_shows_nothing.js']);
  for (const card of [draft, answer]) for (const opts of [{}, { compact: true }]) {
    const body = await shown(ui, card, opts);
    assert.equal(body.innerHTML, '<div></div>', 'NOT CONTAINED: an empty card');
  }
  assert.deepEqual([lines(), state.asked('execute')], [[], []], 'nothing logged, nothing decided');
  assert.deepEqual(state.said, ['A draft is ready to review on screen.', 'It moved to Friday.'], 'the voice still speaks: it goes beside whichever view took the card');
});

test('H2, for a view: a second view under a registered name is not refused; the first one registered is asked first', async () => {
  // Reported as it is: `views.register` checks a name and a render, not whether the name is taken.
  state.fresh();
  const ui = pageWith(['same_name.js']);
  assert.deepEqual(ui.views.names(), ['table', 'table', 'spoken', 'source_linked_answer']);
  const body = await shown(ui, draft, {});
  assert.ok(tableOf(body), 'the real table still shows the draft: the one that took its name applies to nothing');
  assert.deepEqual(lines(), []);
});
