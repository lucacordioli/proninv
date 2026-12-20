// Composition X2 = C2 x P2 x A2, the app's half (SCENARIOS.md: "a
// source-linked answer prepared during a call is held, released at its end and
// spoken once"). The assistant's half held the answer and released it with its
// sources (services/assistant/validation/compositions/
// test_x2_sourced_answer_after_meeting_spoken.py); the card rendered here is
// the JSON it answered with at the release (joined/x2.released.json).
//
// Here: the released answer is spoken exactly once (the voice is a stub that
// records what it is given), however often and wherever its card is drawn,
// and its sources can be opened. The extensions are as they are, in the order
// ui/adapters/index.js lists them, then in every other order.
//
// Run (from apps/proninv): node --test tests/ui/compositions/x2.test.js
process.env.TZ = 'Europe/Rome';
const test = require('node:test');
const assert = require('node:assert/strict');
const { readJoined, thePage, listedViews, cardUI, shown, orders } = require('./joined.js');

// The source view writes a claim's time in the machine's own language; the test reads English.
const own = Date.prototype.toLocaleString;
Date.prototype.toLocaleString = function (locales, options) { return own.call(this, Array.isArray(locales) && !locales.length ? 'en-GB' : locales, options); };

const released = readJoined('x2.released.json');
const card = released.card;
const state = thePage(released.capabilities);
const LISTED = listedViews();
const WINDOW = {}, NOTIFICATION = { compact: true };

test('the card the assistant released is an answer that carries the claim it rests on', () => {
  assert.deepEqual([card.kind, card.text, card.revision], ['recall_card', 'It moved to Friday.', 1]);
  assert.equal(card.sources.length, 1);
  assert.deepEqual(card.sources.map((s) => s.claim_id), card.source_claim_ids);
  assert.equal(released.capabilities.cards.recall_card.decides, false);
});

test('the released answer is spoken exactly once, wherever and however often its card is drawn', async () => {
  state.fresh();
  let ui = cardUI(LISTED);
  assert.deepEqual(ui.views.names(), ['table', 'spoken', 'source_linked_answer']);
  // an unasked card comes up in the notification first, then the person opens the window
  await shown(ui, released, NOTIFICATION);
  assert.deepEqual(state.said, ['It moved to Friday.'], 'the answer\'s own words');
  await shown(ui, released, NOTIFICATION);        // the notification's next poll
  await shown(ui, released, WINDOW);              // the window
  await shown(ui, released, WINDOW);
  ui = cardUI(LISTED);                            // a page loaded again (the banner's watchdog): the storage the windows share remembers
  await shown(ui, released, NOTIFICATION);
  await shown(ui, released, WINDOW);
  assert.deepEqual(state.said, ['It moved to Friday.'], 'drawn six times in two pages, said once');
  assert.deepEqual(state.asked('execute'), [], 'an answer is not decided');
  assert.deepEqual(state.asked('log_line'), [], 'no view failed');
});

test('its sources can be opened in the window: the claim, who said it, when, and what it says', async () => {
  state.fresh();
  const body = await shown(cardUI(LISTED), released, WINDOW);
  assert.equal(body.querySelector('.blk.em').textContent, 'It moved to Friday.');
  const more = body.querySelector('.sources .more'), list = body.querySelector('.sources .list');
  assert.equal(more.textContent, '▸ The source');
  assert.notEqual(list.getAttribute('hidden'), null, 'closed until asked for');
  more.onclick();
  assert.equal(list.getAttribute('hidden'), null, 'open');
  assert.equal(more.getAttribute('aria-expanded'), 'true');
  const items = list.querySelectorAll('.source');
  assert.deepEqual(items.map((li) => li.dataset.claim), card.source_claim_ids, 'one entry per claim the card cites');
  assert.equal(items[0].querySelector('.src').textContent, 'PM · the deploy window · 12 Nov, 10:30 · decision');
  assert.equal(items[0].querySelector('blockquote').textContent, card.sources[0].text);
  assert.equal(body.querySelector('.confirm'), null, 'nothing to approve');
  assert.deepEqual(state.said, ['It moved to Friday.'], 'opening the sources says nothing more');
});

test('in the notification the answer is the default card: its sources are opened in the window only', async () => {
  state.fresh();
  const body = await shown(cardUI(LISTED), released, NOTIFICATION);
  assert.ok(body.querySelector('.ucard.compact'), 'the notification\'s card');
  assert.equal(body.querySelector('.sources'), null, 'the source view does not apply there (its own rule, scenario C2)');
  assert.deepEqual(state.said, ['It moved to Friday.'], 'and it is spoken there all the same');
});

test('whichever order the three views are listed in, the answer is spoken once and its sources open', async () => {
  for (const order of orders(LISTED)) {
    state.fresh();
    const ui = cardUI(order);
    await shown(ui, released, NOTIFICATION);
    const body = await shown(ui, released, WINDOW);
    await shown(ui, released, WINDOW);
    assert.deepEqual(state.said, ['It moved to Friday.'], `${order}: spoken once`);
    const more = body.querySelector('.sources .more');
    assert.ok(more, `${order}: shown by the source view`);
    more.onclick();
    assert.equal(body.querySelectorAll('.sources .source').length, 1, `${order}: the source opens`);
    assert.equal(body.querySelector('table'), null, `${order}: an answer is not a table`);
    assert.deepEqual([state.asked('execute'), state.asked('log_line')], [[], []], `${order}: nothing decided, nothing failed`);
  }
});

test('a page with no voice shows the answer and its sources and says nothing', async () => {
  state.fresh();
  const { speechSynthesis } = global.window;
  delete global.window.speechSynthesis;
  try {
    const body = await shown(cardUI(LISTED), released, WINDOW);
    assert.ok(body.querySelector('.sources .more'));
    assert.deepEqual([state.said, state.asked('log_line')], [[], []]);
  } finally { global.window.speechSynthesis = speechSynthesis; }
});
