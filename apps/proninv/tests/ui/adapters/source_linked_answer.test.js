// Scenario C2, Source-linked answer, on the app's side: the view
// ui/adapters/source_linked_answer.js shows an answer that carries its
// sources (`card.sources`) and opens them when asked. The card below is what
// the assistant answers with the extension loaded
// (services/assistant/validation/extensions/test_c2_source_linked_answer.py).
//
// Run (from apps/proninv): node --test tests/ui/adapters/source_linked_answer.test.js
process.env.TZ = 'Europe/Rome';
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('../dom.js');

// The view formats a claim's time in the machine's own language; the test reads English.
const own = Date.prototype.toLocaleString;
Date.prototype.toLocaleString = function (locales, options) { return own.call(this, Array.isArray(locales) && !locales.length ? 'en-GB' : locales, options); };

const DESCRIBED = { capabilities: [], cards: { recall_card: { decides: false }, action_proposal: { decides: true } } };
const calls = [];
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => { calls.push([cmd, args]); return cmd === 'capabilities' ? JSON.parse(JSON.stringify(DESCRIBED)) : cmd === 'needed' ? [] : {}; } } } };
const UI = path.join(__dirname, '..', '..', '..', 'ui');
require(path.join(UI, 'card.js'));
const { CardUI } = global.window;
global.CardUI = CardUI;
require(path.join(UI, 'adapters', 'source_linked_answer.js'));
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };

const MOVED = { claim_id: 'c-moved', text: 'the deploy window was moved to friday', truncated: false, subject: 'the deploy window', speaker: 'PM', said_at: '2026-11-12T09:30:00+00:00', type: 'decision', status: 'active' };
const OWNER = { claim_id: 'c-owner', text: 'sarah owns the <deploy> "checklist" & the rollback '.repeat(3).trim(), truncated: true, subject: 'the deploy owner', speaker: 'Sarah', said_at: '', type: 'commitment', status: 'superseded' };
const ANSWER = { id: 'a-1', kind: 'recall_card', candidate_id: 'c-a', revision: 1, form: 'value', text: 'It moved to Friday.', source_summary: 'the deploy window · PM · 2026-11-12', source_claim_ids: ['c-moved', 'c-owner'], sources: [MOVED, OWNER] };
async function shown(card, opts, layout) {
  const { body, el } = page();
  CardUI.render(el, { card: JSON.parse(JSON.stringify(card)), layout: layout || null }, opts || {});
  await settle();
  return body;
}

test('the view is registered under its own name', async () => {
  await CardUI.ready();
  assert.deepEqual(CardUI.views.names(), ['source_linked_answer']);
});

test('an answer with sources is the answer as ever, with its sources closed under it', async () => {
  const body = await shown(ANSWER);
  assert.equal(body.querySelector('.blk.em').textContent, 'It moved to Friday.');
  assert.deepEqual(body.querySelectorAll('.src').filter((s) => !s.closest('.sources')).map((s) => s.textContent), ['source: the deploy window · PM · 2026-11-12'], 'the one-line source stays');
  const more = body.querySelector('.sources .more'), list = body.querySelector('.sources .list');
  assert.equal(more.textContent, '▸ The 2 sources');
  assert.equal(more.getAttribute('aria-expanded'), 'false');
  assert.notEqual(list.getAttribute('hidden'), null, 'closed until asked for');
  assert.equal(body.querySelector('.confirm'), null, 'an answer is not decided');
  assert.deepEqual(calls.filter(([c]) => c === 'execute' || c === 'log_line'), [], 'nothing is decided and nothing failed');
});

test('opening the sources lists every claim: who, about what, when, its kind, and what it says', async () => {
  const body = await shown(ANSWER);
  const more = body.querySelector('.sources .more'), list = body.querySelector('.sources .list');
  more.onclick();
  assert.equal(list.getAttribute('hidden'), null, 'open');
  assert.equal(more.getAttribute('aria-expanded'), 'true');
  assert.equal(more.textContent, '▾ The 2 sources');
  const items = list.querySelectorAll('.source');
  assert.deepEqual(items.map((li) => li.dataset.claim), ANSWER.source_claim_ids, 'one entry per claim the card cites, in its order');
  assert.equal(items[0].querySelector('.src').textContent, 'PM · the deploy window · 12 Nov, 10:30 · decision');
  assert.equal(items[0].querySelector('blockquote').textContent, 'the deploy window was moved to friday');
  // a claim that is no longer current says so, one with no time has none, and a text that was cut ends in an ellipsis
  assert.equal(items[1].querySelector('.src').textContent, 'Sarah · the deploy owner · commitment · superseded');
  assert.equal(items[1].querySelector('blockquote').textContent, `${OWNER.text} …`);
  assert.ok(!list.innerHTML.includes('<deploy>'), 'a claim\'s text is escaped');
  // and closes again
  more.onclick();
  assert.notEqual(list.getAttribute('hidden'), null);
  assert.equal(more.textContent, '▸ The 2 sources');
});

test('one source is named as one', async () => {
  const body = await shown({ ...ANSWER, source_claim_ids: ['c-moved'], sources: [MOVED] });
  assert.equal(body.querySelector('.sources .more').textContent, '▸ The source');
});

test('an answer shown through a layout keeps its blocks, and its sources', async () => {
  const layout = { title: 'The deploy window', tone: 'reminder', emphasis: 0, show_source: false, followup: 'Ask who owns it?', blocks: [{ type: 'text', content: ['It moved to Friday.'] }, { type: 'bullets', content: ['from Monday', 'to Friday'] }] };
  const body = await shown(ANSWER, {}, layout);
  assert.equal(body.querySelector('h3').textContent, 'The deploy window');
  assert.ok(body.querySelector('.ucard').classList.contains('reminder'));
  assert.deepEqual(body.querySelectorAll('.blk li').map((li) => li.textContent), ['from Monday', 'to Friday']);
  assert.equal(body.querySelector('.follow').textContent, 'Ask who owns it?');
  assert.equal(body.querySelectorAll('.src').filter((s) => !s.closest('.sources')).length, 0, 'the layout said not to show the source line');
  assert.equal(body.querySelectorAll('.sources .source').length, 2);
});

test('the notification, an answer without sources and a draft are the default card', async () => {
  const plain = { ...ANSWER, sources: undefined };
  const banner = await shown(ANSWER, { compact: true });
  assert.ok(banner.querySelector('.ucard.compact') && !banner.querySelector('.sources'), 'the banner is glanced at: no sources there');
  for (const card of [plain, { ...ANSWER, sources: [] }, { ...ANSWER, sources: 'c-moved' }]) {
    const body = await shown(card);
    assert.equal(body.querySelector('.sources'), null);
    assert.equal(body.querySelector('.blk.em').textContent, 'It moved to Friday.');
  }
  const draft = await shown({ id: 'p-1', kind: 'action_proposal', candidate_id: 'c-p', revision: 1, component: 'Note', content: { title: 'ELIZA' }, placeholders: [], sources: [MOVED] });
  assert.ok(draft.querySelector('.confirm') && !draft.querySelector('.sources'), 'a draft is decided on the card, whatever it carries');
});

test('the words the person must never read are not on the card', async () => {
  const body = await shown(ANSWER);
  body.querySelector('.sources .more').onclick();
  assert.ok(!/\b(recall|action)\b/i.test(body.textContent));
});
