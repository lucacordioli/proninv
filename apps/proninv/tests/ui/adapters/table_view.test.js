// Scenario A1, Table view (ui/adapters/table_view.js): what the table shows
// for each kind of draft, what an edit becomes, and that approving and
// rejecting go through the card's own decision path (`ctx.decide`, so the
// app's `execute`, with the card's candidate id and revision).
//
// The view runs inside the real card (ui/card.js), on tests/ui/dom.js. The
// description is the registry's own with the checklist extension loaded
// (a capability with a nested list), written beside this file by
//   cd services/assistant && COMPOSE_PROJECT_NAME=val docker compose run --rm -T \
//     -e ASSISTANT_EXTENSIONS=extensions.checklist assistant-test \
//     python scripts/export-capabilities.py > ../../apps/proninv/tests/ui/adapters/table_view.capabilities.json
//
// Run (from apps/proninv): node --test tests/ui/adapters/table_view.test.js
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('../dom.js');

const UI = path.join(__dirname, '..', '..', '..', 'ui');
const described = JSON.parse(fs.readFileSync(path.join(__dirname, 'table_view.capabilities.json'), 'utf8'));
let calls = [];
let refuse = null;   // what the app answers to `execute` instead of recording, when set
const sent = () => calls.filter(([c]) => c === 'execute').map(([, a]) => a);
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  calls.push([cmd, args]);
  if (cmd === 'capabilities') return JSON.parse(JSON.stringify(described));
  if (cmd === 'needed') return [];
  if (cmd === 'execute') return refuse || { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: 'done on this Mac' } : null, error: null };
  return {};
} } } };
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };
// The card as a page loads it: with the table view, or with no view at all.
function cardUI(withTable) {
  delete require.cache[require.resolve(path.join(UI, 'card.js'))];
  delete require.cache[require.resolve(path.join(UI, 'adapters', 'table_view.js'))];
  require(path.join(UI, 'card.js'));
  global.CardUI = global.window.CardUI;
  if (withTable) require(path.join(UI, 'adapters', 'table_view.js'));
  return global.CardUI;
}
const plain = cardUI(false), ui = cardUI(true);

// The shapes the assistant's skills produce, the four built in and the checklist.
const DRAFTS = {
  EmailDraft: { to: ['mirna@campus.example'], cc: [], bcc: [], subject: 'Bandwidth slides', body: 'Hi Mirna,\n\nCould you send the slides?\n\nThanks' },
  CalendarEvent: { title: 'Reading group', start: '2026-11-18T17:00:00+01:00', end: '2026-11-18T18:00:00+01:00', all_day: false, location: 'Room 3.2', attendees: ['giulia@campus.example'], notes: 'Chapter 4', url: null, calendar: null },
  Message: { to: ['Sarah'], text: 'Running ten minutes late' },
  Note: { title: 'ELIZA', body: 'keywords and transforms', folder: null },
  Checklist: { title: 'Release', items: [{ text: 'Update the changelog', done: true }, { text: 'Tag the build', done: false }, { text: 'Notify the team', done: false }] },
};
const card = (component, extra) => ({ id: `p-${component}`, kind: 'action_proposal', candidate_id: `c-${component}`, revision: 3, component, content: JSON.parse(JSON.stringify(DRAFTS[component])), placeholders: [], ...extra });
const PLACES = [['the window', {}], ['the banner', { compact: true }]];
async function shown(which, c, opts) {
  const { body, el } = page();
  calls = [];
  await which.ready();
  which.render(el, { card: c, layout: null }, { ...opts });
  await settle();
  return body;
}
const cells = (body) => body.querySelectorAll('[data-path]');
const cell = (body, ...at) => cells(body).find((i) => i.dataset.path === JSON.stringify(at));
const labels = (body) => body.querySelectorAll('tbody th').map((th) => th.textContent);
const press = async (button) => { await button.onclick(); await settle(); };

test('every capability the assistant registers is a table with a row for every value, in the window and in the banner', async () => {
  assert.deepEqual(described.capabilities.map((c) => c.component), Object.keys(DRAFTS), 'the four built-in capabilities and the one with a nested list');
  assert.deepEqual(ui.views.names(), ['table']);
  const expected = { EmailDraft: 5, CalendarEvent: 9, Message: 2, Note: 3, Checklist: 7 };
  for (const component of Object.keys(DRAFTS)) for (const [where, opts] of PLACES) {
    const body = await shown(ui, card(component), opts);
    assert.ok(body.querySelector('table.ptable') && !body.querySelector('details'), `${component} in ${where}: the table, not the card's form`);
    assert.equal(body.querySelectorAll('tbody tr').length, expected[component], `${component} in ${where}`);
    assert.equal(cells(body).length, expected[component], `${component} in ${where}: every value can be edited`);
    assert.ok(!body.innerHTML.includes('[object Object]') && !body.innerHTML.includes('undefined'), `${component} in ${where}: every value is read`);
    assert.ok(!/recall|action/i.test(body.textContent), `${component} in ${where}: the card's kind is never on screen`);
    assert.deepEqual(calls.filter(([c]) => c !== 'capabilities'), [], `${component} in ${where}: showing asks the app nothing and decides nothing`);
  }
});

test('a row is named as the capability names the field, and a nested list is a row per value of each item', async () => {
  const body = await shown(ui, card('Checklist'));
  assert.deepEqual(labels(body), ['Title', 'Items 1 · Item', 'Items 1 · Done', 'Items 2 · Item', 'Items 2 · Done', 'Items 3 · Item', 'Items 3 · Done']);
  assert.equal(cell(body, 'items', 0, 'done').checked, true);
  assert.equal(cell(body, 'items', 1, 'done').checked, false);
  assert.equal(cell(body, 'items', 1, 'text').value, 'Tag the build');
  assert.deepEqual(labels(await shown(ui, card('CalendarEvent'))), ['Title', 'Start', 'End', 'All day', 'Location', 'Attendees', 'Notes', 'Link', 'Calendar'], 'the capability\'s labels (`url` is "Link"), not the keys');
  // a draft nobody described: the keys in plain words
  const receipt = { id: 'p-u', kind: 'action_proposal', candidate_id: 'c-u', revision: 1, component: 'Receipt', content: { shop_name: 'Esselunga', paid: true, lines: [{ what: 'bread', price: 2 }] }, placeholders: [] };
  const undescribed = await shown(ui, receipt);
  assert.deepEqual(labels(undescribed), ['Shop name', 'Paid', 'Lines 1 · What', 'Lines 1 · Price']);
  assert.deepEqual(cells(undescribed).map((i) => i.dataset.kind), ['text', 'bool', 'text', 'number']);
});

test('the kind of a value decides its input: tick box, list, long text, text', async () => {
  const kinds = async (component) => Object.fromEntries(cells(await shown(ui, card(component))).map((i) => [i.dataset.field, [i.tag, i.dataset.kind]]));
  assert.deepEqual(await kinds('CalendarEvent'), { title: ['input', 'text'], start: ['input', 'text'], end: ['input', 'text'], all_day: ['input', 'bool'], location: ['input', 'text'],
    attendees: ['input', 'list'], notes: ['textarea', 'long'], url: ['input', 'text'], calendar: ['input', 'text'] });
  assert.deepEqual(await kinds('EmailDraft'), { to: ['input', 'list'], cc: ['input', 'list'], bcc: ['input', 'list'], subject: ['input', 'text'], body: ['textarea', 'long'] });
  const email = await shown(ui, card('EmailDraft'));
  assert.equal(cell(email, 'to').value, 'mirna@campus.example');
  assert.equal(cell(email, 'body').value, DRAFTS.EmailDraft.body);
  // a value inside a list is found by its path, not by the card's hook for a top-level field
  const list = await shown(ui, card('Checklist'));
  assert.deepEqual(cells(list).filter((i) => i.dataset.field).map((i) => i.dataset.field), ['title']);
  // an empty nested list has a row and nothing to type a wrong shape into
  const empty = await shown(ui, card('Checklist', { content: { title: 'Release', items: [] } }));
  assert.deepEqual([labels(empty), cells(empty).length], [['Title', 'Items'], 1]);
});

test('a field nothing filled is marked, and values are escaped', async () => {
  const body = await shown(ui, card('Checklist', { content: { title: '(untitled checklist)', items: [{ text: 'a "quoted" <b>word</b> & more', done: false }] }, placeholders: ['title'] }));
  assert.ok(cell(body, 'title').classList.contains('standin'));
  assert.ok(!cell(body, 'items', 0, 'text').classList.contains('standin'));
  assert.equal(cell(body, 'items', 0, 'text').value, 'a "quoted" <b>word</b> & more');
  assert.equal(body.querySelector('b'), null, 'a tag in a value stays text');
});

test('an untouched table is approved through the decision path of the card: the same call the card makes', async () => {
  for (const component of Object.keys(DRAFTS)) for (const [where, opts] of PLACES) {
    const c = card(component);
    const body = await shown(ui, c, opts);
    await press(body.querySelector('.confirm'));
    const fromTable = sent();
    assert.equal(fromTable.length, 1, `${component} in ${where}: one decision`);
    assert.deepEqual(fromTable[0], { proposalId: c.id, candidateId: c.candidate_id, revision: 3, component, content: DRAFTS[component], overrides: {}, approved: true }, `${component} in ${where}`);
    // the default card, asked to approve the same draft, sends exactly this
    const asCard = await shown(plain, card(component), opts);
    await press(asCard.querySelector('.confirm'));
    assert.deepEqual(fromTable, sent(), `${component} in ${where}: the table and the card decide with the same call`);
  }
});

test('an edited value reaches the decision with the card\'s candidate id and revision, as the whole top-level field it is in', async () => {
  const c = card('Checklist');
  let body = await shown(ui, c);
  cell(body, 'items', 1, 'done').checked = true;
  cell(body, 'items', 2, 'text').value = 'Notify the whole team';
  await press(body.querySelector('.confirm'));
  assert.deepEqual(sent(), [{ proposalId: 'p-Checklist', candidateId: 'c-Checklist', revision: 3, component: 'Checklist', content: DRAFTS.Checklist, approved: true,
    overrides: { items: [{ text: 'Update the changelog', done: true }, { text: 'Tag the build', done: true }, { text: 'Notify the whole team', done: false }] } }]);
  assert.deepEqual(c.content, DRAFTS.Checklist, 'the card\'s own content is not written to');
  assert.equal(body.querySelector('.outcome').textContent, 'done on this Mac');
  assert.ok(body.querySelector('.confirm').disabled && body.querySelector('.reject').disabled, 'decided and recorded: not decided twice');

  body = await shown(ui, card('CalendarEvent'), { compact: true });
  cell(body, 'location').value = 'Room 5';
  cell(body, 'attendees').value = 'giulia@campus.example, mirna@campus.example';
  cell(body, 'all_day').checked = true;
  cell(body, 'url').value = 'https://campus.example/rg';
  await press(body.querySelector('.confirm'));
  assert.deepEqual([sent().length, sent()[0].candidateId, sent()[0].revision], [1, 'c-CalendarEvent', 3]);
  assert.deepEqual(sent()[0].overrides, { all_day: true, location: 'Room 5', attendees: ['giulia@campus.example', 'mirna@campus.example'], url: 'https://campus.example/rg' });
});

test('a field emptied becomes null, and one that reads as it was drawn is not an edit', async () => {
  let body = await shown(ui, card('Note'));
  cell(body, 'body').value = '';
  cell(body, 'folder').value = '   ';
  await press(body.querySelector('.confirm'));
  assert.deepEqual(sent()[0].overrides, { body: null }, 'an empty field left empty is not an edit');
  // a value the table cannot draw exactly (spaces at its ends, an empty list where nothing was) stays what it was
  body = await shown(ui, card('Note', { content: { title: ' ELIZA ', body: 'keywords and transforms', folder: '' } }));
  await press(body.querySelector('.confirm'));
  assert.deepEqual(sent()[0].overrides, {});
});

test('a rejection goes through the same decision path, and a refusal leaves the draft to be put right', async () => {
  let body = await shown(ui, card('EmailDraft'));
  await press(body.querySelector('.reject'));
  assert.deepEqual(sent(), [{ proposalId: 'p-EmailDraft', candidateId: 'c-EmailDraft', revision: 3, component: 'EmailDraft', content: DRAFTS.EmailDraft, overrides: {}, approved: false }]);
  assert.equal(body.querySelector('.outcome').textContent, 'recorded: rejected');

  // refused before anything was recorded: the reason is shown and both buttons work again
  refuse = { error: 'a recipient address is needed' };
  body = await shown(ui, card('EmailDraft', { content: { ...DRAFTS.EmailDraft, to: [] } }));
  await press(body.querySelector('.confirm'));
  assert.equal(body.querySelector('.outcome').textContent, 'a recipient address is needed');
  assert.ok(!body.querySelector('.confirm').disabled && !body.querySelector('.reject').disabled);
  refuse = null;
  cell(body, 'to').value = 'mirna@campus.example';
  await press(body.querySelector('.confirm'));
  assert.deepEqual([sent().length, sent()[1].overrides, sent()[1].approved], [2, { to: ['mirna@campus.example'] }, true]);
});

test('the page hears of a decision made in the table as it does of one made in the card', async () => {
  const heard = [];
  const body = await shown(ui, card('Note'), { onDeciding: (d) => heard.push(['deciding', d.approved]), onDecided: (d) => heard.push(['decided', d.approved, d.result.confirm.outcome.outcome]) });
  await press(body.querySelector('.confirm'));
  assert.deepEqual(heard, [['deciding', true], ['decided', true, 'approved']]);
});

test('an answer is not a table: it is exactly the card', async () => {
  const answer = { id: 'a-1', kind: 'recall_card', candidate_id: 'c-a', revision: 1, text: 'speech is 39 bps, and reading is around 65 bps', source_summary: 'the lecture, 10:42' };
  for (const [where, opts] of PLACES) {
    const body = await shown(ui, answer, opts);
    assert.equal(body.querySelector('table'), null, where);
    assert.equal(body.innerHTML, (await shown(plain, answer, opts)).innerHTML, where);
  }
});
