// Scenario C1, Checklist, on the app's side: the card (ui/card.js) shows,
// edits and collects a checklist from the description the assistant serves
// (GET /capabilities), with no line of the card written for it.
//
// The description is the real one: checklist.capabilities.json beside this
// file is what the route answers with the extension loaded, written by
//   cd services/assistant && COMPOSE_PROJECT_NAME=val docker compose run --rm -T \
//     -e ASSISTANT_EXTENSIONS=extensions.checklist assistant-test \
//     python scripts/export-capabilities.py > ../../apps/proninv/tests/ui/adapters/checklist.capabilities.json
//
// Run (from apps/proninv): node --test tests/ui/adapters/checklist.test.js
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('../dom.js');

const described = JSON.parse(fs.readFileSync(path.join(__dirname, 'checklist.capabilities.json'), 'utf8'));
const calls = [];
const asked = (cmd) => calls.filter(([c]) => c === cmd);
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  calls.push([cmd, args]);
  if (cmd === 'capabilities') return JSON.parse(JSON.stringify(described));
  if (cmd === 'needed') return [];
  if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: '3 reminders saved in Reminders: 3 in Release' } : null, error: null };
  return {};
} } } };
require('../../../ui/card.js');
const { CardUI } = global.window;
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };

const ITEMS = [{ text: 'Update the changelog', done: true }, { text: 'Tag the "2.1" build', done: false }, { text: 'Notify the team', done: false }];
// The card as POST /press answers it (validation/extensions/test_c1_checklist.py).
const CARD = { id: 'p1', kind: 'action_proposal', candidate_id: 'c1', revision: 1, skill: 'checklist', component: 'Checklist', placeholders: [], content: { title: 'Release', items: ITEMS } };
async function shown(card, opts) {
  const { body, el } = page();
  CardUI.render(el, { card }, opts || {});
  await settle();
  return body;
}
const rows = (body) => body.querySelectorAll('[data-field="items"] .item');

test('the description is the registry\'s own, and the card has no line about a checklist', () => {
  const mine = described.capabilities.find((c) => c.component === 'Checklist');
  assert.equal(mine.name, 'checklist');
  assert.deepEqual(mine.fields.find((f) => f.key === 'items'), { key: 'items', label: 'Items', kind: 'items', fields: [{ key: 'text', label: 'Item', kind: 'text' }, { key: 'done', label: 'Done', kind: 'bool' }] });
  const card = fs.readFileSync(path.join(__dirname, '..', '..', '..', 'ui', 'card.js'), 'utf8');
  assert.ok(!/checklist|reminders/i.test(card), 'ui/card.js names neither the capability nor where it saves');
});

test('the window shows the title and the items, and its form has one row per item: a text and a tick box', async () => {
  await CardUI.ready();
  const body = await shown(CARD);
  const summary = body.querySelectorAll('.field').filter((f) => !f.closest('.decide')).map((f) => f.textContent);
  assert.deepEqual(summary, ['TitleRelease', 'ItemsUpdate the changelog (done), Tag the "2.1" build, Notify the team']);
  assert.ok(!body.innerHTML.includes('[object Object]'));
  const list = body.querySelector('[data-field="items"]');
  assert.equal(list.dataset.kind, 'items');
  assert.deepEqual(rows(body).map((r) => r.querySelectorAll('[data-item]').map((i) => [i.dataset.item, i.dataset.kind])),
    [[['text', 'text'], ['done', 'bool']], [['text', 'text'], ['done', 'bool']], [['text', 'text'], ['done', 'bool']]], 'the fields of a row are the hint\'s, in its order');
  assert.deepEqual(rows(body).map((r) => [r.querySelector('[data-item="text"]').value, r.querySelector('[data-item="done"]').checked]),
    [['Update the changelog', true], ['Tag the "2.1" build', false], ['Notify the team', false]], 'a quote in an item cannot end the attribute');
  assert.equal(rows(body)[0].querySelector('[data-item="text"]').getAttribute('placeholder'), 'Item', 'the label the capability gave the nested field');
  assert.ok(!body.innerHTML.includes('comma separated'), 'never the comma-separated input of a list of strings');
});

test('the notification leads with the title and the items, and its button says where they go', async () => {
  const banner = await shown(CARD, { compact: true });
  assert.deepEqual(banner.querySelectorAll('.field').map((f) => f.textContent), ['TitleRelease', 'ItemsUpdate the changelog (done), Tag the "2.1" build, Notify the team']);
  assert.equal(banner.querySelector('.confirm').textContent, 'Save to Reminders');
  await banner.querySelector('.confirm').onclick();
  assert.deepEqual(asked('execute').pop()[1], { proposalId: 'p1', candidateId: 'c1', revision: 1, component: 'Checklist', content: CARD.content, overrides: {}, approved: true });
});

test('an untouched checklist is approved as it stands: nothing travels as an edit', async () => {
  const body = await shown(CARD);
  await body.querySelector('.confirm').onclick();
  const sent = asked('execute').pop()[1];
  assert.deepEqual(sent.overrides, {});
  assert.deepEqual([sent.component, sent.candidateId, sent.revision, sent.approved], ['Checklist', 'c1', 1, true]);
  assert.deepEqual(sent.content.items, ITEMS);
});

test('items are ticked, reworded, taken out and added, and the approval carries exactly the rows left', async () => {
  const body = await shown(CARD);
  const list = body.querySelector('[data-field="items"]');
  const row = (i) => list.querySelectorAll('.item')[i];
  row(1).querySelector('[data-item="done"]').checked = true;                         // tick the second
  row(2).querySelector('[data-item="text"]').value = 'Notify the whole team';        // reword the third
  row(0).querySelector('.del').onclick();                                            // take the first out
  list.querySelector('.add').onclick();                                              // add one
  row(2).querySelector('[data-item="text"]').value = 'Close the milestone';
  list.querySelector('.add').onclick();                                              // and one left empty
  await body.querySelector('.confirm').onclick();
  const sent = asked('execute').pop()[1];
  assert.deepEqual(sent.overrides, { items: [{ text: 'Tag the "2.1" build', done: true }, { text: 'Notify the whole team', done: false }, { text: 'Close the milestone', done: false }] }, 'in order, the empty row left out');
  assert.equal(sent.approved, true);
  assert.equal(CARD.content.items.length, 3, 'the card itself is not edited');
});

test('a rejection goes through the same decision, with the candidate and the revision', async () => {
  const body = await shown(CARD);
  await body.querySelector('.reject').onclick();
  const sent = asked('execute').pop()[1];
  assert.deepEqual([sent.proposalId, sent.candidateId, sent.revision, sent.approved], ['p1', 'c1', 1, false]);
});
