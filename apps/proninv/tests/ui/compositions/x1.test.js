// Composition X1 = C1 x P1 x A1, the app's half (SCENARIOS.md: "a checklist
// prepared outside the window is held, released when it opens, edited in the
// table and saved once"). The assistant's half held the checklist and released
// it (services/assistant/validation/compositions/test_x1_checklist_window_table.py);
// the card rendered here is the JSON it answered with at the release
// (joined/x1.released.json), with the description of the same run.
//
// Here: the released card is shown by the table view, an item is edited, the
// approval goes through the view's `decide`, and what the page sends becomes
// the POST /confirm body the assistant's test posts (joined/x1.confirm.json:
// written with X_JOIN_WRITE=1, otherwise compared, so a stale file fails).
//
// The extensions are as they are: ui/adapters/table_view.js, spoken_answers.js
// and source_linked_answer.js, loaded in the order ui/adapters/index.js lists
// them, then in every other order.
//
// Run (from apps/proninv): node --test tests/ui/compositions/x1.test.js
const test = require('node:test');
const assert = require('node:assert/strict');
const { WRITE, readJoined, writeJoined, confirmBody, thePage, listedViews, cardUI, shown, press, orders } = require('./joined.js');

const released = readJoined('x1.released.json');
const card = released.card;
const state = thePage(released.capabilities);
const LISTED = listedViews();
const cells = (body) => body.querySelectorAll('[data-path]');
const cell = (body, ...at) => cells(body).find((i) => i.dataset.path === JSON.stringify(at));
// The edit: the first item ticked, the second reworded.
const EDITED_ITEMS = [{ text: 'Update the changelog', done: true }, { text: 'Tag the build as v2.1', done: false }, { text: 'Notify the team', done: false }];
async function editAndApprove(ui, opts) {
  const body = await shown(ui, released, opts);
  cell(body, 'items', 0, 'done').checked = true;
  cell(body, 'items', 1, 'text').value = 'Tag the build as v2.1';
  await press(body.querySelector('.confirm'));
  return body;
}

test('the card the assistant released is a checklist nobody decided yet, and the page lists the three views', () => {
  assert.deepEqual([card.kind, card.component, card.skill, card.revision], ['action_proposal', 'Checklist', 'checklist', 1]);
  assert.equal(card.content.items.length, 3);
  assert.ok(released.capabilities.capabilities.some((c) => c.component === 'Checklist'), 'the description of the same run names the checklist');
  assert.deepEqual(LISTED, ['table_view.js', 'spoken_answers.js', 'source_linked_answer.js']);
});

test('the released checklist is shown by the table view, a row for every value, and showing it decides nothing', async () => {
  state.fresh();
  const ui = cardUI(LISTED);
  assert.deepEqual(ui.views.names(), ['table', 'spoken', 'source_linked_answer']);
  for (const [where, opts] of [['the window', {}], ['the notification', { compact: true }]]) {
    const body = await shown(ui, released, opts);
    assert.ok(body.querySelector('table.ptable') && !body.querySelector('details'), `${where}: the table, not the card's form`);
    assert.deepEqual(body.querySelectorAll('tbody th').map((th) => th.textContent),
      ['Title', 'Items 1 · Item', 'Items 1 · Done', 'Items 2 · Item', 'Items 2 · Done', 'Items 3 · Item', 'Items 3 · Done'], where);
    assert.equal(cell(body, 'title').value, card.content.title, where);
    card.content.items.forEach((item, i) => {
      assert.equal(cell(body, 'items', i, 'text').value, item.text, where);
      assert.equal(cell(body, 'items', i, 'done').checked, item.done, where);
    });
    assert.equal(body.querySelector('.confirm').textContent, 'Save to Reminders', `${where}: the capability's own word on the button`);
    assert.ok(!/recall|action/i.test(body.textContent), `${where}: the card's kind is never on screen`);
  }
  assert.deepEqual(state.asked('execute'), [], 'shown twice, decided by nobody');
  assert.deepEqual(state.asked('log_line'), [], 'and no view failed');
});

test('an item edited in the table and approved through the view reaches POST /confirm with the candidate id and the revision', async () => {
  state.fresh();
  const body = await editAndApprove(cardUI(LISTED), {});
  const sent = state.asked('execute');
  assert.equal(sent.length, 1, 'one decision');
  assert.deepEqual(sent[0], { proposalId: card.id, candidateId: card.candidate_id, revision: card.revision, component: 'Checklist', content: card.content, approved: true,
    overrides: { items: EDITED_ITEMS } });
  assert.ok(body.querySelector('.confirm').disabled && body.querySelector('.reject').disabled, 'decided: the table offers no second decision');

  const made = confirmBody(sent[0]);
  assert.deepEqual(made, { proposal_id: card.id, approved: true, candidate_id: card.candidate_id, revision: card.revision,
    edited_content: { title: card.content.title, items: EDITED_ITEMS } });
  const joined = { written_by: 'apps/proninv/tests/ui/compositions/x1.test.js (X_JOIN_WRITE=1)',
    how: 'the page\'s `execute` call after an edit in the table view, as src/press.rs makes the POST /confirm body of it (mirrored in tests/ui/compositions/joined.js; the Rust is not run)',
    body: made };
  if (WRITE) writeJoined('x1.confirm.json', joined);
  assert.deepEqual(readJoined('x1.confirm.json'), joined, 'the body the assistant\'s test posts is the one this page makes (stale: run services/assistant/validation/compositions/join.sh)');
});

test('whichever order the three views are listed in, the checklist is the table, is announced once, and is decided once with the same body', async () => {
  const expected = readJoined('x1.confirm.json').body;
  for (const order of orders(LISTED)) {
    state.fresh();
    const ui = cardUI(order);
    const body = await editAndApprove(ui, { compact: true });
    assert.ok(body.querySelector('table.ptable'), `${order}: the table`);
    assert.deepEqual(state.asked('execute').map(confirmBody), [expected], `${order}: one decision, the same body`);
    await shown(ui, released, {});
    assert.deepEqual(state.said, ['A draft is ready to review on screen.'], `${order}: the voice announces the draft once and says none of it`);
    assert.deepEqual(state.asked('log_line'), [], `${order}: no view failed`);
  }
});

test('a rejection in the table goes the same way and carries no content', async () => {
  state.fresh();
  const body = await shown(cardUI(LISTED), released, {});
  await press(body.querySelector('.reject'));
  assert.deepEqual(state.asked('execute').map(confirmBody), [{ proposal_id: card.id, approved: false, edited_content: null, candidate_id: card.candidate_id, revision: card.revision }]);
});
