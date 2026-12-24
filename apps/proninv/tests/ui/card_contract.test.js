// The presentation contract on the app's side (ui/card.js, 2026-11-15): the
// card knows no component by name. What is pinned here is what that buys --
// a component nobody described is still shown; one described after the page
// loaded is asked for; a capability with a nested list (described in this
// file, as the assistant would) is shown, edited and collected; and a view
// (defined in this file, as a file in ui/adapters/ would) shows the card,
// decides through the card's own path, and is contained when it throws.
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('./dom.js');

// What the assistant answers on GET /capabilities, as this test changes it.
const CHECKLIST = { name: 'checklist', component: 'Checklist', description: 'A checklist.', confirm: 'Add to Reminders', head: ['title', 'items'], when: null, fields: [
  { key: 'title', label: 'Title', kind: 'text' },
  { key: 'items', label: 'Items', kind: 'items', fields: [{ key: 'text', label: 'Text', kind: 'text' }, { key: 'done', label: 'Done', kind: 'bool' }] }] };
let described = { capabilities: [], cards: { recall_card: { decides: false }, action_proposal: { decides: true } } };
const calls = [];
const asked = (cmd) => calls.filter(([c]) => c === cmd);
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  calls.push([cmd, args]);
  if (cmd === 'capabilities') return JSON.parse(JSON.stringify(described));
  if (cmd === 'needed') return [];
  if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: args.approved ? { executed: true, summary: 'done on this Mac' } : null, error: null };
  return {};
} } } };
require('../../ui/card.js');
const { CardUI } = global.window;
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };
const proposal = (id, component, content) => ({ id, kind: 'action_proposal', candidate_id: `c-${id}`, revision: 2, component, content, placeholders: [] });
// The card's own lines, above the form.
const summary = (body) => body.querySelectorAll('.field').filter((f) => !f.closest('.decide')).map((f) => f.textContent);
async function shown(card, opts) {
  const { body, el } = page();
  CardUI.render(el, { card }, opts || {});
  await settle();
  return body;
}

test('a component nobody described is shown as plain text fields, and asked about once', async () => {
  await CardUI.ready();
  const before = asked('capabilities').length;
  const card = proposal('u1', 'Receipt', { shop: 'Esselunga', total: '12.40', paid: true, tags: ['food', 'home'] });
  const body = await shown(card);
  assert.equal(asked('capabilities').length, before + 1, 'the description was asked again for the unknown component');
  // the summary: every filled field under its own key
  assert.deepEqual(summary(body), ['shopEsselunga', 'total12.40', 'paidyes', 'tagsfood, home']);
  // the form: a text input per field (a flag and a list by their values), and the plain button
  assert.deepEqual(body.querySelectorAll('[data-field]').map((i) => [i.dataset.field, i.dataset.kind]), [['shop', 'text'], ['total', 'text'], ['paid', 'bool'], ['tags', 'list']]);
  assert.equal(body.querySelector('.confirm').textContent, 'Confirm');
  // the banner: the first two fields lead, "Confirm" on the button
  const banner = await shown(card, { compact: true });
  assert.deepEqual(banner.querySelectorAll('.field').map((f) => f.dataset.k), ['shop', 'total']);
  assert.equal(banner.querySelector('.confirm').textContent, 'Confirm');
  assert.equal(asked('capabilities').length, before + 1, 'and not asked again for the same component');
  // it is decided like any card
  await body.querySelector('.confirm').onclick();
  assert.deepEqual(asked('execute').pop()[1], { proposalId: 'u1', candidateId: 'c-u1', revision: 2, component: 'Receipt', content: card.content, overrides: {}, approved: true });
});

test('a capability registered after the page loaded is described when its first card arrives', async () => {
  described = { ...described, capabilities: [CHECKLIST] };
  const card = proposal('k1', 'Checklist', { title: 'Release', items: [{ text: 'Update the changelog', done: true }, { text: 'Tag the "2.1" build', done: false }] });
  const banner = await shown(card, { compact: true });
  assert.deepEqual(banner.querySelectorAll('.field').map((f) => f.textContent), ['TitleRelease', 'ItemsUpdate the changelog (done), Tag the "2.1" build']);
  assert.equal(banner.querySelector('.confirm').textContent, 'Add to Reminders', 'the button says what the capability says it does');
});

test('a nested list is shown, edited, shortened, extended and collected', async () => {
  const content = { title: 'Release', items: [{ text: 'Update the changelog', done: true }, { text: 'Tag the "2.1" build', done: false }, { text: 'Notify the team', done: false }] };
  const card = proposal('k2', 'Checklist', content);
  const body = await shown(card);
  assert.deepEqual(summary(body), ['TitleRelease', 'ItemsUpdate the changelog (done), Tag the "2.1" build, Notify the team']);
  const list = body.querySelector('[data-field="items"]');
  assert.equal(list.dataset.kind, 'items');
  const rows = () => list.querySelectorAll('.item');
  assert.deepEqual(rows().map((r) => [r.querySelector('[data-item="text"]').value, r.querySelector('[data-item="done"]').checked]),
    [['Update the changelog', true], ['Tag the "2.1" build', false], ['Notify the team', false]], 'one row per item, quotes intact');
  assert.ok(!body.innerHTML.includes('[object Object]'));

  // untouched: approved, nothing travels as an edit
  await body.querySelector('.confirm').onclick();
  assert.deepEqual(asked('execute').pop()[1].overrides, {});

  // tick the second, reword the third, take the first out, add a fourth and an empty fifth
  const again = await shown(card);
  const items = again.querySelector('[data-field="items"]');
  const row = (i) => items.querySelectorAll('.item')[i];
  row(1).querySelector('[data-item="done"]').checked = true;
  row(2).querySelector('[data-item="text"]').value = 'Notify the whole team';
  row(0).querySelector('.del').onclick();
  items.querySelector('.add').onclick();
  row(2).querySelector('[data-item="text"]').value = 'Close the milestone';
  items.querySelector('.add').onclick();
  assert.equal(items.querySelectorAll('.item').length, 4);
  row(3).querySelector('.del').onclick();
  items.querySelector('.add').onclick();
  await again.querySelector('.confirm').onclick();
  const sent = asked('execute').pop()[1];
  assert.deepEqual(sent.overrides, { items: [{ text: 'Tag the "2.1" build', done: true }, { text: 'Notify the whole team', done: false }, { text: 'Close the milestone', done: false }] }, 'the empty row is left out');
  assert.deepEqual([sent.candidateId, sent.revision, sent.approved], ['c-k2', 2, true]);
  assert.deepEqual(content.items.length, 3, 'the card itself is not edited');
});

test('a nested list nobody described takes its fields from the first item', async () => {
  const body = await shown(proposal('u2', 'Packing', { items: [{ what: 'tent', packed: false }, { what: 'stove', packed: true }] }));
  const rows = body.querySelectorAll('[data-field="items"] .item');
  assert.deepEqual(rows.map((r) => r.querySelectorAll('[data-item]').map((i) => [i.dataset.item, i.dataset.kind])), [[['what', 'text'], ['packed', 'bool']], [['what', 'text'], ['packed', 'bool']]]);
  rows[0].querySelector('[data-item="packed"]').checked = true;
  await body.querySelector('.confirm').onclick();
  assert.deepEqual(asked('execute').pop()[1].overrides, { items: [{ what: 'tent', packed: true }, { what: 'stove', packed: true }] });
});

test('a view registers, is handed the contract, shows the card and decides through the card\'s own path', async () => {
  const seen = [];
  CardUI.views.register({
    name: 'rows',
    applies: (ctx) => String(ctx.card.id).startsWith('v'),
    render(el, ctx) {
      seen.push(ctx);
      el.innerHTML = `<table class="rows-view">${ctx.capability.fields.map((f) => `<tr><th>${f.label}</th><td>${CardUI.esc(ctx.card.content[f.key])}</td></tr>`).join('')}</table><button class="approve">${ctx.capability.confirm}</button>`;
      el.querySelector('.approve').onclick = () => ctx.decide(ctx.card, { title: 'Release 2.1' }, true);
    },
  });
  assert.deepEqual(CardUI.views.names(), ['rows']);
  const card = proposal('v1', 'Checklist', { title: 'Release', items: [] });
  const decided = [];
  const body = await shown(card, { onDeciding: (d) => decided.push(['deciding', d.approved]), onDecided: (d) => decided.push(['decided', d.approved, (d.result.outcome || {}).summary]) });
  assert.equal(body.querySelector('.ucard'), null, 'the view shows the card, not the default card');
  assert.deepEqual(body.querySelectorAll('th').map((x) => x.textContent), ['Title', 'Items']);
  const ctx = seen[0];
  assert.deepEqual(Object.keys(ctx).sort(), ['capabilities', 'capability', 'card', 'compact', 'decide', 'layout']);
  assert.equal(ctx.capability.component, 'Checklist');
  assert.deepEqual(ctx.capabilities.capabilities.map((c) => c.component), ['Checklist']);
  assert.equal(ctx.compact, false);

  // the same decision path: the same command with the card's candidate and revision, the page's own hooks, the result back
  const before = asked('execute').length;
  const result = await body.querySelector('.approve').onclick();
  assert.equal(asked('execute').length, before + 1);
  assert.deepEqual(asked('execute').pop()[1], { proposalId: 'v1', candidateId: 'c-v1', revision: 2, component: 'Checklist', content: card.content, overrides: { title: 'Release 2.1' }, approved: true });
  assert.deepEqual(decided, [['deciding', true], ['decided', true, 'done on this Mac']]);
  assert.equal(result.outcome.summary, 'done on this Mac');
  // a refusal comes back the way the card gets it
  const refused = await ctx.decide({ ...card, id: 'v-refused' }, {}, false);
  assert.equal(refused.confirm.outcome.outcome, 'rejected');
  assert.deepEqual(decided.slice(2), [['deciding', false], ['decided', false, undefined]]);

  // a card the view does not apply to is the default card
  const other = await shown(proposal('k3', 'Checklist', { title: 'Release', items: [] }));
  assert.ok(other.querySelector('.ucard'));
});

test('a view that throws is contained: the default card is shown and the failure is logged once', async () => {
  const card = proposal('k4', 'Checklist', { title: 'Release', items: [{ text: 'Tag the build', done: false }] });
  const plain = (await shown(card)).innerHTML;
  CardUI.views.register({ name: 'broken', applies: (ctx) => ctx.card.id === 'k4', render(el) { el.innerHTML = '<p>half a view</p>'; throw new Error('no such field'); } });
  const before = asked('log_line').length;
  const first = await shown(card);
  assert.equal(first.innerHTML, plain, 'exactly the default card, nothing of the view left');
  const second = await shown(card, { compact: true });
  assert.ok(second.querySelector('.ucard.compact'));
  const lines = asked('log_line').slice(before).map(([, a]) => a.line);
  assert.equal(lines.length, 1, 'logged once, not at every card');
  assert.match(lines[0], /^view broken failed, the card is shown instead: Error: no such field/);
  // and the card it fell back to still decides
  await first.querySelector('.confirm').onclick();
  assert.equal(asked('execute').pop()[1].proposalId, 'k4');
  assert.throws(() => CardUI.views.register({ name: 'nothing' }), /a view is/);
});
