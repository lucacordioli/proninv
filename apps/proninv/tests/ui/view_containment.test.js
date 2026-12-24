// What the card guarantees whatever a view does (ui/card.js, 2026-11-15, the
// last step before the core is frozen). card_contract.test.js pins a view that
// throws while it renders; here: a view that fails LATER (its `render` returns
// a promise that is rejected) falls back to the default card and is logged
// once, a late failure never replaces a newer card, and a page's own button
// (the banner's Close) decides through the same path, with the candidate and
// revision. The views here are test doubles, not features.
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('./dom.js');

const calls = [];
const asked = (cmd) => calls.filter(([c]) => c === cmd).map(([, a]) => a);
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  calls.push([cmd, args]);
  if (cmd === 'capabilities') return { capabilities: [], cards: { recall_card: { decides: false }, action_proposal: { decides: true } } };
  if (cmd === 'needed') return [];
  if (cmd === 'execute') return { confirm: { outcome: { outcome: args.approved ? 'approved' : 'rejected' } }, outcome: null, error: null };
  return {};
} } } };
require('../../ui/card.js');
const { CardUI } = global.window;
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };
const proposal = (id) => ({ id, kind: 'action_proposal', candidate_id: `c-${id}`, revision: 4, component: 'Receipt', content: { shop: 'Esselunga', total: '12.40' }, placeholders: [] });

test('a view whose render is rejected later falls back to the default card, logged once', async () => {
  await CardUI.ready();
  const { body: plainBody, el: plainEl } = page();
  CardUI.render(plainEl, { card: proposal('late-1') }, {});
  await settle();
  const plain = plainBody.innerHTML;

  CardUI.views.register({ name: 'late', applies: (ctx) => String(ctx.card.id).startsWith('late'), render: async (el) => { el.innerHTML = '<p>half a view</p>'; await null; throw new Error('the data never came'); } });
  const before = asked('log_line').length;
  const { body, el } = page();
  CardUI.render(el, { card: proposal('late-1') }, {});
  await settle();
  assert.equal(body.innerHTML, plain, 'exactly the default card, nothing of the view left');
  const again = page();
  CardUI.render(again.el, { card: proposal('late-1') }, { compact: true });
  await settle();
  assert.ok(again.body.querySelector('.ucard.compact'));
  const lines = asked('log_line').slice(before).map((a) => a.line);
  assert.equal(lines.length, 1, 'logged once, not at every card');
  assert.match(lines[0], /^view late failed, the card is shown instead: Error: the data never came/);
  // and the card it fell back to still decides, as the card it is
  await body.querySelector('.confirm').onclick();
  const sent = asked('execute').pop();
  assert.deepEqual([sent.proposalId, sent.candidateId, sent.revision, sent.approved], ['late-1', 'c-late-1', 4, true]);
});

test('a view that fails later falls back to the next view that applies', async () => {
  CardUI.views.register({ name: 'second', applies: (ctx) => ctx.card.id === 'late-2', render: (el) => { el.innerHTML = '<p class="second">the second view</p>'; } });
  const { body, el } = page();
  CardUI.render(el, { card: proposal('late-2') }, {});
  await settle();
  assert.ok(body.querySelector('.second') && !body.querySelector('.ucard'));
});

test('a late failure does not replace a card shown since', async () => {
  let fail;
  CardUI.views.register({ name: 'slow', applies: (ctx) => ctx.card.id === 'slow-1', render: (el) => { el.innerHTML = '<p>slow</p>'; return new Promise((_, reject) => { fail = reject; }); } });
  const { body, el } = page();
  CardUI.render(el, { card: proposal('slow-1') }, {});
  await settle();
  CardUI.render(el, { card: proposal('newer') }, {});
  await settle();
  const newer = body.innerHTML;
  fail(new Error('too late'));
  await settle();
  assert.equal(body.innerHTML, newer, 'the newer card stays');
  assert.ok(newer.includes('Esselunga') && !newer.includes('slow'));
});

test('a page\'s own button decides through the same path, with the candidate and revision', async () => {
  const before = asked('execute').length;
  const result = await CardUI.decide(proposal('close-1'), {}, false);
  assert.equal(asked('execute').length, before + 1);
  assert.deepEqual(asked('execute').pop(), { proposalId: 'close-1', candidateId: 'c-close-1', revision: 4, component: 'Receipt', content: { shop: 'Esselunga', total: '12.40' }, overrides: {}, approved: false });
  assert.equal(result.confirm.outcome.outcome, 'rejected');
});
