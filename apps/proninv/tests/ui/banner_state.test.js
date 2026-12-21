// The banner's decision, without a DOM (see ui/banner_state.js).
const test = require('node:test');
const assert = require('node:assert/strict');
const { plan, anyLive } = require('../../ui/banner_state.js');

const q = (recall, action) => ({ recall: { live: recall, layout: recall ? { l: 1 } : null }, action: { live: action, layout: null } });

test('one banner per live path, recall first, keyed by kind and id', () => {
  const { want, held } = plan(q({ id: 7 }, { id: 'p1' }), { suppressed: new Set() });
  assert.deepEqual(want.map((w) => w.key), ['recall:7', 'action:p1']);
  assert.deepEqual([...held], ['recall:7', 'action:p1']);
  assert.equal(want[0].layout.l, 1, 'the layout travels with the card');
  assert.equal(want[1].layout, null);
});

test('a dismissed key is held by the queue but not wanted on screen', () => {
  const suppressed = new Set(['recall:7']);
  const { want, held } = plan(q({ id: 7 }, null), { suppressed });
  assert.deepEqual(want, []);
  assert.ok(held.has('recall:7'), 'still the queue\'s until /queue catches up');
  assert.ok(suppressed.has('recall:7'), 'and still remembered while it is');
});

test('once the queue lets a key go it is forgotten, so the set cannot grow forever', () => {
  const suppressed = new Set(['recall:7', 'action:old', 'notice:x']);
  plan(q(null, { id: 'p2' }), { suppressed });
  assert.deepEqual([...suppressed], [], 'none of them is held any more');
});

test('a notice is wanted only when no card is live', () => {
  const withCard = plan(q({ id: 7 }, null), { suppressed: new Set(), notice: 'nothing to recall' });
  assert.deepEqual(withCard.want.map((w) => w.key), ['recall:7']);
  const alone = plan(q(null, null), { suppressed: new Set(), notice: 'nothing to recall' });
  assert.deepEqual(alone.want, [{ key: 'notice:nothing to recall', notice: 'nothing to recall' }]);
  assert.ok(alone.held.has('notice:nothing to recall'));
});

test('quiet shows nothing and holds nothing, but does not forget a dismissal by itself', () => {
  const suppressed = new Set(['recall:7']);
  const { want, held } = plan(q({ id: 7 }, null), { suppressed, quiet: true, notice: 'x' });
  assert.deepEqual(want, []);
  assert.equal(held.size, 0);
  // the pruning rule is "not held" -- under quiet nothing is held, so the
  // dismissal is dropped; when quiet ends and the card is still live it is
  // shown again, which is the documented behaviour of the quiet rule (the
  // items stay in the assistant's queue until their own expiry).
  assert.equal(suppressed.size, 0);
});

test('anyLive says whether the app must be asked for a notice', () => {
  assert.equal(anyLive(q(null, null)), false);
  assert.equal(anyLive(q(null, { id: 1 })), true);
  assert.equal(anyLive(undefined), false);
});

// --- a press in flight (2026-09-27) ---------------------------------------

test('pressing with nothing up wants the one quiet row, with its phase', () => {
  const { want, held } = plan(q(null, null), { suppressed: new Set(), pressing: true, phase: 'listening' });
  assert.deepEqual(want, [{ key: 'pressing', pressing: true, phase: 'listening' }]);
  assert.deepEqual([...held], [], 'the queue holds nothing');
});

test('pressing with a card up marks the card pending instead of adding a row', () => {
  const { want } = plan(q({ id: 7 }, null), { suppressed: new Set(), pressing: true, phase: 'thinking' });
  assert.deepEqual(want.map((w) => w.key), ['recall:7']);
  assert.equal(want[0].pending, true);
});

test('the pressing row beats a notice, and quiet beats both', () => {
  const both = plan(q(null, null), { suppressed: new Set(), pressing: true, notice: 'nothing was said' });
  assert.deepEqual(both.want.map((w) => w.key), ['pressing']);
  const quiet = plan(q(null, null), { suppressed: new Set(), pressing: true, quiet: true });
  assert.deepEqual(quiet.want, []);
});

test('a card is not pending once the press has ended', () => {
  const { want } = plan(q({ id: 7 }, null), { suppressed: new Set(), pressing: false });
  assert.equal(want[0].pending, false);
  assert.ok(!want.some((w) => w.pressing), 'no row either');
});

test('a Regenerate whose card left the queue keeps that card up, dimmed, not the skeleton', () => {
  const held = [{ key: 'action:7', kind: 'action', live: { id: 7 }, layout: null, pending: false }];
  const { want } = plan(q(null, null), { suppressed: new Set(), pressing: true, phase: 'thinking', hold: held });
  assert.deepEqual(want.map((w) => w.key), ['action:7']);
  assert.equal(want[0].pending, true);
  assert.ok(!want.some((w) => w.pressing), 'no first-press skeleton');
  const closed = plan(q(null, null), { suppressed: new Set(['action:7']), pressing: true, hold: held });
  assert.deepEqual(closed.want.map((w) => w.key), ['pressing'], 'a card the person closed is not held');
  const done = plan(q({ id: 8 }, null), { suppressed: new Set(), pressing: false, hold: held });
  assert.deepEqual(done.want.map((w) => w.key), ['recall:8'], 'the answer takes its place');
});

test('a failed decision is shown even while its dismissed card lingers in the queue', () => {
  const { want } = plan(q(null, { id: 9 }), { suppressed: new Set(['action:9']), alert: 'Calendar is not allowed' });
  assert.deepEqual(want.map((w) => w.key), ['notice:Calendar is not allowed']);
  const closed = plan(q(null, null), { suppressed: new Set(['notice:Calendar is not allowed']), alert: 'Calendar is not allowed' });
  assert.deepEqual(closed.want, [], 'closed is closed');
});

