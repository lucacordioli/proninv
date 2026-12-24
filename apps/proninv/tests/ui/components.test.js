// The pure helpers of ui/components.js, run with `node --test tests/ui`
// (see scripts/check-ui.sh). No DOM: only what a repaint decides with.
const test = require('node:test');
const assert = require('node:assert/strict');
const UI = require('../../ui/components.js');

test('optionsSig changes only when the option list changes', () => {
  const a = [{ id: 'x', label: 'X' }, { id: 'y', label: 'Y', available: false, reason: 'no key' }];
  const same = [{ id: 'x', label: 'X' }, { id: 'y', label: 'Y', available: false, reason: 'no key' }];
  assert.equal(UI.optionsSig(a), UI.optionsSig(same));
  assert.notEqual(UI.optionsSig(a), UI.optionsSig(a.slice(0, 1)));
  assert.notEqual(UI.optionsSig(a), UI.optionsSig(a, { none: 'none' }));
  assert.notEqual(UI.optionsSig(a), UI.optionsSig([{ id: 'x', label: 'X' }, { id: 'y', label: 'Y' }]), 'availability is part of the list');
});

test('mergeSettings keeps the object, merges sections, skips pending ones', () => {
  const local = { capture: { screen: true, audio_mic: false }, ui: { theme: 'light', show_json: false }, memory: { writing: false, retention_days: 30 } };
  const server = { capture: { screen: false, audio_mic: false }, ui: { theme: 'dark', show_json: false }, memory: { writing: true, retention_days: 30 } };
  const ref = local;
  const changed = UI.mergeSettings(local, server, new Set(['capture']));
  assert.equal(changed, true);
  assert.equal(local, ref, 'same identity');
  assert.equal(local.capture.screen, true, 'a section with a write in flight is left alone');
  assert.equal(local.ui.theme, 'dark');
  assert.equal(local.memory.writing, true);
  assert.equal(UI.mergeSettings(local, server, new Set(['capture'])), false, 'a second merge changes nothing');
  assert.equal(UI.mergeSettings(local, server, new Set()), true, 'the pending section catches up once the write is done');
  assert.equal(local.capture.screen, false);
});

test('mergeSettings copies new sections and arrays by value', () => {
  const local = { ui: { theme: 'light' } };
  const server = { ui: { theme: 'light' }, study: { enabled: true, condition: 'press' }, list: [1, 2] };
  UI.mergeSettings(local, server, new Set());
  assert.deepEqual(local.study, { enabled: true, condition: 'press' });
  assert.notEqual(local.study, server.study);
  assert.deepEqual(local.list, [1, 2]);
});

test('phaseView is stable for the same process state', () => {
  assert.deepEqual(UI.phaseView({ phase: 'running', adopted: true }), { state: 'ok', text: 'running (external)' });
  assert.deepEqual(UI.phaseView({ phase: 'stopped', hint: 'exited; restarting in 2 s' }), { state: '', text: 'restarting' });
  assert.deepEqual(UI.phaseView(null), { state: '', text: 'off' });
});
