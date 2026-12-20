// The card's prose helper in ui/card.js (loaded with a stub of the Tauri bridge).
const test = require('node:test');
const assert = require('node:assert/strict');
global.window = { __TAURI__: { core: { invoke: async () => ({}) } } };
require('../../ui/card.js');
const { plainText } = global.window.CardUI;

test('a trailing wikilink is a citation and goes; one inside a sentence keeps its words', () => {
  assert.equal(plainText('speech is 39 bps, and reading is around 65 bps. [[bandwidth]]'), 'speech is 39 bps, and reading is around 65 bps.');
  assert.equal(plainText('see the [[bandwidth]] page and [[css units|the units]]'), 'see the bandwidth page and the units');
  assert.equal(plainText('  [[only a link]]  '), 'only a link', 'a card that is only a link shows its words');
  assert.equal(plainText(null), '');
});

test('a card never announces its kind', () => {
  const { noKind } = global.window.CardUI;
  assert.equal(noKind('Recall: the deadline is Friday'), 'the deadline is Friday');
  assert.equal(noKind('Action — email Mirna about the paper'), 'email Mirna about the paper');
  assert.equal(noKind('ACTION PROPOSAL: a note'), 'a note');
  assert.equal(noKind('Recall card: bandwidth'), 'bandwidth');
  assert.equal(noKind('Recalling the numbers she gave'), 'Recalling the numbers she gave', 'a sentence that merely starts with the word is left alone');
  assert.equal(noKind(undefined), '');
});
