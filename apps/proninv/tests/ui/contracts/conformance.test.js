// Conformance of the app's side (ui/card.js, "views"): what a view may reach,
// and where a decision is sent from. Part of the frozen core.
//
//  - A view (every file under ui/adapters/) reaches the app only through the
//    `ctx` it is handed: no bridge call, no network call of its own.
//  - A decision is sent from one place: `decide` in ui/card.js is the only
//    caller of the app's `execute`, so every decision names its candidate and
//    revision, whichever page or view it was made in.
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');

const UI = path.join(__dirname, '..', '..', '..', 'ui');
const files = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? files(path.join(dir, e.name)) : [path.join(dir, e.name)]));
const rel = (f) => path.relative(UI, f);
// Comments say what a view must not do; only the code is held to it.
const code = (f) => fs.readFileSync(f, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '').replace(/(^|[^:'"`\\])\/\/.*$/gm, '$1');

const FORBIDDEN = [['a bridge call', /\binvoke\s*\(/], ['the bridge', /__TAURI__/], ['a network call', /\bfetch\s*\(/], ['a network call', /XMLHttpRequest/],
  ['a network call', /\bWebSocket\b/], ['a network call', /\bEventSource\b/], ['a network call', /sendBeacon/]];

test('a view reaches the app only through its ctx', () => {
  const adapters = files(path.join(UI, 'adapters'));
  assert.ok(adapters.some((f) => rel(f) === path.join('adapters', 'index.js')), 'ui/adapters/index.js names the views');
  for (const f of adapters) for (const [what, pattern] of FORBIDDEN) assert.ok(!pattern.test(code(f)), `${rel(f)}: ${what} (${pattern}); a view is given ctx.decide and nothing else of the app`);
});

test('a decision is sent from one place', () => {
  const senders = files(UI).filter((f) => /\.(js|html)$/.test(f) && /invoke\s*\(\s*['"`]execute['"`]/.test(code(f))).map(rel);
  assert.deepEqual(senders, ['card.js'], 'only ui/card.js calls the app\'s `execute`');
});
