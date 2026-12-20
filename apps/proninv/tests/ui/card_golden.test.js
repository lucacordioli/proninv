// What the person sees, pinned (2026-11-15, before the card was made to read
// its fields from the assistant's capability description): every rendering
// below was recorded from the card as it was, with its per-component tables,
// into card_golden.json, and the card must still write the same HTML, byte
// for byte, and send the same decision. The goldens are never recorded again:
// CARD_GOLDEN_RECORD=1 writes the file only when it does not exist.
//
// The capability description the card renders from is the real one:
// capabilities.fixture.json is written by the assistant's own registry
// (services/assistant/scripts/export-capabilities.py), not by hand.
process.env.TZ = 'Europe/Rome';
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const { page, document } = require('./dom.js');

// The card formats dates in the machine's own language; the goldens are English.
for (const fn of ['toLocaleString', 'toLocaleDateString', 'toLocaleTimeString']) {
  const own = Date.prototype[fn];
  Date.prototype[fn] = function (locales, options) { return own.call(this, Array.isArray(locales) && !locales.length ? 'en-GB' : locales, options); };
}

const GOLDEN = path.join(__dirname, 'card_golden.json');
const FIXTURE = path.join(__dirname, 'capabilities.fixture.json');
const RECORD = process.env.CARD_GOLDEN_RECORD === '1';
const capabilities = fs.existsSync(FIXTURE) ? JSON.parse(fs.readFileSync(FIXTURE, 'utf8')) : {};

// The bridge: what the host skills still need (per rendering), the decision, and the description.
let needed = [], calls = [];
global.document = document;
global.window = { __TAURI__: { core: { invoke: async (cmd, args) => {
  if (cmd === 'capabilities') return capabilities;
  if (cmd === 'needed') { if (needed === 'fails') throw new Error('the app is busy'); return needed; }
  if (cmd === 'execute') { calls.push(args); return args.approved ? { confirm: { outcome: { outcome: 'approved' } }, outcome: { executed: true, summary: 'done on this Mac' }, error: null } : { confirm: { outcome: { outcome: 'rejected' } }, outcome: null, error: null }; }
  return {};
} } } };
require('../../ui/card.js');
const { CardUI } = global.window;
const settle = async () => { for (let i = 0; i < 8; i += 1) await new Promise((r) => setImmediate(r)); };

const proposal = (component, skill, content, extra) => ({ id: 'p1', kind: 'action_proposal', candidate_id: 'c1', revision: 1, skill, component, content, placeholders: [], source_summary: 'the call with Mirna, 10:42', ...extra });
const EMAIL = { to: ['mirna@campus.example'], cc: ['luca@campus.example'], bcc: [], subject: 'Bandwidth slides from today', body: 'Hi Mirna,\n\nCould you send the slides & the <two> figures?\n\nThanks' };
const EVENT = { title: 'Reading group with Giulia', start: '2026-11-18T17:00:00+01:00', end: '2026-11-18T18:00:00+01:00', all_day: false, location: 'Room 3.2', attendees: ['giulia@campus.example', 'mirna@campus.example'], notes: 'Chapter 4; bring the figures', url: 'https://example.org/call', calendar: null };
const MESSAGE = { to: '+39 333 1234567', text: 'Running ten minutes late' };
const NOTE = { title: 'ELIZA', body: 'keywords and transforms, 1966', folder: 'MITA' };
const LAYOUT = { title: 'Recall: the bandwidth numbers', tone: 'reminder', emphasis: 1, show_source: true, followup: 'Ask about reading speed?', blocks: [
  { type: 'text', content: ['Speech is slow.', 'Reading is faster.'] }, { type: 'bullets', content: ['speech: 39 bps', 'reading: 65 bps'] },
  { type: 'quote', content: ['"around 65 bps"'] }, { type: 'kv', content: ['speech: 39 bps', 'when: today, 10:42'] }] };
const ANSWER = { id: 7, kind: 'recall_card', text: 'Answer: speech is 39 bps, and reading is around 65 bps. [[bandwidth]]', source_summary: 'the lecture, 10:42' };

// name -> { card, layout, needs (what the host skill asks for), then (what the person does) }
const CASES = {
  'email, full': { card: proposal('EmailDraft', 'email', EMAIL, { memory_uplift: 'Mirna asked for the figures on Monday' }) },
  'email, needed': { card: proposal('EmailDraft', 'email', { ...EMAIL, to: ['Mirna'], cc: [] }), needs: [{ field: 'to', label: 'To (address)', kind: 'email', default: 'Mirna' }] },
  'email, placeholders': { card: proposal('EmailDraft', 'email', { ...EMAIL, subject: '(no subject)', body: '(nothing to say yet)' }, { placeholders: ['subject', 'body'] }) },
  'email, edited': { card: proposal('EmailDraft', 'email', EMAIL), edit: { subject: 'Slides', cc: 'luca@campus.example, nadia@campus.example', body: '' } },
  'email, rejected': { card: proposal('EmailDraft', 'email', EMAIL), reject: true },
  'event, full': { card: proposal('CalendarEvent', 'calendar', EVENT) },
  'event, all day': { card: proposal('CalendarEvent', 'calendar', { ...EVENT, all_day: true, end: null, attendees: [] }) },
  'event, two days': { card: proposal('CalendarEvent', 'calendar', { ...EVENT, end: '2026-11-19T12:30:00+01:00', notes: null, url: null }) },
  'event, needed': { card: proposal('CalendarEvent', 'calendar', { ...EVENT, title: '', start: null, end: null }), needs: [{ field: 'title', label: 'Title', kind: 'text', default: null }, { field: 'start', label: 'Start', kind: 'datetime', default: '2026-11-16T10:00:00+01:00' }] },
  'event, placeholders': { card: proposal('CalendarEvent', 'calendar', { ...EVENT, title: '(untitled event)' }, { placeholders: ['title'] }) },
  'event, edited': { card: proposal('CalendarEvent', 'calendar', EVENT), edit: { start: '2026-11-18T16:30', all_day: true, attendees: 'giulia@campus.example', location: '' } },
  'message, full': { card: proposal('Message', 'messaging', MESSAGE) },
  'message, needed': { card: proposal('Message', 'messaging', { ...MESSAGE, to: 'Sarah' }), needs: [{ field: 'to', label: 'To (number or Apple ID)', kind: 'text', default: 'Sarah' }] },
  'message, placeholders': { card: proposal('Message', 'messaging', { ...MESSAGE, text: '(nothing to say yet)' }, { placeholders: ['text'] }) },
  'note, full': { card: proposal('Note', 'notes', NOTE) },
  'note, needed': { card: proposal('Note', 'notes', { title: '', body: '', folder: null }), needs: [{ field: 'title', label: 'Title', kind: 'text', default: null }] },
  'note, placeholders': { card: proposal('Note', 'notes', { ...NOTE, title: '(untitled)', body: '(empty note)', folder: null }, { placeholders: ['title', 'body'] }) },
  'proposal with a layout': { card: proposal('Note', 'notes', NOTE), layout: { ...LAYOUT, title: 'Action: a note on ELIZA', show_source: false } },
  'the app cannot say what is needed': { card: proposal('EmailDraft', 'email', EMAIL), needs: 'fails' },
  'answer, text': { card: ANSWER },
  'answer, layout': { card: ANSWER, layout: LAYOUT },
  'answer, layout without points': { card: ANSWER, layout: { title: 'Bandwidth', blocks: [{ type: 'text', content: ['Speech is slow.', 'Reading is faster.'] }] } },
  'no card': { card: null, trace: { reason: 'nothing to recall <yet>' } },
};
// Each case in the window, in the banner (compact, Confirm in the banner's
// footer) and compact on its own; the email also with the study's ratings.
const PLACES = ['window', 'banner', 'compact'];

async function show(name, place, rate) {
  const c = CASES[name];
  needed = c.needs || []; calls = [];
  const { body, el } = page();
  let target = el, opts = {};
  if (place === 'banner') {
    el.className = 'banner';
    el.innerHTML = '<div class="body"></div><div class="actions"></div>';
    target = el.querySelector('.body');
    opts = { compact: true, decideInto: el.querySelector('.actions'), gateScope: el };
  } else if (place === 'compact') opts = { compact: true };
  if (rate) opts.rate = true;
  CardUI.render(target, { card: c.card, layout: c.layout || null, trace: c.trace }, opts);
  await settle();
  const out = { shown: body.innerHTML };
  if (rate) {
    // the three answers, then the buttons are released
    body.querySelectorAll('.rate .q').forEach((q, i) => q.querySelectorAll('button')[i % 2].onclick());
    await settle();
    out.rated = body.innerHTML;
  }
  for (const [k, v] of Object.entries((place === 'window' && c.edit) || {})) {
    const input = body.querySelector(`[data-field="${k}"]`);
    if (typeof v === 'boolean') input.checked = v; else input.value = v;
  }
  const button = body.querySelector(c.reject && place === 'window' ? '.reject' : '.confirm');
  if (button) {
    await button.onclick();
    await settle();
    out.sent = calls;
    out.after = body.innerHTML;
  }
  return out;
}

const renderings = [];
for (const name of Object.keys(CASES)) for (const place of PLACES) renderings.push([`${name} · ${place}`, name, place, false]);
for (const place of ['window', 'banner']) renderings.push([`email, full · ${place} · rated`, 'email, full', place, true]);

test('the card writes the HTML it wrote before, and sends the decision it sent', async () => {
  if (CardUI.ready) await CardUI.ready();
  const now = {};
  for (const [key, name, place, rate] of renderings) now[key] = await show(name, place, rate);
  if (RECORD) {
    assert.ok(!fs.existsSync(GOLDEN), 'the goldens exist: they are never recorded again');
    fs.writeFileSync(GOLDEN, JSON.stringify(now, null, 1) + '\n');
    return;
  }
  assert.ok(fs.existsSync(FIXTURE), 'capabilities.fixture.json is missing: run services/assistant/scripts/export-capabilities.py');
  const golden = JSON.parse(fs.readFileSync(GOLDEN, 'utf8'));
  assert.deepEqual(Object.keys(now), Object.keys(golden), 'the same renderings');
  for (const key of Object.keys(golden)) assert.deepEqual(JSON.parse(JSON.stringify(now[key])), golden[key], key);
});
