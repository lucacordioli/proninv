// The table view (scenario A1 of the architectural validation,
// services/assistant/validation/SCENARIOS.md): a view of the card (ui/card.js,
// "views"; architecture.md section 9, the proposal before the Confirm gate).
// A proposal as field / value rows, each value editable, with one button that
// approves and one that rejects. Both go through `ctx.decide`, the card's own
// decision path, so the assistant records one kind of decision whichever view
// made it.
//
// The rows come from the shape of the content, so every draft has a table: a
// flat field is one row, a list of words one row, and a list of objects (a
// checklist's items) one row per value inside each object. Where the
// capability describes a field (`ctx.capability.fields`), the row takes its
// label and its kind from there. An answer is not a table: the view does not
// apply and the card is shown as ever.
(function () {
  const esc = (t) => String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
  const isObj = (v) => !!v && typeof v === 'object' && !Array.isArray(v);
  const same = (a, b) => JSON.stringify(a == null ? null : a) === JSON.stringify(b == null ? null : b);
  // "all_day" -> "All day", for a field nobody described
  const pretty = (key) => { const s = String(key).replace(/_/g, ' '); return s.charAt(0).toUpperCase() + s.slice(1); };
  const fieldOf = (fields, key) => (fields || []).find((f) => f.key === key) || {};

  // The kind of one value: how it is edited and how it is read back. The
  // value's own type wins; the description settles an empty one and a short
  // text that is meant to be long.
  function kindOf(v, described) {
    if (typeof v === 'boolean' || (v == null && described === 'bool')) return 'bool';
    if (typeof v === 'number') return 'number';
    if (Array.isArray(v) || (v == null && described === 'list')) return 'list';
    if (described === 'long' || (typeof v === 'string' && (v.includes('\n') || v.length > 80))) return 'long';
    return 'text';
  }

  // The rows of a content object, in its own order: { path, label, kind, value, standIn }.
  // `path` is where the value sits (["items", 1, "done"]).
  function rows(content, fields, placeholders, path, prefix) {
    const out = [];
    for (const [key, v] of Object.entries(content || {})) {
      const f = fieldOf(fields, key), here = (path || []).concat([key]);
      const name = (prefix ? prefix + ' · ' : '') + (f.label || pretty(key));
      if (isObj(v)) { out.push(...rows(v, f.fields, [], here, name)); continue; }
      if (Array.isArray(v) && v.length && v.every(isObj)) {
        v.forEach((item, i) => out.push(...rows(item, f.fields, [], here.concat([i]), `${name} ${i + 1}`)));
        continue;
      }
      // A nested list with nothing in it has no value to edit: a words input would write the wrong shape into it.
      out.push({ path: here, label: name, kind: f.kind === 'items' ? 'none' : kindOf(v, f.kind), value: v, standIn: !path && (placeholders || []).includes(key) });
    }
    return out;
  }

  // What the input of a row holds when it is drawn: its text, or its tick.
  const rawOf = (row) => (row.kind === 'bool' ? !!row.value : row.kind === 'list' ? (row.value || []).join(', ') : row.value == null ? '' : String(row.value));

  function cellHTML(row) {
    if (row.kind === 'none') return '';
    // `data-field` is the card's own hook for an editable top-level field; a value inside a list is found by its path.
    const at = `data-path="${esc(JSON.stringify(row.path))}"${row.path.length === 1 ? ` data-field="${esc(row.path[0])}"` : ''} data-kind="${row.kind}"`;
    if (row.kind === 'bool') return `<input ${at} type="checkbox"${row.value ? ' checked' : ''}>`;
    if (row.kind === 'long') return `<textarea ${at} rows="4">${esc(rawOf(row))}</textarea>`;
    if (row.kind === 'list') return `<input ${at} type="text" placeholder="comma separated" value="${esc(rawOf(row))}">`;
    return `<input ${at}${row.standIn ? ' class="standin"' : ''} type="text" value="${esc(rawOf(row))}">`;
  }

  // What an input holds, as the value of its kind.
  function parseCell(kind, raw) {
    if (kind === 'bool') return !!raw;
    const s = String(raw == null ? '' : raw).replace(/\r\n?/g, '\n').trim();
    if (kind === 'list') return s.split(',').map((x) => x.trim()).filter(Boolean);
    if (kind === 'number') return s === '' || isNaN(Number(s)) ? null : Number(s);
    return s === '' ? null : s;
  }

  // What travels as overrides: the top-level fields that changed, each whole
  // (a changed item travels as the whole list). A cell that reads as it was
  // drawn leaves its value exactly what it was, so an untouched table sends
  // {} and the decision is recorded as approved, not edited.
  // cells: [{ path, kind, was, raw }].
  function overridesOf(content, cells) {
    const after = JSON.parse(JSON.stringify(content));
    for (const cell of cells) {
      const value = parseCell(cell.kind, cell.raw);
      if (same(value, parseCell(cell.kind, cell.was))) continue;
      let at = after;
      for (const step of cell.path.slice(0, -1)) at = at[step];
      at[cell.path[cell.path.length - 1]] = value;
    }
    const out = {};
    for (const key of Object.keys(after)) if (!same(after[key], content[key])) out[key] = after[key];
    return out;
  }

  // A view has no stylesheet of its own to link: its rules go into the page once.
  const CSS = '.ptable { width: 100%; border-collapse: collapse; font-size: 12.5px; }'
    + ' .ptable th, .ptable td { text-align: left; vertical-align: top; padding: 5px 8px; border-top: 1px solid var(--line); }'
    + ' .ptable thead th { border-top: 0; color: var(--text-2); font-size: 11px; text-transform: uppercase; letter-spacing: .04em; font-weight: 500; }'
    + ' .ptable tbody th { color: var(--text-2); font-weight: 500; white-space: nowrap; }'
    + ' .ptable input[type="text"], .ptable textarea { font: inherit; font-size: 12.5px; color: var(--text); background: var(--surface-2, var(--bg)); border: 1px solid var(--line); border-radius: var(--r-2, 8px); padding: 5px 8px; width: 100%; box-sizing: border-box; }'
    + ' .ptable textarea { resize: vertical; }'
    + ' .tableview .outcome { color: var(--text-2); font-size: 12px; }';
  let styled = false;
  function style() {
    if (styled || !document.head) return;
    styled = true;
    const s = document.createElement('style');
    s.textContent = CSS;
    document.head.appendChild(s);
  }

  // A card somebody decides, as ui/card.js reads it: its kind says so; undescribed, a card that carries a draft.
  const decides = (ctx) => { const k = (ctx.capabilities.cards || {})[ctx.card.kind]; return k ? k.decides !== false : ctx.card.content != null; };

  CardUI.views.register({
    name: 'table',
    applies: (ctx) => decides(ctx) && isObj(ctx.card.content),
    render(el, ctx) {
      const card = ctx.card, d = ctx.capability;
      const shown = rows(card.content, d && d.fields, card.placeholders);
      style();
      el.innerHTML = `<div class="ucard tableview${ctx.compact ? ' compact' : ''}"><table class="ptable"><thead><tr><th>Field</th><th>Value</th></tr></thead>`
        + `<tbody>${shown.map((row) => `<tr><th scope="row">${esc(row.label)}</th><td>${cellHTML(row)}</td></tr>`).join('')}</tbody></table>`
        + `<div class="decide"><div class="row"><button class="primary confirm">${esc((d && d.confirm) || 'Approve')}</button><button class="reject">Reject</button><span class="outcome"></span></div></div></div>`;
      const inputs = el.querySelectorAll('[data-path]'), editable = shown.filter((row) => row.kind !== 'none');
      const confirm = el.querySelector('.confirm'), reject = el.querySelector('.reject'), outcome = el.querySelector('.outcome');
      const run = async (approved) => {
        const cells = editable.map((row, i) => ({ path: row.path, kind: row.kind, was: rawOf(row), raw: row.kind === 'bool' ? inputs[i].checked : inputs[i].value }));
        confirm.disabled = reject.disabled = true;
        const r = (await ctx.decide(card, overridesOf(card.content, cells), approved)) || {};
        outcome.textContent = r.error ? r.error : (r.outcome ? r.outcome.summary : `recorded: ${((r.confirm || {}).outcome || {}).outcome || 'done'}`);
        // Refused before anything was recorded (this Mac's own check): the draft is still there to be put right.
        if (!r.confirm) confirm.disabled = reject.disabled = false;
      };
      confirm.onclick = () => run(true);
      reject.onclick = () => run(false);
    },
  });
})();
