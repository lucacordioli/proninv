// Source-linked answer (scenario C2 of the architectural validation,
// services/assistant/validation/SCENARIOS.md): a view of the card (ui/card.js,
// "views"; architecture.md section 8, "the recalled fact, its source"). An
// answer that carries the claims it rests on (`card.sources`, added by the
// assistant's extension services/assistant/extensions/source_linked_answer.py)
// is shown as ever, with one control under it that opens the claims: who said
// each, when, what kind of claim it is, and what it says.
//
// In the window only. The notification is glanced at, not worked in: there
// the view does not apply and the card is the default one. An answer without
// sources, and every draft, is not this view's either.
//
// It reads the card and nothing else: no decision is offered (an answer has
// none), and nothing is asked of the app.
(function () {
  const esc = (t) => String(t == null ? '' : t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
  // An answer, as ui/card.js reads it: its kind says nobody decides it; undescribed, a card that carries no draft.
  const isAnswer = (ctx) => { const k = ((ctx.capabilities || {}).cards || {})[ctx.card.kind]; return k ? k.decides === false : ctx.card.content == null; };
  const sourcesOf = (card) => (Array.isArray(card.sources) ? card.sources.filter((s) => s && typeof s === 'object' && (s.text || s.claim_id)) : []);
  // "12 Nov, 10:30" in the person's own time; a timestamp that is not one is shown as it came.
  const when = (iso) => { if (!iso) return ''; const d = new Date(iso); return isNaN(d) ? String(iso) : d.toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', hour12: false }); };
  // Who, about what, when, what kind of claim; a claim memory no longer holds as current says so.
  const headOf = (s) => [s.speaker, s.subject, when(s.said_at), s.type, s.status && s.status !== 'active' ? s.status : ''].filter(Boolean).join(' · ');

  // The answer itself, as the default card writes it: the layout's blocks, or the text.
  function answerHtml(c, L) {
    if (!L) return `<div class="blk em">${esc(c.text || '')}</div>`;
    let html = `<h3>${esc(L.title || '')}</h3>`;
    (L.blocks || []).forEach((b, i) => {
      const em = L.emphasis === i ? ' em' : '', lines = b.content || [];
      if (b.type === 'bullets') html += `<div class="blk${em}"><ul>${lines.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>`;
      else if (b.type === 'quote') html += `<div class="blk${em}"><blockquote>${lines.map(esc).join('<br>')}</blockquote></div>`;
      else if (b.type === 'kv') html += `<div class="blk${em} kv">${lines.map((x) => { const [k, ...v] = String(x).split(':'); return `<b>${esc(k)}</b><span>${esc(v.join(':').trim())}</span>`; }).join('')}</div>`;
      else html += `<div class="blk${em}">${lines.map(esc).join('<br>')}</div>`;
    });
    if (L.followup) html += `<div class="follow">${esc(L.followup)}</div>`;
    return html;
  }

  const label = (n, open) => `${open ? '▾' : '▸'} ${n === 1 ? 'The source' : `The ${n} sources`}`;
  const sourceHtml = (s) => `<li class="source" data-claim="${esc(s.claim_id || '')}">${headOf(s) ? `<div class="src">${esc(headOf(s))}</div>` : ''}`
    + `<blockquote>${esc(s.text || '')}${s.truncated ? ' …' : ''}</blockquote></li>`;

  CardUI.views.register({
    name: 'source_linked_answer',
    applies: (ctx) => !ctx.compact && isAnswer(ctx) && sourcesOf(ctx.card).length > 0,
    render(el, ctx) {
      const c = ctx.card, L = ctx.layout, sources = sourcesOf(c);
      let html = `<div class="ucard ${L && L.tone ? esc(L.tone) : ''}">${answerHtml(c, L)}`;
      if (c.source_summary && (!L || L.show_source !== false)) html += `<div class="src">source: ${esc(c.source_summary)}</div>`;
      // Closed until asked for: the claims are detail, the answer is the card.
      html += `<div class="sources"><button type="button" class="more" aria-expanded="false" style="margin-top:8px">${label(sources.length, false)}</button>`
        + `<ol class="list" hidden style="margin:8px 0 0;padding-left:18px">${sources.map(sourceHtml).join('')}</ol></div>`;
      el.innerHTML = html + '</div>';
      const more = el.querySelector('.sources .more'), list = el.querySelector('.sources .list');
      more.onclick = () => {
        const open = list.getAttribute('hidden') != null;   // closed now, so it opens
        if (open) list.removeAttribute('hidden'); else list.setAttribute('hidden', '');
        more.setAttribute('aria-expanded', open ? 'true' : 'false');
        more.textContent = label(sources.length, open);
      };
    },
  });
})();
