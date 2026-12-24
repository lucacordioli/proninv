// The **Form preview** view (scenario W-A3 of services/web-assistant/web_validation/SCENARIOS.md):
// a *presentation adapter* of the architectural model (the architectural model figure of the paper),
// registered through the view registry of the desktop app's card (apps/proninv/ui/card.js,
// `CardUI.views`), like the views in apps/proninv/ui/adapters/.
//
// A filled form shown as the page's own fields: each row is a field of the form
// with the value that will be typed in it, a value nothing supports is marked,
// and the fields it will write to are outlined in the page. It decides only
// through the card's decision path (`ctx.decide`).
CardUI.views.register({
  name: 'form_preview',
  applies: (ctx) => ctx.card.component === 'FormFill' && !ctx.compact,
  render(el, ctx) {
    const c = ctx.card, content = c.content || {}, blank = new Set(c.placeholders || []);
    const rows = (content.fields || []).map((f) => `<tr><td>${CardUI.esc(f.name)}</td><td class="${blank.has(f.name) ? 'wa-blank' : ''}">${blank.has(f.name) ? 'not found' : CardUI.esc(f.value)}</td></tr>`).join('');
    el.innerHTML = `<div class="ucard"><h3>${CardUI.esc(content.title || '')}</h3><table class="wa-fields">${rows}</table>`
      + `<div class="decide"><button class="btn primary confirm">${CardUI.esc((ctx.capability && ctx.capability.confirm) || 'Confirm')}</button> <button class="btn reject">Reject</button></div><div class="outcome"></div></div>`;
    const said = el.querySelector('.outcome');
    const done = (r) => { said.textContent = r && r.error ? r.error : ''; };
    el.querySelector('.confirm').onclick = () => ctx.decide(c, {}, true).then(done);
    el.querySelector('.reject').onclick = () => ctx.decide(c, {}, false).then(done);
    if (typeof document.querySelectorAll === 'function') {
      document.querySelectorAll('.wa-target').forEach((x) => x.classList.remove('wa-target'));
      (content.fields || []).forEach((f) => { const t = document.querySelector(`form [name="${f.name}"]`); if (t && t.classList) t.classList.add('wa-target'); });
    }
  },
});
