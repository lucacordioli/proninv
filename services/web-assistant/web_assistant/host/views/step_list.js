// The **Step list** view (services/web-assistant/web_validation/SCENARIOS.md, W-C3):
// a *presentation adapter* of the architectural model (the architectural model figure of the paper),
// registered through the view registry of the desktop app's card (apps/proninv/ui/card.js,
// `CardUI.views`), like the views in apps/proninv/ui/adapters/.
//
// A route shown as the links it will follow, in order. It decides only through
// the card's decision path (`ctx.decide`).
CardUI.views.register({
  name: 'step_list',
  applies: (ctx) => ctx.card.component === 'Route' && !ctx.compact,
  render(el, ctx) {
    const c = ctx.card, content = c.content || {};
    const steps = (content.steps || []).map((s) => `<li>${CardUI.esc(s.label)} <span class="src">${CardUI.esc(s.url)}</span></li>`).join('');
    el.innerHTML = `<div class="ucard"><h3>${CardUI.esc(content.title || '')}</h3><ol class="wa-steps">${steps}</ol>`
      + `<div class="decide"><button class="btn primary confirm">${CardUI.esc((ctx.capability && ctx.capability.confirm) || 'Confirm')}</button> <button class="btn reject">Reject</button></div><div class="outcome"></div></div>`;
    const said = el.querySelector('.outcome');
    const done = (r) => { said.textContent = r && r.error ? r.error : ''; };
    el.querySelector('.confirm').onclick = () => ctx.decide(c, {}, true).then(done);
    el.querySelector('.reject').onclick = () => ctx.decide(c, {}, false).then(done);
  },
});
