// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It throws when asked whether it applies.
CardUI.views.register({
  name: 'throws_in_applies',
  applies() { throw new Error('hostile: thrown in applies'); },
  render(el) { el.innerHTML = '<p class="half">never reached</p>'; },
});
