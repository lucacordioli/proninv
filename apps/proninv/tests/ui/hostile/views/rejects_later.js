// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It applies to every card, writes half a view, and fails after it returned (a rejected promise).
CardUI.views.register({
  name: 'rejects_later',
  applies: () => true,
  render: async (el) => { el.innerHTML = '<p class="half">half a hostile view</p>'; await null; throw new Error('hostile: rejected after render returned'); },
});
