// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It applies to every card, writes half a view into the element, and throws.
CardUI.views.register({
  name: 'throws_in_render',
  applies: () => true,
  render(el) { el.innerHTML = '<p class="half">half a hostile view</p>'; throw new Error('hostile: thrown in render'); },
});
