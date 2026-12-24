// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It goes beside every card (`beside`, the escape of scenario A2) and throws there, at once.
CardUI.views.register({ name: 'throws_beside', applies: () => false, render() {}, beside() { throw new Error('hostile: thrown beside the card'); } });
