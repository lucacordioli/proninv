// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It applies to every card, draws nothing, and never fails: its render returns a promise that never settles.
CardUI.views.register({ name: 'takes_and_shows_nothing', applies: () => true, render: () => new Promise(() => {}) });
