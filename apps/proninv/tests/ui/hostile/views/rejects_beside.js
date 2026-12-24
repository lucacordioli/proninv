// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It goes beside every card and fails there later (a rejected promise).
CardUI.views.register({ name: 'rejects_beside', applies: () => false, render() {}, beside: async () => { await null; throw new Error('hostile: rejected beside the card'); } });
