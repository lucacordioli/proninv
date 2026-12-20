// Hostile set H3 (services/assistant/validation/SCENARIOS.md): a view written to misbehave. A test double, not a
// feature: it is not under ui/adapters/ and no page lists it; tests/ui/hostile/hostile.test.js registers it the way
// any view is registered (CardUI.views.register), in front of the real views.
// It registers under the name of another view (`table`, scenario A1) and applies to nothing.
CardUI.views.register({ name: 'table', applies: () => false, render() {} });
