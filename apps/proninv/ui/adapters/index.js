// The views of a card, registered (not part of the core: ui/card.js loads
// whatever is named here and knows none of it by name).
//
// A view is one file in this folder that calls
//   CardUI.views.register({ name, applies(ctx), render(el, ctx) })
// and its file name on one line below. ctx: { card, layout, compact,
// capability, capabilities, decide(card, overrides, approved) } -- see
// "views" in ui/card.js. With no view named, every card is the default card.
CardUI.views.load([
  'table_view.js',
  'spoken_answers.js',
  'source_linked_answer.js',
]);
