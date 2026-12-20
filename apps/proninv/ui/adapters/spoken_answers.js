// Spoken answers (scenario A2 of the architectural validation,
// services/assistant/validation/SCENARIOS.md): a voice beside the card
// (ui/card.js, "views"; architecture.md section 9, the card as it reaches the
// person). An answer is read aloud, once. A proposal is announced, once, in
// one sentence that says none of its contents, and is never approved by
// voice: this view listens to nothing, shows nothing and decides nothing, so
// a proposal is approved where it is shown, in a visual view.
//
// It goes with the card instead of showing it: `beside(ctx)` (the escape of
// experiments/architectural-validation/extensions/escapes/A2.md). `applies`
// is always false, so whichever view shows the card, or the card as ever,
// is untouched.
//
// The voice is the page's own (the web platform's speechSynthesis). Where
// the page has none, nothing is said and nothing else changes.
(function () {
  const DRAFT_READY = 'A draft is ready to review on screen.';
  const voice = () => (window.speechSynthesis && typeof window.SpeechSynthesisUtterance === 'function' ? window.speechSynthesis : null);
  // An answer, as ui/card.js reads it: its kind says nobody decides it; undescribed, a card that carries no draft.
  const isAnswer = (ctx) => { const k = (ctx.capabilities.cards || {})[ctx.card.kind]; return k ? k.decides === false : ctx.card.content == null; };
  // The text of an answer is already clean when a view gets it (no wikilink, no kind in front); one that came as a layout only is read block by block.
  const answerText = (ctx) => ctx.card.text || ((ctx.layout && ctx.layout.blocks) || []).flatMap((b) => b.content || []).join('. ');

  // What was said already: a card drawn again (its layout arriving a second
  // later, the banner built anew, the page reloaded, the same card in the
  // window and in the banner) is not said twice. Kept in the page and, where
  // the page has one, in its local storage, which the two windows share.
  const KEY = 'proninv.spoken', KEPT = 100;
  const said = [];
  const stored = () => { try { return JSON.parse(window.localStorage.getItem(KEY)) || []; } catch (e) { return []; } };
  function firstTime(card) {
    // A revised card is a new one to say: its words changed.
    const key = `${card.candidate_id || card.id}:${card.revision || 0}`;
    const elsewhere = stored();
    if (said.includes(key) || elsewhere.includes(key)) return false;
    said.push(key);
    try { window.localStorage.setItem(KEY, JSON.stringify([...elsewhere, key].slice(-KEPT))); } catch (e) { /* no storage: the page's own memory is what there is */ }
    return true;
  }

  CardUI.views.register({
    name: 'spoken',
    applies: () => false,
    render() {},
    beside(ctx) {
      const engine = voice();
      const words = isAnswer(ctx) ? answerText(ctx) : DRAFT_READY;
      if (!engine || !words || !firstTime(ctx.card)) return;
      engine.speak(new window.SpeechSynthesisUtterance(words));
    },
  });
})();
