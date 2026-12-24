// What the banner window should show, decided without the DOM.
//
// banner.html polls the assistant's queue once a second and reconciles the
// screen against it. The decision -- which keys are wanted, which the queue
// still holds, which dismissed keys may be forgotten -- used to live inline
// in that page's script, where nothing could test it (2026-09-25). It is here
// now, pure: `plan` reads the queue and returns what to show; the page only
// builds elements for it. Loaded by banner.html as a script and by
// tests/ui/banner_state.test.js as a module, like components.js.
(function () {
  // queue: {recall: {live, layout}, action: {live, layout}} as GET /queue
  // returns it; quiet: a meeting app is in front (show nothing, hold
  // everything); notice: the app's text for a press that could not answer,
  // or null; suppressed: keys the user has dismissed or decided; pressing:
  // a press is in flight (2026-09-27), phase: what it is doing ("listening",
  // "thinking") or null.
  //
  // Returns {want, held}: `want` in display order, one entry per banner
  // ({key, kind, live, layout, pending} for a card, {key, notice} for a
  // notice, {key: 'pressing', pressing: true, phase} for the one quiet row
  // shown while a press runs with no card up); `held` every key the queue
  // still owns, shown or not. A notice is wanted only when no card is live,
  // and the suppressed set is pruned to `held` -- once the queue has let go
  // of a key it can never come back, so remembering it would only grow the
  // set for the life of the app. While pressing, a card that is up is
  // `pending` (dimmed, its buttons waiting) rather than replaced: the answer
  // takes its place when it comes.
  function plan(queue, opts) {
    const suppressed = opts.suppressed || new Set();
    const pressing = !!opts.pressing;
    const want = [];
    const held = new Set();
    if (!opts.quiet) {
      for (const kind of ['recall', 'action']) {
        const part = (queue && queue[kind]) || {};
        if (!part.live) continue;
        const key = `${kind}:${part.live.id}`;
        held.add(key);
        if (!suppressed.has(key)) want.push({ key, kind, live: part.live, layout: part.layout || null, pending: pressing });
      }
      // A Regenerate whose card has left the queue (skipped for a new answer):
      // that card stays up, dimmed, until the answer takes its place. The
      // first-press skeleton is only for a press with nothing up
      // (2026-09-28: the Regenerate showed its own light, then the skeleton).
      const hold = (opts.hold || []).filter((w) => !suppressed.has(w.key));
      if (!held.size && pressing && hold.length) {
        for (const w of hold) want.push({ ...w, pending: true });
      } else if (!held.size && pressing) {
        want.push({ key: 'pressing', pressing: true, phase: opts.phase || null });
      } else if (!held.size && opts.notice) {
        const key = `notice:${opts.notice}`;
        held.add(key);
        if (!suppressed.has(key)) want.push({ key, notice: opts.notice });
      }
    }
    // A decision that failed after its card was gone (2026-09-29): its
    // error is shown whatever the queue still holds -- the dismissed card
    // may linger there, and a notice waiting for an empty queue never came.
    if (!opts.quiet && opts.alert) {
      const key = `notice:${opts.alert}`;
      held.add(key);
      if (!suppressed.has(key)) want.push({ key, notice: opts.alert });
    }
    for (const k of [...suppressed]) if (!held.has(k)) suppressed.delete(k);
    return { want, held };
  }

  // Whether the queue has any card live -- the page asks the app for a
  // notice only then, so the round trip is not paid on every poll.
  function anyLive(queue) {
    return ['recall', 'action'].some((k) => !!(queue && queue[k] && queue[k].live));
  }

  const BannerState = { plan, anyLive };
  if (typeof window !== 'undefined') window.BannerState = BannerState;
  if (typeof module !== 'undefined' && module.exports) module.exports = BannerState;
})();
