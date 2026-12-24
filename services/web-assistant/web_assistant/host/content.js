// The **host** of the web instance, in the page (docs/architecture/services/web-assistant.md):
// what the desktop app and its host skills are for ProNInv. It does four things
// and decides nothing:
//
//   observes    the page as it loads and as it changes: its regions (elements
//               with `data-region`), their links, the form's fields; and
//               whether the person is typing or has entered the form
//               (POST /observe, /initiative/signals)
//   starts      Ask (the side panel's line) and Press (Alt+A, no words)
//   shows       the card on screen in two interfaces, an overlay in the page
//               and a side panel, both rendered by the desktop app's card.js
//               from what GET /queue returns
//   executes    an approved draft, and only that: fills and submits a form,
//               or follows a route one page at a time, asking before each step
//               (POST /execution/step); reports what happened (POST /executed)
//
// A run that outlives the page (a submitted form, a route) is kept in
// sessionStorage and picked up when the next page has loaded and been observed.
(function () {
  const { call } = window.WebHost;
  const text = (el) => (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
  const path = (href) => { try { return new URL(href, location.href).pathname; } catch (e) { return href; } };
  const mine = (el) => !!(el && el.closest && el.closest('#wa-overlay, #wa-panel'));

  // ---- observing ----
  function observation() {
    const regions = [...document.querySelectorAll('[data-region]')].filter((el) => !mine(el)).map((el) => ({
      id: el.dataset.region, text: text(el),
      links: [...el.querySelectorAll('a[href]')].map((a) => ({ label: text(a), url: path(a.getAttribute('href')) })),
    }));
    const fields = [...document.querySelectorAll('form [name]')].filter((el) => !mine(el)).map((el) => ({
      name: el.name, label: el.labels && el.labels[0] ? text(el.labels[0]) : el.name, value: el.value || '', required: !!el.required,
    }));
    return { url: location.href, title: document.title, regions, fields };
  }
  let last = '';
  async function observe(force) {
    const seen = observation();
    const key = JSON.stringify(seen);
    if (!force && key === last) return;
    last = key;
    await call('/observe', { observation: seen, signals: { typing } });
  }
  let typing = false, idle = null;
  const setTyping = (on) => { if (on !== typing) { typing = on; call('/initiative/signals', { typing: on }); } };
  document.addEventListener('input', (e) => {
    if (mine(e.target)) return;
    setTyping(true);
    clearTimeout(idle);
    idle = setTimeout(() => { setTyping(false); observe(); }, 1500);
  }, true);
  // v2: whether the cursor is in a field of the page's form (a preparation policy may wait for it)
  const inForm = (el) => !!(el && el.closest && el.closest('form') && !mine(el));
  document.addEventListener('focusin', (e) => { if (inForm(e.target)) call('/initiative/signals', { form_focus: true }).then(refresh); }, true);
  document.addEventListener('focusout', (e) => { if (inForm(e.target) && !inForm(e.relatedTarget)) call('/initiative/signals', { form_focus: false }); }, true);
  let settle = null;
  new MutationObserver((changes) => {
    if (changes.every((m) => mine(m.target))) return;
    clearTimeout(settle);
    settle = setTimeout(() => observe(), 150);
  }).observe(document.body, { childList: true, subtree: true, characterData: true });

  // ---- showing: two interfaces, one card ----
  const style = document.createElement('link');
  style.rel = 'stylesheet';
  style.href = window.WebHost.base + '/host/card.css';
  document.head.appendChild(style);
  const make = (id, html) => { const el = document.createElement('div'); el.id = id; el.innerHTML = html; document.body.appendChild(el); return el; };
  const overlay = make('wa-overlay', '<div class="wa-card"></div><div class="wa-note"></div>');
  const panel = make('wa-panel', '<div class="wa-head">Assistant</div><div class="wa-card"></div><div class="wa-note"></div>'
    + '<form class="wa-ask"><input name="wa-words" placeholder="Ask, or say what to change" autocomplete="off"><button>Ask</button></form>');
  const shown = new Map();   // interface element -> what it shows now
  function show(el, live, compact) {
    const key = live ? `${live.id}/${live.revision}/${live.validity}` : '';
    if (shown.get(el) === key) return;
    shown.set(el, key);
    el.dataset.card = live ? live.id : '';
    el.dataset.candidate = live ? live.candidate_id : '';
    el.dataset.revision = live ? live.revision : '';
    const box = el.querySelector('.wa-card'), note = el.querySelector('.wa-note');
    note.textContent = live && live.validity !== 'valid' ? 'The page changed since this was prepared.' : '';
    el.classList.toggle('wa-empty', !live);
    if (!live) { box.innerHTML = ''; return; }
    window.CardUI.render(box, { card: live, layout: null }, { compact, onDecided: () => refresh() });
  }
  async function refresh() {
    if (window.WebHost.frozen) return;      // an interface that has not read the queue again (the tests' second tab)
    let queue;
    try { queue = await call('/queue'); } catch (e) { return; }
    show(overlay, queue.live, true);
    show(panel, queue.live, false);
    // v2: a policy will approve the card on screen when its veto window ends, and both
    // interfaces say so; a draft a policy approved is done here, once (the queue hands it out once).
    const due = queue.live && queue.veto ? `Done in ${Math.ceil(queue.veto.seconds)} s unless you close or change it.` : '';
    for (const el of [overlay, panel]) {
      el.dataset.veto = queue.live && queue.veto ? queue.veto.policy : '';
      const note = el.querySelector('.wa-note');
      if (due || note.dataset.veto) { note.textContent = due; note.dataset.veto = due ? '1' : ''; }
    }
    if (queue.run) window.WebHost.run(queue.run);
  }
  panel.querySelector('.wa-ask').addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = panel.querySelector('[name="wa-words"]');
    const words = input.value.trim();
    if (!words) return;
    input.value = '';
    await call('/ask', { words });
    refresh();
  });
  document.addEventListener('keydown', async (e) => {
    if (e.altKey && e.code === 'KeyA') { e.preventDefault(); await call('/press', {}); refresh(); }
  });

  // ---- executing an approved draft ----
  const PENDING = 'wa-pending';
  const pending = () => { try { return JSON.parse(sessionStorage.getItem(PENDING) || 'null'); } catch (e) { return null; } };
  const keep = (run) => (run ? sessionStorage.setItem(PENDING, JSON.stringify(run)) : sessionStorage.removeItem(PENDING));
  const report = (run, status, detail) => { keep(null); return call('/executed', { candidate_id: run.candidate_id, revision: run.revision, status, detail }).catch(() => {}); };

  function fillAndSubmit(run) {
    const content = run.content;
    if (location.pathname !== content.page) return report(run, 'failed', `the form is on ${content.page}, the page is ${location.pathname}`);
    const form = document.querySelector('form');
    if (!form) return report(run, 'failed', 'there is no form on the page');
    for (const field of content.fields) {
      const el = form.querySelector(`[name="${CSS.escape(field.name)}"]`);
      if (!el) return report(run, 'failed', `the form has no field ${field.name}`);
      el.value = field.value;
    }
    keep({ ...run, submitted: true });      // the answer arrives on the next page
    form.requestSubmit();
  }
  async function follow(run) {
    const steps = run.content.steps, at = run.at || 0;
    if (at > 0 && location.pathname !== steps[at - 1].url) return report(run, 'failed', `step ${at} led to ${location.pathname}, not ${steps[at - 1].url}`);
    if (at >= steps.length) return report(run, 'done', `arrived at ${location.pathname}`);
    const answer = await call('/execution/step', { candidate_id: run.candidate_id, revision: run.revision, step: at });
    if (!answer.go) { keep(null); return; }     // the assistant recorded why
    const link = [...document.querySelectorAll('a[href]')].find((a) => !mine(a) && path(a.getAttribute('href')) === steps[at].url);
    if (!link) return report(run, 'failed', `stopped before step ${at + 1}: no link to ${steps[at].url} on ${location.pathname}`);
    keep({ ...run, at: at + 1 });
    link.click();
  }
  window.WebHost.run = (execution) => {
    const run = { candidate_id: execution.candidate_id, revision: execution.revision, component: execution.component, content: execution.content };
    if (run.component === 'FormFill') return fillAndSubmit(run);
    if (run.component === 'Route') return follow(run);
    return report(run, 'failed', `this host cannot do a ${run.component}`);
  };
  async function resume() {
    const run = pending();
    if (!run) return;
    if (run.component === 'Route') return follow(run);
    if (run.submitted) {
      const ok = document.querySelector('[data-region="confirmation"]');
      return report(run, ok ? 'done' : 'failed', ok ? text(ok) : `the site did not confirm: ${document.title}`);
    }
  }

  // The page is observed before anything else: a run that continues here is
  // judged against the page as it is now.
  observe(true).then(resume).then(refresh);
  setInterval(refresh, 400);
})();
