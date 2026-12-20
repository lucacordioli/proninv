// The **bridge** of the web instance's host (docs/architecture/services/web-assistant.md;
// presentation adapters of the architectural model, the architectural model figure of the paper).
//
// The card of the desktop app (apps/proninv/ui/card.js, part of the frozen
// core) reaches its host through the desktop shell's `invoke`. In a web page
// there is no shell: this file stands where it stands and answers the same
// four commands over HTTP, so that card.js and its view registry are loaded in
// the page as they are.
//
//   capabilities   GET  /capabilities
//   execute        POST /confirm, then the approved draft is done in the page
//                  (content.js `WebHost.run`) and reported with POST /executed
//   needed         nothing is missing that the card must ask for
//   log_line       the page's console
(function () {
  const base = window.__ASSISTANT__;
  const call = (path, body) => fetch(base + path, body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
    .then((r) => r.json().then((j) => (r.ok ? j : Promise.reject(new Error(j.detail || r.statusText)))));
  window.WebHost = { call, base };
  window.__TAURI__ = { core: { invoke: async (cmd, args) => {
    if (cmd === 'capabilities') return call('/capabilities');
    if (cmd === 'needed') return [];
    if (cmd === 'log_line') { console.log('[assistant]', args.line); return null; }
    if (cmd === 'execute') {
      const edited = args.overrides && Object.keys(args.overrides).length ? { ...args.content, ...args.overrides } : null;
      const confirm = await call('/confirm', { proposal_id: args.proposalId, candidate_id: args.candidateId, revision: args.revision, approved: args.approved, edited_content: edited });
      const said = confirm.outcome || {};
      const stands = said.outcome === 'approved' || said.outcome === 'edited';
      // An approval that stands and hands nothing over was already given (the other interface): it runs once.
      if (args.approved && !confirm.execution) return stands ? { confirm, outcome: { executed: false, summary: 'already approved' }, error: null }
        : { confirm, outcome: null, error: `nothing executed: ${said.detail || said.outcome}` };
      if (confirm.execution) window.WebHost.run(confirm.execution);
      return { confirm, outcome: confirm.execution ? { executed: false, summary: 'handed to the page' } : null, error: null };
    }
    return {};
  } } };
})();
