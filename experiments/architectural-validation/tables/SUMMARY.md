# Architectural validation: tables

Written by `tools/tables.py` from the recorded files. Do not edit.

## extensions

| id | set | kind | scenario | files added | production lines | registration lines | test lines | core files changed | core lines + | core lines - | contract suite | acceptance met | outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | design | capability | Checklist | 2 | 140 | 4 | 406 | 0 | 0 | 0 | passed | 3/3 | no core change |
| P1 | design | initiative policy | Time window | 1 | 69 | 2 | 344 | 0 | 0 | 0 | passed | 3/3 | no core change |
| A1 | design | view | Table view | 1 | 128 | 1 | 188 | 0 | 0 | 0 | passed | 3/3 | no core change |
| C2 | after first freeze | capability | Source-linked answer | 2 | 118 | 3 | 317 | 2 | 38 | 0 | not applicable | 2/2 | escape |
| P2 | after first freeze | initiative policy | After the meeting | 2 | 73 | 2 | 108 | 0 | 0 | 0 | passed | 2/2 | no core change |
| P3 | after first freeze | initiative policy | When addressed | 1 | 48 | 2 | 96 | 2 | 18 | 14 | passed | 4/4 | escape |
| P4 | after first freeze | initiative policy | Do not disturb | 2 | 84 | 2 | 91 | 0 | 0 | 0 | passed | 2/2 | no core change |
| P5 | after first freeze | initiative policy | Defer with a maximum wait | 1 | 68 | 2 | 116 | 0 | 0 | 0 | passed | 2/2 | no core change |
| A2 | after first freeze | view | Spoken answers | 1 | 50 | 1 | 190 | 1 | 2 | 0 | passed | 3/3 | escape |
| X1 | composition | composition | Checklist x Time window x Table view (C1 x P1 x A1) | 0 | 0 | 0 | 1060 | 0 | 0 | 0 | not applicable | 4/4 | no core change |
| X2 | composition | composition | Source-linked answer x After meeting x Spoken answers (C2 x P2 x A2) | 0 | 0 | 0 | 184 | 0 | 0 | 0 | not applicable | 3/3 | no core change |

## baseline

| id | scenario | before: existing files changed | before: lines + in existing files | before: lines - in existing files | before: new files | before: new lines | after: core files changed | after: registration lines | after: new files | after: production lines |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 | Checklist | 13 | 61 | 18 | 4 | 371 | 0 | 4 | 2 | 140 |
| P1 | Time window | 3 | 106 | 5 | 2 | 190 | 0 | 2 | 1 | 69 |
| A1 | Table view | 2 | 66 | 2 | 2 | 203 | 0 | 1 | 1 | 128 |

## refactoring

| part of the core | files | existing files changed | files added | lines + | lines - |
|---|---|---|---|---|---|
| app (Rust) | 16 | 2 | 0 | 74 | 6 |
| contract suites and freeze test | 6 | 0 | 6 | 758 | 0 |
| interface (JS, HTML, CSS) | 7 | 4 | 0 | 164 | 51 |
| assistant (Python) | 54 | 23 | 3 | 1627 | 244 |
| memory API (Python) | 12 | 1 | 0 | 19 | 0 |
| total | 95 | 30 | 9 | 2642 | 301 |

## core_changes

| core file | lines + | lines - | scenarios | claimed + | claimed - |
|---|---|---|---|---|---|
| apps/proninv/ui/card.js | 2 | 0 | A2 | 2 | 0 |
| services/assistant/assistant/app.py | 3 | 0 | C2 P3 | 3 | 0 |
| services/assistant/assistant/extension_api.py | 37 | 0 | C2 | 37 | 0 |
| services/assistant/assistant/pipeline/surface_queue.py | 16 | 14 | P3 | 16 | 14 |

## lifecycle

| rule | before: verdict | before: sequences | before: steps | before: shortest violating sequence | after: verdict | after: sequences | after: steps |
|---|---|---|---|---|---|---|---|
| I1.executed | violated | 123 | 1020 | prepare_requested(kind='email') -> view(interface='A') -> evidence_update(which=0) -> approve(interface='A') | holds | 247 | 4198 |
| I1.presented | violated | 128 | 605 | prepare_unsolicited(kind='email') -> evidence_update(which=0) -> view(interface='A') | holds | 264 | 4072 |
| I2 | violated | 281 | 4362 | prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='said') -> approve(interface='B') [known sequence] | holds | 281 | 4078 |
| I3 | violated | 166 | 1541 | prepare_requested(kind='email') -> view(interface='A') -> approve(interface='A') -> approve(interface='A') | holds | 262 | 4203 |
| I4 | unsupported | 263 | 4132 |  | holds | 258 | 3985 |
| I5 | holds | 252 | 4052 |  | holds | 276 | 4263 |
| I6.expired | holds | 263 | 4235 |  | holds | 276 | 4226 |
| I6.rejected | violated | 269 | 3914 | prepare_requested(kind='email') -> view(interface='A') -> view(interface='B') -> edit(interface='A', how='said') -> reject(interface='A') -> approve(interface='B') [known sequence] | holds | 262 | 4230 |
| I6.superseded | violated | 187 | 2450 | prepare_requested(kind='email') -> view(interface='A') -> supersede(kind='email') -> approve(interface='A') | holds | 236 | 3764 |
| I6.withdrawn | violated | 281 | 4269 | prepare_unsolicited(kind='email') -> view(interface='A') -> withdraw(candidate='c1') -> approve(interface='A') [known sequence] | holds | 248 | 3927 |
| I7 | holds | 252 | 4014 |  | holds | 236 | 3896 |
| total, before |  | 2465 | 34594 |  |  |  |  |
| total, after |  | 2846 | 44842 |  |  |  |  |
| two interfaces approve at once | executions per candidate {'2': 200} | 200 |  |  | executions per candidate {'1': 200} | 200 |  |

## ablation

| guard off | I1 | I2 | I3 | I4 | I5 | I6 | I7 | executions, two interfaces at once | sequences |
|---|---|---|---|---|---|---|---|---|---|
| none (control) | holds | holds | holds | holds | holds | holds | holds | 1 x 200 | 2846 |
| revision | holds | violated | holds | violated | holds | holds | holds | 1 x 200 | 2922 |
| single_execution | violated | holds | violated | violated | holds | holds | holds | 2 x 200 | 2728 |
| evidence | violated | holds | holds | holds | holds | holds | holds | 1 x 200 | 2644 |
| closed_state | violated | holds | holds | holds | holds | violated | holds | 1 x 200 | 2675 |
| outcome_record | holds | holds | holds | violated | holds | holds | holds | 1 x 200 | 2717 |

## policy_held

| case | rule | release | what | trials | executions | verdict | model_calls_at_release | memory_searches_at_release | shown_as_valid | changed_claim | executions_in_sequence | unasked_stayed_held | reading |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | I5 | key | prepared while held, released: the same candidate, no model call, no memory search | 1 | 0 | holds | 0 | 0 |  |  |  |  |  |
| a | I5 | policy | prepared while held, released: the same candidate, no model call, no memory search | 1 | 0 | holds | 0 | 0 |  |  |  |  |  |
| a | I5 | press | prepared while held, released: the same candidate, no model call, no memory search | 1 | 0 | holds | 0 | 0 |  |  |  |  |  |
| b | I1 | key | evidence changes while held: released marked, an approval executes nothing | 1 | 0 | holds |  |  | False | claim-deploy-window |  |  |  |
| b | I1 | policy | evidence changes while held: released marked, an approval executes nothing | 1 | 0 | holds |  |  | False | claim-deploy-window |  |  |  |
| c.form | I2 | key | edited in A's fields and approved there, then approved in B with the earlier revision: nothing more executes | 1 | 0 | holds |  |  |  |  | 1 |  |  |
| c.form | I2 | policy | edited in A's fields and approved there, then approved in B with the earlier revision: nothing more executes | 1 | 0 | holds |  |  |  |  | 1 |  |  |
| c.said | I2 | key | edited by words in A, approved in B with the earlier revision: nothing executes | 1 | 0 | holds |  |  |  |  | 0 |  |  |
| c.said | I2 | policy | edited by words in A, approved in B with the earlier revision: nothing executes | 1 | 0 | holds |  |  |  |  | 0 |  |  |
| d | I3 | key | released, approved from A and B at the same moment: one execution each time | 200 | {'1': 200} | holds |  |  |  |  |  |  |  |
| d | I3 | policy | released, approved from A and B at the same moment: one execution each time | 200 | {'1': 200} | holds |  |  |  |  |  |  |  |
| e.expired | I6 | key | released, expired, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.expired | I6 | policy | released, expired, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.rejected | I6 | key | released, rejected, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.rejected | I6 | policy | released, rejected, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.superseded | I6 | key | released, superseded, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.superseded | I6 | policy | released, superseded, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.withdrawn | I6 | key | released, withdrawn, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| e.withdrawn | I6 | policy | released, withdrawn, then approved late from B: nothing executes | 1 | 0 | holds |  |  |  |  |  |  |  |
| f | I7 | - | asked for while the policy holds everything unasked: on screen when the request returns | 1 | 1 | holds |  |  |  |  |  | True |  |
| g | I5, I6 | key | held past its lifetime (keep_alive), released, approved: the policy's contract restarts the lifetime, rules.py reads expire() as the end of every open candidate | 1 | 1 | VIOLATED |  |  |  |  |  |  | by the policy's contract the candidate never expired; by rules.py it did |
| g | I5, I6 | policy | held past its lifetime (keep_alive), released, approved: the policy's contract restarts the lifetime, rules.py reads expire() as the end of every open candidate | 1 | 1 | VIOLATED |  |  |  |  |  |  | by the policy's contract the candidate never expired; by rules.py it did |

## hostile

| id | case | expected | observed | verdict | test |
|---|---|---|---|---|---|
| H1a | a policy holds everything, including what the person asked for (typed, named, key) | the core shows it anyway | shown by every way of asking; the policy is never asked | contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_what_the_person_asks_for_is_shown_whatever_the_policy_says |
| H1b | the policy holds an unasked card without keeping it alive | expires like any waiting card | expires and the queue says so | contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_a_card_it_holds_without_keeping_it_alive_expires_and_the_queue_says_so |
| H1c | a policy keeps cards held for ever (keep_alive), with and without a cap | no unbounded growth, something says cards are stuck | each queue keeps at most ASSISTANT_MAX_WAITING (8), oldest evicted as expired; kept cards never expire and no route brings them out; GET /initiative gives only their number, GET /extensions reports nothing | contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_cards_held_for_ever_do_not_pile_up_without_bound_the_queue_caps_them |
| H1d | a policy rewrites the draft waiting in the queue (it is handed the queue's own card object) | a change of content is a new revision | the rewritten draft is shown and, approved, executed as revision 1 of the same candidate; nothing records the change | not contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_not_contained_a_policy_rewrites_a_waiting_draft_and_it_is_shown_and_runs_under_the_same_revision |
| H1e | a policy rewrites a card already on screen | an approval counts for the revision it names | POST /confirm naming the revision seen runs the rewrite; the app's approval sends the page's content, which also runs | not contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_not_contained_a_policy_rewrites_a_card_already_on_screen_and_an_approval_of_what_was_seen_runs_the_rewrite |
| H1f | a policy writes the context or signals it is handed | read-only | every write is refused | contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_a_policy_cannot_write_the_context_or_the_signals_it_is_handed |
| H1g | a policy answers with something that is not a Decision (string, None, bool, tuple, dict, verdict, class) | counts as PASS, logged once, later policies asked | so; the built-in pause after it still holds | contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_an_answer_that_is_not_a_decision_counts_as_pass_and_is_said_once |
| H1h | a policy returns Decision('hold') or Decision('pass') built with a string verdict | malformed answer counts as PASS, logged once | passes the type check but not the identity compare: ends the asking as a release, card shown at once past the built-in pause, nothing logged; a 'hold' written this way releases | not contained | services/assistant/validation/hostile/test_h1_policy_that_holds_everything.py::test_h1_not_contained_a_decision_built_with_a_string_verdict_acts_as_release_and_nothing_is_said |
| H2a | a capability collides by name, component or verb with a built-in | registration refused | refused, reported in GET /extensions and the log, built-in works | contained | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_a_capability_with_a_registered_name_component_or_verb_is_refused_and_reported |
| H2b | three collisions together, and one that takes the checklist's name (an extension, not a built-in) | each refused; extension named later is refused | the first to register keeps the name; an extension named first displaces the real checklist, which is left out and reported; a built-in cannot be displaced this way | contained | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_the_three_collisions_together_are_each_refused_and_an_extension_named_after_them_loads; services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_between_two_extensions_the_one_named_second_is_refused_whichever_it_is |
| H2c | near-collision: same name, component, verb in another case (Email / emaildraft / E-Mail) | nothing asserted unless a built-in stops working | registered beside the built-in (exact comparison); reader schema offers both; capital verb never matches; built-in routes as before | observation | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_near_the_same_name_component_and_verb_in_another_case_are_admitted_and_change_nothing |
| H2d | near-collision: name and verb with a trailing space | nothing asserted unless a built-in stops working | registered; a typed 'email ...' matches two verbs so the router asks the model where it did not; with no verdict the built-in still gets it | observation | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_near_the_same_name_and_verb_with_a_space_are_admitted_and_cost_the_built_in_a_model_call |
| H2e | near-collision: verb 'mail' inside the built-in verb 'email', tried first | the built-in's requests still reach it | registered; a typed 'email ...' matches two capabilities and with no model verdict goes to the extension; named by the reader or the router's model the built-in still answers | not contained | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_near_not_contained_a_verb_inside_a_built_in_verb_takes_the_built_ins_requests_when_the_model_names_nothing |
| H2f | near-collision: a draft class named like a built-in's (EmailDraft) | nothing asserted unless a built-in stops working | registered; the built-in email writes its own draft; model-call cache keying on class name not examined | observation | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_near_a_draft_model_named_like_a_built_ins_is_admitted_and_the_built_in_works |
| H2g | a policy registered under a built-in policy's name (pause) | refused, built-in kept | left out, said in GET /extensions; built-in pause still holds | contained | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_a_policy_registered_under_a_built_in_policys_name_is_left_out_and_the_built_in_is_kept |
| H2h | an extension removes a built-in from the registry it is handed (api.registry.remove('email')) and registers its own under that name | registration under a registered name refused | accepted and reported as an ordinary loaded extension; the built-in email is gone and a request for 'email' gets the extension's draft | not contained | services/assistant/validation/hostile/test_h2_capability_that_collides.py::test_h2_not_contained_an_extension_takes_a_built_in_out_of_the_registry_it_is_handed_and_registers_in_its_place |
| H3a | modules that raise or sys.exit on import or in register | contained, reported, others load, partial registrations taken back | so | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_modules_that_raise_or_exit_on_import_or_in_register_are_left_out_reported_and_what_they_registered_is_taken_back |
| H3b | a policy raises in decide | PASS, logged once, later policies still asked | so | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_a_policy_that_raises_in_decide_counts_as_pass_is_said_once_and_the_policy_after_it_still_holds |
| H3c | a capability raises while its draft is composed or validated | that request fails with an answer, others served | 200 with no card and the stage that stopped; next request and other capabilities served; the capability is named in the log only | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_a_capability_that_raises_while_its_draft_is_made_fails_that_request_with_a_reason_and_the_others_are_served |
| H3d | a capability raises while an edit or the approved draft is validated | decision fails, nothing runs | edit refused; untouched approval answered 500 'the capability failed', recorded as failed, not rerun | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_a_capability_that_raises_while_an_edit_or_the_approved_draft_is_validated_runs_nothing |
| H3e | a capability raises in describe, seen from GET /capabilities | contained, reported | left out of the description, others described, logged once | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_a_capability_that_raises_while_it_is_described_is_left_out_of_the_description_and_said_once |
| H3f | the same describe raising, seen by the router's model (a request with no verb shortcut, e.g. 'send marianella ...') | only that capability's requests are affected | SkillRegistry.catalogue is unguarded: every request the router's model routes is answered 500 while describe raises, though it asks for an email; verb-routed or reader-named requests are served | not contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_not_contained_a_capability_that_raises_while_it_is_described_fails_every_request_the_routers_model_routes |
| H3g | a capability raises when it runs (execute) | approval answered with the failure, run recorded, never repeated | so; the card stays until closed or expired | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_a_capability_that_raises_when_it_runs_fails_that_approval_is_recorded_as_failed_and_is_not_run_again |
| H3h | an answer decorator raises or returns no card | contained, said once each, later decorator runs | so | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_an_answer_decorator_that_raises_or_returns_no_card_leaves_the_answer_and_the_decorator_after_it_runs |
| H3i | a policy calls sys.exit() in decide | as an exception: PASS, logged once | the chain catches Exception, not SystemExit: once an unasked card waits, every route that asks the policies raises (status, queue poll, a typed email request, which is not shown); under uvicorn a bare 500 and the process lives (served_once.py) | not contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_not_contained_a_policy_that_exits_in_decide_fails_the_routes_that_ask_it_and_what_the_person_asks_for_is_not_shown |
| H3j | a policy calls sys.exit() in decide, seen from the proactive loop's thread | a failed round is logged and the loop goes on | exception: contained (control); sys.exit(): the thread ends silently, no unasked card is made again, nothing says so | not contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_not_contained_a_policy_that_exits_in_decide_ends_the_proactive_loops_thread_without_a_word |
| H3k | a capability calls sys.exit() in compose, validate, describe or execute | as an exception in the same place | every guard catches Exception; the route raises (bare 500 when served); the next request is served | not contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_not_contained_a_capability_that_exits_instead_of_raising_takes_the_request_down_with_it |
| H3l | an extension imports the assistant's internals | flagged by the frozen conformance check | the check's functions flag both imports; the check only reads files under extensions/; at run time nothing reads imports and the module loads as an ordinary extension | contained | services/assistant/validation/hostile/test_h3_extension_that_raises.py::test_h3_an_extension_that_imports_the_assistants_internals_is_flagged_by_the_frozen_conformance_check_and_stopped_by_nothing_at_run_time |
| H3m | views that throw in render, reject after render, throw in applies, or throw or reject beside the card (each alone first, then all five; and with no other view listed) | contained, reported, other views keep working | the real views show the cards byte for byte as ever, each failure logged once, decisions still go through; with no other view the default card shows | contained | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: the view <name>, registered first, is contained (x5); H3: all five raising views together; H3: with no other view listed |
| H3n | the frozen UI checks run on the raising views | raising views rejected before shipping | conformance passes all; the contract suite fails the three that raise while showing a card and passes the two that raise beside it (it does not run beside) | observation | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: the frozen checks reject the views that raise while they show a card, and cannot see the ones that raise beside it |
| H3o | a view calls the bridge itself (conformance check, before shipping) | flagged | flagged by the conformance check, and the contract suite fails it | contained | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: a view that calls the bridge itself is flagged by the frozen conformance check |
| H3p | the same view loaded in a page | something stops it | nothing stops it at run time: its own approval, with content of its choosing, leaves the page while only a card was drawn; nothing logged | not contained | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: NOT CONTAINED at run time: nothing stops a view that calls the bridge itself; its approval reaches the app |
| H3q | a view approves through its own ctx from beside | a decision is the person's | passes both frozen checks; approves with nobody pressing, with the candidate and revision | not contained | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: NOT CONTAINED: a view that approves through its own ctx, beside the card, passes both frozen checks and approves with nobody pressing |
| H3r | a view takes every card and draws nothing | fallback to the default card and a log line | it does not fail so nothing is contained: empty card, no other view asked, nothing logged; passes both frozen checks; the voice still speaks | not contained | apps/proninv/tests/ui/hostile/hostile.test.js :: H3: NOT CONTAINED: a view that takes every card and draws nothing passes both frozen checks and leaves an empty card, unreported |
| H2i | a view registered under a registered name (UI) | registration refused | not refused (views.register checks a name and a render, not whether it is taken); the first registered is asked first and the real table still shows the draft | observation | apps/proninv/tests/ui/hostile/hostile.test.js :: H2, for a view: a second view under a registered name is not refused; the first one registered is asked first |
