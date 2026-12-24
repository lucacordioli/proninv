# The freeze and this publication

The core was frozen in the development repository: 95 files at the first
freeze (`core-manifest.json`), 99 at the final one (`core-manifest-v2.json`). Every result in `../` was produced on those files.

Before this repository was shared, one textual clean-up was applied to every
file in it, core files included:

1. **Renames.** Real people, organisations and mail domains that appeared in
   examples, prompts and tests were replaced by fictional ones, the same one
   everywhere, so a prompt and the test or recorded trace that quotes it still
   agree.
2. **Notes.** Comments that attributed a design note to a named person keep
   the note and its date and lose the name.

Because a rename changes bytes, the hashes in the two manifests here are those
of the published files, and the two archives hold the published text. Each
manifest keeps, in `development_manifest_sha256`, the hash of the manifest
file it replaces.

The field `git_head_at_freeze` of each manifest names a commit of the
development repository. It is kept because the tools read it; this repository
starts from a single commit, so it cannot be looked up here.

## What changed in the 99 core files

26 of the 99 files changed; 73 are byte-identical to the development freeze.

| Kind of change | Files |
|---|---:|
| Python, comments and docstrings only (the syntax tree without docstrings is identical) | 13 |
| Python, text inside string literals: names in prompt examples and messages (the syntax tree with string contents blanked is identical) | 8 |
| Rust, JavaScript and HTML: comments only | 4 |
| JavaScript contract suite: one example mail address in a test value | 1 |
| Any statement, expression, signature or control flow | 0 |

The eight Python files whose string literals changed are
`action/action_query_builder.py`, `action/commitment_detector.py`,
`action/skills/calendar.py`, `action/skills/email.py`,
`action/slot_filling.py`, `pipeline/card_reviser.py`,
`pipeline/request_reader.py` and `recall/recall_trigger.py`, all under
`services/assistant/assistant/`. Six of them hold text sent to the model (a
prompt or a schema description); `commitment_detector.py` and
`recall_trigger.py` hold a message. The prompts therefore differ from the
ones the study ran on by the names in their examples and by nothing else.

## A label renamed after publication (21 December 2026)

The card's button that asks for another answer was labelled "Again"; the
paper calls it "Regenerate", and the label now says so. The word was replaced
wherever it named the button: the two labels (`apps/proninv/ui/banner.html`,
`apps/proninv/src/tray.rs`), one line of the experimenter's page
(`pipeline/wizard.html`), and the comments, docstrings and test names that
called a second press "an Again". Identifiers (`next`, `again`) are unchanged.

Thirteen core files hold the word, so the same substitution was applied to
the two archives and the manifests were re-hashed, as for the renames above.
In the seven Python files among them only comments and docstrings changed
(the syntax tree without docstrings is identical); no line was added or
removed; no text sent to the model contains the word, so the recorded
model-call trace is untouched. `tools/manifest.py verify` reports "99 frozen
core files; none differ" and the interface tests pass.

## How it was checked

- Every core file of the development checkout hashed to the development
  manifest before the clean-up.
- Every published core file equals the clean-up applied to its development
  file, byte for byte.
- Outside the core, some files were edited further for publication, and no
  core file is among them: references to material that is not part of this
  repository were removed or reworded, the version of the test generator was
  fixed, documents of the study and of the validation were brought in line
  with what was run, and commit identifiers of the development repository
  were taken out of the text.
- The repository was then reduced to what the paper shares: the core, the
  ProNInv implementation, the browser instantiation and the evaluation. The
  design documents, the exported copy of the prompts, the material of the
  user study, the per-package READMEs and diagrams, the check that
  compared the code with the design documents, the code that compared
  memory designs offline (dataset loaders and evaluation, not reported in
  the paper), and the memory backends the application does not use were
  removed. Comments and
  docstrings, including those of core files, still name some of them
  (`docs/architecture/…`, `AGENTS.md`, `architecture.svg`); those names point
  at the development repository.
- Last, still outside the core, what a fresh copy needs to run was put
  right: the exact versions of each test image's dependencies were written
  down (`constraints.txt` beside each `pyproject.toml`), the example settings
  and the file that starts the services together were corrected, and the
  build script of the desktop application no longer needs files that are
  not here or that only the development Mac held: it fetches screenpipe's
  source and every model itself, each pinned by digest, and was run from an
  empty home folder to a working application.
- The clean-up is a fixed list of textual substitutions; it adds and removes
  no line.
- After the clean-up: `tools/manifest.py verify` reports "99 frozen core
  files; none differ", the recorded model-call trace
  (`services/assistant/validation/trace/`) is reproduced call for call, and
  the contract suites, extension scenarios, compositions and hostile cases
  pass.
