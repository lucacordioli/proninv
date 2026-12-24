#!/bin/sh
# The pages' JavaScript: a syntax check of every inline script and the unit
# tests of the pure helpers in ui/components.js. Needs node (>= 18).
#
# Every inline script, not just the first: the page's real script is the last
# one, and a duplicate `const` in it shipped unnoticed for a whole day, which
# kills the entire script and leaves the window showing its static HTML only
# (2026-09-23).
set -eu
cd "$(dirname "$0")/.."
tmp="${TMPDIR:-/tmp}/proninv-ui-check.$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
for page in index banner; do
  python3 - "ui/$page.html" "$tmp/$page.js" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
blocks = re.findall(r"<script>(.*?)</script>", s, re.S)
if not blocks:
    sys.exit(f"{sys.argv[1]}: no inline script found")
# one block per scope, so a name reused across scripts is not a false alarm
out = "\n".join("{" + b + "\n}" for b in blocks)
open(sys.argv[2], "w").write(out)
print(f"ui/{sys.argv[1].split('/')[-1]}: {len(blocks)} inline script(s)")
PY
  node --check "$tmp/$page.js" && echo "  parses"
done
node --check ui/components.js && node --check ui/card.js && node --check ui/banner_state.js && echo "ui/*.js parse"
# The views: every file in ui/adapters/, so a new one needs no line here.
for view in ui/adapters/*.js; do node --check "$view"; done && echo "ui/adapters/*.js parse"
# The unit tests, then the contracts every view passes unmodified (the default
# card and each view named in ui/adapters/index.js) and the conformance checks,
# then each extension's own tests (tests/ui/adapters/), the compositions and
# the hostile set of the architectural validation.
node --test 'tests/ui/*.test.js' 'tests/ui/contracts/*.test.js' 'tests/ui/adapters/*.test.js' 'tests/ui/compositions/*.test.js' 'tests/ui/hostile/*.test.js'
