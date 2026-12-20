#!/bin/sh
# Fetch screenpipe at the pinned MIT commit and apply our patch.
#
#   capture/fetch-screenpipe.sh
#
# screenpipe is not redistributed in this repository. This script clones the
# upstream tag `app-v2.5.27` into capture/screenpipe, checks that it is the
# commit the patch was written against, and applies capture/screenpipe.patch
# (the local modifications).
#
# The tag is the last one published under the plain MIT License. The clone
# also contains upstream's `ee/` folder, which has its own licence; nothing
# in this repository builds or uses it.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM="${SCREENPIPE_UPSTREAM:-https://github.com/mediar-ai/screenpipe.git}"
TAG="app-v2.5.27"
COMMIT="54ecdf8d77799b2b42ad4964931bfac906f4b2e5"
DEST="$HERE/screenpipe"

if [ -e "$DEST" ]; then
  echo "capture/screenpipe already exists; remove it to fetch again" >&2
  exit 1
fi

git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$TAG" "$UPSTREAM" "$DEST"
got="$(git -C "$DEST" rev-parse HEAD)"
if [ "$got" != "$COMMIT" ]; then
  echo "tag $TAG is at $got, expected $COMMIT: the patch may not apply" >&2
  exit 1
fi

# `git apply` refuses a partial application, so the tree is either patched
# completely or left as upstream.
git -C "$DEST" apply --whitespace=nowarn "$HERE/screenpipe.patch"
echo "screenpipe $TAG ($COMMIT) fetched and patched in capture/screenpipe"
