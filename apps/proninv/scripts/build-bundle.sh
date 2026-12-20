#!/usr/bin/env bash
# Builds proninv.app with everything inside it: the Python services, the
# screenpipe capture binary, ffmpeg, Ollama, the Swift helper, every model
# (whisper, VAD, speaker, the three local writers) and, when SEED_MEMORY
# names one, a starting memory. Nothing is downloaded when the app first runs.
#
#   scripts/build-bundle.sh stage        # stages 1-8: everything cargo tauri build needs, no build
#   scripts/build-bundle.sh all          # stage + cargo tauri build + verify
#   scripts/build-bundle.sh python       # one stage by name (preflight screenpipe ffmpeg ollama helper python models seed build sign dmg verify)
#
# Every stage is idempotent; outputs go to binaries/ (Tauri externalBin, named
# <name>-<target>) and dist/ (Tauri resources). Both are gitignored.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"           # apps/proninv
ROOT="$(cd "$HERE/../.." && pwd)"                   # repository
# shellcheck source=versions.env
source "$HERE/scripts/versions.env"
BIN="$HERE/binaries"; DIST="$HERE/dist"; DL="$HERE/.downloads"
# Signing identity: CODESIGN_IDENTITY, else the self-signed "proninv dev"
# certificate when the login keychain has one (scripts/make-identity.sh),
# else ad-hoc ("-"). A stable identity keeps the TCC grants (microphone,
# screen recording, automation) across rebuilds; ad-hoc resets them.
# The keychain may still ask for permission to use the key (a dialog the
# first time; "Always Allow" ends it, or scripts/make-identity.sh's
# partition-list step): the identity is used only if a probe signs a scratch
# file within five seconds, else the build stays ad-hoc and says so.
sign_probe() {  # identity -> 0 if codesign works without a prompt
  local f; f="$(mktemp)"; cp /bin/ls "$f"
  codesign --force -s "$1" "$f" >/dev/null 2>&1 & local pid=$!
  local n=0; while kill -0 $pid 2>/dev/null && [ $n -lt 50 ]; do sleep 0.1; n=$((n+1)); done
  if kill -0 $pid 2>/dev/null; then kill $pid 2>/dev/null; wait $pid 2>/dev/null; rm -f "$f"; return 1; fi
  wait $pid; local rc=$?; rm -f "$f"; return $rc
}
ADHOC_REASON=""
# Output is read into a variable before it is searched, here and below: under
# `pipefail` a `cmd | grep -q` fails when grep leaves before cmd has finished
# writing, and the answer would then be read as "no match".
HAVE_DEV_IDENTITY=0
case "$(security find-identity -p codesigning 2>/dev/null || true)" in *'"proninv dev"'*) HAVE_DEV_IDENTITY=1 ;; esac
if [ -n "${CODESIGN_IDENTITY:-}" ]; then IDENTITY="$CODESIGN_IDENTITY"
elif [ "$HAVE_DEV_IDENTITY" = 1 ] && sign_probe "proninv dev"; then IDENTITY="proninv dev"
else
  IDENTITY="-"
  if [ "$HAVE_DEV_IDENTITY" = 1 ]; then
    ADHOC_REASON="'proninv dev' is in the keychain but codesign cannot use it without a prompt"
  else
    ADHOC_REASON="no 'proninv dev' identity in the login keychain"
  fi
fi
# Ad-hoc signing is a refusal, not a fallback: every TCC grant (microphone,
# screen recording, automation) is filed against the signature, so an ad-hoc
# rebuild resets them and the app asks for the microphone again — which is
# exactly what "grant once" cannot afford (2026-09-22).
require_identity() {
  [ "$IDENTITY" = "-" ] || return 0
  local why="${ADHOC_REASON:-CODESIGN_IDENTITY is \"-\", which is ad-hoc}"
  if [ "${ALLOW_ADHOC:-0}" = "1" ]; then
    [ -n "${ADHOC_SAID:-}" ] || echo "[bundle] WARNING: signing ad-hoc ($why). ALLOW_ADHOC=1, so this is allowed: every microphone and screen-recording grant will be asked for again."
    ADHOC_SAID=1
    return 0
  fi
  die "$why.
  Ad-hoc signing resets every permission grant on each rebuild, so it is refused here.
  Fix it:   apps/proninv/scripts/make-identity.sh     (creates the certificate and lets codesign use it without a prompt)
  Or set:   CODESIGN_IDENTITY=\"<your identity>\"
  Throwaway build, grants may reset:  ALLOW_ADHOC=1 scripts/build-bundle.sh build"
}
STRICT="${STRICT:-0}"
NEED_FREE_GB="${NEED_FREE_GB:-30}"   # preflight warns below this
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DL/uv-cache}"   # uv is a build tool only; keep its cache with the other downloads
mkdir -p "$BIN" "$DIST" "$DL"
say() { printf '\033[1m[bundle] %s\033[0m\n' "$*"; }
die() { echo "[bundle] ERROR: $*" >&2; exit 1; }

sha_check() {  # file expected-sha name
  local got; got=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ -z "$2" ]; then
    echo "  sha256 of $3: $got  (pin it in scripts/versions.env)"
    if [ "$STRICT" = "1" ]; then die "$3: no sha256 pinned and STRICT=1"; fi
  elif [ "$got" != "$2" ]; then
    die "$3: sha256 mismatch ($got != $2). If upstream published a newer $3, check it and pin its version and digest in scripts/versions.env"
  fi
}
# A download lands as <dest>.part and is renamed when complete, so a file
# that exists is whole and an interrupted one is resumed, not trusted.
fetch() {  # url dest
  [ -s "$2" ] && return 0
  say "fetching $1"
  local bar=-sS; [ -t 2 ] && bar=-#
  mkdir -p "$(dirname "$2")"
  curl -fL "$bar" --retry 5 --retry-delay 3 -C - -A "proninv-build" -o "$2.part" "$1" || return 1
  mv -f "$2.part" "$2"
}

# One pinned model file in the bundle: kept when it is already there and
# right, else cloned from this Mac's own cache when that holds the pinned
# file (cp -c, an APFS clone, costs no disk), else fetched. Always checked.
stage_file() {  # dest cached-copy url sha256 name
  local have=""; [ -s "$1" ] && have=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ -z "$have" ] || { [ -n "$4" ] && [ "$have" != "$4" ]; }; then
    /bin/rm -f "$1"; mkdir -p "$(dirname "$1")"
    if [ -s "$2" ] && { [ -z "$4" ] || [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$4" ]; }; then
      cp -c "$2" "$1" 2>/dev/null || cp -f "$2" "$1"
    else
      fetch "$3" "$1" || die "could not fetch $5 from $3"
    fi
  fi
  sha_check "$1" "$4" "$5"
}

stage_preflight() {
  say "preflight"
  [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ] || die "the application is built on an Apple-silicon Mac; this is $(uname -s) $(uname -m)"
  local t how
  for t in xcrun codesign git curl shasum unzip python3 cargo uv node cmake; do
    case "$t" in
      xcrun|codesign|git|python3) how="install Xcode, then: sudo xcode-select -s /Applications/Xcode.app" ;;
      cargo) how="install Rust: https://rustup.rs" ;;
      uv) how="install uv: https://docs.astral.sh/uv/getting-started/installation/" ;;
      node) how="install Node.js 18 or later: https://nodejs.org" ;;
      cmake) how="install CMake: https://cmake.org/download/ (or: brew install cmake)" ;;
      *) how="it is part of macOS" ;;
    esac
    command -v "$t" >/dev/null || die "$t not found ($how)"
  done
  cargo tauri --version >/dev/null 2>&1 || die "tauri-cli 2 not installed (cargo install tauri-cli --version '^2' --locked)"
  echo "  cargo $(cargo --version | cut -d' ' -f2), tauri-cli $(cargo tauri --version | cut -d' ' -f2), uv $(uv --version | cut -d' ' -f2), node $(node --version)"
  # What a first build writes: the screenpipe build, the application build,
  # and the models twice (once staged, once inside the application).
  local free; free=$(df -k "$HERE" | tail -1 | awk '{print int($4/1000000)}')
  if [ "$free" -lt "$NEED_FREE_GB" ]; then echo "  WARNING: $free GB free here; a first build needs about $NEED_FREE_GB GB"; fi
  if [ "$IDENTITY" = "-" ] && [ "${ALLOW_ADHOC:-0}" != "1" ]; then
    echo "  note: no signing identity this build can use (${ADHOC_REASON:-CODESIGN_IDENTITY is ad-hoc}); the build stage will stop and say how to get one, or run it with ALLOW_ADHOC=1"
  fi
}

stage_screenpipe() {
  say "screenpipe ($SCREENPIPE_PROFILE)"
  # screenpipe is not in this repository: the pinned commit, patched.
  [ -f "$ROOT/capture/screenpipe/Cargo.toml" ] || sh "$ROOT/capture/fetch-screenpipe.sh"
  local src="$ROOT/capture/screenpipe/target/$SCREENPIPE_PROFILE/screenpipe"
  if [ ! -x "$src" ] || [ "${REBUILD_SCREENPIPE:-0}" = "1" ]; then
    # SDKROOT: with both Xcode and the Command Line Tools installed, cc and
    # the linker can each pick a different SDK and the link fails; name one.
    (cd "$ROOT/capture/screenpipe" && SDKROOT="${SDKROOT:-$(xcrun --sdk macosx --show-sdk-path)}" CARGO_PROFILE_RELEASE_DEV_STRIP=false cargo build --profile "$SCREENPIPE_PROFILE" -p screenpipe-engine --bin screenpipe --features metal)
  fi
  cp -f "$src" "$BIN/screenpipe-$TARGET"
  echo "  $(du -h "$BIN/screenpipe-$TARGET" | cut -f1) $BIN/screenpipe-$TARGET"
}

stage_ffmpeg() {
  say "ffmpeg (static)"
  local zip="$DL/ffmpeg-$FFMPEG_VERSION.zip" from="$FFMPEG_URL"
  if fetch "$FFMPEG_URL" "$zip"; then
    sha_check "$zip" "$FFMPEG_SHA256" ffmpeg
  else
    # The site keeps only its newest release (see versions.env).
    [ "$STRICT" != "1" ] || die "ffmpeg $FFMPEG_VERSION is no longer at $FFMPEG_URL and STRICT=1: pin the current release in scripts/versions.env"
    # the address the "latest" link redirects to; the digest is published beside that file
    from=$(curl -fsSL -r 0-0 -A "proninv-build" -o /dev/null -w '%{url_effective}' "$FFMPEG_LATEST_URL") || die "could not fetch ffmpeg from $FFMPEG_URL or $FFMPEG_LATEST_URL"
    zip="$DL/ffmpeg-latest.zip"; /bin/rm -f "$zip" "$zip.part" "$zip.sha256"
    fetch "$from" "$zip" || die "could not fetch ffmpeg from $from"
    curl -fsSL --retry 3 -A "proninv-build" -o "$zip.sha256" "$from.sha256" || die "could not fetch the digest published at $from.sha256"
    local published; published=$(cut -d' ' -f1 "$zip.sha256")
    [ "${#published}" = 64 ] || die "$from.sha256 does not hold a sha256"
    sha_check "$zip" "$published" ffmpeg
    echo "  WARNING: ffmpeg $FFMPEG_VERSION is no longer published; using upstream's newest release, checked against the digest published beside it. Pin it in scripts/versions.env."
  fi
  (cd "$DL" && /bin/rm -rf ffmpeg-unzip && mkdir ffmpeg-unzip && unzip -q -o "$zip" -d ffmpeg-unzip)
  local found; found=$(find "$DL/ffmpeg-unzip" -type f -name ffmpeg | head -n1); [ -n "$found" ] || die "no ffmpeg in the zip"
  cp -f "$found" "$BIN/ffmpeg-$TARGET"; chmod +x "$BIN/ffmpeg-$TARGET"; xattr -c "$BIN/ffmpeg-$TARGET" 2>/dev/null || true
  file "$BIN/ffmpeg-$TARGET" | grep -q arm64 || die "ffmpeg is not an arm64 build"
  case "$(otool -L "$BIN/ffmpeg-$TARGET")" in */opt/homebrew*|*/usr/local/*) die "ffmpeg is not static" ;; esac
  mkdir -p "$DIST/licenses"; echo "ffmpeg: static macOS arm64 build from $from, GPL, https://ffmpeg.org/legal.html" > "$DIST/licenses/ffmpeg.txt"
  echo "  $("$BIN/ffmpeg-$TARGET" -version | head -n1)"
}

stage_ollama() {
  say "ollama $OLLAMA_VERSION"
  fetch "$OLLAMA_URL" "$DL/ollama-darwin.tgz"
  sha_check "$DL/ollama-darwin.tgz" "$OLLAMA_SHA256" ollama
  (cd "$DL" && /bin/rm -rf ollama-untar && mkdir ollama-untar && tar -xzf ollama-darwin.tgz -C ollama-untar)
  # The release tarball is flat: the binary, llama-server, the dylibs, the MLX
  # Metal runtimes and the licences side by side. The binary becomes an
  # externalBin; the rest goes to Resources/ollama/lib/ollama, which the app
  # passes as OLLAMA_LIBRARY_PATH. The x86 CPU variants (*.so) are dropped.
  cp -f "$DL/ollama-untar/ollama" "$BIN/ollama-$TARGET"; chmod +x "$BIN/ollama-$TARGET"
  /bin/rm -rf "$DIST/ollama-runtime"; mkdir -p "$DIST/ollama-runtime/lib/ollama" "$DIST/licenses"
  (cd "$DL/ollama-untar" && for f in *; do
    # -L: the versioned dylib symlinks become copies; tauri-build cannot walk symlinks in resources.
    case "$f" in ollama|*.so) ;; *LICENSE*|*NOTICE*) cp -f "$f" "$DIST/licenses/ollama-$f" ;; *) cp -RL "$f" "$DIST/ollama-runtime/lib/ollama/$f" ;; esac
  done)
  echo "  $("$BIN/ollama-$TARGET" --version 2>/dev/null | head -n1); libs $(du -sh "$DIST/ollama-runtime/lib/ollama" | cut -f1)"
}

stage_helper() {
  say "proninv-helper (Swift)"
  xcrun swiftc -O -framework AVFoundation -framework MediaPlayer -framework CoreAudio -framework CoreGraphics \
    -o "$BIN/proninv-helper-$TARGET" "$HERE/helpers/proninv-helper.swift"
  echo "  $(du -h "$BIN/proninv-helper-$TARGET" | cut -f1)"
}

stage_python() {
  say "python $PYTHON_VERSION runtime + services"
  local src; src="$(uv python dir)/cpython-$PYTHON_VERSION-macos-aarch64-none"
  [ -d "$src" ] || uv python install "$PYTHON_VERSION" >/dev/null
  [ -d "$src" ] || die "runtime not found at $src"
  /bin/rm -rf "$DIST/python"; cp -RL "$src" "$DIST/python"
  local py="$DIST/python/bin/python3.12"
  /bin/rm -f "$DIST/python/lib/python3.12/EXTERNALLY-MANAGED"   # uv's marker; this copy is ours to fill
  # prune what four services never need
  /bin/rm -rf "$DIST/python/lib/python3.12/"{tkinter,idlelib,turtledemo,test,ensurepip,lib2to3} "$DIST/python/lib/"{tcl*,tk*,itcl*,Tk*} "$DIST/python/share" 2>/dev/null || true
  find "$DIST/python/bin" -type f ! -name 'python3.12' -delete
  uv pip install --python "$py" --require-hashes --no-deps -r "$HERE/python/requirements.txt" >/dev/null
  uv pip install --python "$py" --no-deps \
    "$ROOT/libs/text-similarity" "$ROOT/services/turn-assembler" "$ROOT/services/window-buffer" \
    "$ROOT/services/ingest-forwarder" "$ROOT/services/memory" "$ROOT/services/memory-api" "$ROOT/services/assistant" >/dev/null
  # setuptools leaves a build/ dir in each package it built; not ours to keep
  /bin/rm -rf "$ROOT"/libs/text-similarity/build "$ROOT"/services/{turn-assembler,window-buffer,ingest-forwarder,memory,memory-api,assistant}/build
  find "$DIST/python/lib/python3.12/site-packages" -type d -name tests -prune -exec /bin/rm -rf {} + 2>/dev/null || true
  "$py" -m compileall -q "$DIST/python/lib" >/dev/null 2>&1 || true
  # LITELLM_LOCAL_MODEL_COST_MAP: litellm otherwise fetches its price table from GitHub at import; the app sets it too.
  LITELLM_LOCAL_MODEL_COST_MAP=True "$py" -c 'import memory_api, assistant, window_buffer, forwarder, litellm, fastapi; print("  imports ok")'
  echo "  $(du -sh "$DIST/python" | cut -f1) $DIST/python"
}

stage_models() {
  say "models"
  # Every file is pinned by digest in versions.env (the local models by their
  # manifests in scripts/ollama-manifests/). A file this Mac already holds
  # in one of its own caches is cloned from there (cp -c, APFS copy-on-write,
  # no disk); anything else is fetched. Fetched files stay in dist/, so a
  # second run downloads nothing.
  # whisper, in the hf-hub cache layout screenpipe reads through HF_HOME
  # (refs/main names the snapshot dir; hf_hub's Cache::get follows it).
  local hub="$DIST/models/hf/hub/models--${WHISPER_REPO/\//--}"
  mkdir -p "$hub/snapshots/main" "$hub/refs"; printf main > "$hub/refs/main"
  local f cached
  for f in $WHISPER_FILES; do
    local key="WHISPER_SHA256_${f%.bin}"; key="${key//[-.]/_}"
    cached=$(find "$HOME/.cache/huggingface/hub/models--${WHISPER_REPO/\//--}/snapshots" -name "$f" 2>/dev/null | head -n1 || true)
    stage_file "$hub/snapshots/main/$f" "${cached:-/nonexistent}" "https://huggingface.co/$WHISPER_REPO/resolve/main/$f" "${!key:-}" "$f"
  done
  # screenpipe's voice-activity and speaker models, under the names it looks for
  local sp="$DIST/models/screenpipe" spc="$HOME/Library/Caches/screenpipe"
  stage_file "$sp/vad/silero_vad_v5.onnx" "$spc/vad/silero_vad_v5.onnx" "$SILERO_VAD_URL" "$SILERO_VAD_SHA256" "the voice-activity model"
  stage_file "$sp/models/segmentation-3.0.onnx" "$spc/models/segmentation-3.0.onnx" "$SPEAKER_MODELS_URL/segmentation-3.0.onnx" "$SPEAKER_SEGMENTATION_SHA256" "the speaker segmentation model"
  stage_file "$sp/models/wespeaker_en_voxceleb_CAM++.onnx" "$spc/models/wespeaker_en_voxceleb_CAM++.onnx" "$SPEAKER_MODELS_URL/wespeaker_en_voxceleb_CAM%2B%2B.onnx" "$SPEAKER_EMBEDDING_SHA256" "the speaker embedding model"
  # the local models: the pinned manifest, and each file it names by digest
  local store="$DIST/models/ollama" wanted=" " m digest blob
  /bin/rm -rf "$store/manifests"; mkdir -p "$store/blobs" "$store/manifests/registry.ollama.ai/library"
  for m in $OLLAMA_MODELS; do
    local name="${m%%:*}" tag="${m#*:}"
    local mf="$HERE/scripts/ollama-manifests/$name-$tag.json"
    [ -f "$mf" ] || die "no pinned manifest for $m: scripts/ollama-manifests/$name-$tag.json is missing"
    mkdir -p "$store/manifests/registry.ollama.ai/library/$name"; cp -f "$mf" "$store/manifests/registry.ollama.ai/library/$name/$tag"
    for digest in $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["config"]["digest"]); [print(l["digest"]) for l in d["layers"]]' "$mf"); do
      blob="sha256-${digest#sha256:}"; wanted="$wanted$blob "
      stage_file "$store/blobs/$blob" "$HOME/.ollama/models/blobs/$blob" "$OLLAMA_REGISTRY/$name/blobs/$digest" "${digest#sha256:}" "$m (${digest:7:12})"
    done
    echo "  $m staged"
  done
  # a file of a model that is no longer listed
  for f in "$store"/blobs/*; do case "$wanted" in *" $(basename "$f") "*) ;; *) /bin/rm -f "$f" ;; esac; done
  echo "  $(du -sh "$DIST/models" | cut -f1) $DIST/models"
}

stage_seed() {
  say "seed memory"
  /bin/rm -rf "$DIST/seed"; mkdir -p "$DIST/seed/memory" "$DIST/seed/llm-cache" "$DIST/licenses"
  # A starting memory is optional: SEED_MEMORY names a memory folder (with
  # wiki/ and episodes/) to ship in the bundle. Without it the app starts
  # with an empty memory; this repository holds none.
  echo "What the app copies into a new support folder at first launch." > "$DIST/seed/README.txt"
  if [ -n "${SEED_MEMORY:-}" ]; then
    [ -d "$SEED_MEMORY/wiki" ] && [ -d "$SEED_MEMORY/episodes" ] || die "SEED_MEMORY=$SEED_MEMORY has no wiki/ and episodes/"
    cp -R "$SEED_MEMORY/wiki" "$SEED_MEMORY/episodes" "$DIST/seed/memory/"
    cp -f "$SEED_MEMORY/what-the-memory-holds.md" "$DIST/seed/memory/" 2>/dev/null || true
    if [ -d "$ROOT/services/memory/.local/cache" ]; then cp -R "$ROOT/services/memory/.local/cache/." "$DIST/seed/llm-cache/"; fi
  else
    echo "  no SEED_MEMORY: the app starts with an empty memory"
  fi
  # screenpipe is modified: its licence, and the modifications as the patch
  cp -f "$ROOT/capture/screenpipe.patch" "$DIST/licenses/screenpipe-modifications.patch"
  cp -f "$ROOT/THIRD-PARTY-NOTICES.md" "$DIST/licenses/THIRD-PARTY-NOTICES.md"
  for f in "$ROOT"/capture/screenpipe/LICENSE*; do cp -f "$f" "$DIST/licenses/screenpipe-$(basename "$f")"; done
  cp -f "$DIST/python/LICENSE"* "$DIST/licenses/python-LICENSE" 2>/dev/null || true
  echo "  $(du -sh "$DIST/seed" | cut -f1) $DIST/seed"
}

# The models (11 GB) are added only here, through tauri.bundle.conf.json:
# tauri-build copies every resource into target/ on each build, and a copy
# over an existing file is real bytes, not an APFS clone (a plain rebuild
# once filled the disk). Fresh copies clone, so the old ones go first; in
# development paths.rs reads the models from dist/models directly.
stage_build() {
  # The pages are shipped as-is; a syntax error in one is a dead window and
  # nothing says so at runtime (2026-09-23). The build refuses it.
  sh "$HERE/scripts/check-ui.sh" > /dev/null || die "the pages do not parse (scripts/check-ui.sh)"

  require_identity
  say "cargo tauri build"
  /bin/rm -rf "$HERE/target/release/models" "$HERE/target/release/bundle" "$HERE/target/debug/models"
  (cd "$HERE" && cargo tauri build --bundles app --config tauri.bundle.conf.json)
  /bin/rm -rf "$HERE/target/release/models"
  # Ollama's runtime where its binary looks for it (see stage_ollama)
  mkdir -p "$HERE/target/release/bundle/macos/proninv.app/Contents/lib"
  cp -R "$DIST/ollama-runtime/lib/ollama" "$HERE/target/release/bundle/macos/proninv.app/Contents/lib/ollama"
  stage_sign
}

# Tauri signs nothing unless signingIdentity is set, and it leaves the nested
# executables, dylibs and the Python runtime unsealed. One deep signature over
# the whole bundle with the hardened-runtime entitlements: ad-hoc ("-") by
# default; CODESIGN_IDENTITY="proninv dev" (a self-signed code-signing
# certificate in the login keychain) keeps the TCC grants (microphone, screen
# recording, automation) across rebuilds, which ad-hoc signatures reset.
stage_sign() {
  require_identity
  say "codesign ($IDENTITY)"
  local app="$HERE/target/release/bundle/macos/proninv.app"
  [ -d "$app" ] || die "no bundle at $app"
  xattr -cr "$app" 2>/dev/null || true
  # Nested code first (inside-out), then the bundle. The Python runtime and
  # Ollama's libraries are signed without the hardened runtime: with it, an
  # ad-hoc python3.12 refuses its own libpython (no Team ID to match).
  find "$app/Contents/Resources/python" "$app/Contents/lib/ollama" -type f \( -name '*.dylib' -o -name '*.so' -o -perm -u+x \) 2>/dev/null \
    | while read -r f; do file -b "$f" | grep -q Mach-O && codesign --force --timestamp=none -s "$IDENTITY" "$f" >/dev/null 2>&1; done || true
  for b in ffmpeg ollama screenpipe proninv-helper; do codesign --force --options runtime --timestamp=none --entitlements "$HERE/entitlements.plist" -s "$IDENTITY" "$app/Contents/MacOS/$b"; done
  # A STABLE identity for the permission grants (2026-09-27). Without an
  # explicit requirement, codesign gave this self-signed app the designated
  # requirement `cdhash H"..."` -- the hash of THIS build -- and macOS keys
  # the microphone and screen-recording grants on it, so every rebuild
  # silently revoked both ("microphone: denied" at the next launch while
  # the page still showed the grant from the build before). The
  # requirement below names the bundle identifier and the certificate,
  # both of which survive a rebuild. Grants given to a cdhash-keyed build
  # must be reset once (tccutil reset Microphone/ScreenCapture) and given
  # again to this identity.
  local bundle_id; bundle_id="$(/usr/libexec/PlistBuddy -c "Print :CFBundleIdentifier" "$app/Contents/Info.plist")"
  local req=""
  if [ "$IDENTITY" != "-" ]; then
    local cert_sha1; cert_sha1="$(security find-certificate -c "$IDENTITY" -Z 2>/dev/null | awk '/SHA-1 hash:/{print $3; exit}')"
    [ -n "$cert_sha1" ] || die "could not read the SHA-1 of the '$IDENTITY' certificate"
    req="designated => identifier \"$bundle_id\" and certificate leaf = H\"$cert_sha1\""
  fi
  if [ -n "$req" ]; then
    codesign --force --options runtime --timestamp=none --entitlements "$HERE/entitlements.plist" -s "$IDENTITY" --identifier "$bundle_id" -r="$req" "$app"
  else
    codesign --force --options runtime --timestamp=none --entitlements "$HERE/entitlements.plist" -s "$IDENTITY" "$app"
  fi
  codesign --verify --strict "$app" && echo "  sealed"
  echo "  requirement: $(codesign -d -r- "$app" 2>&1 | grep designated | cut -c1-160)"
}

# A compressed disk image of the app for handing around. The models barely
# compress, so the image is close to the app's size and needs that much
# free disk while it is written.
stage_dmg() {
  say "dmg"
  local app="$HERE/target/release/bundle/macos/proninv.app"
  [ -d "$app" ] || die "no bundle at $app"
  local out="$HERE/target/release/bundle/proninv.dmg"
  local need free; need=$(du -sk "$app" | cut -f1); free=$(df -k "$HERE" | tail -1 | awk '{print $4}')
  if [ "$free" -lt $((need + 1000000)) ]; then die "dmg needs about $((need / 1000000)) GB free, $((free / 1000000)) GB available: free disk first"; fi
  /bin/rm -f "$out"
  local stage; stage="$(mktemp -d "$HERE/target/release/bundle/dmg-stage.XXXXXX")"
  cp -Rc "$app" "$stage/proninv.app"; ln -s /Applications "$stage/Applications"
  hdiutil create -volname proninv -srcfolder "$stage" -ov -format UDZO -imagekey zlib-level=6 "$out" | tail -n1
  /bin/rm -rf "$stage"
  codesign --force -s "$IDENTITY" "$out" >/dev/null 2>&1 || true
  echo "  $(du -h "$out" | cut -f1) $out"
}

stage_verify() {
  say "verify"
  local app="$HERE/target/release/bundle/macos/proninv.app"
  [ -d "$app" ] || die "no bundle at $app"
  codesign --verify --deep --strict "$app" || die "the bundle's signature does not verify: run scripts/build-bundle.sh sign"
  echo "  codesign ok"
  # The grants survive a rebuild only if the requirement is NOT this build's cdhash (2026-09-27).
  local sig req; sig="$(codesign -dvv "$app" 2>&1 || true)"; req="$(codesign -d -r- "$app" 2>&1 || true)"
  if [ "$IDENTITY" != "-" ]; then case "$req" in *'designated => identifier "'*) ;; *) die "the app's designated requirement is the build hash, not the identifier: the permission grants would reset on every rebuild (run scripts/build-bundle.sh sign)" ;; esac; fi
  # An ad-hoc bundle verifies fine and still resets every TCC grant, so the
  # signature is checked for what it is, not only that it is valid.
  if [[ "$sig" == *Signature=adhoc* ]]; then
    [ "${ALLOW_ADHOC:-0}" = "1" ] || die "the bundle is ad-hoc signed: the microphone and screen-recording grants reset on every rebuild.
  Run apps/proninv/scripts/make-identity.sh and rebuild, or accept it with ALLOW_ADHOC=1."
    echo "  signature: ad-hoc (ALLOW_ADHOC=1; permissions will be asked for again)"
  else
    echo "  signature: $(printf '%s\n' "$sig" | sed -n 's/^Authority=//p' | sed -n 1p) (stable: the permission grants survive a rebuild)"
  fi
  # The wiki's lecture conventions are a data file next to the code; the bundle
  # shipped without it once (2026-09-27) and memory-api crashed on any fresh wiki.
  MEMORY_WIKI_CONVENTIONS=lecture LITELLM_LOCAL_MODEL_COST_MAP=True "$app/Contents/Resources/python/bin/python3.12" -c 'from memory.wiki.conventions import seed_text; t = seed_text(); assert "course" in t.lower(), t[:80]; print("  wiki conventions (lecture) seed ok")' 2>/dev/null || die "the bundled memory package cannot seed the lecture conventions (wiki/conventions-lecture.md missing from the wheel?)"
  # The study control page is a data file next to the assistant's code too (2026-10-11).
  LITELLM_LOCAL_MODEL_COST_MAP=True "$app/Contents/Resources/python/bin/python3.12" -c 'import assistant.pipeline.wizard as w, pathlib; p = pathlib.Path(w.__file__).with_name("wizard.html"); assert p.is_file() and "Study control" in p.read_text(), p; print("  study control page shipped")' 2>/dev/null || die "the bundled assistant package has no pipeline/wizard.html (package-data missing from the wheel?)"
  LITELLM_LOCAL_MODEL_COST_MAP=True "$app/Contents/Resources/python/bin/python3.12" -c 'import memory_api, assistant, window_buffer, forwarder; print("  bundled python imports ok")'
  "$app/Contents/MacOS/screenpipe" --version | sed 's/^/  /'
  echo "  ollama $("$app/Contents/MacOS/ollama" --version 2>/dev/null | sed -n 's/.*version is //p' | sed -n 1p)"
  [ -x "$app/Contents/lib/ollama/llama-server" ] && echo "  llama-server beside ollama ok" || die "Contents/lib/ollama/llama-server missing: Ollama would run on nothing"
  local lib="$app/Contents/Resources/models/ollama/manifests/registry.ollama.ai/library" m
  for m in $OLLAMA_MODELS; do [ -s "$lib/${m%%:*}/${m#*:}" ] && echo "  local model $m ok" || die "the local model $m is missing from the bundle"; done
  for f in $WHISPER_FILES; do [ -s "$app/Contents/Resources/models/hf/hub/models--${WHISPER_REPO/\//--}/snapshots/main/$f" ] && echo "  whisper $f ok" || die "whisper $f missing from the bundle"; done
  echo "  bundle: $(du -sh "$app" | cut -f1)"
}

case "${1:-stage}" in
  stage) for s in preflight screenpipe ffmpeg ollama helper python models seed; do "stage_$s"; done ;;
  all) require_identity; for s in preflight screenpipe ffmpeg ollama helper python models seed build verify; do "stage_$s"; done ;;
  preflight|screenpipe|ffmpeg|ollama|helper|python|models|seed|build|sign|dmg|verify) "stage_$1" ;;
  *) die "unknown stage $1" ;;
esac
