#!/usr/bin/env bash
# Creates the self-signed "proninv dev" code-signing identity in the login
# keychain (once per Mac). scripts/build-bundle.sh signs with it when it
# exists, so the permissions macOS granted to proninv survive rebuilds. It is
# not trusted by macOS (no Gatekeeper, no notarisation); it only makes the
# signature stable. Remove it with:  security delete-identity -c "proninv dev"
set -euo pipefail
if security find-identity -p codesigning 2>/dev/null | grep -q '"proninv dev"'; then
  echo "identity 'proninv dev' already in the keychain"
  if [ -n "${KEYCHAIN_PASSWORD:-}" ]; then
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$KEYCHAIN_PASSWORD" "$HOME/Library/Keychains/login.keychain-db" >/dev/null && echo "codesign pre-authorised for the key"
  fi
  exit 0
fi
D="$(mktemp -d)"; trap 'rm -rf "$D"' EXIT
cat > "$D/ext.cnf" <<'CNF'
[req]
distinguished_name = dn
x509_extensions = v3
prompt = no
[dn]
CN = proninv dev
[v3]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
subjectKeyIdentifier = hash
CNF
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -keyout "$D/key.pem" -out "$D/cert.pem" -config "$D/ext.cnf" >/dev/null 2>&1
openssl pkcs12 -export -inkey "$D/key.pem" -in "$D/cert.pem" -name "proninv dev" -out "$D/id.p12" -passout pass:proninv
security import "$D/id.p12" -k "$HOME/Library/Keychains/login.keychain-db" -P proninv -T /usr/bin/codesign -T /usr/bin/security
# Without this, macOS shows a dialog the first time codesign uses the key
# (click "Always Allow" there, or give the login keychain password here).
if [ -n "${KEYCHAIN_PASSWORD:-}" ]; then
  security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$KEYCHAIN_PASSWORD" "$HOME/Library/Keychains/login.keychain-db" >/dev/null
  echo "codesign pre-authorised for the key"
else
  echo "identity 'proninv dev' created. The first codesign shows a keychain dialog: click 'Always Allow',"
  echo "or run:  KEYCHAIN_PASSWORD='<your login password>' scripts/make-identity.sh   to pre-authorise it."
fi
