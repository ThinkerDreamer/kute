#!/usr/bin/env bash
# CI only: imports the self-signed identity from scripts/macos/make-signing-identity.sh into a
# throwaway keychain, trusts it for code signing, and prints its hash for make-app.sh.
#
# Reads MACOS_SIGNING_P12 (the .p12, base64) and MACOS_SIGNING_PASSWORD. Needs sudo, to trust
# the certificate in the System keychain, so run it on a CI runner, not on your own Mac.
set -euo pipefail

: "${MACOS_SIGNING_P12:?}" "${MACOS_SIGNING_PASSWORD:?}"
# Only the hash goes to stdout.
exec 3>&1 1>&2
tmp="${RUNNER_TEMP:-$(mktemp -d)}"
kc="$tmp/kute.keychain-db"
kc_password="$(openssl rand -hex 16)"
security create-keychain -p "$kc_password" "$kc"
security set-keychain-settings -lut 21600 "$kc"
security unlock-keychain -p "$kc_password" "$kc"
echo "$MACOS_SIGNING_P12" | base64 --decode > "$tmp/kute.p12"
trap 'rm -f "$tmp/kute.p12" "$tmp/kute.pem"' EXIT
security import "$tmp/kute.p12" -k "$kc" -P "$MACOS_SIGNING_PASSWORD" -T /usr/bin/codesign
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$kc_password" "$kc" >/dev/null
# shellcheck disable=SC2046 # the keychain list is several words on purpose
security list-keychains -d user -s "$kc" $(security list-keychains -d user | tr -d '"')
# A self-signed certificate signs only once it is trusted for code signing.
openssl pkcs12 -in "$tmp/kute.p12" -nokeys -passin "pass:$MACOS_SIGNING_PASSWORD" \
  -legacy -out "$tmp/kute.pem" 2>/dev/null \
  || openssl pkcs12 -in "$tmp/kute.p12" -nokeys -passin "pass:$MACOS_SIGNING_PASSWORD" \
    -out "$tmp/kute.pem"
sudo security add-trusted-cert -d -r trustRoot -p codeSign \
  -k /Library/Keychains/System.keychain "$tmp/kute.pem"
hash="$(security find-identity -p codesigning "$kc" | awk '/Kute Self-Signed/ { print $2; exit }')"
[ -n "$hash" ] || { security find-identity -p codesigning "$kc"; exit 1; }
echo "$hash" >&3
