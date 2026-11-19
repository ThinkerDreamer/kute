#!/usr/bin/env bash
# Makes a self-signed code signing identity for Kute.app, free and without an Apple Developer
# account: kute-signing.p12 and its password. Run it once and keep both; every build signed
# with this identity is the same app to macOS, so permissions survive updates.
#
# Runs anywhere with openssl (Linux too). For the macOS app workflow, add two repository
# secrets: MACOS_SIGNING_P12 (the base64 this prints) and MACOS_SIGNING_PASSWORD.
# To sign on a Mac by hand instead: double-click kute-signing.p12 to add it to the login
# keychain, then run scripts/macos/make-app.sh "Kute Self-Signed".
#
# Usage: scripts/macos/make-signing-identity.sh [output folder]   (default: .)
set -euo pipefail

out="${1:-.}"
name="Kute Self-Signed"
dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT

cat > "$dir/cert.cnf" <<CNF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $name
[ext]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
CNF

openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
  -keyout "$dir/key.pem" -out "$dir/cert.pem" -config "$dir/cert.cnf" 2>/dev/null
password="$(openssl rand -hex 16)"
# -legacy where OpenSSL 3 has it: macOS's keychain can't read its newer default encryption.
legacy=""
if openssl pkcs12 -help 2>&1 | grep -q -- '-legacy'; then legacy="-legacy"; fi
openssl pkcs12 -export $legacy -inkey "$dir/key.pem" -in "$dir/cert.pem" \
  -name "$name" -out "$out/kute-signing.p12" -passout "pass:$password"

echo "wrote $out/kute-signing.p12 (identity \"$name\"); keep it private."
echo
echo "MACOS_SIGNING_PASSWORD:"
echo "$password"
echo
echo "MACOS_SIGNING_P12:"
base64 < "$out/kute-signing.p12" | tr -d '\n'
echo
