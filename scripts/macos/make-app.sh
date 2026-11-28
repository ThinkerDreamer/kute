#!/usr/bin/env bash
# Builds Kute.app on a Mac and zips it as dist/Kute-<version>-macos-<arch>.zip.
#
# macOS gives Microphone and System Audio Recording permission to an app's signature. Signed
# with the same identity every time, Kute keeps those permissions across updates; signed
# ad hoc (the default without an identity), every build is a new app to macOS and asks again.
# scripts/macos/make-signing-identity.sh makes a free self-signed identity for this.
#
# Usage: scripts/macos/make-app.sh [codesign identity]   (or KUTE_SIGN_IDENTITY; default: ad hoc)
set -euo pipefail

cd "$(dirname "$0")/../.."
identity="${1:-${KUTE_SIGN_IDENTITY:--}}"
arch="$(uname -m)"

version="$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n1)"
[ -n "$version" ] || { echo "no version in Cargo.toml" >&2; exit 1; }
label="$version"
if [ "$(git describe --tags --exact-match 2>/dev/null)" != "v$version" ] || [ -n "$(git status --porcelain)" ]; then
  label="$version-$(git rev-parse --short=7 HEAD)"
fi

# Metal comes in by itself on macOS; the default `vulkan` feature would need the Vulkan SDK.
# GGML_NATIVE=OFF so the binary runs on every Apple Silicon generation, not just this one.
GGML_NATIVE=OFF cargo build --release --locked --no-default-features

app=dist/Kute.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
sed "s/@VERSION@/$version/g" scripts/macos/Info.plist > "$app/Contents/Info.plist"
install -m 755 target/release/kute "$app/Contents/MacOS/kute"

if [ "$identity" = "-" ]; then
  echo "signing ad hoc: macOS will ask for permissions again after every update" >&2
fi
codesign --force --entitlements scripts/macos/entitlements.plist --sign "$identity" "$app"
codesign --verify --strict "$app"

zip="dist/Kute-$label-macos-$arch.zip"
rm -f "$zip"
ditto -c -k --keepParent "$app" "$zip"
echo "$zip"
