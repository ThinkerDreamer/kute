#!/bin/sh
# Builds KuteSpike.app: the probe inside a bundle of its own, so macOS asks for (and remembers)
# its Microphone and System Audio Recording permissions instead of the terminal's.
set -eu
cd "$(dirname "$0")"
cargo build --release
app=KuteSpike.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS"
cp Info.plist "$app/Contents/"
cp target/release/kute-macos-spike "$app/Contents/MacOS/"
codesign --force --sign - "$app"
echo "built $app"
