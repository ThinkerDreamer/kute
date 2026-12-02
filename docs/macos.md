# kute on macOS (experimental)

kute's macOS support is new and still being tested. It detects calls, records both sides and
transcribes them, like on Linux, but a few things are missing so far:

- **No menu bar icon** yet. Use `kute status`, `kute stop` and `kute discard` in a terminal.
- **Notifications** come from Script Editor and have no buttons.
- **No echo cancellation.** Use headphones, or the others' voices end up in your track too.

You need a Mac with Apple Silicon (M1 or later) on macOS 14.2 or later.

## Install

1. Install ffmpeg, which kute uses to compress recordings: `brew install ffmpeg`
   ([Homebrew](https://brew.sh)).
2. Download `Kute-<version>-macos-arm64.zip` from the
   [latest release](https://github.com/ThinkerDreamer/kute/releases), unzip it and move
   `Kute.app` to `/Applications`. (`cargo install kute` builds a plain binary instead, which
   macOS doesn't ask for permissions on its own behalf; build `Kute.app` from a clone with
   `scripts/macos/make-app.sh` if you'd rather build it yourself.)
3. Kute isn't notarized by Apple, so macOS blocks it the first time. Open Terminal and run
   `/Applications/Kute.app/Contents/MacOS/kute --version`. When macOS says it can't verify
   the developer, open **System Settings › Privacy & Security**, scroll down to the message
   about kute, click **Open Anyway** and confirm. Run the command again; it prints the version.

   Alternatively, remove the download mark yourself:
   `xattr -dr com.apple.quarantine /Applications/Kute.app`
4. Make `kute` a command:
   `ln -s /Applications/Kute.app/Contents/MacOS/kute /opt/homebrew/bin/kute`
5. Download the transcription model (about 1.6 GB): `kute model download`
6. Check the setup: `kute doctor`
7. Start kute at login: `kute service install`

Its log is `~/Library/Logs/kute.log`: `kute log` shows its end, and `kute log -f` follows it.
Recordings, transcripts and summaries go to `~/Library/Application Support/kute/sessions`, and
the config file is `~/Library/Application Support/kute/config.toml` (see
[configuration.md](configuration.md)).
`kute service install` writes that file with every key commented out at its default if it
doesn't exist yet.

## Permissions

When `kute daemon` starts (or records for the first time), macOS asks whether **Kute** may use
the **Microphone** and record **system audio**. Allow both. Without the first, your track is
silent; without the second, the others' track is.

If no prompt appears, or you clicked Don't Allow, open **System Settings › Privacy &
Security** and turn Kute on under **Microphone** and under **Screen & System Audio
Recording** (in its "System Audio Recording Only" list), adding it with **+** if it isn't
listed. Then restart kute: `kute service install` again, or log out and back in.

Run the daemon via `kute service install` (or `open /Applications/Kute.app --args daemon`) so
macOS asks on **Kute**'s behalf. Starting `kute daemon` directly in a terminal (even through
the `/opt/homebrew/bin/kute` symlink) attributes permissions to the terminal app instead; if
that terminal lacks `NSMicrophoneUsageDescription` or `NSAudioCaptureUsageDescription`, macOS
cannot show a permission prompt and delivers silent audio.

## Testing it

Make a few calls as you normally would: Google Meet or Zoom in the browser, the Zoom or Teams
app, FaceTime, Slack huddles. For each, please note:

- Did kute notice the call? `kute status` shows `recording` and the app during the call, and
  `kute list` shows the session afterwards.
- Did it stop recording when the call ended (within about half a minute)?
- Do both sides of the conversation appear in the transcript (`kute show <session>`)?
- Did it record something that wasn't a call?

When something goes wrong, `kute doctor` and the end of its log (`kute log -n 100`) help the
most. The log names apps and devices, but contains no audio or transcripts.

## Updating and removing

To update, quit kute (`kute service uninstall`), replace `Kute.app`, and run
`kute service install` again. Builds signed with the same identity keep their permissions.

To remove kute: `kute service uninstall`, then delete `Kute.app`, the `kute` link and, if
you want, `~/Library/Application Support/kute` (your recordings).

## Building and signing Kute.app

`scripts/macos/make-app.sh` builds `dist/Kute.app` and zips it, on a Mac with Rust and
Xcode's command line tools. The macOS CI job, which runs only when started by hand (*Run
workflow* on the CI workflow), does the same and uploads the zip as a build artifact.

macOS ties Kute's permissions to its signature. Signed ad hoc (the default), every build is a
new app to macOS, which asks for the permissions again after each update. A self-signed
certificate is free, needs no Apple Developer account, and keeps the signature stable:

1. Run `scripts/macos/make-signing-identity.sh` once, anywhere with openssl. Keep
   `kute-signing.p12` and the password it prints somewhere safe.
2. For CI, add the repository secrets `MACOS_SIGNING_P12` (the base64 it prints) and
   `MACOS_SIGNING_PASSWORD`.
3. To sign on a Mac instead, double-click `kute-signing.p12` to import it, set the
   certificate to **Always Trust** for code signing in Keychain Access, and run
   `scripts/macos/make-app.sh "Kute Self-Signed"`.

Notarizing the app, which removes the "Open Anyway" step, needs a paid Apple Developer
account.
