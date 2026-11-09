# kute-macos-spike

A throwaway probe for porting kute to macOS. It answers, on a real Mac during real calls:

1. **Can we see calls?** Which processes macOS reports as using audio input and output, and
   when, for each call app. Call detection would be built on exactly this.
2. **Can we record both sides?** Whether recording the microphone and a process tap of the
   system output works, and which permissions that takes.

It is not part of kute's build and will be deleted once the real macOS backend exists.

Needs macOS 14.2 or later, Xcode's command line tools (`xcode-select --install`) and Rust
(<https://rustup.rs>).

```sh
cd contrib/macos-spike
cargo build --release
```

## 1. Traces of real calls

`monitor` prints one JSON line whenever the set of processes using audio changes, until you
stop it with Ctrl-C. It needs no permissions.

```sh
./target/release/kute-macos-spike monitor > meet-chrome.jsonl
```

Please record one trace per scenario below. While it runs, jot down roughly when you did what
("0:10 joined, 0:40 muted, 1:00 unmuted, 1:30 left"), since that is what the trace is
compared against. A minute or two per scenario is plenty.

| Trace | What to do |
|---|---|
| `meet-chrome.jsonl` | Google Meet in Chrome: open the pre-join page, join, mute, unmute, leave, close the tab |
| `meet-safari.jsonl` | The same in Safari |
| `meet-youtube.jsonl` | A YouTube video playing in another tab **before** joining Meet, still playing after leaving |
| `zoom.jsonl` | The Zoom app: join, mute, unmute, leave |
| `facetime.jsonl` | A FaceTime call (audio is enough) |
| `other-app.jsonl` | Any other call app you use (Slack huddle, Teams, Signal, Discord...) |
| `idle.jsonl` | Five minutes of ordinary use with no call: music, a video, a voice memo |

The traces name your apps, audio devices and macOS version; paths under your home folder are
shortened to `~`. They are only read to design the detection, and anything that becomes a test
fixture gets scrubbed first.

## 2. Recording both sides

`record` records the default microphone to `me.wav` and everything the system plays (minus
itself) to `others.wav`, then prints how loud each was. Play some audio or join a test call
while it runs, and talk.

Try it two ways, because macOS grants these permissions to whichever app it holds
responsible, and we need to know which works:

**A. Straight from the terminal.** macOS asks on behalf of Terminal (or iTerm, etc.).

```sh
./target/release/kute-macos-spike record --seconds 20 --out "$PWD/test-terminal"
```

**B. As its own app.** macOS asks on behalf of KuteSpike.

```sh
./bundle.sh
open -W --stdout "$PWD/test-app.out" --stderr "$PWD/test-app.err" KuteSpike.app \
  --args record --seconds 20 --out "$PWD/test-app"
cat test-app.err test-app.out
```

Then the bonus: tap only one app's audio (here Chrome; the text matches bundle IDs and
paths), while something else plays too, such as Music:

```sh
./target/release/kute-macos-spike record --seconds 20 --app Chrome --out "$PWD/test-chrome-only"
```

For each run, please send back the printed output, and say whether `others.wav` contained
only what it should. Useful to note: whether a permission prompt appeared and for which app,
what System Settings > Privacy & Security > Microphone and > Screen & System Audio Recording
list afterwards, and whether macOS showed the orange microphone dot or the purple recording
indicator.

The WAV files are 32-bit float at the devices' own rate; no need to send them unless
something sounds wrong.
