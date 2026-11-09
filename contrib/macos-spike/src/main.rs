//! A throwaway probe of the macOS audio APIs kute would build on, to run on a real Mac
//! during real calls. See README.md.
//!
//! - `monitor`: prints which processes use audio input and output (Core Audio process
//!   objects, macOS 14), one JSON line per change. This is what call detection would see.
//! - `record`: records the microphone and a process tap of the system output (macOS 14.2)
//!   to two WAV files, and prints their levels, to check permissions and capture.

#[cfg(target_os = "macos")]
mod mac;

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = mac::run(std::env::args().skip(1).collect()) {
        eprintln!("kute-macos-spike: {e}");
        std::process::exit(1);
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("kute-macos-spike only runs on macOS");
    std::process::exit(1);
}
