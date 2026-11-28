//! macOS privacy permissions (Microphone and System Audio Recording) and TCC responsible
//! process checks.
//!
//! Core Audio HAL (`AudioDeviceStart` and `AudioHardwareCreateProcessTap`) returns `noErr`
//! and streams digital silence when macOS has not granted permission, and raw HAL input does
//! not reliably trigger the Microphone prompt on its own. Using `AVCaptureDevice` checks and
//! requests Microphone access explicitly, while inspecting the responsible process lets kute
//! explain when a terminal (rather than `Kute.app`) owns the permissions or lacks the
//! `Info.plist` usage descriptions macOS requires to show a prompt.

use super::{app_from_path, process_path, responsible_pid};
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool};
use objc2::{ClassType, msg_send};
use objc2_foundation::{NSDictionary, NSString};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {
    static AVMediaTypeAudio: &'static NSString;
}

/// Authorization state reported by `AVCaptureDevice.authorizationStatusForMediaType:`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicAuth {
    NotDetermined,
    Restricted,
    Denied,
    Authorized,
}

impl MicAuth {
    fn from_raw(status: isize) -> MicAuth {
        match status {
            0 => MicAuth::NotDetermined,
            1 => MicAuth::Restricted,
            2 => MicAuth::Denied,
            3 => MicAuth::Authorized,
            _ => MicAuth::Denied,
        }
    }
}

/// The process macOS TCC holds responsible for this `kute` process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResponsibleApp {
    pub pid: i32,
    pub is_self: bool,
    pub app_name: Option<String>,
    pub bundle_path: Option<PathBuf>,
    /// Whether the responsible bundle's `Info.plist` has `NSMicrophoneUsageDescription`.
    pub has_mic_usage: Option<bool>,
    /// Whether the responsible bundle's `Info.plist` has `NSAudioCaptureUsageDescription`.
    pub has_audio_capture_usage: Option<bool>,
}

impl ResponsibleApp {
    pub fn current() -> ResponsibleApp {
        let self_pid = std::process::id() as i32;
        let pid = responsible_pid(self_pid).unwrap_or(self_pid);
        let is_self = pid == self_pid;
        let path = process_path(pid);
        let app_name = path
            .as_deref()
            .map(app_from_path)
            .and_then(|a| a.name.or(a.binary));
        let bundle_path = path.as_deref().and_then(app_bundle_from_path);
        let (has_mic_usage, has_audio_capture_usage) = match &bundle_path {
            Some(bundle) => {
                let info = read_info_plist(bundle);
                (
                    info.as_ref()
                        .map(|d| plist_has_nonempty_string(d, "NSMicrophoneUsageDescription")),
                    info.as_ref()
                        .map(|d| plist_has_nonempty_string(d, "NSAudioCaptureUsageDescription")),
                )
            }
            None => (Some(false), Some(false)),
        };
        ResponsibleApp {
            pid,
            is_self,
            app_name,
            bundle_path,
            has_mic_usage,
            has_audio_capture_usage,
        }
    }

    pub fn display_name(&self) -> &str {
        self.app_name.as_deref().unwrap_or("this process")
    }

    /// Calling `AVCaptureDevice.requestAccessForMediaType:` when the responsible app lacks
    /// `NSMicrophoneUsageDescription` causes macOS TCC to abort the process immediately.
    pub fn can_prompt_microphone(&self) -> bool {
        self.has_mic_usage != Some(false)
    }

    pub fn can_prompt_audio_capture(&self) -> bool {
        self.has_audio_capture_usage != Some(false)
    }
}

/// The outermost `.app` bundle directory containing `path`, if any.
pub fn app_bundle_from_path(path: &str) -> Option<PathBuf> {
    let mut current = PathBuf::new();
    for component in Path::new(path).components() {
        current.push(component);
        if current
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".app"))
        {
            return Some(current);
        }
    }
    None
}

/// The `CFBundleIdentifier` from `<bundle>/Contents/Info.plist`, if readable.
pub fn bundle_identifier(bundle: &Path) -> Option<String> {
    let dict = read_info_plist(bundle)?;
    plist_string(&dict, "CFBundleIdentifier")
}

fn read_info_plist(bundle: &Path) -> Option<Retained<NSDictionary<NSString, AnyObject>>> {
    let plist_path = bundle.join("Contents").join("Info.plist");
    let path_str = plist_path.to_str()?;
    let ns_path = NSString::from_str(path_str);
    // SAFETY: `NSDictionary` class method `+dictionaryWithContentsOfFile:` returns a
    // retained/autoreleased dictionary or nil for missing/unparseable files.
    unsafe {
        msg_send![
            NSDictionary::<NSString, AnyObject>::class(),
            dictionaryWithContentsOfFile: &*ns_path
        ]
    }
}

fn plist_string(dict: &NSDictionary<NSString, AnyObject>, key: &str) -> Option<String> {
    let ns_key = NSString::from_str(key);
    let obj = dict.objectForKey(&ns_key)?;
    let str_cls = NSString::class();
    // SAFETY: checking ObjC runtime class before casting to NSString.
    let is_string: bool = unsafe { msg_send![&*obj, isKindOfClass: str_cls] };
    if !is_string {
        return None;
    }
    // SAFETY: verified `obj` is an instance of `NSString`.
    let ns_str: &NSString = unsafe { &*(Retained::as_ptr(&obj).cast::<NSString>()) };
    Some(ns_str.to_string())
}

fn plist_has_nonempty_string(dict: &NSDictionary<NSString, AnyObject>, key: &str) -> bool {
    plist_string(dict, key).is_some_and(|s| !s.trim().is_empty())
}

/// Current Microphone authorization status for the responsible process.
pub fn microphone_status() -> MicAuth {
    let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
        return MicAuth::NotDetermined;
    };
    // SAFETY: `AVCaptureDevice` class method `+authorizationStatusForMediaType:` takes
    // `AVMediaTypeAudio` and returns `AVAuthorizationStatus` (`NSInteger`).
    let status: isize =
        unsafe { msg_send![cls, authorizationStatusForMediaType: AVMediaTypeAudio] };
    MicAuth::from_raw(status)
}

/// Requests Microphone permission via `AVCaptureDevice.requestAccessForMediaType:` and waits
/// up to `timeout` for the user to respond. Returns the resulting authorization status.
pub fn request_microphone(timeout: Duration) -> MicAuth {
    let Some(cls) = AnyClass::get(c"AVCaptureDevice") else {
        return MicAuth::NotDetermined;
    };
    let (tx, rx) = mpsc::channel::<bool>();
    let block = RcBlock::new(move |granted: Bool| {
        let _ = tx.send(granted.as_bool());
    });
    // SAFETY: `+requestAccessForMediaType:completionHandler:` takes `AVMediaTypeAudio` and a
    // `void (^)(BOOL)` block. `RcBlock` is copied by AVFoundation if it outlives this call.
    unsafe {
        let _: () = msg_send![
            cls,
            requestAccessForMediaType: AVMediaTypeAudio,
            completionHandler: &*block
        ];
    }
    let _ = rx.recv_timeout(timeout);
    microphone_status()
}

/// Ensures Microphone permission has been requested when possible. Never calls the TCC
/// prompt if the responsible app lacks `NSMicrophoneUsageDescription` (which would abort).
pub fn ensure_microphone(timeout: Duration) -> (MicAuth, ResponsibleApp) {
    let responsible = ResponsibleApp::current();
    let status = microphone_status();
    if status == MicAuth::NotDetermined && responsible.can_prompt_microphone() {
        return (request_microphone(timeout), responsible);
    }
    (status, responsible)
}

/// Human-readable guidance when Microphone permission is missing or cannot be requested.
pub fn microphone_problem(status: MicAuth, responsible: &ResponsibleApp) -> Option<String> {
    let who = responsible.display_name();
    match status {
        MicAuth::Authorized => None,
        MicAuth::NotDetermined if !responsible.can_prompt_microphone() => Some(format!(
            "cannot ask macOS for Microphone permission because {who} lacks \
             NSMicrophoneUsageDescription; run kute through Kute.app (`kute service install`)"
        )),
        MicAuth::NotDetermined => Some(format!(
            "Microphone permission has not been granted to {who} yet; allow it in the macOS \
             prompt or in System Settings > Privacy & Security > Microphone"
        )),
        MicAuth::Denied | MicAuth::Restricted => Some(format!(
            "Microphone permission is denied for {who}; enable it in System Settings > Privacy & \
             Security > Microphone and restart kute"
        )),
    }
}

/// Human-readable warning when System Audio Recording cannot prompt under the current
/// responsible process.
pub fn audio_capture_warning(responsible: &ResponsibleApp) -> Option<String> {
    if responsible.can_prompt_audio_capture() {
        return None;
    }
    let who = responsible.display_name();
    Some(format!(
        "cannot ask macOS for System Audio Recording permission because {who} lacks \
         NSAudioCaptureUsageDescription; run kute through Kute.app (`kute service install`)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_bundle_is_found_from_executable_path() {
        assert_eq!(
            app_bundle_from_path("/Applications/Kute.app/Contents/MacOS/kute"),
            Some(PathBuf::from("/Applications/Kute.app"))
        );
        assert_eq!(
            app_bundle_from_path(
                "/Applications/Google Chrome.app/Contents/Frameworks/Helper.app/Contents/MacOS/Helper"
            ),
            Some(PathBuf::from("/Applications/Google Chrome.app"))
        );
        assert_eq!(app_bundle_from_path("/opt/homebrew/bin/kute"), None);
    }

    #[test]
    fn responsible_app_and_microphone_status_can_be_queried() {
        let responsible = ResponsibleApp::current();
        assert!(responsible.pid > 0);
        // Should not panic regardless of the host environment's TCC state.
        let _ = microphone_status();
    }

    #[test]
    fn missing_usage_description_prevents_prompting_and_explains_why() {
        let responsible = ResponsibleApp {
            pid: 123,
            is_self: false,
            app_name: Some("Tecolot".into()),
            bundle_path: Some(PathBuf::from("/Applications/Tecolot.app")),
            has_mic_usage: Some(false),
            has_audio_capture_usage: Some(false),
        };
        assert!(!responsible.can_prompt_microphone());
        assert!(!responsible.can_prompt_audio_capture());
        let msg = microphone_problem(MicAuth::NotDetermined, &responsible).unwrap();
        assert!(msg.contains("Tecolot"), "{msg}");
        assert!(msg.contains("NSMicrophoneUsageDescription"), "{msg}");
        let tap_msg = audio_capture_warning(&responsible).unwrap();
        assert!(
            tap_msg.contains("NSAudioCaptureUsageDescription"),
            "{tap_msg}"
        );
    }

    #[test]
    fn bundle_identifier_reads_xml_info_plist() {
        let dir = tempfile::tempdir().unwrap();
        let contents = dir.path().join("Kute.app/Contents");
        std::fs::create_dir_all(&contents).unwrap();
        std::fs::write(
            contents.join("Info.plist"),
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>io.github.thinkerdreamer.kute</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>Records calls.</string>
</dict>
</plist>"#,
        )
        .unwrap();
        let bundle = dir.path().join("Kute.app");
        assert_eq!(
            bundle_identifier(&bundle).as_deref(),
            Some("io.github.thinkerdreamer.kute")
        );
        let dict = read_info_plist(&bundle).unwrap();
        assert!(plist_has_nonempty_string(
            &dict,
            "NSMicrophoneUsageDescription"
        ));
        assert!(!plist_has_nonempty_string(
            &dict,
            "NSAudioCaptureUsageDescription"
        ));
    }
}
