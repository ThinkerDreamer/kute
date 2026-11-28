//! macOS's audio, through Core Audio: which processes use the microphone and the speakers
//! (process objects, macOS 14), and capture of both tracks (`capture`, process taps from
//! macOS 14.2). It produces the same `Snapshot`s as `pw`, so the detector is shared.
//!
//! Core Audio reports audio per process, not per stream. Each process that is running input
//! becomes one mic stream, and each one running output one output stream, with serials
//! derived from the process object's ID. Browsers and Electron apps play and record in
//! helper processes, so a stream's app is the app macOS holds responsible for the helper.

pub mod capture;
pub mod permissions;

use crate::pw::{App, MonitorEvent, Snapshot, Source, Stream, StreamKind};
use objc2::rc::Retained;
use objc2_core_audio::*;
use objc2_foundation::NSString;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::mpsc::Sender;
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// How often the monitor looks. Core Audio can notify, but a poll is simpler and quick
/// enough: a call's mic gap allowance is 2 s.
const POLL: Duration = Duration::from_millis(250);

pub(crate) const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;
const GLOBAL: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal;
const INPUT: AudioObjectPropertyScope = kAudioObjectPropertyScopeInput;

fn address(selector: AudioObjectPropertySelector, scope: u32) -> AudioObjectPropertyAddress {
    AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    }
}

/// An OSStatus as Core Audio's four characters when it is one, else as a number.
fn status_text(status: i32) -> String {
    let bytes = status.to_be_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        format!("'{}'", String::from_utf8_lossy(&bytes))
    } else {
        status.to_string()
    }
}

pub(crate) fn check(status: i32, what: &str) -> anyhow::Result<()> {
    anyhow::ensure!(status == 0, "{what} failed ({})", status_text(status));
    Ok(())
}

/// A fixed-size property. `qualifier`'s bytes are passed as the qualifier data.
pub(crate) fn get<T: Copy>(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: u32,
    qualifier: Option<&[u8]>,
) -> anyhow::Result<T> {
    let addr = address(selector, scope);
    let mut value = MaybeUninit::<T>::zeroed();
    let mut size = size_of::<T>() as u32;
    let (q_size, q_ptr) = match qualifier {
        Some(q) => (q.len() as u32, q.as_ptr().cast::<c_void>()),
        None => (0, std::ptr::null()),
    };
    // SAFETY: the address, size and buffer are valid, and the buffer holds `size` bytes.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object,
            NonNull::from(&addr),
            q_size,
            q_ptr,
            NonNull::from(&mut size),
            NonNull::new(value.as_mut_ptr().cast()).unwrap(),
        )
    };
    check(status, &format!("reading {}", status_text(selector as i32)))?;
    // SAFETY: Core Audio filled it, and every T used here is plain data valid when zeroed.
    Ok(unsafe { value.assume_init() })
}

/// A property that is an array of `T`.
fn get_vec<T: Copy>(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: u32,
) -> anyhow::Result<Vec<T>> {
    let addr = address(selector, scope);
    let mut size = 0u32;
    // SAFETY: a valid address and out pointer.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(
            object,
            NonNull::from(&addr),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
        )
    };
    check(status, "reading a list's size")?;
    let mut items: Vec<T> = Vec::with_capacity(size as usize / size_of::<T>() + 1);
    if size == 0 {
        return Ok(items);
    }
    // SAFETY: the buffer holds at least `size` bytes.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object,
            NonNull::from(&addr),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::new(items.as_mut_ptr().cast()).unwrap(),
        )
    };
    check(status, "reading a list")?;
    // SAFETY: Core Audio wrote `size` bytes of T.
    unsafe { items.set_len(size as usize / size_of::<T>()) };
    Ok(items)
}

/// A CFString property; Core Audio hands over a reference the caller releases.
pub(crate) fn get_string(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: u32,
) -> Option<String> {
    let ptr: *mut NSString = get(object, selector, scope, None).ok()?;
    // SAFETY: a +1 CFString, which is toll-free bridged to NSString.
    let string = unsafe { Retained::from_raw(ptr) }?;
    Some(string.to_string())
}

pub(crate) fn default_device(selector: AudioObjectPropertySelector) -> Option<AudioObjectID> {
    get::<AudioObjectID>(SYSTEM, selector, GLOBAL, None)
        .ok()
        .filter(|&id| id != kAudioObjectUnknown)
}

pub(crate) fn device_uid(id: AudioObjectID) -> Option<String> {
    get_string(id, kAudioDevicePropertyDeviceUID, GLOBAL)
}

/// Devices with input streams: what `capture.mic` can pick, named by UID.
fn input_devices() -> Vec<Source> {
    let devices: Vec<AudioObjectID> =
        get_vec(SYSTEM, kAudioHardwarePropertyDevices, GLOBAL).unwrap_or_default();
    devices
        .into_iter()
        .filter(|&id| {
            get_vec::<AudioObjectID>(id, kAudioDevicePropertyStreams, INPUT)
                .is_ok_and(|s| !s.is_empty())
        })
        .filter_map(|id| {
            Some(Source {
                name: device_uid(id)?,
                description: get_string(id, kAudioObjectPropertyName, GLOBAL),
            })
        })
        .collect()
}

/// The input device with this UID.
pub(crate) fn device_by_uid(uid: &str) -> Option<AudioObjectID> {
    let devices: Vec<AudioObjectID> =
        get_vec(SYSTEM, kAudioHardwarePropertyDevices, GLOBAL).ok()?;
    devices
        .into_iter()
        .find(|&id| device_uid(id).as_deref() == Some(uid))
}

pub(crate) fn process_path(pid: i32) -> Option<String> {
    let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the buffer holds `buf.len()` bytes.
    let n = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if n <= 0 {
        return None;
    }
    buf.truncate(n as usize);
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// The process macOS holds responsible for `pid`: the browser for its helpers. This is a
/// private libSystem call, looked up at run time so kute still works where it is missing.
pub(crate) fn responsible_pid(pid: i32) -> Option<i32> {
    type Responsible = unsafe extern "C" fn(i32) -> i32;
    let name = c"responsibility_get_pid_responsible_for_pid";
    // SAFETY: dlsym with a valid C string.
    let symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    // SAFETY: the symbol has this signature.
    let f: Responsible = unsafe { std::mem::transmute(symbol) };
    // SAFETY: takes and returns a pid.
    let responsible = unsafe { f(pid) };
    (responsible > 0).then_some(responsible)
}

/// The app an executable belongs to: the outermost `.app` bundle in its path (helpers sit
/// inside their app's bundle), and the executable's file name.
pub fn app_from_path(path: &str) -> App {
    let name = permissions::app_bundle_from_path(path)
        .and_then(|bundle| Some(bundle.file_stem()?.to_string_lossy().into_owned()));
    let binary = path.rsplit('/').next().filter(|b| !b.is_empty());
    App {
        name,
        binary: binary.map(str::to_string),
    }
}

/// A process using audio, as Core Audio reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessAudio {
    pub object: AudioObjectID,
    pub pid: i32,
    pub app: App,
    pub input: bool,
    pub output: bool,
}

fn processes() -> anyhow::Result<Vec<ProcessAudio>> {
    let ids: Vec<AudioObjectID> = get_vec(SYSTEM, kAudioHardwarePropertyProcessObjectList, GLOBAL)?;
    Ok(ids
        .into_iter()
        .filter_map(|object| {
            let running = |selector| get::<u32>(object, selector, GLOBAL, None).unwrap_or(0) != 0;
            let input = running(kAudioProcessPropertyIsRunningInput);
            let output = running(kAudioProcessPropertyIsRunningOutput);
            if !input && !output {
                return None;
            }
            let pid: i32 = get(object, kAudioProcessPropertyPID, GLOBAL, None).ok()?;
            // The responsible app names a helper; WebKit's audio process lives outside
            // Safari's bundle, so its own path would not.
            let path = responsible_pid(pid)
                .and_then(process_path)
                .or_else(|| process_path(pid));
            let mut app = path.as_deref().map(app_from_path).unwrap_or_default();
            if app.name.is_none() {
                app.name = get_string(object, kAudioProcessPropertyBundleID, GLOBAL);
            }
            Some(ProcessAudio {
                object,
                pid,
                app,
                input,
                output,
            })
        })
        .collect())
}

/// The detector's view of `processes`: a mic stream per process recording, an output stream
/// per process playing. Only running ones are listed, so all are `running`.
pub fn streams(processes: &[ProcessAudio]) -> Vec<Stream> {
    let mut streams: Vec<Stream> = processes
        .iter()
        .flat_map(|p| {
            [
                (p.input, StreamKind::Mic, 0),
                (p.output, StreamKind::Output, 1),
            ]
            .into_iter()
            .filter(|(on, _, _)| *on)
            .map(|(_, kind, n)| Stream {
                serial: u64::from(p.object) * 2 + n,
                kind,
                app: p.app.clone(),
                node_name: None,
                pid: u32::try_from(p.pid).ok(),
                monitor: false,
                running: true,
            })
        })
        .collect();
    streams.sort_by_key(|s| s.serial);
    streams
}

pub fn snapshot() -> anyhow::Result<Snapshot> {
    Ok(Snapshot {
        streams: streams(&processes()?),
        default_source: default_device(kAudioHardwarePropertyDefaultInputDevice)
            .and_then(device_uid),
        default_sink: default_device(kAudioHardwarePropertyDefaultOutputDevice)
            .and_then(device_uid),
        sources: input_devices(),
    })
}

/// Watches Core Audio on its own thread until `tx`'s receiver is gone, sending a snapshot
/// whenever it changes.
pub fn spawn(tx: Sender<MonitorEvent>) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut last = None;
        let mut failing = false;
        loop {
            let event = match snapshot() {
                Ok(snap) if last.as_ref() == Some(&snap) => None,
                Ok(snap) => {
                    failing = false;
                    last = Some(snap.clone());
                    Some(MonitorEvent::Snapshot(snap))
                }
                // Reported once per run of failures.
                Err(e) if !failing => {
                    failing = true;
                    last = None;
                    Some(MonitorEvent::Disconnected(format!("{e:#}")))
                }
                Err(_) => None,
            };
            if let Some(event) = event
                && tx.send(event).is_err()
            {
                return;
            }
            thread::sleep(POLL);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_helper_belongs_to_the_outermost_app() {
        let app = app_from_path(
            "/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework\
             /Helpers/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper",
        );
        assert_eq!(app.name.as_deref(), Some("Google Chrome"));
        assert_eq!(app.binary.as_deref(), Some("Google Chrome Helper"));
        let app = app_from_path("/usr/libexec/something");
        assert_eq!(app.name, None);
        assert_eq!(app.binary.as_deref(), Some("something"));
    }

    #[test]
    fn a_process_doing_both_becomes_two_streams() {
        let p = ProcessAudio {
            object: 70,
            pid: 4321,
            app: app_from_path("/Applications/zoom.us.app/Contents/MacOS/zoom.us"),
            input: true,
            output: true,
        };
        let s = streams(&[p]);
        assert_eq!(s.len(), 2);
        assert_eq!((s[0].kind, s[0].serial), (StreamKind::Mic, 140));
        assert_eq!((s[1].kind, s[1].serial), (StreamKind::Output, 141));
        assert_eq!(s[0].app.name.as_deref(), Some("zoom.us"));
        assert_eq!(s[0].pid, Some(4321));
    }

    #[test]
    fn the_snapshot_reads_without_failing() {
        // Whatever the machine plays, listing it must work (CI runners have no devices).
        snapshot().unwrap();
    }
}
