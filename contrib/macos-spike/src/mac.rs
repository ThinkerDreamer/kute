//! Everything that touches Core Audio. Errors are strings: this is a probe, not a library.

use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_core_audio::*;
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp,
    kAudioFormatFlagIsFloat, kAudioFormatFlagIsNonInterleaved, kAudioFormatLinearPCM,
};
use objc2_core_foundation::CFDictionary;
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSUUID};
use serde_json::{Value, json};
use std::ffi::{CStr, c_void};
use std::io::Write;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::mpsc;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

const USAGE: &str = "usage:
  kute-macos-spike monitor [--for SECONDS]
      One JSON line per change in which processes use audio input or output.
  kute-macos-spike record [--seconds N] [--out DIR] [--app TEXT]
      Records the microphone to DIR/me.wav and the system output to DIR/others.wav
      (only processes whose bundle ID or path contains TEXT, with --app).";

pub fn run(args: Vec<String>) -> Result<()> {
    let (command, rest) = args.split_first().ok_or(USAGE)?;
    let options = Options::parse(rest)?;
    match command.as_str() {
        "monitor" => monitor(options.get("--for").map(parse_secs).transpose()?),
        "record" => record(
            options
                .get("--seconds")
                .map(parse_secs)
                .transpose()?
                .unwrap_or(30.0),
            options.get("--out").map(PathBuf::from),
            options.get("--app"),
        ),
        _ => Err(USAGE.into()),
    }
}

/// `--name value` pairs.
struct Options(Vec<(String, String)>);

impl Options {
    fn parse(args: &[String]) -> Result<Options> {
        let mut pairs = Vec::new();
        let mut it = args.iter();
        while let Some(name) = it.next() {
            if !name.starts_with("--") {
                return Err(format!("unexpected {name:?}\n{USAGE}"));
            }
            let value = it.next().ok_or_else(|| format!("{name} needs a value"))?;
            pairs.push((name.clone(), value.clone()));
        }
        Ok(Options(pairs))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }
}

fn parse_secs(text: &str) -> Result<f64> {
    text.parse()
        .map_err(|_| format!("not a number of seconds: {text:?}"))
}

// ---------------------------------------------------------------------------------------
// Core Audio properties

const SYSTEM: AudioObjectID = kAudioObjectSystemObject as AudioObjectID;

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

fn check(status: i32, what: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed ({})", status_text(status)))
    }
}

/// A fixed-size property. `qualifier`'s bytes are passed as the qualifier data.
fn get<T: Copy>(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: u32,
    qualifier: Option<&[u8]>,
) -> Result<T> {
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
    check(
        status,
        &format!("reading property {}", status_text(selector as i32)),
    )?;
    // SAFETY: Core Audio filled it; every T used here is plain data that zero is valid for.
    Ok(unsafe { value.assume_init() })
}

/// A property that is an array of `T`.
fn get_vec<T: Copy>(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
) -> Result<Vec<T>> {
    let addr = address(selector, kAudioObjectPropertyScopeGlobal);
    let mut size = 0u32;
    // SAFETY: valid address and out pointer.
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
fn get_string(
    object: AudioObjectID,
    selector: AudioObjectPropertySelector,
    scope: u32,
) -> Option<String> {
    let ptr: *mut NSString = get(object, selector, scope, None).ok()?;
    // SAFETY: a +1 CFString, which is toll-free bridged to NSString.
    let string = unsafe { Retained::from_raw(ptr) }?;
    Some(string.to_string())
}

fn default_device(selector: AudioObjectPropertySelector) -> Result<AudioObjectID> {
    let id: AudioObjectID = get(SYSTEM, selector, kAudioObjectPropertyScopeGlobal, None)?;
    if id == kAudioObjectUnknown {
        return Err("no default device".into());
    }
    Ok(id)
}

fn device_name(id: AudioObjectID) -> Option<String> {
    get_string(
        id,
        kAudioObjectPropertyName,
        kAudioObjectPropertyScopeGlobal,
    )
}

// ---------------------------------------------------------------------------------------
// Processes

/// A path with the home folder shown as `~`, so traces don't carry the user's name.
fn tidy_path(path: String) -> String {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && path.starts_with(&home) => {
            format!("~{}", &path[home.len()..])
        }
        _ => path,
    }
}

fn process_path(pid: i32) -> Option<String> {
    let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the buffer holds `buf.len()` bytes.
    let n = unsafe { libc::proc_pidpath(pid, buf.as_mut_ptr().cast(), buf.len() as u32) };
    if n <= 0 {
        return None;
    }
    buf.truncate(n as usize);
    Some(tidy_path(String::from_utf8_lossy(&buf).into_owned()))
}

fn parent_pid(pid: i32) -> Option<i32> {
    let mut info = MaybeUninit::<libc::proc_bsdinfo>::zeroed();
    let size = size_of::<libc::proc_bsdinfo>() as i32;
    // SAFETY: the buffer is a proc_bsdinfo of `size` bytes.
    let n = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    // SAFETY: filled when the full size came back.
    (n == size).then(|| unsafe { info.assume_init() }.pbi_ppid as i32)
}

/// The app macOS holds responsible for `pid` (a browser for its helpers), through a private
/// libSystem call looked up at run time, so the probe still works where it is missing.
fn responsible_pid(pid: i32) -> Option<i32> {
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

struct Process {
    object: AudioObjectID,
    pid: i32,
    bundle_id: Option<String>,
    path: Option<String>,
    input: bool,
    output: bool,
}

fn processes() -> Result<Vec<Process>> {
    let ids: Vec<AudioObjectID> = get_vec(SYSTEM, kAudioHardwarePropertyProcessObjectList)?;
    let global = kAudioObjectPropertyScopeGlobal;
    let mut list: Vec<Process> = ids
        .into_iter()
        .filter_map(|object| {
            let pid: i32 = get(object, kAudioProcessPropertyPID, global, None).ok()?;
            let input: u32 =
                get(object, kAudioProcessPropertyIsRunningInput, global, None).unwrap_or(0);
            let output: u32 =
                get(object, kAudioProcessPropertyIsRunningOutput, global, None).unwrap_or(0);
            Some(Process {
                object,
                pid,
                bundle_id: get_string(object, kAudioProcessPropertyBundleID, global),
                path: process_path(pid),
                input: input != 0,
                output: output != 0,
            })
        })
        .collect();
    list.sort_by_key(|p| p.pid);
    Ok(list)
}

/// What call detection would see: the processes using audio, and the default devices.
fn snapshot() -> Result<Value> {
    let input = default_device(kAudioHardwarePropertyDefaultInputDevice).ok();
    let output = default_device(kAudioHardwarePropertyDefaultOutputDevice).ok();
    let mic_in_use = input.and_then(|id| {
        get::<u32>(
            id,
            kAudioDevicePropertyDeviceIsRunningSomewhere,
            kAudioObjectPropertyScopeGlobal,
            None,
        )
        .ok()
    });
    let own = std::process::id() as i32;
    let processes: Vec<Value> = processes()?
        .into_iter()
        .filter(|p| (p.input || p.output) && p.pid != own)
        .map(|p| {
            let responsible = responsible_pid(p.pid).filter(|&r| r != p.pid);
            json!({
                "pid": p.pid,
                "bundle_id": p.bundle_id,
                "path": p.path,
                "ppid": parent_pid(p.pid),
                "responsible_pid": responsible,
                "responsible_path": responsible.and_then(process_path),
                "input": p.input,
                "output": p.output,
            })
        })
        .collect();
    Ok(json!({
        "default_input": input.and_then(device_name),
        "default_output": output.and_then(device_name),
        "mic_in_use": mic_in_use.map(|v| v != 0),
        "processes": processes,
    }))
}

fn macos_version() -> Option<String> {
    let out = std::process::Command::new("sw_vers")
        .arg("-productVersion")
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn monitor(duration: Option<f64>) -> Result<()> {
    let start = Instant::now();
    let mut stdout = std::io::stdout().lock();
    let header = json!({"kute_macos_trace": 1, "macos": macos_version()});
    writeln!(stdout, "{header}").map_err(|e| e.to_string())?;
    let mut last = Value::Null;
    loop {
        let snap = snapshot()?;
        if snap != last {
            let mut line = snap.clone();
            line["t_ms"] = json!(start.elapsed().as_millis() as u64);
            writeln!(stdout, "{line}").map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
            last = snap;
        }
        if duration.is_some_and(|d| start.elapsed().as_secs_f64() >= d) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

// ---------------------------------------------------------------------------------------
// Recording

fn ns(text: &str) -> Retained<NSString> {
    NSString::from_str(text)
}

fn key(k: &CStr) -> Retained<NSString> {
    ns(k.to_str().expect("Core Audio's keys are ASCII"))
}

/// An NSDictionary from key/value pairs; values of any class.
fn dict(pairs: &[(&CStr, &AnyObject)]) -> Retained<NSDictionary<NSString, AnyObject>> {
    let keys: Vec<Retained<NSString>> = pairs.iter().map(|(k, _)| key(k)).collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let values: Vec<&AnyObject> = pairs.iter().map(|(_, v)| *v).collect();
    NSDictionary::from_slices(&key_refs, &values)
}

/// A capture's audio: interleaved f32 frames.
struct Format {
    rate: f64,
    channels: u32,
}

fn float_format(asbd: &AudioStreamBasicDescription, what: &str) -> Result<Format> {
    let float = asbd.mFormatID == kAudioFormatLinearPCM
        && asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0
        && asbd.mBitsPerChannel == 32;
    if !float {
        return Err(format!(
            "{what} is not 32-bit float PCM (format {}, flags {:#x}, {} bits)",
            status_text(asbd.mFormatID as i32),
            asbd.mFormatFlags,
            asbd.mBitsPerChannel
        ));
    }
    let _ = kAudioFormatFlagIsNonInterleaved; // Both layouts are handled in `frames`.
    Ok(Format {
        rate: asbd.mSampleRate,
        channels: asbd.mChannelsPerFrame.max(1),
    })
}

/// The samples in a buffer list, interleaved: one buffer with all channels, or one per channel.
fn frames(list: &AudioBufferList) -> Vec<f32> {
    // SAFETY: the list holds `mNumberBuffers` buffers.
    let buffers: &[AudioBuffer] =
        unsafe { std::slice::from_raw_parts(list.mBuffers.as_ptr(), list.mNumberBuffers as usize) };
    let as_f32 = |b: &AudioBuffer| -> &[f32] {
        if b.mData.is_null() {
            return &[];
        }
        // SAFETY: the buffer holds `mDataByteSize` bytes of f32 samples.
        unsafe { std::slice::from_raw_parts(b.mData.cast::<f32>(), b.mDataByteSize as usize / 4) }
    };
    match buffers {
        [] => Vec::new(),
        [one] => as_f32(one).to_vec(),
        many => {
            let channels: Vec<&[f32]> = many.iter().map(as_f32).collect();
            let len = channels.iter().map(|c| c.len()).min().unwrap_or(0);
            (0..len)
                .flat_map(|i| channels.iter().map(move |c| c[i]))
                .collect()
        }
    }
}

/// What an IOProc block is called with: now, input data and time, output data and time.
type IoBlock = dyn Fn(
    NonNull<AudioTimeStamp>,
    NonNull<AudioBufferList>,
    NonNull<AudioTimeStamp>,
    NonNull<AudioBufferList>,
    NonNull<AudioTimeStamp>,
);

/// An IOProc on `device` that sends what comes in to a writer thread.
struct Capture {
    device: AudioObjectID,
    proc_id: AudioDeviceIOProcID,
    block: Option<RcBlock<IoBlock>>,
    writer: Option<std::thread::JoinHandle<Result<Levels>>>,
}

#[derive(Default)]
struct Levels {
    samples: u64,
    peak: f32,
    sum_squares: f64,
    first_callback_ms: Option<u128>,
}

impl Levels {
    fn describe(&self, rate: f64, channels: u32) -> String {
        if self.samples == 0 {
            return "no audio arrived at all".into();
        }
        let secs = self.samples as f64 / channels as f64 / rate;
        let rms = (self.sum_squares / self.samples as f64).sqrt();
        let db = |v: f64| {
            if v > 0.0 {
                format!("{:.1} dBFS", 20.0 * v.log10())
            } else {
                "silent".into()
            }
        };
        format!(
            "{secs:.1} s, peak {}, RMS {}, first audio after {} ms",
            db(self.peak as f64),
            db(rms),
            self.first_callback_ms.unwrap_or(0)
        )
    }
}

impl Capture {
    fn start(
        device: AudioObjectID,
        format: &Format,
        path: &Path,
        started: Instant,
    ) -> Result<Capture> {
        let (tx, rx) = mpsc::channel::<Vec<f32>>();
        let block = RcBlock::new(
            move |_: NonNull<AudioTimeStamp>,
                  input: NonNull<AudioBufferList>,
                  _: NonNull<AudioTimeStamp>,
                  _: NonNull<AudioBufferList>,
                  _: NonNull<AudioTimeStamp>| {
                // SAFETY: Core Audio passes a valid list for the duration of the call.
                let samples = frames(unsafe { input.as_ref() });
                // Allocating here is wrong for a real-time thread; fine for a probe.
                let _ = tx.send(samples);
            },
        );
        let spec = hound::WavSpec {
            channels: format.channels as u16,
            sample_rate: format.rate.round() as u32,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut wav =
            hound::WavWriter::create(path, spec).map_err(|e| format!("{}: {e}", path.display()))?;
        let writer = std::thread::spawn(move || -> Result<Levels> {
            let mut levels = Levels::default();
            for chunk in rx {
                if levels.first_callback_ms.is_none() && !chunk.is_empty() {
                    levels.first_callback_ms = Some(started.elapsed().as_millis());
                }
                for s in chunk {
                    levels.samples += 1;
                    levels.peak = levels.peak.max(s.abs());
                    levels.sum_squares += (s as f64) * (s as f64);
                    wav.write_sample(s).map_err(|e| e.to_string())?;
                }
            }
            wav.finalize().map_err(|e| e.to_string())?;
            Ok(levels)
        });
        let mut proc_id: AudioDeviceIOProcID = None;
        // SAFETY: valid out pointer and a block that outlives the IOProc (kept in `Capture`).
        let status = unsafe {
            AudioDeviceCreateIOProcIDWithBlock(
                NonNull::from(&mut proc_id),
                device,
                None,
                RcBlock::as_ptr(&block),
            )
        };
        check(status, "creating the IOProc")?;
        let mut capture = Capture {
            device,
            proc_id,
            block: Some(block),
            writer: Some(writer),
        };
        // SAFETY: the IOProc was just created on this device.
        check(
            unsafe { AudioDeviceStart(device, proc_id) },
            "starting the device",
        )
        .inspect_err(|_| capture.proc_id = None)?;
        Ok(capture)
    }

    /// Stops the IOProc and waits for the file.
    fn finish(mut self) -> Result<Levels> {
        self.stop();
        self.writer
            .take()
            .unwrap()
            .join()
            .map_err(|_| "the writer panicked".to_string())?
    }

    fn stop(&mut self) {
        if self.proc_id.is_some() {
            // SAFETY: the IOProc exists on this device.
            unsafe {
                AudioDeviceStop(self.device, self.proc_id);
                AudioDeviceDestroyIOProcID(self.device, self.proc_id);
            }
            self.proc_id = None;
        }
        // Dropping the block drops the sender, which ends the writer.
        self.block = None;
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A process tap and the private aggregate device that reads it.
struct Tap {
    tap: AudioObjectID,
    aggregate: AudioObjectID,
}

impl Tap {
    fn create(only: Option<&str>) -> Result<Tap> {
        let all = processes()?;
        // SAFETY: plain Objective-C allocation and initialisation.
        let description = unsafe {
            match only {
                Some(text) => {
                    let ids: Vec<Retained<NSNumber>> = all
                        .iter()
                        .filter(|p| {
                            p.bundle_id.as_deref().is_some_and(|b| b.contains(text))
                                || p.path.as_deref().is_some_and(|b| b.contains(text))
                        })
                        .map(|p| NSNumber::numberWithUnsignedInt(p.object))
                        .collect();
                    if ids.is_empty() {
                        return Err(format!(
                            "no audio process matches {text:?}; is the app running?"
                        ));
                    }
                    eprintln!("tapping {} process(es) matching {text:?}", ids.len());
                    CATapDescription::initStereoMixdownOfProcesses(
                        CATapDescription::alloc(),
                        &NSArray::from_retained_slice(&ids),
                    )
                }
                None => {
                    let own = std::process::id() as i32;
                    let own_object: AudioObjectID = get(
                        SYSTEM,
                        kAudioHardwarePropertyTranslatePIDToProcessObject,
                        kAudioObjectPropertyScopeGlobal,
                        Some(&own.to_ne_bytes()),
                    )?;
                    let exclude: Vec<Retained<NSNumber>> = if own_object == kAudioObjectUnknown {
                        Vec::new()
                    } else {
                        vec![NSNumber::numberWithUnsignedInt(own_object)]
                    };
                    CATapDescription::initStereoGlobalTapButExcludeProcesses(
                        CATapDescription::alloc(),
                        &NSArray::from_retained_slice(&exclude),
                    )
                }
            }
        };
        // SAFETY: setters on a tap description we own.
        unsafe {
            description.setName(&ns("kute-macos-spike"));
            description.setPrivate(true);
            description.setMuteBehavior(CATapMuteBehavior::Unmuted);
        }
        let mut tap: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: a valid description and out pointer.
        check(
            unsafe { AudioHardwareCreateProcessTap(Some(&description), &mut tap) },
            "creating the process tap (is this macOS 14.2 or later?)",
        )?;
        // SAFETY: reads the description's UUID.
        let tap_uid = unsafe { description.UUID().UUIDString() };

        let output = default_device(kAudioHardwarePropertyDefaultOutputDevice)?;
        let output_uid = get_string(
            output,
            kAudioDevicePropertyDeviceUID,
            kAudioObjectPropertyScopeGlobal,
        )
        .ok_or("the default output has no UID")?;
        let output_uid = ns(&output_uid);
        let aggregate_uid = NSUUID::new().UUIDString();
        let yes = NSNumber::numberWithBool(true);
        let no = NSNumber::numberWithBool(false);
        let sub_device = dict(&[(kAudioSubDeviceUIDKey, output_uid.as_ref())]);
        let sub_tap = dict(&[
            (kAudioSubTapUIDKey, tap_uid.as_ref()),
            (kAudioSubTapDriftCompensationKey, yes.as_ref()),
        ]);
        let sub_devices = NSArray::from_retained_slice(&[sub_device]);
        let sub_taps = NSArray::from_retained_slice(&[sub_tap]);
        let description = dict(&[
            (
                kAudioAggregateDeviceNameKey,
                ns("kute-macos-spike").as_ref(),
            ),
            (kAudioAggregateDeviceUIDKey, aggregate_uid.as_ref()),
            (kAudioAggregateDeviceMainSubDeviceKey, output_uid.as_ref()),
            (kAudioAggregateDeviceIsPrivateKey, yes.as_ref()),
            (kAudioAggregateDeviceIsStackedKey, no.as_ref()),
            (kAudioAggregateDeviceTapAutoStartKey, yes.as_ref()),
            (kAudioAggregateDeviceSubDeviceListKey, sub_devices.as_ref()),
            (kAudioAggregateDeviceTapListKey, sub_taps.as_ref()),
        ]);
        let mut aggregate: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: NSDictionary is toll-free bridged to CFDictionary.
        let cf: &CFDictionary =
            unsafe { &*(Retained::as_ptr(&description) as *const CFDictionary) };
        // SAFETY: a valid description and out pointer.
        let status =
            unsafe { AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut aggregate)) };
        if let Err(e) = check(status, "creating the aggregate device") {
            // SAFETY: the tap exists.
            unsafe { AudioHardwareDestroyProcessTap(tap) };
            return Err(e);
        }
        Ok(Tap { tap, aggregate })
    }

    fn format(&self) -> Result<Format> {
        let asbd: AudioStreamBasicDescription = get(
            self.tap,
            kAudioTapPropertyFormat,
            kAudioObjectPropertyScopeGlobal,
            None,
        )?;
        float_format(&asbd, "the tap")
    }
}

impl Drop for Tap {
    fn drop(&mut self) {
        // SAFETY: both exist until here.
        unsafe {
            AudioHardwareDestroyAggregateDevice(self.aggregate);
            AudioHardwareDestroyProcessTap(self.tap);
        }
    }
}

fn record(seconds: f64, out: Option<PathBuf>, only: Option<&str>) -> Result<()> {
    let out = out.unwrap_or_else(|| {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        PathBuf::from(format!("kute-spike-{secs}"))
    });
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    eprintln!("macOS {}", macos_version().unwrap_or_default());

    let mic = default_device(kAudioHardwarePropertyDefaultInputDevice)?;
    let mic_asbd: AudioStreamBasicDescription = get(
        mic,
        kAudioDevicePropertyStreamFormat,
        kAudioObjectPropertyScopeInput,
        None,
    )?;
    let mic_format = float_format(&mic_asbd, "the microphone")?;
    eprintln!(
        "microphone: {} ({} Hz, {} ch)",
        device_name(mic).unwrap_or_default(),
        mic_format.rate,
        mic_format.channels
    );

    let tap = Tap::create(only)?;
    let tap_format = tap.format()?;
    eprintln!(
        "system output tap: {} Hz, {} ch",
        tap_format.rate, tap_format.channels
    );

    let started = Instant::now();
    let me = Capture::start(mic, &mic_format, &out.join("me.wav"), started)?;
    let others = Capture::start(tap.aggregate, &tap_format, &out.join("others.wav"), started)?;
    eprintln!("recording for {seconds} s; speak, and play some sound or join a call");
    std::thread::sleep(Duration::from_secs_f64(seconds));
    let me = me.finish()?;
    let others = others.finish()?;
    drop(tap);

    println!(
        "me.wav:     {}",
        me.describe(mic_format.rate, mic_format.channels)
    );
    println!(
        "others.wav: {}",
        others.describe(tap_format.rate, tap_format.channels)
    );
    if me.peak == 0.0 {
        println!(
            "me.wav is silent: Microphone permission is probably missing (System Settings > Privacy & Security > Microphone)."
        );
    }
    if others.peak == 0.0 {
        println!(
            "others.wav is silent: was anything playing? If so, System Audio Recording permission is probably missing (Privacy & Security > Screen & System Audio Recording)."
        );
    }
    println!("files in {}", out.display());
    Ok(())
}
