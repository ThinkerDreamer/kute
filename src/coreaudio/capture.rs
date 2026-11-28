//! Capture on macOS: Me from an input device, Others from a process tap of everything the
//! system plays except kute itself. Both arrive as f32 at the device's rate and leave as
//! the 16 kHz mono S16LE that `pw-record` gives on Linux.

use super::{
    GLOBAL, INPUT, SYSTEM, check, default_device, device_by_uid, device_uid, get, permissions,
};
use crate::capture::{Capture, CaptureSource};
use crate::resample::Resampler;
use crate::store::Track;
use anyhow::{Context, Result, bail};
use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_core_audio::*;
use objc2_core_audio_types::{
    AudioBuffer, AudioBufferList, AudioStreamBasicDescription, AudioTimeStamp,
    kAudioFormatFlagIsFloat, kAudioFormatLinearPCM,
};
use objc2_core_foundation::CFDictionary;
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSUUID};
use std::ffi::CStr;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::ptr::NonNull;
use std::sync::mpsc;
use std::time::Duration;

/// 5 seconds of 16 kHz mono audio: if a capture produces only digital zeros for this long,
/// macOS TCC has almost certainly muted the track.
const SILENCE_WARN_SAMPLES: u64 = 16_000 * 5;

pub struct CoreAudio;

impl CaptureSource for CoreAudio {
    fn open(&self, track: Track, target: Option<&str>) -> Result<Capture> {
        match track {
            Track::Me => {
                // The daemon asks for the permission when it starts; waiting on the prompt
                // here would hold up the call's recording.
                let status = permissions::microphone_status();
                let responsible = permissions::ResponsibleApp::current();
                if let Some(msg) = permissions::microphone_problem(status, &responsible) {
                    eprintln!("kute: {msg}");
                }
                let device = match target {
                    Some(uid) => device_by_uid(uid)
                        .with_context(|| format!("no input device with UID {uid:?}"))?,
                    None => default_device(kAudioHardwarePropertyDefaultInputDevice)
                        .context("there is no default microphone")?,
                };
                let asbd: AudioStreamBasicDescription =
                    get(device, kAudioDevicePropertyStreamFormat, INPUT, None)?;
                let format = float_format(&asbd, "the microphone")?;
                start(track, device, format, Buffers::All, None)
            }
            Track::Others => {
                let responsible = permissions::ResponsibleApp::current();
                if let Some(msg) = permissions::audio_capture_warning(&responsible) {
                    eprintln!("kute: {msg}");
                }
                let tap = Tap::create()?;
                let asbd: AudioStreamBasicDescription =
                    get(tap.tap, kAudioTapPropertyFormat, GLOBAL, None)?;
                let format = float_format(&asbd, "the system output tap")?;
                let device = tap.aggregate;
                start(
                    track,
                    device,
                    format,
                    Buffers::Last(format.channels),
                    Some(tap),
                )
            }
        }
    }
}

/// Briefly opens and starts a system audio process tap so macOS presents the System Audio
/// Recording permission prompt (if not yet decided) before a real call begins.
pub fn probe_system_audio_tap() -> Result<()> {
    let tap = Tap::create()?;
    let asbd: AudioStreamBasicDescription = get(tap.tap, kAudioTapPropertyFormat, GLOBAL, None)?;
    let format = float_format(&asbd, "the system output tap")?;
    let device = tap.aggregate;
    let capture = start(
        Track::Others,
        device,
        format,
        Buffers::Last(format.channels),
        Some(tap),
    )?;
    std::thread::sleep(Duration::from_millis(200));
    capture.stop();
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct Format {
    rate: f64,
    channels: u32,
}

fn float_format(asbd: &AudioStreamBasicDescription, what: &str) -> Result<Format> {
    let float = asbd.mFormatID == kAudioFormatLinearPCM
        && asbd.mFormatFlags & kAudioFormatFlagIsFloat != 0
        && asbd.mBitsPerChannel == 32;
    if !float {
        bail!(
            "{what} is not 32-bit float PCM (format {:#x}, flags {:#x}, {} bits)",
            asbd.mFormatID,
            asbd.mFormatFlags,
            asbd.mBitsPerChannel
        );
    }
    Ok(Format {
        rate: asbd.mSampleRate,
        channels: asbd.mChannelsPerFrame.max(1),
    })
}

/// Which of the IOProc's input buffers hold the track.
#[derive(Debug, Clone, Copy)]
enum Buffers {
    All,
    /// The last ones, holding this many channels: an aggregate device lists its sub-devices'
    /// inputs (a headset's microphone, say) before its taps.
    Last(u32),
}

/// The samples of the chosen buffers, interleaved: one buffer with every channel, or one per
/// channel.
fn frames(list: &AudioBufferList, which: Buffers) -> Vec<f32> {
    // SAFETY: the list holds `mNumberBuffers` buffers.
    let mut buffers: &[AudioBuffer] =
        unsafe { std::slice::from_raw_parts(list.mBuffers.as_ptr(), list.mNumberBuffers as usize) };
    if let Buffers::Last(channels) = which {
        let mut have = 0;
        let mut start = buffers.len();
        while start > 0 && have < channels {
            start -= 1;
            have += buffers[start].mNumberChannels;
        }
        buffers = &buffers[start..];
    }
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

/// A running IOProc and what it needs kept alive. Dropping it stops the device.
struct Running {
    device: AudioObjectID,
    proc_id: AudioDeviceIOProcID,
    _block: RcBlock<IoBlock>,
    _tap: Option<Tap>,
}

// SAFETY: the IOProc ID and device are plain handles; the block is only called by Core Audio
// and dropped after the IOProc is destroyed.
unsafe impl Send for Running {}

impl Drop for Running {
    fn drop(&mut self) {
        // SAFETY: the IOProc exists on this device.
        unsafe {
            AudioDeviceStop(self.device, self.proc_id);
            AudioDeviceDestroyIOProcID(self.device, self.proc_id);
        }
    }
}

/// Starts an IOProc on `device` whose audio a converter thread turns into 16 kHz mono PCM
/// on a socket, the read end of which is the capture's reader.
fn start(
    track: Track,
    device: AudioObjectID,
    format: Format,
    which: Buffers,
    tap: Option<Tap>,
) -> Result<Capture> {
    let (reader, mut writer) = UnixStream::pair().context("creating the capture's socket")?;
    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    // Allocating on Core Audio's real-time thread is not ideal, but the chunks are small and
    // the conversion happens elsewhere.
    let block: RcBlock<IoBlock> = RcBlock::new(
        move |_: NonNull<AudioTimeStamp>,
              input: NonNull<AudioBufferList>,
              _: NonNull<AudioTimeStamp>,
              _: NonNull<AudioBufferList>,
              _: NonNull<AudioTimeStamp>| {
            // SAFETY: Core Audio passes a valid list for the duration of the call.
            let samples = frames(unsafe { input.as_ref() }, which);
            let _ = tx.send(samples);
        },
    );
    std::thread::Builder::new()
        .name("kute-capture".into())
        .spawn(move || {
            let mut resampler = Resampler::new(format.rate, format.channels);
            let mut silent_samples: u64 = 0;
            let mut saw_audio = false;
            let mut warned_silent = false;
            for chunk in rx {
                let pcm = resampler.process(&chunk);
                if !saw_audio {
                    if pcm.iter().any(|&s| s != 0) {
                        saw_audio = true;
                    } else {
                        silent_samples += pcm.len() as u64;
                        if !warned_silent && silent_samples >= SILENCE_WARN_SAMPLES {
                            warned_silent = true;
                            warn_silent_track(track);
                        }
                    }
                }
                let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
                // The reader is gone: the capture stopped.
                if writer.write_all(&bytes).is_err() {
                    return;
                }
            }
        })
        .context("starting the capture's converter")?;

    let mut proc_id: AudioDeviceIOProcID = None;
    // SAFETY: a valid out pointer, and a block kept alive in `Running` until the IOProc is
    // destroyed.
    let status = unsafe {
        AudioDeviceCreateIOProcIDWithBlock(
            NonNull::from(&mut proc_id),
            device,
            None,
            RcBlock::as_ptr(&block),
        )
    };
    check(status, "creating the capture's IOProc")?;
    let running = Running {
        device,
        proc_id,
        _block: block,
        _tap: tap,
    };
    // SAFETY: the IOProc was just created on this device.
    check(
        unsafe { AudioDeviceStart(device, proc_id) },
        "starting the capture (does kute have Microphone and System Audio Recording \
         permission?)",
    )?;
    // Stopping drops the IOProc and its block, whose sender ends the converter, which
    // closes the socket: the reader sees EOF.
    Ok(Capture::new(Box::new(reader), move || drop(running)))
}

fn warn_silent_track(track: Track) {
    let responsible = permissions::ResponsibleApp::current();
    let who = responsible.display_name();
    match track {
        Track::Me => eprintln!(
            "kute: microphone track has been completely silent; check System Settings > Privacy & \
             Security > Microphone for {who}"
        ),
        Track::Others => eprintln!(
            "kute: system audio track has been completely silent; if audio is playing, check \
             System Settings > Privacy & Security > Screen & System Audio Recording (System \
             Audio Recording Only) for {who}"
        ),
    }
}

/// A process tap of the system output, and the private aggregate device that reads it.
struct Tap {
    tap: AudioObjectID,
    aggregate: AudioObjectID,
}

fn ns(text: &str) -> Retained<NSString> {
    NSString::from_str(text)
}

fn dict(pairs: &[(&CStr, &AnyObject)]) -> Retained<NSDictionary<NSString, AnyObject>> {
    let keys: Vec<Retained<NSString>> = pairs
        .iter()
        .map(|(k, _)| ns(k.to_str().expect("Core Audio's keys are ASCII")))
        .collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let values: Vec<&AnyObject> = pairs.iter().map(|(_, v)| *v).collect();
    NSDictionary::from_slices(&key_refs, &values)
}

impl Tap {
    fn create() -> Result<Tap> {
        let own = std::process::id() as i32;
        let own_object: AudioObjectID = get(
            SYSTEM,
            kAudioHardwarePropertyTranslatePIDToProcessObject,
            GLOBAL,
            Some(&own.to_ne_bytes()),
        )?;
        let exclude: Vec<Retained<NSNumber>> = if own_object == kAudioObjectUnknown {
            Vec::new()
        } else {
            vec![NSNumber::numberWithUnsignedInt(own_object)]
        };
        // SAFETY: plain Objective-C allocation, initialisation and setters.
        let description = unsafe {
            let d = CATapDescription::initStereoGlobalTapButExcludeProcesses(
                CATapDescription::alloc(),
                &NSArray::from_retained_slice(&exclude),
            );
            d.setName(&ns("kute"));
            d.setPrivate(true);
            d.setMuteBehavior(CATapMuteBehavior::Unmuted);
            d
        };
        let mut tap: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: a valid description and out pointer.
        check(
            unsafe { AudioHardwareCreateProcessTap(Some(&description), &mut tap) },
            "creating the system output tap (this needs macOS 14.2)",
        )?;
        match Self::aggregate(&description) {
            Ok(aggregate) => Ok(Tap { tap, aggregate }),
            Err(e) => {
                // SAFETY: the tap exists.
                unsafe { AudioHardwareDestroyProcessTap(tap) };
                Err(e)
            }
        }
    }

    /// A private aggregate device clocked by the default output, holding the tap.
    fn aggregate(description: &CATapDescription) -> Result<AudioObjectID> {
        // SAFETY: reads the description's UUID.
        let tap_uid = unsafe { description.UUID().UUIDString() };
        let output = default_device(kAudioHardwarePropertyDefaultOutputDevice)
            .context("there is no default output device")?;
        let output_uid = ns(&device_uid(output).context("the default output has no UID")?);
        let aggregate_uid = NSUUID::new().UUIDString();
        let yes = NSNumber::numberWithBool(true);
        let no = NSNumber::numberWithBool(false);
        let name = ns("kute");
        let sub_device = dict(&[(kAudioSubDeviceUIDKey, output_uid.as_ref())]);
        let sub_tap = dict(&[
            (kAudioSubTapUIDKey, tap_uid.as_ref()),
            (kAudioSubTapDriftCompensationKey, yes.as_ref()),
        ]);
        let sub_devices = NSArray::from_retained_slice(&[sub_device]);
        let sub_taps = NSArray::from_retained_slice(&[sub_tap]);
        let description = dict(&[
            (kAudioAggregateDeviceNameKey, name.as_ref()),
            (kAudioAggregateDeviceUIDKey, aggregate_uid.as_ref()),
            (kAudioAggregateDeviceMainSubDeviceKey, output_uid.as_ref()),
            (kAudioAggregateDeviceIsPrivateKey, yes.as_ref()),
            (kAudioAggregateDeviceIsStackedKey, no.as_ref()),
            (kAudioAggregateDeviceTapAutoStartKey, yes.as_ref()),
            (kAudioAggregateDeviceSubDeviceListKey, sub_devices.as_ref()),
            (kAudioAggregateDeviceTapListKey, sub_taps.as_ref()),
        ]);
        // SAFETY: NSDictionary is toll-free bridged to CFDictionary.
        let cf: &CFDictionary =
            unsafe { &*(Retained::as_ptr(&description) as *const CFDictionary) };
        let mut aggregate: AudioObjectID = kAudioObjectUnknown;
        // SAFETY: a valid description and out pointer.
        let status =
            unsafe { AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut aggregate)) };
        check(status, "creating the tap's aggregate device")?;
        Ok(aggregate)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(channels: u32, data: &mut [f32]) -> AudioBuffer {
        AudioBuffer {
            mNumberChannels: channels,
            mDataByteSize: (data.len() * 4) as u32,
            mData: data.as_mut_ptr().cast(),
        }
    }

    #[test]
    fn the_tap_is_read_from_the_last_buffers() {
        // A headset's mono microphone, then the stereo tap, as one interleaved buffer.
        let mut mic = [9.0f32; 4];
        let mut tap = [1.0f32, 2.0, 3.0, 4.0];
        #[repr(C)]
        struct TwoBuffers {
            n: u32,
            buffers: [AudioBuffer; 2],
        }
        let list = TwoBuffers {
            n: 2,
            buffers: [buffer(1, &mut mic), buffer(2, &mut tap)],
        };
        // SAFETY: the same layout as an AudioBufferList with two buffers.
        let list = unsafe { &*(&list as *const TwoBuffers).cast::<AudioBufferList>() };
        assert_eq!(frames(list, Buffers::Last(2)), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn separate_channel_buffers_are_interleaved() {
        // A stereo microphone that delivers one buffer per channel.
        let mut left = [1.0f32, 3.0];
        let mut right = [2.0f32, 4.0];
        #[repr(C)]
        struct TwoBuffers {
            n: u32,
            buffers: [AudioBuffer; 2],
        }
        let list = TwoBuffers {
            n: 2,
            buffers: [buffer(1, &mut left), buffer(1, &mut right)],
        };
        // SAFETY: the same layout as an AudioBufferList with two buffers.
        let list = unsafe { &*(&list as *const TwoBuffers).cast::<AudioBufferList>() };
        assert_eq!(frames(list, Buffers::All), [1.0, 2.0, 3.0, 4.0]);
    }
}
