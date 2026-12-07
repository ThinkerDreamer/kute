//! Which GPU whisper.cpp would transcribe on, and whether to use it when `transcribe.gpu` is
//! not set.
//!
//! An integrated GPU shares the CPU's memory and power budget, and on a desktop CPU it is often
//! slower than the CPU itself. So with the setting left unset, kute uses the GPU only when it
//! is a discrete one; `kute doctor --bench` measures and can set it either way. Apple's GPUs
//! share memory with the CPU too, but ggml's Metal backend reports them as plain GPUs, and they
//! are far faster than the CPU at this, so on a Mac an unset setting uses the GPU.

use std::ffi::CStr;
use whisper_rs::whisper_rs_sys as sys;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Discrete,
    Integrated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// What the backend calls it, such as "AMD Radeon RX 7800 XT (RADV NAVI32)".
    pub name: String,
    pub kind: Kind,
}

/// The GPU backend this build of whisper.cpp has: Metal on macOS, else the enabled feature's.
pub fn backend() -> Option<&'static str> {
    if cfg!(target_os = "macos") {
        Some("Metal")
    } else if cfg!(feature = "cuda") {
        Some("CUDA")
    } else if cfg!(feature = "vulkan") {
        Some("Vulkan")
    } else {
        None
    }
}

/// The device whisper.cpp picks when told to use the GPU: the first GPU, discrete or
/// integrated, in ggml's list (which puts discrete ones first). None in a CPU-only build, or
/// when the backend finds no device.
pub fn device() -> Option<Device> {
    let (dev, kind) = first_gpu()?;
    // SAFETY: the handle comes from ggml's registry (see `first_gpu`); its strings live as long
    // as the process.
    unsafe {
        let description = sys::ggml_backend_dev_description(dev);
        let name = if description.is_null() {
            sys::ggml_backend_dev_name(dev)
        } else {
            description
        };
        let name = if name.is_null() {
            "unnamed GPU".to_string()
        } else {
            CStr::from_ptr(name).to_string_lossy().into_owned()
        };
        Some(Device { name, kind })
    }
}

/// The free memory, in bytes, of the GPU [`device`] names, as the backend reports it. None
/// when there is no GPU.
pub fn free_memory() -> Option<u64> {
    let (dev, _) = first_gpu()?;
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: a valid device handle (see `first_gpu`) and two writable out-parameters.
    unsafe { sys::ggml_backend_dev_memory(dev, &mut free, &mut total) };
    Some(free as u64)
}

/// The first GPU in ggml's device list, with its kind.
fn first_gpu() -> Option<(sys::ggml_backend_dev_t, Kind)> {
    // SAFETY: ggml's device registry is a lazily built, thread-safe singleton; the device
    // handles live as long as the process.
    unsafe {
        for i in 0..sys::ggml_backend_dev_count() {
            let dev = sys::ggml_backend_dev_get(i);
            let kind = match sys::ggml_backend_dev_type(dev) {
                sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU => Kind::Discrete,
                sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU => Kind::Integrated,
                _ => continue,
            };
            return Some((dev, kind));
        }
    }
    None
}

/// What whisper.cpp needs on the GPU beyond the model's weights: its KV caches and compute
/// buffers. A few hundred MB for the large models; the rest is margin for the desktop and
/// other programs growing while a transcription runs.
const VRAM_HEADROOM: u64 = 1 << 30;

/// Why a model of `model_bytes` should not load on a GPU with `free` bytes free, or None
/// when it fits. whisper.cpp cannot recover from running out of GPU memory: the allocation
/// failure aborts or crashes the whole process, recording included. So when the model won't
/// fit, it is better to transcribe on the CPU.
pub fn short_of_memory(model_bytes: u64, free: u64) -> Option<String> {
    let needed = model_bytes.saturating_add(VRAM_HEADROOM);
    (free < needed).then(|| {
        format!(
            "the GPU has {} MiB free and the model needs about {} MiB, so this run transcribes \
             on the CPU",
            free >> 20,
            needed >> 20
        )
    })
}

/// Whether to transcribe on the GPU: the setting when there is one, else only on a discrete GPU.
pub fn use_gpu(setting: Option<bool>, device: Option<&Device>) -> bool {
    setting.unwrap_or_else(|| device.is_some_and(|d| d.kind == Kind::Discrete))
}

/// Why an unset `transcribe.gpu` leaves the GPU out, for the daemon's log and `kute doctor`.
pub fn integrated_note(setting: Option<bool>, device: Option<&Device>) -> Option<String> {
    match (setting, device) {
        (None, Some(d)) if d.kind == Kind::Integrated => Some(format!(
            "the only GPU is integrated ({}), so transcription uses the CPU; \
             `kute doctor --bench` checks which is faster",
            d.name
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(kind: Kind) -> Device {
        Device {
            name: "GPU".into(),
            kind,
        }
    }

    #[test]
    fn unset_uses_only_a_discrete_gpu() {
        assert!(use_gpu(None, Some(&dev(Kind::Discrete))));
        assert!(!use_gpu(None, Some(&dev(Kind::Integrated))));
        assert!(!use_gpu(None, None));
    }

    #[test]
    fn the_setting_wins() {
        assert!(use_gpu(Some(true), Some(&dev(Kind::Integrated))));
        assert!(!use_gpu(Some(false), Some(&dev(Kind::Discrete))));
    }

    #[test]
    fn explains_only_the_integrated_default() {
        let igpu = dev(Kind::Integrated);
        assert!(integrated_note(None, Some(&igpu)).is_some());
        assert_eq!(integrated_note(Some(true), Some(&igpu)), None);
        assert_eq!(integrated_note(None, Some(&dev(Kind::Discrete))), None);
        assert_eq!(integrated_note(None, None), None);
    }

    #[test]
    fn a_model_that_does_not_fit_uses_the_cpu() {
        let gib = 1u64 << 30;
        assert_eq!(short_of_memory(gib, 3 * gib), None);
        assert_eq!(short_of_memory(gib, 2 * gib), None);
        assert!(short_of_memory(gib, 2 * gib - 1).is_some());
        assert!(short_of_memory(u64::MAX, 0).is_some());
    }

    #[test]
    fn a_cpu_only_build_finds_no_gpu() {
        if backend().is_none() {
            assert_eq!(device(), None);
        }
    }
}
