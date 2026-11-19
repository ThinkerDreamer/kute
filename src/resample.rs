//! Turns a device's audio (any rate, any number of channels, f32) into the 16 kHz mono that
//! kute records, for capture backends that can't ask for that format themselves (macOS).
//!
//! Band-limited interpolation: each output sample is the input around its position, weighted
//! by a Blackman-windowed sinc whose cutoff sits below both Nyquist frequencies, so nothing
//! above 8 kHz folds back into speech.

/// Output samples per second.
pub const RATE: u32 = 16_000;

/// Input samples on each side of an output position that the kernel reaches, at the output
/// rate: more is sharper and slower.
const HALF_TAPS: f64 = 16.0;

/// The cutoff, as a share of the lower Nyquist frequency.
const CUTOFF: f64 = 0.9;

pub struct Resampler {
    channels: usize,
    /// Input frames per output frame.
    step: f64,
    /// The kernel's cutoff, in cycles per input sample.
    cutoff: f64,
    /// How far the kernel reaches, in input samples.
    reach: f64,
    /// Mono input not yet fully used.
    history: Vec<f32>,
    /// Where the next output sample sits, in input samples from `history[0]`.
    position: f64,
}

impl Resampler {
    pub fn new(input_rate: f64, channels: u32) -> Resampler {
        let step = input_rate / RATE as f64;
        // Cycles per input sample at the lower of the two Nyquist frequencies.
        let nyquist = 0.5 * (RATE as f64).min(input_rate) / input_rate;
        let cutoff = CUTOFF * nyquist;
        Resampler {
            channels: channels.max(1) as usize,
            step,
            cutoff,
            reach: HALF_TAPS * step.max(1.0),
            history: Vec::new(),
            position: 0.0,
        }
    }

    /// Feeds interleaved frames and returns the 16 kHz mono samples they complete.
    pub fn process(&mut self, interleaved: &[f32]) -> Vec<i16> {
        let scale = 1.0 / self.channels as f32;
        self.history.extend(
            interleaved
                .chunks_exact(self.channels)
                .map(|frame| frame.iter().sum::<f32>() * scale),
        );
        let mut out = Vec::new();
        // An output sample needs `reach` input samples past its position.
        while self.position + self.reach < self.history.len() as f64 {
            out.push(to_i16(self.sample_at(self.position)));
            self.position += self.step;
        }
        // Keep what the next output samples still reach back to.
        let keep_from = (self.position - self.reach).floor().max(0.0) as usize;
        self.history.drain(..keep_from);
        self.position -= keep_from as f64;
        out
    }

    fn sample_at(&self, t: f64) -> f32 {
        let first = (t - self.reach).ceil().max(0.0) as usize;
        let last = ((t + self.reach).floor() as usize).min(self.history.len() - 1);
        let mut sum = 0.0;
        for (k, &x) in self.history.iter().enumerate().take(last + 1).skip(first) {
            sum += x as f64 * self.kernel(t - k as f64);
        }
        sum as f32
    }

    /// The windowed sinc at `d` input samples from the output position, with unit gain at DC.
    fn kernel(&self, d: f64) -> f64 {
        let x = d / self.reach;
        if x.abs() >= 1.0 {
            return 0.0;
        }
        let w = 2.0 * self.cutoff;
        let sinc = if d == 0.0 {
            1.0
        } else {
            let a = std::f64::consts::PI * w * d;
            a.sin() / a
        };
        // Blackman window over [-reach, reach].
        let p = std::f64::consts::PI * (x + 1.0);
        let window = 0.42 - 0.5 * p.cos() + 0.08 * (2.0 * p).cos();
        w * sinc * window
    }
}

fn to_i16(x: f32) -> i16 {
    (x * 32767.0).round().clamp(-32768.0, 32767.0) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: f64, secs: f64, channels: usize) -> Vec<f32> {
        let n = (rate * secs) as usize;
        (0..n)
            .flat_map(|i| {
                let v = (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin() as f32 * 0.5;
                std::iter::repeat_n(v, channels)
            })
            .collect()
    }

    fn rms(samples: &[i16]) -> f64 {
        let sum: f64 = samples.iter().map(|&s| (s as f64 / 32767.0).powi(2)).sum();
        (sum / samples.len() as f64).sqrt()
    }

    /// Resamples in uneven chunks, as a device delivers them.
    fn run(r: &mut Resampler, input: &[f32], channels: usize) -> Vec<i16> {
        let mut out = Vec::new();
        for chunk in input.chunks(channels * 479) {
            out.extend(r.process(chunk));
        }
        out
    }

    #[test]
    fn keeps_the_length_and_the_level_of_speech() {
        for rate in [48_000.0, 44_100.0, 16_000.0, 8_000.0] {
            let mut r = Resampler::new(rate, 2);
            let out = run(&mut r, &sine(440.0, rate, 2.0, 2), 2);
            let expected = 2.0 * RATE as f64;
            assert!(
                (out.len() as f64 - expected).abs() < 0.01 * expected,
                "{rate}: {} samples",
                out.len()
            );
            // A 0.5 sine has an RMS of 0.354; skip the edges.
            let level = rms(&out[1000..out.len() - 1000]);
            assert!((level - 0.354).abs() < 0.01, "{rate}: rms {level}");
        }
    }

    #[test]
    fn drops_what_16_khz_cannot_hold() {
        // 12 kHz would fold back to 4 kHz in a naive decimation.
        let mut r = Resampler::new(48_000.0, 1);
        let out = run(&mut r, &sine(12_000.0, 48_000.0, 1.0, 1), 1);
        assert!(rms(&out[500..out.len() - 500]) < 0.005);
    }

    #[test]
    fn averages_the_channels() {
        let mut r = Resampler::new(16_000.0, 2);
        let frames: Vec<f32> = (0..16_000).flat_map(|_| [0.5, -0.5]).collect();
        let out = run(&mut r, &frames, 2);
        assert!(out.iter().all(|&s| s == 0));
    }
}
