//! Zero-latency soft limiter at the plugin's outputs, so PipeWire's conversion
//! to an integer device format never hard-clips.
//!
//! - One gain for all live outputs: limiting never shifts the spatial image.
//! - No lookahead: the gain needed for the current sample applies at once
//!   (instant attack), then recovers with an 80 ms time constant (release).
//! - Below the threshold (-0.5 dBFS, a margin for inter-sample peaks) the gain
//!   is exactly 1.0, so quiet content stays bit-exact.
//! - Fast path: with the gain at 1.0, one peak scan per block; if nothing is
//!   above the threshold, no sample is touched.

pub struct Limiter {
    /// Attenuation 1 - gain (0 = unity). Kept as attenuation so the release can
    /// decay it multiplicatively: adding a tiny step to a gain near 1.0 rounds
    /// to nothing in f32 and would stall just below unity.
    att: f32,
    thr: f32,
    /// Per-sample release factor exp(-1 / (RELEASE_S * rate)).
    decay: f32,
}

pub const THRESHOLD_DB: f32 = -0.5;
pub const RELEASE_S: f32 = 0.080;

impl Limiter {
    pub fn new(rate: f32) -> Limiter {
        Limiter { att: 0.0, thr: 10f32.powf(THRESHOLD_DB / 20.0), decay: (-1.0 / (RELEASE_S * rate)).exp() }
    }

    pub fn reset(&mut self) {
        self.att = 0.0;
    }

    /// # Safety
    /// Every `outs[o]` for `o` in `live` must be valid for `n` samples.
    pub unsafe fn process(&mut self, outs: &[*mut f32], live: &[u8], n: usize) {
        if self.att == 0.0 {
            // |x| as bits: for finite floats the integer order is the magnitude order.
            let thr_bits = self.thr.to_bits();
            let mut peak = 0u32;
            for &o in live {
                let x = unsafe { std::slice::from_raw_parts(outs[o as usize], n) };
                for &v in x {
                    peak = peak.max(v.to_bits() & 0x7fff_ffff);
                }
            }
            if peak <= thr_bits {
                return;
            }
        }
        for k in 0..n {
            let mut p = 0.0f32;
            for &o in live {
                p = p.max(unsafe { *outs[o as usize].add(k) }.abs());
            }
            // Instant attack to the attenuation this sample needs, else release.
            let need = if p > self.thr { 1.0 - self.thr / p } else { 0.0 };
            self.att = (self.att * self.decay).max(need);
            // Within 1e-6 of unity (0.00001 dB) the gain snaps to exactly 1.0,
            // so audio after a limited passage is bit-exact again.
            if need == 0.0 && self.att < 1e-6 {
                self.att = 0.0;
            }
            if self.att != 0.0 {
                let g = 1.0 - self.att;
                for &o in live {
                    unsafe { *outs[o as usize].add(k) *= g };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(l: &mut Limiter, data: &mut [Vec<f32>]) {
        let ptrs: Vec<*mut f32> = data.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let live: Vec<u8> = (0..data.len() as u8).collect();
        unsafe { l.process(&ptrs, &live, data[0].len()) };
    }

    #[test]
    fn quiet_is_bit_exact() {
        let mut l = Limiter::new(48000.0);
        let orig: Vec<f32> = (0..1024).map(|k| 0.9 * ((k as f32) * 0.01).sin()).collect();
        let mut d = vec![orig.clone(), orig.clone()];
        run(&mut l, &mut d);
        assert_eq!(d[0], orig);
    }

    #[test]
    fn loud_never_exceeds_threshold_and_gain_is_linked() {
        let mut l = Limiter::new(48000.0);
        let a: Vec<f32> = (0..4096).map(|k| 3.0 * ((k as f32) * 0.05).sin()).collect();
        let b: Vec<f32> = a.iter().map(|x| 0.5 * x).collect();
        let mut d = vec![a.clone(), b.clone()];
        run(&mut l, &mut d);
        let thr = 10f32.powf(THRESHOLD_DB / 20.0);
        for k in 0..4096 {
            assert!(d[0][k].abs() <= thr * (1.0 + 1e-6) && d[1][k].abs() <= thr * (1.0 + 1e-6));
            if a[k].abs() > 1e-3 {
                // same gain on both channels
                assert!((d[0][k] / a[k] - d[1][k] / b[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn recovers_to_exactly_unity() {
        let mut l = Limiter::new(48000.0);
        let mut d = vec![vec![2.0f32; 16]];
        run(&mut l, &mut d);
        let mut quiet = vec![vec![0.1f32; 96000]]; // ~25 release time constants
        run(&mut l, &mut quiet);
        let mut after = vec![vec![0.3f32; 64]];
        run(&mut l, &mut after);
        assert_eq!(after[0], vec![0.3f32; 64]);
    }
}
