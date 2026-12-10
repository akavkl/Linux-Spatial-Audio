//! Bass management's filters: Linkwitz-Riley 4th order (two cascaded
//! 2nd-order Butterworth sections, Q = 1/sqrt(2)), and the 2nd-order allpass
//! that equals high-pass plus low-pass, all by the bilinear transform
//! prewarped at the crossover, so the identity holds exactly. f64: a 40 Hz
//! section at 192 kHz has its poles within ~1e-3 of the unit circle, where
//! f32 coefficients lose the low end.

/// (b0, b1, b2, a1, a2), a0 = 1.
pub type Biquad = [f64; 5];

/// One 2nd-order Butterworth section (Q = 1/sqrt(2)) at `fc`: its
/// denominator (a1, a2), its normalisation, and K = tan(pi fc / rate).
fn section(fc: f64, rate: f64) -> (f64, f64, f64, f64) {
    let k = (std::f64::consts::PI * fc / rate).tan();
    let q = std::f64::consts::FRAC_1_SQRT_2;
    let norm = 1.0 / (1.0 + k / q + k * k);
    (2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm, norm, k)
}

/// LR4 low-pass at `fc` Hz.
pub fn lr4_lowpass(fc: f64, rate: f64) -> [Biquad; 2] {
    let (a1, a2, norm, k) = section(fc, rate);
    let b0 = k * k * norm;
    [[b0, 2.0 * b0, b0, a1, a2]; 2]
}

/// LR4 high-pass at `fc` Hz.
pub fn lr4_highpass(fc: f64, rate: f64) -> [Biquad; 2] {
    let (a1, a2, norm, _) = section(fc, rate);
    [[norm, -2.0 * norm, norm, a1, a2]; 2]
}

/// The allpass equal to `lr4_highpass` + `lr4_lowpass` (full-range speakers
/// in a layout with small ones): the section's denominator reversed.
pub fn lr4_allpass(fc: f64, rate: f64) -> Biquad {
    let (a1, a2, _, _) = section(fc, rate);
    [a2, a1, 1.0, a1, a2]
}

#[cfg(test)]
/// The cascade's complex response at `f` Hz.
pub fn response(c: &[Biquad], f: f64, rate: f64) -> (f64, f64) {
    let w = 2.0 * std::f64::consts::PI * f / rate;
    let (z1, z2) = ((w.cos(), -w.sin()), ((2.0 * w).cos(), -(2.0 * w).sin()));
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    c.iter().fold((1.0, 0.0), |acc, &[b0, b1, b2, a1, a2]| {
        let num = (b0 + b1 * z1.0 + b2 * z2.0, b1 * z1.1 + b2 * z2.1);
        let den = (1.0 + a1 * z1.0 + a2 * z2.0, a1 * z1.1 + a2 * z2.1);
        let d = den.0 * den.0 + den.1 * den.1;
        mul(acc, mul(num, (den.0 / d, -den.1 / d)))
    })
}

/// Sum of squares of the LR4 low-pass's impulse response (its first second):
/// how much a path through it counts in the headroom.
pub fn lowpass_energy(fc: f64, rate: f64) -> f64 {
    let lp = lr4_lowpass(fc, rate);
    let mut z = [[0.0f64; 2]; 2];
    let mut e = 0.0;
    for n in 0..rate as usize {
        let mut x = if n == 0 { 1.0 } else { 0.0 };
        for (s, &[b0, b1, b2, a1, a2]) in z.iter_mut().zip(&lp) {
            let y = b0 * x + s[0];
            s[0] = b1 * x - a1 * y + s[1];
            s[1] = b2 * x - a2 * y;
            x = y;
        }
        e += x * x;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATES: [f64; 4] = [44100.0, 48000.0, 96000.0, 192000.0];
    const FCS: [f64; 4] = [40.0, 80.0, 120.0, 250.0];

    fn freqs(rate: f64) -> impl Iterator<Item = f64> {
        (0..200).map(move |k| 10.0 * (0.45 * rate / 10.0).powf(k as f64 / 199.0))
    }

    #[test]
    fn highpass_plus_lowpass_is_the_allpass() {
        for rate in RATES {
            for fc in FCS {
                let (lp, hp, ap) = (lr4_lowpass(fc, rate), lr4_highpass(fc, rate), lr4_allpass(fc, rate));
                for f in freqs(rate) {
                    let (l, h, a) = (response(&lp, f, rate), response(&hp, f, rate), response(&[ap], f, rate));
                    let err = ((l.0 + h.0 - a.0).powi(2) + (l.1 + h.1 - a.1).powi(2)).sqrt();
                    assert!(err < 1e-9, "{fc} Hz at {rate}, {f:.1} Hz: |hp + lp - ap| = {err:e}");
                    assert!((a.0.hypot(a.1) - 1.0).abs() < 1e-9, "{fc} Hz at {rate}, {f:.1} Hz: |ap| = {}", a.0.hypot(a.1));
                }
            }
        }
    }

    #[test]
    fn lowpass_passes_dc_and_highpass_blocks_it() {
        for rate in RATES {
            for fc in FCS {
                let (l, h) = (response(&lr4_lowpass(fc, rate), 0.0, rate), response(&lr4_highpass(fc, rate), 0.0, rate));
                // 1 + a1 + a2 cancels down to 4 K^2 (3e-5 at 40 Hz, 44.1 kHz): ~1e-11 in f64.
                assert!((l.0.hypot(l.1) - 1.0).abs() < 1e-9 && h.0.hypot(h.1) < 1e-12, "{fc} Hz at {rate}: {} {}", l.0.hypot(l.1), h.0.hypot(h.1));
                // -6 dB at the crossover (each LR4 half).
                let x = response(&lr4_lowpass(fc, rate), fc, rate);
                assert!((x.0.hypot(x.1) - 0.5).abs() < 1e-9, "{fc} Hz at {rate}: {}", x.0.hypot(x.1));
            }
        }
    }

    #[test]
    fn lowpass_energy_matches_parseval() {
        // sum h^2 = (1/pi) * integral over 0..pi of |H|^2 (an independent route).
        for rate in [48000.0, 192000.0] {
            for fc in FCS {
                let lp = lr4_lowpass(fc, rate);
                let n = 400_000;
                let integral: f64 = (0..n)
                    .map(|k| {
                        let f = (k as f64 + 0.5) / n as f64 * rate / 2.0;
                        let (re, im) = response(&lp, f, rate);
                        re * re + im * im
                    })
                    .sum::<f64>()
                    / n as f64;
                let e = lowpass_energy(fc, rate);
                assert!((e - integral).abs() < 1e-6 * integral, "{fc} Hz at {rate}: {e} vs {integral}");
            }
        }
    }
}
