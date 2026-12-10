//! Crosstalk-cancellation filters for one virtual speaker on a pair of real
//! speakers (M5). Design-time only.
//!
//! Per frequency, with C the 2 x 2 plant (ears x speakers: the HRTFs of the
//! two speakers' directions) and d the HRTF pair of the virtual direction:
//!   w = C^H (C C^H + beta I)^-1 d e^{-j w tau},   beta = 0.05 tr(C^H C) / 2,
//! so the ears receive about d, tau later. Below LOW_HZ and above HIGH_HZ
//! (crossfades of half an octave) the filters become amplitude panning of
//! the virtual direction onto the pair, tau later; the gain of each filter
//! is capped at +MAX_BOOST_DB. All HRTFs come from the rate-independent model
//! at the graph rate (`hrtf::filters_at`).

use realfft::RealFftPlanner;
use realfft::num_complex::Complex64 as C64;

use crate::hrtf::{self, HrtfSet};

/// Modelling delay (seconds): the virtual speakers' filters, and so every
/// direct speaker feed, are this late.
pub const TAU_S: f64 = 0.001;
pub const LOW_HZ: f64 = 200.0;
pub const HIGH_HZ: f64 = 8_000.0;
pub const MAX_BOOST_DB: f64 = 10.0;
const BETA: f64 = 0.05;

/// The modelling delay in whole samples at a rate.
pub fn tau_samples(rate: f64) -> usize {
    (TAU_S * rate).round() as usize
}

/// Filter length: the HRTF length plus the modelling delay on both sides.
pub fn taps(set: &HrtfSet, rate: f64) -> usize {
    hrtf::taps_at(set, rate) + 2 * tau_samples(rate)
}

/// Amplitude panning (tangent law, clamped to the pair, unit power) of
/// azimuth `az` between speakers at `a` (left) and `b` (right) azimuths. The
/// pair spans the shorter arc between them (a rear pair the back), measured
/// from its middle towards `a`; a direction outside the arc goes to the
/// nearer speaker, and one straight opposite the middle to both alike.
pub(crate) fn pan(az: f64, a: f64, b: f64) -> (f64, f64) {
    use crate::geometry::wrap180;
    let arc = wrap180(a - b); // signed: positive when `a` lies anticlockwise of `b`
    let half = 0.5 * arc.abs();
    let mid = wrap180(b + 0.5 * arc);
    let rel = wrap180(az - mid);
    let x = if rel.abs() > 180.0 - 1e-9 { 0.0 } else { (rel * arc.signum()).clamp(-half, half) };
    let (t, th) = (x.to_radians().tan(), half.to_radians().tan());
    let (gl, gr) = if th.abs() < 1e-9 { (1.0, 1.0) } else { (th + t, th - t) };
    let n = (gl * gl + gr * gr).sqrt();
    (gl / n, gr / n)
}

fn blend(f: f64) -> f64 {
    // 0 outside, 1 inside [LOW_HZ, HIGH_HZ]; half-octave sin^2 ramps centred on the edges.
    let ramp = |x: f64| (std::f64::consts::FRAC_PI_2 * x.clamp(0.0, 1.0)).sin().powi(2);
    if f <= 0.0 {
        return 0.0;
    }
    ramp((f / LOW_HZ).log2() * 2.0 + 0.5) * ramp((HIGH_HZ / f).log2() * 2.0 + 0.5)
}

/// Filters (left speaker, right speaker) rendering a virtual speaker at
/// `virt` on the pair at `spk` (left, right), `taps(set, rate)` long.
pub fn filters(set: &HrtfSet, rate: f64, spk: [(f64, f64); 2], virt: (f64, f64)) -> [Vec<f32>; 2] {
    let len = taps(set, rate);
    let tau = tau_samples(rate) as f64 / rate;
    let (th, h) = hrtf::filters_at(set, &[spk[0], spk[1], virt], rate);
    let nd = (4 * len).next_power_of_two();
    let bins = nd / 2 + 1;
    let mut planner = RealFftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(nd);
    let inv = planner.plan_fft_inverse(nd);
    let mut time = vec![0.0; nd];
    let mut spec = vec![C64::new(0.0, 0.0); bins];
    // [direction][ear] spectra
    let mut s = vec![vec![C64::new(0.0, 0.0); bins]; 6];
    for (k, out) in s.iter_mut().enumerate() {
        time.iter_mut().for_each(|x| *x = 0.0);
        for (d, &x) in time.iter_mut().zip(&h[k * th..(k + 1) * th]) {
            *d = x as f64;
        }
        let _ = fwd.process(&mut time, out);
    }
    let (pl, pr) = pan(virt.0, spk[0].0, spk[1].0);
    let cap = 10f64.powf(MAX_BOOST_DB / 20.0);
    let mut w = [vec![C64::new(0.0, 0.0); bins], vec![C64::new(0.0, 0.0); bins]];
    for j in 0..bins {
        let f = j as f64 * rate / nd as f64;
        let delay = C64::from_polar(1.0, -2.0 * std::f64::consts::PI * f * tau);
        // C: rows ears (L, R), columns speakers (a, b); d: ears.
        let c = [[s[0][j], s[2][j]], [s[1][j], s[3][j]]];
        let d = [s[4][j], s[5][j]];
        let tr = (0..2).map(|e| (0..2).map(|k| c[e][k].norm_sqr()).sum::<f64>()).sum::<f64>();
        let beta = BETA * tr / 2.0;
        // M = C C^H + beta I (2 x 2 Hermitian), y = M^-1 d, w = C^H y.
        let m00 = c[0][0] * c[0][0].conj() + c[0][1] * c[0][1].conj() + beta;
        let m01 = c[0][0] * c[1][0].conj() + c[0][1] * c[1][1].conj();
        let m10 = m01.conj();
        let m11 = c[1][0] * c[1][0].conj() + c[1][1] * c[1][1].conj() + beta;
        let det = m00 * m11 - m01 * m10;
        let (mut wa, mut wb) = if det.norm() > 0.0 {
            let y0 = (m11 * d[0] - m01 * d[1]) / det;
            let y1 = (m00 * d[1] - m10 * d[0]) / det;
            (c[0][0].conj() * y0 + c[1][0].conj() * y1, c[0][1].conj() * y0 + c[1][1].conj() * y1)
        } else {
            (C64::new(0.0, 0.0), C64::new(0.0, 0.0))
        };
        let peak = wa.norm().max(wb.norm());
        if peak > cap {
            wa *= cap / peak;
            wb *= cap / peak;
        }
        let b = blend(f);
        w[0][j] = (wa * b + C64::new(pl * (1.0 - b), 0.0)) * delay;
        w[1][j] = (wb * b + C64::new(pr * (1.0 - b), 0.0)) * delay;
    }
    let fade = ((0.0005 * rate).round() as usize).clamp(1, len / 8 + 1);
    let mut out = [Vec::with_capacity(len), Vec::with_capacity(len)];
    for (k, o) in out.iter_mut().enumerate() {
        spec.copy_from_slice(&w[k]);
        spec[0].im = 0.0;
        spec[bins - 1].im = 0.0;
        let _ = inv.process(&mut spec, &mut time);
        for t in 0..len {
            let wnd = if t + fade >= len { (std::f64::consts::FRAC_PI_2 * (t + fade + 1 - len) as f64 / fade as f64).cos().powi(2) } else { 1.0 };
            o.push((time[t] / nd as f64 * wnd) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plan's sanity check: the speaker filters through the plant (the
    /// HRTFs of the two speakers) reproduce the virtual direction's HRTFs,
    /// tau later, in the cancellation band.
    #[test]
    fn ears_hear_the_virtual_direction() {
        let path = "/usr/share/libmysofa/default.sofa";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let set = hrtf::set(path).unwrap();
        let rate = 48000.0;
        let spk = [(30.0, 0.0), (-30.0, 0.0)];
        for virt in [(90.0, 0.0), (110.0, 0.0), (-110.0, 0.0), (30.0, 30.0)] {
            let w = filters(&set, rate, spk, virt);
            let (th, h) = hrtf::filters_at(&set, &[spk[0], spk[1], virt], rate);
            let tau = tau_samples(rate);
            // ear signals = sum over speakers of plant * w, against d delayed tau
            let n = 4 * (th + w[0].len());
            let conv = |a: &[f32], b: &[f32]| {
                let mut y = vec![0.0f64; n];
                for (i, &x) in a.iter().enumerate() {
                    for (k, &g) in b.iter().enumerate() {
                        y[i + k] += x as f64 * g as f64;
                    }
                }
                y
            };
            let mut planner = RealFftPlanner::<f64>::new();
            let fft = planner.plan_fft_forward(n);
            let spectrum = |mut x: Vec<f64>| {
                let mut s = fft.make_output_vec();
                let _ = fft.process(&mut x, &mut s);
                s
            };
            let (mut e, mut r) = (0.0, 0.0);
            for ear in 0..2 {
                let mut y = conv(&h[ear * th..(ear + 1) * th], &w[0]);
                let yb = conv(&h[(2 + ear) * th..(3 + ear) * th], &w[1]);
                for (a, b) in y.iter_mut().zip(&yb) {
                    *a += b;
                }
                let mut d = vec![0.0f64; n];
                for (k, &x) in h[(4 + ear) * th..(5 + ear) * th].iter().enumerate() {
                    d[k + tau] = x as f64;
                }
                let (ys, ds) = (spectrum(y), spectrum(d));
                for j in 0..ys.len() {
                    let f = j as f64 * rate / n as f64;
                    if f >= 2.0 * LOW_HZ && f <= HIGH_HZ / 2.0 {
                        e += (ys[j] - ds[j]).norm_sqr();
                        r += ds[j].norm_sqr();
                    }
                }
            }
            let nmse = 10.0 * (e / r).log10();
            eprintln!("virtual {virt:?} on +-30: ears vs target, 400 Hz - 4 kHz: {nmse:.1} dB");
            assert!(nmse < -10.0, "virtual {virt:?}: {nmse} dB");
        }
    }

    #[test]
    fn panning_law() {
        let (l, r) = pan(30.0, 30.0, -30.0);
        assert!((l - 1.0).abs() < 1e-12 && r.abs() < 1e-12);
        let (l, r) = pan(0.0, 30.0, -30.0);
        assert!((l - r).abs() < 1e-12 && (l * l + r * r - 1.0).abs() < 1e-12);
        let (l, r) = pan(110.0, 30.0, -30.0);
        assert!((l - 1.0).abs() < 1e-12 && r.abs() < 1e-12, "clamped to the left speaker");
    }

    #[test]
    fn panning_law_on_rear_pairs_and_behind() {
        // A rear pair (RL/RR at +-110) spans the back: unit power, never a negative gain.
        for az in [110.0, 135.0, 180.0, -180.0, -150.0, -110.0, 90.0, 0.0, -90.0, 30.0] {
            let (l, r) = pan(az, 110.0, -110.0);
            assert!(l >= 0.0 && r >= 0.0 && (l * l + r * r - 1.0).abs() < 1e-12, "{az}: ({l}, {r})");
        }
        let (l, r) = pan(110.0, 110.0, -110.0);
        assert!((l - 1.0).abs() < 1e-12 && r.abs() < 1e-12, "at the left speaker: ({l}, {r})");
        let (l, r) = pan(-100.0, 110.0, -110.0);
        assert!(l.abs() < 1e-12 && (r - 1.0).abs() < 1e-12, "beyond the right speaker, towards the front: ({l}, {r})");
        let (l, r) = pan(-120.0, 110.0, -110.0);
        assert!(r > l && l > 0.0, "inside the arc, near the right speaker: ({l}, {r})");
        let (l, r) = pan(180.0, 110.0, -110.0);
        assert!((l - r).abs() < 1e-12, "the middle of the rear arc: ({l}, {r})");
        let (l, r) = pan(150.0, 110.0, -110.0);
        assert!(l > r, "left of the middle behind: ({l}, {r})");
        // Straight behind a front pair: as near to either speaker, so equal gains.
        for az in [180.0, -180.0] {
            let (l, r) = pan(az, 30.0, -30.0);
            assert!((l - r).abs() < 1e-12, "{az} behind +-30: ({l}, {r})");
        }
    }
}
