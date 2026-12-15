//! HRTF tables (M3). Design-time only (worker thread); nothing here runs in
//! `run()`.
//!
//! A SOFA set becomes a rate-independent model:
//! - per measured direction and ear: magnitude in dB on a fixed axis in Hz
//!   (1/48 octave from 20 Hz), psychoacoustically smoothed (as REW's
//!   "psychoacoustic" smoothing: 1/3 octave below 100 Hz, 1/6 octave above
//!   1 kHz, in between varying linearly with log frequency; cubic mean of the
//!   magnitude, so peaks weigh more than notches), diffuse-field equalised
//!   (solid-angle weights from the direction mesh);
//! - per direction and ear: onset in seconds (peak of the cross-correlation with
//!   the minimum-phase version, 1/16 sample, parabolic), relative to the set's
//!   earliest onset;
//! - the directions' hull (`geometry::Mesh`), plus fill poles where the set has
//!   no measurements (KEMAR stops at -40 degrees): each pole is the mean of its
//!   hull neighbours.
//!
//! Filters at any graph rate are synthesised from it as minimum phase (folded
//! cepstrum) plus a phase-ramp delay of `ONSET_MARGIN_SAMPLES` + onset: no
//! time-domain resampling, sub-sample ITDs exact. Above the set's band the
//! magnitude tapers to 0 dB (neutral). Directions between measurements are
//! interpolated (dB and seconds) with barycentric weights from a walk on the
//! mesh.
//!
//! Headphone SH filters (64 channels x 2 ears, ACN/SN3D order 7): weighted,
//! lightly regularised least squares below `MAGLS_HZ`, magnitude least squares
//! (MagLS) above, then a diffuse-field correction so the renderer's diffuse
//! response equals the HRTFs'.

use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use realfft::num_complex::Complex64 as C64;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::cache;
use crate::geometry::{Mesh, Vec3, group_directions, solid_angle, unit};
use crate::mysofa;
use crate::sh::{self, NCH};

/// Frequency axis: 1/48 octave from 20 Hz up to the set's Nyquist.
const AXIS_START_HZ: f64 = 20.0;
const AXIS_PER_OCTAVE: f64 = 48.0;
/// The set's own magnitude is used up to here (at most 0.9 x its Nyquist),
/// fading to 0 dB over the 10% below.
const BAND_TOP_HZ: f64 = 20_000.0;
/// Least squares below, MagLS above (order 7, head radius 8.75 cm: N c / 2 pi r = 4.4 kHz).
const MAGLS_HZ: f64 = 4_000.0;
/// Bulk delay every synthesised filter carries, in samples (as low as
/// possible: the fractional-delay kernel's width is fixed in samples by the
/// roll-off below, so its pre-ringing needs the same number at every rate).
/// Five samples is the least that leaves no trace (KEMAR, 80 ms filters, every
/// direction, 25 Hz - 19.8 kHz, error vs the model: 1 sample 0.22 dB, 4 samples
/// 0.056 dB, 5 and more 0.040 dB, the floor, at 44.1, 48 and 192 kHz). Fewer
/// cut the band-limited interpolation's ringing before time zero.
pub const ONSET_MARGIN_SAMPLES: f64 = 5.0;
/// Every rate rolls off to -60 dB over its top 10% below Nyquist, so filters
/// with fractional delays stay compact (an ideal sinc otherwise).
const NYQ_ROLLOFF_FROM: f64 = 0.9;
const NYQ_ROLLOFF_DB: f64 = -60.0;
/// The minimum-phase synthesis works on an FFT spanning at least this long
/// (in seconds, so no rate aliases the low-frequency ringing more than another).
const MINPHASE_SPAN_S: f64 = 0.17;
/// ... and at least this many points: the Nyquist roll-off is equally sharp
/// in bins at every rate, so its cepstral aliasing needs a fixed size.
const MINPHASE_MIN_N: usize = 32768;
/// Filters end where less than this much energy (dB re total) is left: 10 ms
/// for KEMAR, which keeps the 192 kHz budget (decided 2026-12-05).
pub(crate) const TAIL_DB: f64 = -40.0;
/// Fade-out at the end of a truncated filter.
const FADE_OUT_S: f64 = 0.000_5;

/// The fade-out's taps at `rate`.
pub(crate) fn fade_taps(rate: f64) -> usize {
    ((FADE_OUT_S * rate).round() as usize).max(1)
}
/// A pole gets a fill point when no measurement lies within this angle.
const POLE_GAP_DEG: f64 = 10.0;

/// Psychoacoustic smoothing width in octaves at frequency f.
fn smoothing_octaves(f: f64) -> f64 {
    let t = ((f / 100.0).log10()).clamp(0.0, 1.0); // 0 at 100 Hz, 1 at 1 kHz
    1.0 / 3.0 + (1.0 / 6.0 - 1.0 / 3.0) * t
}

/// One real FFT size: plans, buffers and scratch, allocated once.
struct Fft {
    n: usize,
    fwd: Arc<dyn RealToComplex<f64>>,
    inv: Arc<dyn ComplexToReal<f64>>,
    time: Vec<f64>,
    spec: Vec<C64>,
    scratch_f: Vec<C64>,
    scratch_i: Vec<C64>,
}

impl Fft {
    fn new(planner: &mut RealFftPlanner<f64>, n: usize) -> Fft {
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(n);
        let (scratch_f, scratch_i) = (fwd.make_scratch_vec(), inv.make_scratch_vec());
        Fft { n, fwd, inv, time: vec![0.0; n], spec: vec![C64::new(0.0, 0.0); n / 2 + 1], scratch_f, scratch_i }
    }

    /// `time` -> `spec` (`time` is clobbered).
    fn forward(&mut self) {
        let _ = self.fwd.process_with_scratch(&mut self.time, &mut self.spec, &mut self.scratch_f);
    }

    /// `spec` -> `time`, normalised (`spec` is clobbered).
    fn inverse(&mut self) {
        let last = self.spec.len() - 1;
        self.spec[0].im = 0.0;
        self.spec[last].im = 0.0;
        let _ = self.inv.process_with_scratch(&mut self.spec, &mut self.time, &mut self.scratch_i);
        let s = 1.0 / self.n as f64;
        self.time.iter_mut().for_each(|x| *x *= s);
    }
}

/// Minimum-phase spectrum of magnitude `exp(logmag)` in place: `fft.spec`
/// holds ln|H| (real) on entry, the complex minimum-phase H on exit.
fn min_phase(fft: &mut Fft) {
    fft.inverse(); // real cepstrum
    let n = fft.n;
    for x in &mut fft.time[1..n / 2] {
        *x *= 2.0;
    }
    fft.time[n / 2 + 1..].iter_mut().for_each(|x| *x = 0.0);
    fft.forward();
    for z in &mut fft.spec {
        *z = z.exp();
    }
}

/// The rate-independent table of one SOFA file.
pub struct HrtfSet {
    pub source_rate: f64,
    /// Axis frequencies (Hz).
    pub freqs: Vec<f64>,
    /// Measured directions, then fill poles (degrees, azimuth positive left).
    #[cfg_attr(not(test), allow(dead_code))]
    pub dirs: Vec<(f64, f64)>,
    pub n_measured: usize,
    pub mesh: Mesh,
    /// Solid angle per point (sums to 4 pi).
    #[cfg_attr(not(test), allow(dead_code))]
    pub area: Vec<f64>,
    /// `[point][ear][freq]`, dB, diffuse-field equalised.
    pub mag_db: Vec<f32>,
    /// `[point][ear]`, seconds after the set's earliest onset.
    pub onset: Vec<f64>,
    /// The magnitude fades to 0 dB from 0.9 x this to this (Hz).
    pub band_top: f64,
    /// Filter length that holds every direction to `TAIL_DB` (seconds).
    pub length_s: f64,
    /// Left ear at (az, el) equals right ear at (-az, el) for every point.
    pub symmetric: bool,
    /// Points the SH fit uses: the mesh points, then fill points where the
    /// set has no measurements (spaced like the measurements), each with its
    /// interpolation weights on the mesh and its solid angle.
    pub fit_dirs: Vec<(f64, f64)>,
    pub fit_w: Vec<[(usize, f64); 3]>,
    pub fit_area: Vec<f64>,
}

impl HrtfSet {
    fn k(&self) -> usize {
        self.freqs.len()
    }

    pub fn point_db(&self, p: usize, ear: usize) -> &[f32] {
        let k = self.k();
        &self.mag_db[(p * 2 + ear) * k..(p * 2 + ear + 1) * k]
    }

    /// Barycentric interpolation weights (summing to 1) of a direction,
    /// found by walking the mesh from face `hint`; returns the face too.
    pub fn weights(&self, az: f64, el: f64, hint: usize) -> (usize, [(usize, f64); 3]) {
        let (f, g) = self.mesh.locate(unit(az, el), hint);
        let g = g.map(|x| x.max(0.0));
        let s = g[0] + g[1] + g[2];
        let t = self.mesh.tris[f];
        (f, [0, 1, 2].map(|k| (t[k], g[k] / s)))
    }

    /// `weights` for a unit vector. No allocation.
    pub fn weights_unit(&self, u: crate::geometry::Vec3, hint: usize) -> (usize, [(usize, f64); 3]) {
        let (f, g) = self.mesh.locate(u, hint);
        let g = g.map(|x| x.max(0.0));
        let s = g[0] + g[1] + g[2];
        let t = self.mesh.tris[f];
        (f, [0, 1, 2].map(|k| (t[k], g[k] / s)))
    }

    /// Magnitude (dB, on the axis) and onset (s) of one ear at a direction.
    pub fn interpolate(&self, w: &[(usize, f64); 3], ear: usize, db: &mut [f32]) -> f64 {
        db.iter_mut().for_each(|x| *x = 0.0);
        let mut onset = 0.0;
        for &(p, g) in w {
            for (d, &s) in db.iter_mut().zip(self.point_db(p, ear)) {
                *d += (g * s as f64) as f32;
            }
            onset += g * self.onset[p * 2 + ear];
        }
        onset
    }
}

/// Bin -> axis lookup for one (rate, FFT size): which axis interval each bin
/// falls in, where in it, and how much of the set's magnitude it keeps (the
/// band-top taper). Shared by every direction synthesised at that rate.
struct BinMap {
    idx: Vec<u32>,
    frac: Vec<f64>,
    keep: Vec<f64>,
    /// The Nyquist roll-off (dB).
    ny: Vec<f64>,
}

impl BinMap {
    fn new(set: &HrtfSet, rate: f64, n: usize) -> BinMap {
        let k = set.k();
        let lo = 0.9 * set.band_top;
        let (mut idx, mut frac, mut keep) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..=n / 2 {
            let f = j as f64 * rate / n as f64;
            let x = if f <= AXIS_START_HZ { 0.0 } else { AXIS_PER_OCTAVE * (f / AXIS_START_HZ).log2() };
            let i = (x.floor() as usize).min(k - 2);
            idx.push(i as u32);
            frac.push((x - i as f64).clamp(0.0, 1.0));
            keep.push(if f <= lo {
                1.0
            } else if f >= set.band_top {
                0.0
            } else {
                let c = (std::f64::consts::FRAC_PI_2 * (f - lo) / (set.band_top - lo)).cos();
                c * c
            });
        }
        let nyq = rate / 2.0;
        let lo = NYQ_ROLLOFF_FROM * nyq;
        let ny = (0..=n / 2)
            .map(|j| {
                let f = j as f64 * rate / n as f64;
                if f <= lo {
                    0.0
                } else {
                    let s = (std::f64::consts::FRAC_PI_2 * (f - lo) / (nyq - lo)).sin();
                    NYQ_ROLLOFF_DB * s * s
                }
            })
            .collect();
        BinMap { idx, frac, keep, ny }
    }
}

/// Synthesises filters at one rate: minimum phase of the table magnitude plus
/// a phase-ramp delay. Buffers allocated once per (rate, size).
pub struct Synth {
    rate: f64,
    fft: Fft,
    map: BinMap,
}

impl Synth {
    pub fn new(set: &HrtfSet, rate: f64, taps: usize) -> Synth {
        let n = (4 * taps).max((MINPHASE_SPAN_S * rate).ceil() as usize).max(MINPHASE_MIN_N).next_power_of_two();
        let mut planner = RealFftPlanner::<f64>::new();
        let fft = Fft::new(&mut planner, n);
        let map = BinMap::new(set, rate, n);
        Synth { rate, fft, map }
    }

    /// Writes `taps` samples of the filter with magnitude `db` (on the
    /// axis) and onset `onset_s` into `out`. `fade`: fade out the end.
    pub fn filter(&mut self, db: &[f32], onset_s: f64, out: &mut [f64], fade: bool) {
        const LN10_20: f64 = std::f64::consts::LN_10 / 20.0;
        let n = self.fft.n;
        for (j, z) in self.fft.spec.iter_mut().enumerate() {
            let i = self.map.idx[j] as usize;
            let t = self.map.frac[j];
            let d = db[i] as f64 * (1.0 - t) + db[i + 1] as f64 * t;
            *z = C64::new((self.map.keep[j] * d + self.map.ny[j]) * LN10_20, 0.0);
        }
        min_phase(&mut self.fft);
        let tau = ONSET_MARGIN_SAMPLES / self.rate + onset_s;
        let w = -2.0 * std::f64::consts::PI * tau * self.rate / n as f64;
        for (j, z) in self.fft.spec.iter_mut().enumerate() {
            *z *= C64::from_polar(1.0, w * j as f64);
        }
        self.fft.inverse();
        let len = out.len().min(n);
        out[..len].copy_from_slice(&self.fft.time[..len]);
        if fade {
            let m_out = ((FADE_OUT_S * self.rate).round() as usize).clamp(1, len / 8 + 1);
            for t in 0..m_out {
                let c = (std::f64::consts::FRAC_PI_2 * (t + 1) as f64 / m_out as f64).cos();
                out[len - m_out + t] *= c * c;
            }
        }
    }
}

/// Onset of an impulse response in samples: peak of its cross-correlation
/// with its own minimum-phase version, at 1/16 sample, refined by a parabola.
/// `fft` and `mp` have the same size (>= 2 `ir.len()`), `up` 16 times that.
fn onset_samples(ir: &[f64], fft: &mut Fft, mp: &mut Fft, up: &mut Fft) -> f64 {
    fft.time.iter_mut().for_each(|x| *x = 0.0);
    fft.time[..ir.len()].copy_from_slice(ir);
    fft.forward();
    let peak = fft.spec.iter().map(|z| z.norm()).fold(0.0, f64::max);
    let floor = peak * 1e-5;
    for (m, z) in mp.spec.iter_mut().zip(&fft.spec) {
        *m = C64::new(z.norm().max(floor).ln(), 0.0);
    }
    min_phase(mp);
    let bins = fft.spec.len();
    up.spec.iter_mut().for_each(|z| *z = C64::new(0.0, 0.0));
    for j in 0..bins {
        up.spec[j] = fft.spec[j] * mp.spec[j].conj();
    }
    up.inverse();
    let n = up.n;
    let mut best = 0;
    for t in 1..n {
        if up.time[t] > up.time[best] {
            best = t;
        }
    }
    let (a, b, c) = (up.time[(best + n - 1) % n], up.time[best], up.time[(best + 1) % n]);
    let den = a - 2.0 * b + c;
    let delta = if den.abs() > 1e-30 { 0.5 * (a - c) / den } else { 0.0 };
    let lag = if best > n / 2 { best as f64 - n as f64 } else { best as f64 };
    (lag + delta) * fft.n as f64 / n as f64
}

/// Loads and analyses a SOFA file (seconds of CPU for a 710-direction set).
pub fn analyse(path: &str) -> Result<HrtfSet, String> {
    without_panics(path, || analyse_unguarded(path))
}

/// `f`, with a panic turned into an error for `path`: the analysis runs while
/// `SETS` is held, and an unusual SOFA file (directions in one plane, an odd
/// rate) must not poison the lock that every new instance reads.
fn without_panics<T>(path: &str, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
        Err(format!("{path}: the HRTF analysis failed: {}", msg.unwrap_or_else(|| "a panic".into())))
    })
}

/// A cache lock for the readers that must not wait: `None` while another
/// thread holds it; a lock poisoned by an earlier panic is still used.
fn try_lock_cache<T>(m: &Mutex<T>) -> Option<std::sync::MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(g) => Some(g),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

fn analyse_unguarded(path: &str) -> Result<HrtfSet, String> {
    let sofa = mysofa::load(path)?;
    let fs = sofa.rate;
    let n = sofa.n;
    let vecs: Vec<Vec3> = sofa.dirs.iter().map(|d| unit(d.0, d.1)).collect();
    // Duplicate directions: keep the first measurement.
    let keep: Vec<usize> = group_directions(&vecs).into_iter().map(|g| g[0]).collect();
    let n_measured = keep.len();
    if n_measured < 4 {
        return Err(format!("{path}: only {n_measured} distinct directions"));
    }
    let nyq = fs / 2.0;
    let k = (AXIS_PER_OCTAVE * (nyq / AXIS_START_HZ).log2()).floor() as usize + 1;
    let freqs: Vec<f64> = (0..k).map(|i| AXIS_START_HZ * (i as f64 / AXIS_PER_OCTAVE).exp2()).collect();

    // Analysis buffers: 4x zero-padding, 16x upsampled cross-correlation.
    let na = (4 * n).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let (mut fa, mut fm, mut fu) = (Fft::new(&mut planner, na), Fft::new(&mut planner, na), Fft::new(&mut planner, 16 * na));
    let df = fs / na as f64;
    let bins = na / 2 + 1;
    // Smoothing window per axis point, as bin ranges (computed once).
    let win: Vec<(usize, usize, f64)> = freqs
        .iter()
        .map(|&f| {
            let h = (smoothing_octaves(f) / 2.0).exp2();
            let (lo, hi) = (f / h, f * h);
            let a = ((lo / df).ceil().max(0.0) as usize).min(bins - 1);
            let b = ((hi / df).floor() as usize).min(bins - 1);
            (a, b, f / df)
        })
        .collect();

    let mut mag_db = vec![0f32; (n_measured + 2) * 2 * k];
    let mut onset = vec![0f64; (n_measured + 2) * 2];
    let mut ir = vec![0f64; n];
    let mut cube = vec![0f64; bins];
    let mut prefix = vec![0f64; bins + 1];
    for (p, &src) in keep.iter().enumerate() {
        if build_cancelled() {
            return Err(CANCELLED.to_string());
        }
        for ear in 0..2 {
            let o = (src * 2 + ear) * n;
            for (d, &s) in ir.iter_mut().zip(&sofa.ir[o..o + n]) {
                *d = s as f64;
            }
            onset[p * 2 + ear] = (onset_samples(&ir, &mut fa, &mut fm, &mut fu) + sofa.delay[src * 2 + ear]) / fs;
            // `fa.spec` still holds this IR's spectrum.
            for (c, z) in cube.iter_mut().zip(&fa.spec) {
                *c = z.norm().powi(3);
            }
            for j in 0..bins {
                prefix[j + 1] = prefix[j] + cube[j];
            }
            let out = &mut mag_db[(p * 2 + ear) * k..(p * 2 + ear + 1) * k];
            for (d, &(a, b, x)) in out.iter_mut().zip(&win) {
                // Cubic mean of the magnitude over the window.
                let m3 = if b >= a {
                    (prefix[b + 1] - prefix[a]) / (b + 1 - a) as f64
                } else {
                    // Window narrower than a bin: interpolate.
                    let i = (x.floor() as usize).min(bins - 2);
                    let t = x - i as f64;
                    cube[i] * (1.0 - t) + cube[i + 1] * t
                };
                *d = (20.0 / 3.0 * m3.max(1e-45).log10()) as f32;
            }
        }
    }

    // Below twice the measurement's frequency resolution (fs / n) the
    // magnitude is noise: hold it flat at its value there (decided
    // 2026-12-05). The onset (low-frequency ITD) is kept.
    let f_lf = 2.0 * fs / n as f64;
    let j_lf = freqs.iter().position(|&f| f >= f_lf).unwrap_or(0);
    for p in 0..n_measured {
        if build_cancelled() {
            return Err(CANCELLED.to_string());
        }
        for ear in 0..2 {
            let row = &mut mag_db[(p * 2 + ear) * k..(p * 2 + ear + 1) * k];
            let v = row[j_lf];
            row[..j_lf].iter_mut().for_each(|x| *x = v);
        }
    }

    // Fill poles where the set has no measurement near them.
    let mut dirs: Vec<(f64, f64)> = keep.iter().map(|&i| sofa.dirs[i]).collect();
    let mut pts: Vec<Vec3> = keep.iter().map(|&i| vecs[i]).collect();
    for pole in [90.0, -90.0] {
        let z = unit(0.0, pole);
        let near = pts.iter().map(|v| v[0] * z[0] + v[1] * z[1] + v[2] * z[2]).fold(-1.0, f64::max);
        if near < POLE_GAP_DEG.to_radians().cos() {
            dirs.push((0.0, pole));
            pts.push(z);
        }
    }
    let n_pts = pts.len();
    mag_db.truncate(n_pts * 2 * k);
    onset.truncate(n_pts * 2);
    let real: Vec<bool> = (0..n_pts).map(|i| i < n_measured).collect();
    let mesh = Mesh::new(pts.clone(), &real);
    for p in n_measured..n_pts {
        let mut nb: Vec<usize> = mesh.faces_around(p).iter().flat_map(|&f| mesh.tris[f]).filter(|&v| v < n_measured).collect();
        nb.sort_unstable();
        nb.dedup();
        let w = 1.0 / nb.len() as f64;
        for ear in 0..2 {
            for j in 0..k {
                let s: f64 = nb.iter().map(|&q| mag_db[(q * 2 + ear) * k + j] as f64).sum();
                mag_db[(p * 2 + ear) * k + j] = (s * w) as f32;
            }
            onset[p * 2 + ear] = nb.iter().map(|&q| onset[q * 2 + ear]).sum::<f64>() * w;
        }
    }

    // Solid angle per point: a third of each face around it.
    let mut area = vec![0.0; n_pts];
    for t in &mesh.tris {
        let a = solid_angle(pts[t[0]], pts[t[1]], pts[t[2]]) / 3.0;
        for &v in t {
            area[v] += a;
        }
    }
    // Diffuse-field equalisation.
    let total: f64 = area.iter().sum();
    for j in 0..k {
        let mut pw = 0.0;
        for p in 0..n_pts {
            for ear in 0..2 {
                pw += area[p] * 0.5 * 10f64.powf(mag_db[(p * 2 + ear) * k + j] as f64 / 10.0);
            }
        }
        let eq = (10.0 * (pw / total).log10()) as f32;
        for p in 0..n_pts {
            for ear in 0..2 {
                mag_db[(p * 2 + ear) * k + j] -= eq;
            }
        }
    }
    let first = onset.iter().copied().fold(f64::INFINITY, f64::min);
    onset.iter_mut().for_each(|x| *x -= first);

    // Mirror symmetry: (az, el) left == (-az, el) right. The mirror point is
    // found by walking the mesh (positions are f32 in SOFA, so no exact keys).
    let mut hint = 0;
    let symmetric = (0..n_pts).all(|p| {
        let (f, g) = mesh.locate([pts[p][0], -pts[p][1], pts[p][2]], hint);
        hint = f;
        let k3 = if g[0] >= g[1] && g[0] >= g[2] { 0 } else if g[1] >= g[2] { 1 } else { 2 };
        let r = mesh.tris[f][k3];
        (g[k3] / (g[0] + g[1] + g[2]) > 1.0 - 1e-5).then_some(r).is_some_and(|r| {
            (0..k).all(|j| (mag_db[(p * 2) * k + j] - mag_db[(r * 2 + 1) * k + j]).abs() < 0.01)
                && (onset[p * 2] - onset[r * 2 + 1]).abs() < 1e-6
        })
    });

    // Fit points: the mesh points, plus a Fibonacci grid at the measurements'
    // median neighbour spacing, kept where it falls in a triangle touching a
    // fill pole and is farther than that spacing from its measured corners.
    let mut nn = vec![f64::INFINITY; n_measured];
    for tri in &mesh.tris {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            let ang = (pts[a][0] * pts[b][0] + pts[a][1] * pts[b][1] + pts[a][2] * pts[b][2]).clamp(-1.0, 1.0).acos();
            if a < n_measured {
                nn[a] = nn[a].min(ang);
            }
            if b < n_measured {
                nn[b] = nn[b].min(ang);
            }
        }
    }
    nn.sort_by(f64::total_cmp);
    let spacing = nn[n_measured / 2];
    let mut fit_dirs: Vec<(f64, f64)> = dirs.clone();
    let mut fit_w: Vec<[(usize, f64); 3]> = (0..n_pts).map(|p| [(p, 1.0), (p, 0.0), (p, 0.0)]).collect();
    if n_pts > n_measured {
        let m = (4.0 * std::f64::consts::PI / (spacing * spacing * 0.866)).ceil() as usize;
        let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        let mut hint = 0;
        for i in 0..m {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / m as f64;
            let r = (1.0 - z * z).sqrt();
            let u = [r * (golden * i as f64).cos(), r * (golden * i as f64).sin(), z];
            let (f, g) = mesh.locate(u, hint);
            hint = f;
            let tri = mesh.tris[f];
            if tri.iter().all(|&v| v < n_measured) {
                continue;
            }
            let far = tri.iter().filter(|&&v| v < n_measured).all(|&v| {
                (pts[v][0] * u[0] + pts[v][1] * u[1] + pts[v][2] * u[2]).clamp(-1.0, 1.0).acos() > spacing
            });
            if !far {
                continue;
            }
            let g = g.map(|x| x.max(0.0));
            let s = g[0] + g[1] + g[2];
            fit_dirs.push((u[1].atan2(u[0]).to_degrees(), z.asin().to_degrees()));
            fit_w.push([0, 1, 2].map(|k| (tri[k], g[k] / s)));
        }
    }
    let fit_vecs: Vec<Vec3> = fit_dirs.iter().map(|d| unit(d.0, d.1)).collect();
    let fit_real: Vec<bool> = (0..fit_vecs.len()).map(|i| i < n_measured).collect();
    let fit_mesh = Mesh::new(fit_vecs.clone(), &fit_real);
    let mut fit_area = vec![0.0; fit_vecs.len()];
    for tri in &fit_mesh.tris {
        let a = solid_angle(fit_vecs[tri[0]], fit_vecs[tri[1]], fit_vecs[tri[2]]) / 3.0;
        for &v in tri {
            fit_area[v] += a;
        }
    }

    let mut set = HrtfSet {
        source_rate: fs,
        freqs,
        dirs,
        n_measured,
        mesh,
        area,
        mag_db,
        onset,
        band_top: BAND_TOP_HZ.min(0.9 * nyq),
        length_s: 0.0,
        symmetric,
        fit_dirs,
        fit_w,
        fit_area,
    };
    // Filter length: the longest any point needs to fall below TAIL_DB, at
    // the set's own rate (the decay of a smoothed magnitude is rate-independent).
    // Only positive time counts: the second half of the buffer holds the
    // (wrapped) pre-ringing.
    let long = 8192;
    let half = long / 2;
    let mut syn = Synth::new(&set, fs, long);
    let mut h = vec![0.0; long];
    let mut need = 0usize;
    let lim = 10f64.powf(TAIL_DB / 10.0);
    for p in 0..n_pts {
        for ear in 0..2 {
            syn.filter(set.point_db(p, ear), set.onset[p * 2 + ear], &mut h, false);
            let total: f64 = h[..half].iter().map(|x| x * x).sum();
            let mut tail = 0.0;
            let mut t = half;
            while t > 0 && tail + h[t - 1] * h[t - 1] <= lim * total {
                t -= 1;
                tail += h[t] * h[t];
            }
            need = need.max(t);
        }
    }
    set.length_s = need as f64 / fs + FADE_OUT_S;
    Ok(set)
}

/// Taps of a filter of the set at `rate`.
pub fn taps_at(set: &HrtfSet, rate: f64) -> usize {
    (set.length_s * rate).ceil() as usize
}

/// Filters for arbitrary directions at `rate`: `[dir][ear][taps]`.
pub fn filters_at(set: &HrtfSet, dirs: &[(f64, f64)], rate: f64) -> (usize, Vec<f32>) {
    let taps = taps_at(set, rate);
    let mut syn = Synth::new(set, rate, taps);
    let mut db = vec![0f32; set.k()];
    let mut h = vec![0.0; taps];
    let mut out = Vec::with_capacity(dirs.len() * 2 * taps);
    let mut hint = 0;
    for &(az, el) in dirs {
        let (f, w) = set.weights(az, el, hint);
        hint = f;
        for ear in 0..2 {
            let on = set.interpolate(&w, ear, &mut db);
            syn.filter(&db, on, &mut h, true);
            out.extend(h.iter().map(|&x| x as f32));
        }
    }
    (taps, out)
}

/// `Bank::filter`'s fractional delay: a windowed sinc of this many samples
/// (Kaiser, beta 8), kept for this many fractions of a sample (the nearest
/// one is used: 1/128 of a sample off at most, 0.16 us at 48 kHz).
const FRAC_TAPS: usize = 16;
const FRAC_PHASES: usize = 64;

/// Every mesh point's minimum-phase filter at one rate, without its onset
/// (the margin's delay only): what a filter for any direction is made of on
/// the audio thread (`Bank::filter`), where `filters_at`'s minimum-phase
/// synthesis is far too slow. For a listener who turns (the Android port's
/// head tracking on the headphones' per-position filters).
pub struct Bank {
    pub rate: u32,
    pub taps: usize,
    /// `[point][ear][taps]`.
    pub ir: Vec<f32>,
    /// The fractional delays' kernels: `[phase][FRAC_TAPS]`, phase q for a
    /// delay of q / FRAC_PHASES samples (tap j: FRAC_TAPS / 2 - 1 - j ahead).
    frac: Vec<f32>,
}

/// The modified Bessel function of the first kind, order 0 (the Kaiser window's).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > 1e-16 * sum {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

impl Bank {
    /// A bank of these filters (`build`, or read from the disk cache).
    pub fn from_parts(rate: u32, taps: usize, ir: Vec<f32>) -> Bank {
        let half = (FRAC_TAPS / 2) as f64;
        let mut frac = Vec::with_capacity(FRAC_PHASES * FRAC_TAPS);
        for q in 0..FRAC_PHASES {
            let phi = q as f64 / FRAC_PHASES as f64;
            let k: Vec<f64> = (0..FRAC_TAPS)
                .map(|j| {
                    let x = j as f64 - (half - 1.0) - phi;
                    let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                    sinc * bessel_i0(8.0 * (1.0 - (x / half) * (x / half)).max(0.0).sqrt()) / bessel_i0(8.0)
                })
                .collect();
            let sum: f64 = k.iter().sum();
            frac.extend(k.iter().map(|v| (v / sum) as f32));
        }
        Bank { rate, taps, ir, frac }
    }

    fn build(set: &HrtfSet, rate: u32) -> Bank {
        let taps = taps_at(set, rate as f64);
        let points = set.mag_db.len() / (2 * set.k());
        let mut syn = Synth::new(set, rate as f64, taps);
        let mut h = vec![0.0; taps];
        let mut ir = Vec::with_capacity(points * 2 * taps);
        for p in 0..points {
            for ear in 0..2 {
                syn.filter(set.point_db(p, ear), 0.0, &mut h, false);
                ir.extend(h.iter().map(|&x| x as f32));
            }
        }
        Bank::from_parts(rate, taps, ir)
    }

    pub fn points(&self) -> usize {
        self.ir.len() / (2 * self.taps)
    }

    /// The filter of one ear for a direction between three mesh points
    /// (`w`: `HrtfSet::weights_unit`), into `out[..taps]`: the points'
    /// filters summed by their weights, delayed by the onsets summed the
    /// same way (whole samples by position, the rest by a windowed sinc)
    /// and faded out at the end as `Synth::filter` fades.
    /// `tmp`: `taps` samples of scratch. No allocation.
    pub fn filter(&self, set: &HrtfSet, w: &[(usize, f64); 3], ear: usize, tmp: &mut [f32], out: &mut [f32]) {
        let taps = self.taps;
        let (m, out) = (&mut tmp[..taps], &mut out[..taps]);
        m.iter_mut().for_each(|x| *x = 0.0);
        let mut onset = 0.0;
        for &(p, g) in w {
            let h = &self.ir[(p * 2 + ear) * taps..(p * 2 + ear + 1) * taps];
            let g32 = g as f32;
            for (a, &b) in m.iter_mut().zip(h) {
                *a += g32 * b;
            }
            onset += g * set.onset[p * 2 + ear];
        }
        let d = (onset * self.rate as f64).max(0.0);
        let mut whole = d.floor() as isize;
        let mut q = ((d - d.floor()) * FRAC_PHASES as f64).round() as usize;
        if q == FRAC_PHASES {
            (whole, q) = (whole + 1, 0);
        }
        let kernel = &self.frac[q * FRAC_TAPS..(q + 1) * FRAC_TAPS];
        out.iter_mut().for_each(|x| *x = 0.0);
        for (j, &g) in kernel.iter().enumerate() {
            if g == 0.0 {
                continue;
            }
            // out[n] += g * m[n - shift]
            let shift = whole + j as isize - (FRAC_TAPS / 2 - 1) as isize;
            if shift < 0 {
                if ((-shift) as usize) < taps {
                    for (o, &v) in out.iter_mut().zip(&m[(-shift) as usize..]) {
                        *o += g * v;
                    }
                }
            } else if (shift as usize) < taps {
                for (o, &v) in out[shift as usize..].iter_mut().zip(m.iter()) {
                    *o += g * v;
                }
            }
        }
        let m_out = ((FADE_OUT_S * self.rate as f64).round() as usize).clamp(1, taps / 8 + 1);
        for t in 0..m_out {
            let c = (std::f64::consts::FRAC_PI_2 * (t + 1) as f64 / m_out as f64).cos();
            out[taps - m_out + t] *= (c * c) as f32;
        }
    }
}

/// Headphone filters for the 64-channel scene: ear signal = sum over ACN
/// channels c of `filters[ear][c]` * channel c.
pub struct HeadphoneSh {
    pub taps: usize,
    /// `[ear][channel][taps]`.
    pub filters: Vec<f32>,
    pub symmetric: bool,
    pub fit: ShFit,
}

/// Cholesky solve of the SPD system `a x = b` in place (`a`: n x n, `b`: n x m,
/// row-major). Returns false if `a` is not positive definite.
fn cholesky_solve(a: &mut [f64], n: usize, b: &mut [f64], m: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for c in 0..m {
        for i in 0..n {
            let mut s = b[i * m + c];
            for k in 0..i {
                s -= a[i * n + k] * b[k * m + c];
            }
            b[i * m + c] = s / a[i * n + i];
        }
        for i in (0..n).rev() {
            let mut s = b[i * m + c];
            for k in i + 1..n {
                s -= a[k * n + i] * b[k * m + c];
            }
            b[i * m + c] = s / a[i * n + i];
        }
    }
    true
}

/// Two dot products sharing `a`: (a . b, a . c), with 8 independent partial
/// sums per product so the compiler can vectorise them.
#[inline]
fn dot2(a: &[f64], b: &[f64], c: &[f64]) -> (f64, f64) {
    let n = a.len().min(b.len()).min(c.len());
    let (mut sb, mut sc) = ([0.0f64; 8], [0.0f64; 8]);
    let (a8, b8, c8) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8), c[..n].chunks_exact(8));
    let (ra, rb, rc) = (a8.remainder(), b8.remainder(), c8.remainder());
    for ((x, y), z) in a8.zip(b8).zip(c8) {
        for k in 0..8 {
            sb[k] += x[k] * y[k];
            sc[k] += x[k] * z[k];
        }
    }
    let (mut tb, mut tc) = (sb.iter().sum::<f64>(), sc.iter().sum::<f64>());
    for ((x, y), z) in ra.iter().zip(rb).zip(rc) {
        tb += x * y;
        tc += x * z;
    }
    (tb, tc)
}

/// The order of ACN channel c.
fn order_of(c: usize) -> usize {
    (c as f64).sqrt().floor() as usize
}

/// MagLS / time-limit alternations: at most this many, stopping earlier when
/// a pass improves the magnitude error by less than `MAGLS_CONVERGED`.
const MAGLS_MAX_PASSES: usize = 60;
const MAGLS_CONVERGED: f64 = 1e-3;

/// What a headphone SH design achieves (for the tests and the status file).
#[derive(Debug, Clone, Copy)]
pub struct ShFit {
    /// Passes the MagLS / time-limit alternation took.
    pub passes: usize,
    /// Mean |dB| magnitude error over the measured directions (solid-angle
    /// weighted), MAGLS_HZ to 16 kHz, of the final filters.
    pub magls_db: f64,
    /// The same for plain least squares on the time-aligned targets (the start).
    pub ls_db: f64,
}

/// Headphone SH filters at `rate`.
///
/// 1. Targets: the set's filters at every point (measured + fill), on an FFT
///    grid of `nd` >= 2 x taps.
/// 2. Time alignment: over one octave around `MAGLS_HZ` each direction's
///    group delay moves from its own onset to the earliest (0) and stays
///    there above. Blending the group delay (not the phase) keeps it between
///    the two, never negative, so the targets stay causal (the rotation is
///    2 pi onset S(f), S the running integral of the blend). Below, the full
///    ITD is kept; above, order 7 cannot carry it anyway (at 8 kHz it needs
///    about order 17), which is why MagLS frees the phase there.
/// 3. Weighted, lightly regularised least squares at every bin,
///    `c = (Y'WY + lambda I)^-1 Y'W t` (W: solid angles): causal and
///    time-limited, being a fixed combination of causal, time-limited targets.
/// 4. Above `MAGLS_HZ`: MagLS alternated with time limiting. Cut the filters
///    to [0, taps); give each direction the target's magnitude with the
///    phase the cut filters produce there; solve again. Converges to filters
///    that fit the window (no added delay) and match the magnitudes.
/// 5. Diffuse-field correction of the cut filters (SN3D: the renderer's
///    diffuse response is sum |c|^2 / (2n + 1), made equal to the targets'),
///    then cut once more.
pub fn build_headphone_sh(set: &HrtfSet, rate: f64) -> Result<HeadphoneSh, String> {
    build_headphone_sh_with(set, rate, &build_cancelled)
}

/// `build_headphone_sh` that gives up with `Err(CANCELLED)` soon after
/// `cancel` returns true (checked per direction, per bin and per pass).
pub fn build_headphone_sh_with(set: &HrtfSet, rate: f64, cancel: &dyn Fn() -> bool) -> Result<HeadphoneSh, String> {
    use std::f64::consts::{FRAC_PI_2, PI};
    let stop = || if cancel() { Err(CANCELLED.to_string()) } else { Ok(()) };
    let taps = taps_at(set, rate);
    let nd = (2 * taps).next_power_of_two();
    let bins = nd / 2 + 1;
    let df = rate / nd as f64;
    let np = set.fit_dirs.len();
    let area = &set.fit_area;
    let mut planner = RealFftPlanner::<f64>::new();
    let mut fd = Fft::new(&mut planner, nd);
    let mut syn = Synth::new(set, rate, taps);
    let mut h = vec![0.0; taps];
    let mut db = vec![0f32; set.k()];
    let mut onset = vec![0.0; 2 * np];

    // Targets [ear][bin][point], contiguous over points.
    let at = |ear: usize, j: usize| (ear * bins + j) * np;
    let mut t_re = vec![0.0; 2 * bins * np];
    let mut t_im = vec![0.0; 2 * bins * np];
    for p in 0..np {
        stop()?;
        for ear in 0..2 {
            onset[p * 2 + ear] = set.interpolate(&set.fit_w[p], ear, &mut db);
            syn.filter(&db, onset[p * 2 + ear], &mut h, true);
            fd.time.iter_mut().for_each(|x| *x = 0.0);
            fd.time[..taps].copy_from_slice(&h);
            fd.forward();
            for (j, z) in fd.spec.iter().enumerate() {
                t_re[at(ear, j) + p] = z.re;
                t_im[at(ear, j) + p] = z.im;
            }
        }
    }
    let t_mag: Vec<f64> = t_re.iter().zip(&t_im).map(|(r, i)| r.hypot(*i)).collect();
    let total: f64 = area.iter().sum();

    // Time alignment (2).
    let blend = |f: f64| {
        let x = ((f / MAGLS_HZ).log2() + 0.5).clamp(0.0, 1.0); // 0 at fc/sqrt2, 1 at fc*sqrt2
        (FRAC_PI_2 * x).sin().powi(2)
    };
    let mut s_int = 0.0;
    for j in 1..bins {
        s_int += 0.5 * (blend((j - 1) as f64 * df) + blend(j as f64 * df)) * df;
        if s_int == 0.0 {
            continue;
        }
        for ear in 0..2 {
            for p in 0..np {
                let rot = C64::from_polar(1.0, 2.0 * PI * onset[p * 2 + ear] * s_int);
                let z = C64::new(t_re[at(ear, j) + p], t_im[at(ear, j) + p]) * rot;
                t_re[at(ear, j) + p] = z.re;
                t_im[at(ear, j) + p] = z.im;
            }
        }
    }

    // Y [point][channel] and P = (Y'WY + lambda I)^-1 Y'W [channel][point].
    let y: Vec<f64> = set.fit_dirs.iter().flat_map(|&(az, el)| sh::sh(az, el)).collect();
    let mut g = vec![0.0; NCH * NCH];
    for p in 0..np {
        let w = area[p];
        let yp = &y[p * NCH..(p + 1) * NCH];
        for a in 0..NCH {
            for b in 0..NCH {
                g[a * NCH + b] += w * yp[a] * yp[b];
            }
        }
    }
    let lambda = 1e-4 * (0..NCH).map(|a| g[a * NCH + a]).sum::<f64>() / NCH as f64;
    for a in 0..NCH {
        g[a * NCH + a] += lambda;
    }
    let mut pm = vec![0.0; NCH * np];
    for p in 0..np {
        for c in 0..NCH {
            pm[c * np + p] = area[p] * y[p * NCH + c];
        }
    }
    if !cholesky_solve(&mut g, NCH, &mut pm, np) {
        return Err("least squares: matrix not positive definite".to_string());
    }

    // Coefficients [ear][bin][channel], contiguous over channels.
    let ci = |ear: usize, j: usize| (ear * bins + j) * NCH;
    let mut c_re = vec![0.0; 2 * bins * NCH];
    let mut c_im = vec![0.0; 2 * bins * NCH];
    // c[ear][j] = P t
    let solve = |c_re: &mut [f64], c_im: &mut [f64], ear: usize, j: usize, tr: &[f64], ti: &[f64]| {
        let o = ci(ear, j);
        for c in 0..NCH {
            let (ar, ai) = dot2(&pm[c * np..(c + 1) * np], tr, ti);
            c_re[o + c] = ar;
            c_im[o + c] = ai;
        }
    };
    // MagLS targets at bin j: |target| with the phase coefficients `src`
    // give each direction there. Returns sum over measured points of
    // area x squared magnitude error (linear), for the convergence test.
    let magls_target = |src_re: &[f64], src_im: &[f64], ear: usize, j: usize, tr: &mut [f64], ti: &mut [f64]| {
        let (sr, si) = (&src_re[ci(ear, j)..ci(ear, j) + NCH], &src_im[ci(ear, j)..ci(ear, j) + NCH]);
        let mut err = 0.0;
        for p in 0..np {
            let (er, ei) = dot2(&y[p * NCH..(p + 1) * NCH], sr, si);
            let m = t_mag[at(ear, j) + p];
            let e = er.hypot(ei);
            if p < set.n_measured {
                err += area[p] * (e - m) * (e - m);
            }
            let (s, c) = if e > 0.0 { (ei / e, er / e) } else { (0.0, 1.0) };
            tr[p] = m * c;
            ti[p] = m * s;
        }
        err
    };
    let m_out = ((FADE_OUT_S * rate).round() as usize).clamp(1, taps / 8 + 1);
    let window: Vec<f64> = (0..nd)
        .map(|t| {
            if t >= taps {
                0.0
            } else if t + m_out >= taps {
                (FRAC_PI_2 * (t + m_out + 1 - taps) as f64 / m_out as f64).cos().powi(2)
            } else {
                1.0
            }
        })
        .collect();
    // Cut every filter to [0, taps) with the fade-out, in place.
    let time_limit = |fd: &mut Fft, a_re: &mut [f64], a_im: &mut [f64]| {
        for ear in 0..2 {
            for c in 0..NCH {
                for (j, z) in fd.spec.iter_mut().enumerate() {
                    *z = C64::new(a_re[ci(ear, j) + c], a_im[ci(ear, j) + c]);
                }
                fd.inverse();
                for (x, w) in fd.time.iter_mut().zip(&window) {
                    *x *= w;
                }
                fd.forward();
                for (j, z) in fd.spec.iter().enumerate() {
                    a_re[ci(ear, j) + c] = z.re;
                    a_im[ci(ear, j) + c] = z.im;
                }
            }
        }
    };
    // Mean |dB| magnitude error, MAGLS_HZ..16 kHz, measured points.
    let j_c = ((MAGLS_HZ / df).ceil() as usize).clamp(1, bins);
    let j_16 = ((16_000.0 / df).floor() as usize + 1).clamp(j_c, bins);
    let mean_db = |a_re: &[f64], a_im: &[f64]| {
        let (mut e, mut n) = (0.0, 0.0);
        for ear in 0..2 {
            for j in j_c..j_16 {
                let (sr, si) = (&a_re[ci(ear, j)..ci(ear, j) + NCH], &a_im[ci(ear, j)..ci(ear, j) + NCH]);
                for p in 0..set.n_measured {
                    let (r, i) = dot2(&y[p * NCH..(p + 1) * NCH], sr, si);
                    e += area[p] * (20.0 * (r.hypot(i) / t_mag[at(ear, j) + p]).log10()).abs();
                    n += area[p];
                }
            }
        }
        e / n
    };

    // (3) least squares at every bin.
    let (mut tr, mut ti) = (vec![0.0; np], vec![0.0; np]);
    for ear in 0..2 {
        stop()?;
        for j in 0..bins {
            tr.copy_from_slice(&t_re[at(ear, j)..at(ear, j) + np]);
            ti.copy_from_slice(&t_im[at(ear, j)..at(ear, j) + np]);
            solve(&mut c_re, &mut c_im, ear, j, &tr, &ti);
        }
    }
    let ls_db = mean_db(&c_re, &c_im);
    // (4) MagLS alternated with time limiting, between the crossover and the
    // set's band top. Elsewhere the least-squares solution is put back after
    // every cut: below the crossover it is the fit; above the band top every
    // target has the same (neutral) magnitude, which the omni channel alone
    // represents exactly.
    let j_top = (((set.band_top / df).floor() as usize) + 1).clamp(j_c, bins);
    let (mut ls_re, mut ls_im) = (c_re.clone(), c_im.clone());
    // Above the band top: the exact magnitude-only solution, omni alone with the
    // common magnitude (SN3D: Y_00 = 1), phase from the weighted mean target.
    for ear in 0..2 {
        for j in j_top..bins {
            let (mut mr, mut mi, mut mm) = (0.0, 0.0, 0.0);
            for p in 0..np {
                let a = at(ear, j) + p;
                mr += area[p] * t_re[a];
                mi += area[p] * t_im[a];
                mm += area[p] * t_mag[a];
            }
            let (m, ph) = (mm / total, mi.atan2(mr));
            let o = ci(ear, j);
            ls_re[o..o + NCH].iter_mut().for_each(|x| *x = 0.0);
            ls_im[o..o + NCH].iter_mut().for_each(|x| *x = 0.0);
            ls_re[o] = m * ph.cos();
            ls_im[o] = m * ph.sin();
        }
    }
    let held: Vec<std::ops::Range<usize>> =
        [0usize, 1].iter().flat_map(|&ear| [ci(ear, 0)..ci(ear, j_c), ci(ear, j_top)..ci(ear, bins)]).collect();
    let mut passes = 0;
    let mut last = f64::INFINITY;
    while passes < MAGLS_MAX_PASSES {
        stop()?;
        time_limit(&mut fd, &mut c_re, &mut c_im);
        let mut err = 0.0;
        let (k_re, k_im) = (c_re.clone(), c_im.clone());
        for ear in 0..2 {
            for j in j_c..j_top {
                err += magls_target(&k_re, &k_im, ear, j, &mut tr, &mut ti);
                solve(&mut c_re, &mut c_im, ear, j, &tr, &ti);
            }
        }
        for r in &held {
            c_re[r.clone()].copy_from_slice(&ls_re[r.clone()]);
            c_im[r.clone()].copy_from_slice(&ls_im[r.clone()]);
        }
        passes += 1;
        if err > last * (1.0 - MAGLS_CONVERGED) {
            // No longer improving: keep the cut filters this pass started from.
            c_re = k_re;
            c_im = k_im;
            break;
        }
        last = err;
    }
    time_limit(&mut fd, &mut c_re, &mut c_im);
    // (5) diffuse-field correction, then cut again (twice: the cut moves it a little).
    for _ in 0..2 {
    stop()?;
    for j in 0..bins {
        let want: f64 = (0..2).map(|ear| (0..np).map(|p| area[p] * t_mag[at(ear, j) + p].powi(2)).sum::<f64>()).sum::<f64>() / total;
        let mut got = 0.0;
        for ear in 0..2 {
            for c in 0..NCH {
                let o = ci(ear, j) + c;
                got += (c_re[o] * c_re[o] + c_im[o] * c_im[o]) / (2 * order_of(c) + 1) as f64;
            }
        }
        let gain = if got > 0.0 { (want / got).sqrt().clamp(0.25, 4.0) } else { 1.0 };
        for ear in 0..2 {
            for c in 0..NCH {
                c_re[ci(ear, j) + c] *= gain;
                c_im[ci(ear, j) + c] *= gain;
            }
        }
    }
    time_limit(&mut fd, &mut c_re, &mut c_im);
    }
    let magls_db = mean_db(&c_re, &c_im);

    let mut out = vec![0.0f64; 2 * NCH * taps];
    for ear in 0..2 {
        for c in 0..NCH {
            for (j, z) in fd.spec.iter_mut().enumerate() {
                *z = C64::new(c_re[ci(ear, j) + c], c_im[ci(ear, j) + c]);
            }
            fd.inverse();
            out[(ear * NCH + c) * taps..(ear * NCH + c + 1) * taps].copy_from_slice(&fd.time[..taps]);
        }
    }
    // A mirror-symmetric set: make the right ear exactly the mirror of the
    // left (channels odd in azimuth change sign), the closest such pair.
    if set.symmetric {
        for c in 0..NCH {
            let n = order_of(c);
            let sign = if c < n * n + n { -1.0 } else { 1.0 };
            for t in 0..taps {
                let (l, r) = (out[c * taps + t], out[(NCH + c) * taps + t]);
                let m = 0.5 * (l + sign * r);
                out[c * taps + t] = m;
                out[(NCH + c) * taps + t] = sign * m;
            }
        }
    }
    let filters: Vec<f32> = out.iter().map(|&x| x as f32).collect();
    Ok(HeadphoneSh { taps, filters, symmetric: set.symmetric, fit: ShFit { passes, magls_db, ls_db } })
}

// In-process caches, keyed by path and modification time (and rate), in
// front of the disk cache (`cache.rs`).
type SetCache = Vec<(String, Option<SystemTime>, Arc<HrtfSet>)>;
type ShCache = Vec<(String, Option<SystemTime>, u32, Arc<HeadphoneSh>)>;
static SETS: Mutex<SetCache> = Mutex::new(Vec::new());
static SHS: Mutex<ShCache> = Mutex::new(Vec::new());
/// The banks in memory: (path, the file's time, rate, bank).
type BankCache = Vec<(String, Option<SystemTime>, u32, Arc<Bank>)>;
static BANKS: Mutex<BankCache> = Mutex::new(Vec::new());

fn mtime(path: &str) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Where a design's HRTF tables came from (for the status file).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Memory,
    Disk,
    Built,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Memory => "memory",
            Source::Disk => "disk",
            Source::Built => "built",
        }
    }
}

/// The error a cancelled build returns.
pub const CANCELLED: &str = "cancelled";

thread_local! {
    /// The shutdown flag of the plugin instance whose worker runs on this
    /// thread (null elsewhere): the long builds stop with `CANCELLED` once it
    /// is set, so `cleanup` (PipeWire's main thread) never waits for them.
    static SHUTDOWN: std::cell::Cell<*const std::sync::atomic::AtomicBool> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// Makes the long builds on this thread stop once `flag` is set.
///
/// # Safety
/// `flag` must stay valid for as long as this thread runs builds (a worker
/// passes its instance's `Shared`, which it holds until it ends).
pub unsafe fn cancel_builds_on(flag: *const std::sync::atomic::AtomicBool) {
    SHUTDOWN.with(|c| c.set(flag));
}

/// Whether the build running on this thread should stop (never, off a worker).
pub fn build_cancelled() -> bool {
    SHUTDOWN.with(|c| {
        let p = c.get();
        !p.is_null() && unsafe { (*p).load(std::sync::atomic::Ordering::Acquire) }
    })
}

fn remember_set(c: &mut SetCache, path: &str, m: Option<SystemTime>, s: Arc<HrtfSet>) {
    c.push((path.to_string(), m, s));
    if c.len() > 2 {
        c.remove(0);
    }
}

fn remember_sh(c: &mut ShCache, path: &str, m: Option<SystemTime>, rate: u32, h: Arc<HeadphoneSh>) {
    c.push((path.to_string(), m, rate, h));
    if c.len() > 4 {
        c.remove(0);
    }
}

fn remember_bank(c: &mut BankCache, path: &str, m: Option<SystemTime>, rate: u32, b: Arc<Bank>) {
    c.push((path.to_string(), m, rate, b));
    if c.len() > 2 {
        c.remove(0);
    }
}

/// The minimum-phase bank of a SOFA file at a rate (memory, the disk cache,
/// or built now and saved), and where it came from.
pub fn bank_with_source(path: &str, rate: u32) -> Result<(Arc<Bank>, Source), String> {
    let m = mtime(path);
    {
        let mut c = BANKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = c.iter().position(|(p, t, r, _)| p == path && *t == m && *r == rate) {
            let e = c.remove(pos);
            let b = e.3.clone();
            c.push(e);
            return Ok((b, Source::Memory));
        }
    }
    let key = cache::Key::of(path);
    if let (Some(dir), Some(k)) = (cache::dir(), key)
        && let Some(b) = cache::load_bank(&dir, &k, rate)
    {
        let b = Arc::new(b);
        remember_bank(&mut BANKS.lock().unwrap_or_else(|e| e.into_inner()), path, m, rate, b.clone());
        return Ok((b, Source::Disk));
    }
    let s = set(path)?;
    let b = Arc::new(Bank::build(&s, rate));
    if let Some(k) = key {
        save_if_unchanged(path, k, |dir| cache::save_bank(dir, &k, &b));
    }
    remember_bank(&mut BANKS.lock().unwrap_or_else(|e| e.into_inner()), path, m, rate, b.clone());
    Ok((b, Source::Built))
}

/// The bank if it is in memory or on disk, without building it or waiting.
pub fn bank_if_cached(path: &str, rate: u32) -> Option<(Arc<Bank>, Source)> {
    let m = mtime(path);
    let mut c = try_lock_cache(&BANKS)?;
    if let Some(e) = c.iter().find(|(p, t, r, _)| p == path && *t == m && *r == rate) {
        return Some((e.3.clone(), Source::Memory));
    }
    let b = Arc::new(cache::load_bank(&cache::dir()?, &cache::Key::of(path)?, rate)?);
    remember_bank(&mut c, path, m, rate, b.clone());
    Some((b, Source::Disk))
}

/// Saves under `key` only if the SOFA file still has that key (it was not
/// replaced while the tables were built from it). Errors are ignored: the
/// tables are built again next time.
fn save_if_unchanged(path: &str, key: cache::Key, save: impl FnOnce(&std::path::Path) -> std::io::Result<()>) {
    if let Some(dir) = cache::dir()
        && cache::Key::of(path) == Some(key)
    {
        let _ = save(&dir);
    }
}

/// The analysed set for a SOFA file (built once per file version; the lock
/// is held while building, so a second plugin waits and then reuses it).
pub fn set(path: &str) -> Result<Arc<HrtfSet>, String> {
    set_with_source(path).map(|(s, _)| s)
}

/// `set`, and where it came from: memory, the disk cache, or analysed now
/// (then saved to the disk cache).
pub fn set_with_source(path: &str) -> Result<(Arc<HrtfSet>, Source), String> {
    let m = mtime(path);
    let mut c = SETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(pos) = c.iter().position(|(p, t, _)| p == path && *t == m) {
        let e = c.remove(pos);
        let s = e.2.clone();
        c.push(e);
        return Ok((s, Source::Memory));
    }
    let key = cache::Key::of(path);
    if let (Some(dir), Some(k)) = (cache::dir(), key)
        && let Some(s) = cache::load_set(&dir, &k)
    {
        let s = Arc::new(s);
        remember_set(&mut c, path, m, s.clone());
        return Ok((s, Source::Disk));
    }
    let s = Arc::new(analyse(path)?);
    if let Some(k) = key {
        save_if_unchanged(path, k, |dir| cache::save_set(dir, &k, &s));
    }
    remember_set(&mut c, path, m, s.clone());
    Ok((s, Source::Built))
}

/// The analysed set if it is in memory or on disk, without building it or
/// waiting: `None` when it is not built yet or another thread is building it
/// right now. Reading the disk cache here is allowed in `instantiate` (user,
/// 2026-12-05): a few ms, and HRTF rendering from the first sample.
pub fn set_if_cached(path: &str) -> Option<(Arc<HrtfSet>, Source)> {
    let m = mtime(path);
    let mut c = try_lock_cache(&SETS)?;
    if let Some(e) = c.iter().find(|(p, t, _)| p == path && *t == m) {
        return Some((e.2.clone(), Source::Memory));
    }
    let s = Arc::new(cache::load_set(&cache::dir()?, &cache::Key::of(path)?)?);
    remember_set(&mut c, path, m, s.clone());
    Some((s, Source::Disk))
}

/// Headphone SH filters if in memory or on disk, without building or waiting.
pub fn headphone_sh_if_cached(path: &str, rate: u32) -> Option<(Arc<HeadphoneSh>, Source)> {
    let m = mtime(path);
    let mut c = try_lock_cache(&SHS)?;
    if let Some(e) = c.iter().find(|(p, t, r, _)| p == path && *t == m && *r == rate) {
        return Some((e.3.clone(), Source::Memory));
    }
    let h = Arc::new(cache::load_sh(&cache::dir()?, &cache::Key::of(path)?, rate)?);
    remember_sh(&mut c, path, m, rate, h.clone());
    Some((h, Source::Disk))
}

/// Headphone SH filters for a SOFA file at a rate (cached in memory and on disk).
#[cfg(any(test, feature = "test-api"))]
pub fn headphone_sh(path: &str, rate: u32) -> Result<Arc<HeadphoneSh>, String> {
    headphone_sh_with_source(path, rate).map(|(h, _)| h)
}

/// `headphone_sh`, and where the filters came from.
pub fn headphone_sh_with_source(path: &str, rate: u32) -> Result<(Arc<HeadphoneSh>, Source), String> {
    let m = mtime(path);
    {
        let mut c = SHS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = c.iter().position(|(p, t, r, _)| p == path && *t == m && *r == rate) {
            let e = c.remove(pos);
            let s = e.3.clone();
            c.push(e);
            return Ok((s, Source::Memory));
        }
    }
    let key = cache::Key::of(path);
    if let (Some(dir), Some(k)) = (cache::dir(), key)
        && let Some(h) = cache::load_sh(&dir, &k, rate)
    {
        let h = Arc::new(h);
        remember_sh(&mut SHS.lock().unwrap_or_else(|e| e.into_inner()), path, m, rate, h.clone());
        return Ok((h, Source::Disk));
    }
    let s = set(path)?;
    let h = Arc::new(build_headphone_sh(&s, rate as f64)?);
    if let Some(k) = key {
        save_if_unchanged(path, k, |dir| cache::save_sh(dir, &k, rate, &h));
    }
    remember_sh(&mut SHS.lock().unwrap_or_else(|e| e.into_inner()), path, m, rate, h.clone());
    Ok((h, Source::Built))
}

/// Background prebuilding (M7): builds the SH filters for `rate` and saves
/// them to the disk cache only (not memory), unless they are there already.
/// Returns whether it built them; `Err(CANCELLED)` when `cancel` said so.
pub fn prebuild_sh(path: &str, rate: u32, cancel: &dyn Fn() -> bool) -> Result<bool, String> {
    let (Some(dir), Some(key)) = (cache::dir(), cache::Key::of(path)) else {
        return Err(format!("{path}: no cache directory, or the file can't be read"));
    };
    if cache::has_sh(&dir, &key, rate) {
        return Ok(false);
    }
    let s = set(path)?;
    let h = build_headphone_sh_with(&s, rate as f64, cancel)?;
    if cache::Key::of(path) == Some(key) {
        cache::save_sh(&dir, &key, rate, &h).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(true)
}

/// Per rate: whether the disk cache has SH filters for `path` (header check).
pub fn sh_rates_on_disk(path: &str, rates: &[u32]) -> Vec<bool> {
    match (cache::dir(), cache::Key::of(path)) {
        (Some(d), Some(k)) => rates.iter().map(|&r| cache::has_sh(&d, &k, r)).collect(),
        _ => vec![false; rates.len()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const KEMAR: &str = "/usr/share/libmysofa/default.sofa";

    fn kemar() -> Option<Arc<HrtfSet>> {
        if !std::path::Path::new(KEMAR).exists() {
            eprintln!("skipped: {KEMAR} missing");
            return None;
        }
        let t0 = Instant::now();
        let s = set(KEMAR).unwrap();
        eprintln!("KEMAR analysed (or cached) in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        Some(s)
    }

    /// The target the synthesiser aims at, at one frequency: table dB with
    /// the band-top taper (as BinMap).
    fn target_db(s: &HrtfSet, db: &[f32], f: f64) -> f64 {
        let k = s.freqs.len();
        let x = if f <= AXIS_START_HZ { 0.0 } else { AXIS_PER_OCTAVE * (f / AXIS_START_HZ).log2() };
        let i = (x.floor() as usize).min(k - 2);
        let t = (x - i as f64).clamp(0.0, 1.0);
        let d = db[i] as f64 * (1.0 - t) + db[i + 1] as f64 * t;
        let lo = 0.9 * s.band_top;
        let keep = if f <= lo {
            1.0
        } else if f >= s.band_top {
            0.0
        } else {
            let c = (std::f64::consts::FRAC_PI_2 * (f - lo) / (s.band_top - lo)).cos();
            c * c
        };
        keep * d
    }

    fn dtft_db(h: &[f64], f: f64, rate: f64) -> f64 {
        let w = -2.0 * std::f64::consts::PI * f / rate;
        let (mut re, mut im) = (0.0, 0.0);
        for (t, &x) in h.iter().enumerate() {
            re += x * (w * t as f64).cos();
            im += x * (w * t as f64).sin();
        }
        20.0 * re.hypot(im).log10()
    }

    fn onset_of(h: &[f64]) -> f64 {
        let n = (2 * h.len()).next_power_of_two();
        let mut planner = RealFftPlanner::<f64>::new();
        let (mut a, mut m, mut u) = (Fft::new(&mut planner, n), Fft::new(&mut planner, n), Fft::new(&mut planner, 16 * n));
        onset_samples(h, &mut a, &mut m, &mut u)
    }

    #[test]
    fn kemar_facts() {
        let Some(s) = kemar() else { return };
        assert_eq!(s.n_measured, 710);
        assert_eq!(s.dirs.len(), 711, "one fill pole (nothing below -40 degrees)");
        assert_eq!(s.dirs[710], (0.0, -90.0));
        assert!(s.symmetric, "KEMAR is mirror-symmetric");
        assert_eq!(s.mesh.tris.len(), 2 * 711 - 4);
        let total: f64 = s.area.iter().sum();
        assert!((total - 4.0 * std::f64::consts::PI).abs() < 1e-9);
        eprintln!("filter length {:.2} ms, band top {} Hz, {} axis points, {} fit points ({} fill)", s.length_s * 1e3, s.band_top, s.freqs.len(), s.fit_dirs.len(), s.fit_dirs.len() - s.dirs.len());
    }

    #[test]
    fn interpolation_is_exact_at_measured_points() {
        let Some(s) = kemar() else { return };
        let mut db = vec![0f32; s.freqs.len()];
        let mut hint = 0;
        for p in (0..s.n_measured).step_by(3) {
            let (f, w) = s.weights(s.dirs[p].0, s.dirs[p].1, hint);
            hint = f;
            for ear in 0..2 {
                let on = s.interpolate(&w, ear, &mut db);
                let worst = db.iter().zip(s.point_db(p, ear)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(worst < 1e-4, "point {p} ear {ear}: dB off by {worst}");
                assert!((on - s.onset[p * 2 + ear]).abs() < 1e-12, "point {p}: onset off");
            }
        }
    }

    /// `Bank::filter` against `filters_at` (the minimum phase of the
    /// interpolated magnitude, delayed by a phase ramp): at a measured point
    /// the same filter but for the delay's interpolator; between points
    /// close to it. And the bank through the disk cache.
    #[test]
    fn the_bank_makes_the_filter_of_any_direction() {
        let Some(s) = kemar() else { return };
        let rate = 48000u32;
        let t0 = Instant::now();
        let bank = Bank::build(&s, rate);
        eprintln!("bank: {} points x 2 ears x {} taps built in {:.1} s", bank.points(), bank.taps, t0.elapsed().as_secs_f64());
        assert_eq!((bank.points(), bank.taps), (s.dirs.len(), taps_at(&s, rate as f64)));
        let (mut tmp, mut out) = (vec![0f32; bank.taps], vec![0f32; bank.taps]);
        // Against the reference up to 16 kHz: the largest difference of the two
        // responses (as complex numbers: level and delay) relative to the
        // reference's, and of their magnitudes (dB). Above, the reference is
        // flat to its roll-off at Nyquist and the delay's kernel is not.
        let compare = |got: &[f32], want: &[f32]| {
            let at = |h: &[f32], f: f64| {
                let w = -2.0 * std::f64::consts::PI * f / rate as f64;
                h.iter().enumerate().fold((0.0, 0.0), |(re, im), (t, &x)| (re + x as f64 * (w * t as f64).cos(), im + x as f64 * (w * t as f64).sin()))
            };
            let (mut rel, mut mag) = (0.0f64, 0.0f64);
            for f in [250.0, 500.0, 1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 12000.0, 16000.0] {
                let (g, w) = (at(got, f), at(want, f));
                let (gm, wm) = (g.0.hypot(g.1), w.0.hypot(w.1));
                rel = rel.max((g.0 - w.0).hypot(g.1 - w.1) / wm);
                mag = mag.max((20.0 * (gm / wm).log10()).abs());
            }
            (rel, mag)
        };
        let mut hint = 0;
        let (mut worst_at, mut worst_between) = ((0.0f64, 0.0f64), (0.0f64, 0.0f64));
        // Measured points all around.
        for p in (0..s.n_measured).step_by(29) {
            let (f, w) = s.weights(s.dirs[p].0, s.dirs[p].1, hint);
            hint = f;
            let (_, want) = filters_at(&s, &[s.dirs[p]], rate as f64);
            for ear in 0..2 {
                bank.filter(&s, &w, ear, &mut tmp, &mut out);
                let (rel, mag) = compare(&out, &want[ear * bank.taps..(ear + 1) * bank.taps]);
                worst_at = (worst_at.0.max(rel), worst_at.1.max(mag));
            }
        }
        // Directions between the measurements.
        for (az, el) in [(2.5, 0.0), (-47.5, 3.0), (92.0, 12.0), (178.0, -7.0), (33.0, 44.0), (-120.0, 28.0), (10.0, 80.0), (60.0, -35.0)] {
            let (f, w) = s.weights(az, el, hint);
            hint = f;
            let (_, want) = filters_at(&s, &[(az, el)], rate as f64);
            let (f2, w2) = s.weights_unit(unit(az, el), hint);
            assert!(f2 == f && w2.iter().zip(&w).all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-12), "weights of a unit vector");
            for ear in 0..2 {
                bank.filter(&s, &w, ear, &mut tmp, &mut out);
                let (rel, mag) = compare(&out, &want[ear * bank.taps..(ear + 1) * bank.taps]);
                worst_between = (worst_between.0.max(rel), worst_between.1.max(mag));
            }
        }
        eprintln!(
            "bank against filters_at up to 16 kHz: at measured points within {:.1} % and {:.2} dB; between them {:.1} % and {:.2} dB",
            100.0 * worst_at.0,
            worst_at.1,
            100.0 * worst_between.0,
            worst_between.1
        );
        assert!(worst_at.0 < 0.03 && worst_at.1 < 0.2, "at measured points: {worst_at:?}");
        assert!(worst_between.0 < 0.25 && worst_between.1 < 1.0, "between measured points: {worst_between:?}");

        let dir = std::env::temp_dir().join(format!("lsa-bank-{}", std::process::id()));
        let key = cache::Key { path: 1, sofa: 2, build: cache::build_hash() };
        cache::save_bank(&dir, &key, &bank).unwrap();
        assert!(cache::has_bank(&dir, &key, rate) && !cache::has_bank(&dir, &key, 44100));
        let back = cache::load_bank(&dir, &key, rate).expect("the bank from disk");
        assert!(back.taps == bank.taps && back.rate == rate && back.ir.iter().zip(&bank.ir).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(cache::load_bank(&dir, &cache::Key { path: 9, ..key }, rate).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_response_at_every_rate() {
        let Some(s) = kemar() else { return };
        // Measured points and directions between them.
        let mut dirs: Vec<(f64, f64)> = (0..s.n_measured).step_by(37).map(|p| s.dirs[p]).collect();
        dirs.extend([(17.0, 3.0), (-95.0, -37.0), (133.0, 55.0), (-161.0, 12.0), (0.0, -70.0)]);
        // Up to where every rate's own roll-off begins (0.9 x 22.05 kHz).
        let freqs: Vec<f64> = (0..30).map(|i| 25.0 * 2f64.powf(i as f64 / 3.0)).filter(|&f| f <= 19_800.0).collect();
        let rates = [48000.0, 44100.0, 88200.0, 96000.0, 176400.0, 192000.0];
        let mut reference: Vec<Vec<f64>> = Vec::new(); // dB at 48 kHz per (dir, ear)
        let mut ref_on: Vec<f64> = Vec::new(); // onset (s, margin removed) at 48 kHz
        let (mut worst_rate, mut worst_target, mut worst_on, mut worst_itd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut db = vec![0f32; s.freqs.len()];
        for (ri, &rate) in rates.iter().enumerate() {
            let (taps, f) = filters_at(&s, &dirs, rate);
            for (d, &(az, el)) in dirs.iter().enumerate() {
                let (_, w) = s.weights(az, el, 0);
                let mut ons = [0.0; 2];
                for ear in 0..2 {
                    let on = s.interpolate(&w, ear, &mut db);
                    let h: Vec<f64> = f[(d * 2 + ear) * taps..(d * 2 + ear + 1) * taps].iter().map(|&x| x as f64).collect();
                    let mags: Vec<f64> = freqs.iter().map(|&fr| dtft_db(&h, fr, rate)).collect();
                    for (m, &fr) in mags.iter().zip(&freqs) {
                        worst_target = worst_target.max((m - target_db(&s, &db, fr)).abs());
                    }
                    let got = onset_of(&h) / rate - ONSET_MARGIN_SAMPLES / rate;
                    ons[ear] = got;
                    worst_on = worst_on.max((got - on).abs());
                    if ri == 0 {
                        reference.push(mags);
                        ref_on.push(got);
                    } else {
                        let r = &reference[d * 2 + ear];
                        worst_rate = worst_rate.max(mags.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max));
                        worst_on = worst_on.max((got - ref_on[d * 2 + ear]).abs());
                    }
                }
                let table_itd = s.interpolate(&w, 0, &mut db) - s.interpolate(&w, 1, &mut db);
                worst_itd = worst_itd.max(((ons[0] - ons[1]) - table_itd).abs());
            }
        }
        eprintln!(
            "every rate: magnitude within {worst_rate:.3} dB of 48 kHz (25 Hz - 19.8 kHz), within {worst_target:.3} dB of the model; \
             ITD within {:.2} us of the model; onsets within {:.2} us",
            worst_itd * 1e6,
            worst_on * 1e6
        );
        assert!(worst_rate < 0.1, "rates differ by {worst_rate} dB");
        assert!(worst_target < 0.45, "filters differ from the model by {worst_target} dB");
        assert!(worst_itd < 2e-6, "ITD off by {} us", worst_itd * 1e6);
    }

    #[test]
    fn headphone_sh_reproduces_the_hrtfs() {
        let Some(s) = kemar() else { return };
        let rate = 48000.0;
        let t0 = Instant::now();
        let hp = build_headphone_sh(&s, rate).unwrap();
        let fit = hp.fit;
        eprintln!("headphone SH filters at 48 kHz: {} taps, {} MagLS passes, built in {:.0} ms", hp.taps, fit.passes, t0.elapsed().as_secs_f64() * 1e3);
        let taps = hp.taps;
        let nd = (2 * taps).next_power_of_two();
        let bins = nd / 2 + 1;
        let mut planner = RealFftPlanner::<f64>::new();
        let mut fd = Fft::new(&mut planner, nd);
        let spectrum = |fd: &mut Fft, h: &[f32]| -> Vec<C64> {
            fd.time.iter_mut().for_each(|x| *x = 0.0);
            for (d, &x) in fd.time.iter_mut().zip(h) {
                *d = x as f64;
            }
            fd.forward();
            fd.spec.clone()
        };
        let fil: Vec<Vec<C64>> = (0..2 * NCH).map(|i| spectrum(&mut fd, &hp.filters[i * taps..(i + 1) * taps])).collect();
        // Parity: right = left for channels symmetric in azimuth, -left otherwise.
        let peak = hp.filters.iter().fold(0f32, |m, &x| m.max(x.abs())) as f64;
        let mut worst_sym = 0.0f64;
        for c in 0..NCH {
            let m = c as i64 - (order_of(c) * order_of(c) + order_of(c)) as i64;
            let sign = if m < 0 { -1.0 } else { 1.0 };
            for t in 0..taps {
                let (l, r) = (hp.filters[c * taps + t] as f64, hp.filters[(NCH + c) * taps + t] as f64);
                worst_sym = worst_sym.max((r - sign * l).abs() / peak);
            }
        }
        // Rendered vs target at the measured directions; diffuse response over all points.
        let mut syn = Synth::new(&s, rate, taps);
        let mut h = vec![0.0; taps];
        let (mut ls_err, mut ls_ref) = (0.0, 0.0);
        let total: f64 = s.area.iter().sum();
        let mut df_want = vec![0.0; bins];
        for p in 0..s.dirs.len() {
            let y = sh::sh(s.dirs[p].0, s.dirs[p].1);
            for ear in 0..2 {
                syn.filter(s.point_db(p, ear), s.onset[p * 2 + ear], &mut h, true);
                let hf: Vec<f32> = h.iter().map(|&x| x as f32).collect();
                let tg = spectrum(&mut fd, &hf);
                for j in 1..bins {
                    let f = j as f64 * rate / nd as f64;
                    df_want[j] += s.area[p] * tg[j].norm_sqr() / total;
                    if p >= s.n_measured || f >= 1_500.0 {
                        continue;
                    }
                    let mut r = C64::new(0.0, 0.0);
                    for c in 0..NCH {
                        r += fil[ear * NCH + c][j] * y[c];
                    }
                    ls_err += s.area[p] * (r - tg[j]).norm_sqr();
                    ls_ref += s.area[p] * tg[j].norm_sqr();
                }
            }
        }
        let mut df_worst = 0.0f64;
        for j in 1..bins {
            if j as f64 * rate / nd as f64 > 16_000.0 {
                break;
            }
            let mut got = 0.0;
            for ear in 0..2 {
                for c in 0..NCH {
                    got += fil[ear * NCH + c][j].norm_sqr() / (2 * order_of(c) + 1) as f64;
                }
            }
            df_worst = df_worst.max((10.0 * (got / df_want[j]).log10()).abs());
        }
        let ls_nmse = 10.0 * (ls_err / ls_ref).log10();
        eprintln!(
            "SH: below 1.5 kHz (full ITD) error {ls_nmse:.1} dB re signal; {:.0} kHz - 16 kHz mean |magnitude error| {:.2} dB \
             (least squares alone {:.2} dB); diffuse response within {df_worst:.2} dB up to 16 kHz; left/right parity within {worst_sym:.1e} of peak",
            MAGLS_HZ / 1e3, fit.magls_db, fit.ls_db
        );
        assert!(fit.magls_db < fit.ls_db - 1.0, "MagLS ({}) should beat least squares ({})", fit.magls_db, fit.ls_db);
        assert!(fit.magls_db < 2.5, "MagLS band error {} dB", fit.magls_db);
        assert!(ls_nmse < -10.0, "low band error {ls_nmse} dB");
        assert!(df_worst < 1.0, "diffuse response off by {df_worst} dB");
        assert!(worst_sym < 1e-2, "left/right parity off by {worst_sym}");
    }

    /// A cancelled build (prebuilding, M7) gives up soon: while synthesising
    /// the targets and during MagLS. Release only (minutes unoptimised).
    #[cfg(not(debug_assertions))]
    #[test]
    fn a_cancelled_build_stops_early() {
        let Some(s) = kemar() else { return };
        let t0 = Instant::now();
        build_headphone_sh(&s, 48000.0).unwrap();
        let full = t0.elapsed().as_secs_f64();
        let np = s.fit_dirs.len();
        // the longest stretch without a check: how late a cancel can be
        let last = std::cell::Cell::new(Instant::now());
        let gap = std::cell::Cell::new((0.0f64, 0usize));
        let n = std::cell::Cell::new(0usize);
        build_headphone_sh_with(&s, 48000.0, &|| {
            let dt = last.get().elapsed().as_secs_f64();
            n.set(n.get() + 1);
            if dt > gap.get().0 {
                gap.set((dt, n.get()));
            }
            last.set(Instant::now());
            false
        })
        .unwrap();
        eprintln!("{} checks, longest gap {:.0} ms (before check {})", n.get(), gap.get().0 * 1e3, gap.get().1);
        assert!(gap.get().0 < 0.25 * full, "a cancel can wait {:.0} ms", gap.get().0 * 1e3);
        for after in [np / 3, np + 5] {
            let calls = std::cell::Cell::new(0usize);
            let t0 = Instant::now();
            let r = build_headphone_sh_with(&s, 48000.0, &|| {
                calls.set(calls.get() + 1);
                calls.get() > after
            });
            let secs = t0.elapsed().as_secs_f64();
            assert_eq!(r.err().as_deref(), Some(CANCELLED), "cancel after {after} checks");
            assert_eq!(calls.get(), after + 1, "stopped at the first true");
            assert!(secs < full, "cancelled after {after} checks: {secs:.2} s, full build {full:.2} s");
            eprintln!("cancelled after {after} checks in {:.0} ms (full build {:.0} ms)", secs * 1e3, full * 1e3);
        }
    }

    /// Cold-build times (run with `cargo test --release cold_build -- --ignored --nocapture`).
    #[test]
    fn a_poisoned_cache_lock_still_serves_cached_sets() {
        set(KEMAR).unwrap();
        // A panic while the lock is held (an analysis that panicked) poisons it.
        let _ = std::thread::spawn(|| {
            let _held = SETS.lock();
            panic!("a panic while analysing");
        })
        .join();
        assert!(SETS.is_poisoned());
        // (`set_if_cached` never waits: while another test's thread holds the
        // cache for its own look-up, it finds nothing. Seen once in the gate.)
        let found = (0..200).any(|_| {
            set_if_cached(KEMAR).is_some() || {
                std::thread::sleep(std::time::Duration::from_millis(5));
                false
            }
        });
        assert!(found, "instances must still find the cached set");
    }

    #[test]
    fn a_panic_in_the_analysis_is_an_error() {
        let r: Result<(), String> = without_panics("x.sofa", || panic!("points are coplanar"));
        let e = r.unwrap_err();
        assert!(e.contains("x.sofa") && e.contains("points are coplanar"), "{e}");
    }

    #[test]
    #[ignore]
    fn cold_build_timing() {
        let t0 = Instant::now();
        let s = analyse(KEMAR).unwrap();
        eprintln!("analysis of {KEMAR}: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        for rate in [44100.0, 48000.0, 96000.0, 192000.0] {
            let t0 = Instant::now();
            let hp = build_headphone_sh(&s, rate).unwrap();
            let fit = hp.fit;
            eprintln!(
                "headphone SH at {rate}: {} taps, {} passes, MagLS band {:.2} dB (LS {:.2}), {:.0} ms",
                hp.taps, fit.passes, fit.magls_db, fit.ls_db, t0.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}




