//! Master Objects (M6): up to 64 mono objects with positions, encoded into
//! the 7th-order scene, which then renders like Master Ambisonics.
//!
//! Per object (controls, modelled on Dolby OAMD and Windows `SetPosition`):
//! X, Y, Z in metres (listener-relative, Windows convention: x right, y up,
//! z back), Gain (linear), Ramp (ms), Distance (on/off), Commit. Values take
//! effect when Commit changes, at the next block, ramped linearly over Ramp
//! (at least one tile). Tearing guard (`read_controls`): the app writes Commit last; the host
//! reads Commit first, then the values (volatile reads after an acquire
//! fence). Valid because x86-64 makes stores visible in order (an assumption
//! of this design).
//!
//! Per tile (64 samples) and active object:
//! 1. the input goes into the object's delay ring;
//! 2. it is read back `delay` samples late, fractionally (polyphase
//!    Kaiser-windowed sinc, length per rate for -90 dB below 20 kHz): with
//!    Distance on, delay = r / c, moving sample by sample (Doppler); off, 0;
//!    switching glides over max(Ramp, 50 ms). Every delay has `half` (half
//!    the interpolator) added: the objects sink's constant latency (user,
//!    2026-12-05);
//! 3. Distance on: level min(1, r_min / r) and ISO 9613-1 air absorption
//!    (20 C, 50 % RH) as three bands (below 800 Hz, 800 Hz - 8 kHz, above):
//!    a low and a high second-order shelf around the mid band's gain,
//!    designed per rate (bilinear, prewarped; transitions of about an octave
//!    centred on the band edges);
//! 4. SH gains (ACN/SN3D, by recurrence) x gain x level, ramped per sample
//!    across the tile into the 64-channel scene (2 FMAs per channel and sample).
//!
//! An object whose input has been silent longer than its delay (plus the
//! interpolator and filters) costs nothing. All buffers are allocated in `new`.

use std::f64::consts::PI;
use std::ptr;
use std::sync::atomic::{Ordering, compiler_fence};

use crate::block;
use crate::kernel::TILE;
use crate::probe;
use crate::sh::{NCH, ORDER};

pub const MAX_OBJECTS: usize = 64;
/// Samples a bit of `Objects::set_scan` stands for (the renderer's granule, `fused::GRAN`).
pub const SCAN_GRAN: usize = 32;
/// The pieces a host's input for one call may come in (`Objects::set_pieces`).
pub const PIECES: usize = 8;
/// The controls a host may have waiting (`Objects::schedule`).
pub const SCHEDULE: usize = 1024;

/// One piece of a host's input (`Objects::set_pieces`): `frames` samples of
/// every plane from sample `first` on; plane k starts `k * stride` floats
/// after `base` (an address: a decoder's unit of planes, read where it lies).
#[derive(Clone, Copy, Default)]
pub struct Piece {
    pub base: usize,
    pub stride: usize,
    pub first: usize,
    pub frames: usize,
}

/// A host's controls for an object, taken `at` samples into the calls that
/// follow (`Objects::schedule`).
#[derive(Clone, Copy)]
struct Scheduled {
    at: usize,
    k: usize,
    v: [f64; 6],
}
/// Controls per object: X, Y, Z, Gain, Ramp, Distance, Commit.
pub const CONTROLS: usize = 7;
pub const CONTROL_NAMES: [&str; CONTROLS] = ["X", "Y", "Z", "Gain", "Ramp", "Distance", "Commit"];
pub const SPEED_OF_SOUND: f64 = 343.0;
/// A Distance switch glides the delay over at least this long.
pub const GLIDE_MIN_S: f64 = 0.05;
/// The interpolator's target: error below this (dB) up to `BAND_HZ`.
pub const INTERP_DB: f64 = -90.0;
pub const BAND_HZ: f64 = 20_000.0;
const PHASES: usize = 512;
const PHASE_BITS: u32 = 9; // PHASES = 2^9

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    sum
}

/// Polyphase Kaiser-windowed sinc fractional delay. A read at fractional
/// position m + mu uses samples m - half + 1 ..= m + half.
pub struct Interp {
    pub half: usize,
    pub taps: usize,
    /// `[PHASES + 1][taps]`, phase p = mu x PHASES.
    table: Vec<f32>,
}

impl Interp {
    /// Starts from the Kaiser formula for `INTERP_DB` with the transition
    /// between BAND_HZ and rate - BAND_HZ (images of the band), at least 8
    /// taps, then grows by 2 until the measured error meets the target.
    pub fn new(rate: f64) -> Interp {
        let atten = -INTERP_DB + 6.0;
        let delta = ((rate - 2.0 * BAND_HZ) / rate).max(0.02);
        let mut taps = ((atten - 8.0) / (2.285 * 2.0 * PI * delta)).ceil() as usize;
        taps = (taps.max(8) + 1) & !1;
        loop {
            let ip = Interp::design(taps, atten);
            if taps >= 256 || 20.0 * ip.worst_error(rate).log10() <= INTERP_DB - 1.0 {
                return ip;
            }
            taps += 2;
        }
    }

    /// Worst deviation from an ideal delay below BAND_HZ, over fractions and
    /// frequencies (linear).
    pub fn worst_error(&self, rate: f64) -> f64 {
        let mut k = vec![0f32; self.taps];
        let mut worst = 0.0f64;
        for q in 0..128 {
            let mu = (q as f64 + 0.5) / 128.0;
            self.taps_at(mu, &mut k);
            for f in (1..=80).map(|i| BAND_HZ.min(0.49 * rate) * i as f64 / 80.0) {
                let w = 2.0 * PI * f / rate;
                let (mut re, mut im) = (0.0, 0.0);
                for (j, &h) in k.iter().enumerate() {
                    let ph = w * (j as f64 - (self.half as f64 - 1.0) - mu);
                    re += h as f64 * ph.cos();
                    im += h as f64 * ph.sin();
                }
                worst = worst.max(((re - 1.0).powi(2) + im * im).sqrt());
            }
        }
        worst
    }

    /// The interpolator for `rate`, designed once per process: the design
    /// costs 5-36 ms and `Objects::new` runs in `instantiate`, on PipeWire's
    /// main thread, at every resume and rate change.
    pub fn shared(rate: f64) -> std::sync::Arc<Interp> {
        static CACHE: std::sync::Mutex<Vec<(u64, std::sync::Arc<Interp>)>> = std::sync::Mutex::new(Vec::new());
        let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, i)) = c.iter().find(|(r, _)| *r == rate.to_bits()) {
            return i.clone();
        }
        let i = std::sync::Arc::new(Interp::new(rate));
        c.push((rate.to_bits(), i.clone()));
        i
    }

    fn design(taps: usize, atten: f64) -> Interp {
        let half = taps / 2;
        let beta = 0.1102 * (atten - 8.7);
        let i0b = bessel_i0(beta);
        let mut table = vec![0f32; (PHASES + 1) * taps];
        for p in 0..=PHASES {
            let mu = p as f64 / PHASES as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            let mut sum = 0.0;
            let mut h = vec![0.0f64; taps];
            for (k, hk) in h.iter_mut().enumerate() {
                let j = k as f64 - (half as f64 - 1.0); // sample offset m + j
                let x = mu - j;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { (PI * x).sin() / (PI * x) };
                let u = x / half as f64;
                let w = if u.abs() >= 1.0 { 0.0 } else { bessel_i0(beta * (1.0 - u * u).sqrt()) / i0b };
                *hk = sinc * w;
                sum += *hk;
            }
            for (r, hk) in row.iter_mut().zip(&h) {
                *r = (hk / sum) as f32;
            }
        }
        Interp { half, taps, table }
    }

    /// The sample between x[half - 1] and x[half] at fraction `frac` (32
    /// fixed-point bits) of the window `x` (taps samples): the two neighbouring
    /// table phases' dot products, blended linearly.
    #[inline]
    fn read_fixed(&self, frac: u32, x: &[f32]) -> f32 {
        let p0 = (frac >> (32 - PHASE_BITS)) as usize;
        let f = (frac & ((1 << (32 - PHASE_BITS)) - 1)) as f32 * (1.0 / (1u32 << (32 - PHASE_BITS)) as f32);
        let a = &self.table[p0 * self.taps..(p0 + 1) * self.taps];
        let b = &self.table[(p0 + 1) * self.taps..(p0 + 2) * self.taps];
        let (da, db) = dot2f(x, a, b);
        da + f * (db - da)
    }

    /// The taps for fraction `mu` in [0, 1), linear between table phases.
    #[inline]
    fn taps_at(&self, mu: f64, out: &mut [f32]) {
        let p = mu * PHASES as f64;
        let p0 = (p as usize).min(PHASES - 1);
        let f = (p - p0 as f64) as f32;
        let (a, b) = (&self.table[p0 * self.taps..(p0 + 1) * self.taps], &self.table[(p0 + 1) * self.taps..(p0 + 2) * self.taps]);
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = x + f * (y - x);
        }
    }
}

/// (x . a, x . b) with 8 independent partial sums each, so it vectorises.
#[inline]
fn dot2f(x: &[f32], a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut sa, mut sb) = ([0f32; 8], [0f32; 8]);
    let (x8, a8, b8) = (x.chunks_exact(8), a.chunks_exact(8), b.chunks_exact(8));
    let (rx, ra, rb) = (x8.remainder(), a8.remainder(), b8.remainder());
    for ((xs, as_), bs) in x8.zip(a8).zip(b8) {
        for k in 0..8 {
            sa[k] += xs[k] * as_[k];
            sb[k] += xs[k] * bs[k];
        }
    }
    let (mut ta, mut tb) = (sa.iter().sum::<f32>(), sb.iter().sum::<f32>());
    for ((&xv, &av), &bv) in rx.iter().zip(ra).zip(rb) {
        ta += xv * av;
        tb += xv * bv;
    }
    (ta, tb)
}

/// ISO 9613-1 pure-tone air absorption (dB per metre) at 20 C, 50 % RH, 101.325 kPa.
pub fn air_absorption_db_per_m(f: f64) -> f64 {
    air_absorption(f, 50.0)
}

/// ISO 9613-1 at 20 C and 101.325 kPa, relative humidity `rh` (%).
pub fn air_absorption(f: f64, rh: f64) -> f64 {
    let t: f64 = 293.15;
    let t0: f64 = 293.15;
    let t01: f64 = 273.16;
    let psat = 10f64.powf(-6.8346 * (t01 / t).powf(1.261) + 4.6151);
    let h = rh * psat; // molar concentration of water vapour (%), pa = pr
    let fr_o = 24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h);
    let fr_n = (t / t0).powf(-0.5) * (9.0 + 280.0 * h * (-4.170 * ((t / t0).powf(-1.0 / 3.0) - 1.0)).exp());
    8.686
        * f
        * f
        * (1.84e-11 * (t / t0).sqrt()
            + (t / t0).powf(-2.5)
                * (0.01275 * (-2239.1 / t).exp() / (fr_o + f * f / fr_o) + 0.1068 * (-3352.0 / t).exp() / (fr_n + f * f / fr_n)))
}

/// Band edges of the 3-band air absorption and the frequencies representing each band.
pub const LOW_EDGE_HZ: f64 = 800.0;
pub const HIGH_EDGE_HZ: f64 = 8_000.0;
/// A silent object is skipped once its shelves' state is this small
/// (-180 dB re full scale): their tail is not cut off.
const SHELF_REST: f32 = 1e-9;
/// How far a shelf reaches from the mid band's gain (dB): a deeper
/// second-order shelf spreads into the neighbouring bands.
const SHELF_MAX_DB: f64 = 30.0;
/// The Ramp port's upper bound (ms).
pub const RAMP_MAX_MS: f64 = 60_000.0;
const BAND_CENTRES: [f64; 3] = [400.0, 2_530.0, 12_650.0];

/// SN3D real spherical harmonics (ACN) of order 7 by recurrence, as `sh::sh`
/// (no Condon-Shortley phase), with the normalisation precomputed.
pub struct ShFast {
    norm: [[f64; ORDER + 1]; ORDER + 1],
    /// `eval_scaled`'s Legendre recurrence: (2n - 1) / (n - m) and
    /// (n + m - 1) / (n - m), so a row takes no division.
    rec: [[(f64, f64); ORDER + 1]; ORDER + 1],
}

impl ShFast {
    pub fn new() -> ShFast {
        let fact = |k: usize| (1..=k).fold(1.0f64, |a, b| a * b as f64);
        let mut norm = [[0.0; ORDER + 1]; ORDER + 1];
        for (n, row) in norm.iter_mut().enumerate() {
            for (m, v) in row.iter_mut().enumerate().take(n + 1) {
                *v = ((if m > 0 { 2.0 } else { 1.0 }) * fact(n - m) / fact(n + m)).sqrt();
            }
        }
        let rec = std::array::from_fn(|n| std::array::from_fn(|m| if n > m { ((2 * n - 1) as f64 / (n - m) as f64, (n + m - 1) as f64 / (n - m) as f64) } else { (0.0, 0.0) }));
        ShFast { norm, rec }
    }

    /// Directions in radians, azimuth positive to the left.
    pub fn eval(&self, az: f64, el: f64, out: &mut [f32; NCH]) {
        self.eval_trig(el.sin(), el.cos(), az.cos(), az.sin(), out)
    }

    /// `eval` from the direction's sines and cosines: `x`, `s` the
    /// elevation's sine and cosine, `ca`, `sa` the azimuth's cosine and sine.
    #[inline]
    pub fn eval_trig(&self, x: f64, s: f64, ca: f64, sa: f64, out: &mut [f32; NCH]) {
        // associated Legendre P[n][m] (no Condon-Shortley phase)
        let mut p = [[0.0f64; ORDER + 1]; ORDER + 1];
        let mut pmm = 1.0;
        for m in 0..=ORDER {
            if m > 0 {
                pmm *= (2 * m - 1) as f64 * s;
            }
            p[m][m] = pmm;
            if m < ORDER {
                p[m + 1][m] = x * (2 * m + 1) as f64 * pmm;
            }
            for n in m + 2..=ORDER {
                p[n][m] = ((2 * n - 1) as f64 * x * p[n - 1][m] - (n + m - 1) as f64 * p[n - 2][m]) / (n - m) as f64;
            }
        }
        // cos(m az), sin(m az) by angle addition
        let (mut c, mut sn) = ([0.0f64; ORDER + 1], [0.0f64; ORDER + 1]);
        c[0] = 1.0;
        for m in 1..=ORDER {
            c[m] = c[m - 1] * ca - sn[m - 1] * sa;
            sn[m] = sn[m - 1] * ca + c[m - 1] * sa;
        }
        for n in 0..=ORDER {
            for m in -(n as i64)..=(n as i64) {
                let am = m.unsigned_abs() as usize;
                let trig = if m >= 0 { c[am] } else { sn[am] };
                let idx = ((n * n + n) as i64 + m) as usize;
                out[idx] = (self.norm[n][am] * p[n][am] * trig) as f32;
            }
        }
    }
}

impl ShFast {
    /// `eval_trig` times `amp`, for a core that runs in order (the Android
    /// port's Cortex-A55; used on aarch64): the same harmonics, each order m
    /// up its degrees with the last two Legendre values in registers and the
    /// gains written as they come, no table of them on the stack and no
    /// division. (`eval_trig` took some 3900 cycles a row there: its
    /// recurrence went through memory, each value waiting for the store
    /// before it.) Equal to `eval_trig` to rounding.
    pub fn eval_scaled(&self, x: f64, s: f64, ca: f64, sa: f64, amp: f64, out: &mut [f32; NCH]) {
        let (mut c, mut sn) = (amp, 0.0f64);
        let mut pmm = 1.0f64;
        for m in 0..=ORDER {
            if m > 0 {
                // cos(m az) and sin(m az) by angle addition (times amp), P[m][m].
                (c, sn) = (c * ca - sn * sa, sn * ca + c * sa);
                pmm *= (2 * m - 1) as f64 * s;
            }
            let (mut p2, mut p1) = (0.0f64, pmm);
            for n in m..=ORDER {
                let p = if n == m {
                    pmm
                } else if n == m + 1 {
                    x * (2 * m + 1) as f64 * pmm
                } else {
                    let (a, b) = self.rec[n][m];
                    a * x * p1 - b * p2
                };
                (p2, p1) = (p1, p);
                let g = self.norm[n][m] * p;
                // ACN: n^2 + n + m, below NCH.
                let at = n * n + n;
                out[(at + m) & (NCH - 1)] = (g * c) as f32;
                if m > 0 {
                    out[(at - m) & (NCH - 1)] = (g * sn) as f32;
                }
            }
        }
    }
}

impl Default for ShFast {
    fn default() -> Self {
        Self::new()
    }
}

/// The lowest gain the mid band's air absorption reaches (-160 dB, below every
/// device's noise floor). The mid band is the shelves' reference (the low
/// shelf's gain is low over mid, the high shelf's high over mid); without a
/// floor an object beyond about 150 km made the low shelf's ratio overflow its
/// f32 coefficients and put NaN into its state (user, 2026-12-10: bound the
/// filter). The low band stays exact (its gain is mid x ratio), the high
/// shelf's ratio is bounded in `shelf`, and only a mid band already below
/// -160 dB changes (beyond about 12 km).
const MID_FLOOR: f64 = 1e-8;

/// The air absorption's gain at each band centre for a distance of `r` metres.
fn band_gains(r: f64) -> [f64; 3] {
    let mut g = BAND_CENTRES.map(|f| 10f64.powf(-air_absorption_db_per_m(f) * r / 20.0));
    g[1] = g[1].max(MID_FLOOR);
    g
}

/// The low and high shelves around the mid band's gain for band gains `gb`.
/// Each reaches at most SHELF_MAX_DB from the mid band: beyond ~200 m the
/// high band falls 60-180 dB below it, and a shelf that deep cut the mid and
/// low bands too (-17 dB at 2.53 kHz for a -4 dB band at 300 m).
fn air_shelves(gb: [f64; 3], rate: f64) -> [[f32; 5]; 2] {
    let reach = 10f64.powf(SHELF_MAX_DB / 20.0);
    let ratio = |x: f64| x.clamp(1.0 / reach, reach);
    [shelf(LOW_EDGE_HZ, ratio(gb[0] / gb[1]), rate, true), shelf(HIGH_EDGE_HZ, ratio(gb[2] / gb[1]), rate, false)]
}

/// Second-order shelf (b0, b1, b2, a1, a2): bilinear transform prewarped at
/// `fc`, slope 1 (the RBJ cookbook design), transition centred on `fc`.
/// `low`: gain `g` below fc, 1 above; else 1 below, `g` above.
fn shelf(fc: f64, g: f64, rate: f64, low: bool) -> [f32; 5] {
    // At or above Nyquist (a graph at 16 kHz or less) the prewarped design has
    // poles outside the unit circle: the edge stays below 0.45 x rate.
    let fc = fc.min(0.45 * rate);
    let a = g.max(1e-9).sqrt();
    let w0 = 2.0 * PI * fc / rate;
    let (c, alpha) = (w0.cos(), w0.sin() / 2f64.sqrt());
    let sa = 2.0 * a.sqrt() * alpha;
    let (b0, b1, b2, a0, a1, a2) = if low {
        (
            a * ((a + 1.0) - (a - 1.0) * c + sa),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - sa),
            (a + 1.0) + (a - 1.0) * c + sa,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - sa,
        )
    } else {
        (
            a * ((a + 1.0) + (a - 1.0) * c + sa),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - sa),
            (a + 1.0) - (a - 1.0) * c + sa,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - sa,
        )
    };
    [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0].map(|x| x as f32)
}

/// Committed control values of one object.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Target {
    pos: [f64; 3],
    gain: f64,
}

pub struct Objects {
    rate: f64,
    pub interp: std::sync::Arc<Interp>,
    sh: ShFast,
    r_min: f64,
    max_delay: f64,
    ring_len: usize,
    /// `[object][ring_len]`; all rings share the write position.
    ring: Vec<f32>,
    /// Objects this instance has (`with_count`): MAX_OBJECTS for the plugin.
    count: usize,
    wpos: usize,
    // per object (SoA)
    commit: [f32; MAX_OBJECTS],
    from: [Target; MAX_OBJECTS],
    to: [Target; MAX_OBJECTS],
    ramp_len: [usize; MAX_OBJECTS],
    ramp_done: [usize; MAX_OBJECTS],
    distance: [bool; MAX_OBJECTS],
    glide_from: [f64; MAX_OBJECTS],
    glide_len: [usize; MAX_OBJECTS],
    glide_done: [usize; MAX_OBJECTS],
    /// Current delay (samples, including `half`).
    delay: [f64; MAX_OBJECTS],
    /// Last direction (radians), kept when the object sits at the listener.
    #[cfg(not(target_arch = "aarch64"))]
    dir: [(f64, f64); MAX_OBJECTS],
    /// aarch64: the same direction as its elevation's sine and cosine and
    /// its azimuth's cosine and sine, straight from the position: the
    /// phone's Cortex-A55 spent as long in atan2, sin and cos per object and
    /// tile as in the gains themselves.
    #[cfg(target_arch = "aarch64")]
    dir_t: [[f64; 4]; MAX_OBJECTS],
    /// SH gains at the end of the last tile (x gain x level).
    gains: Vec<[f32; NCH]>,
    /// Shelf states (transposed direct form II: 2 per shelf) and
    /// coefficients (low, high), and the mid-band gain.
    shelf_z: [[[f32; 2]; 2]; MAX_OBJECTS],
    shelf_c: [[[f32; 5]; 2]; MAX_OBJECTS],
    mid: [f32; MAX_OBJECTS],
    /// Samples since the input was last non-zero.
    silent: [usize; MAX_OBJECTS],
    /// Gains at the end of the current tile, per object.
    new_gains: Vec<[f32; NCH]>,
    // tile scratch: every active object's delayed tile, their indices, the ramp
    rows: Vec<f32>,
    active: [u8; MAX_OBJECTS],
    ramp: [f32; TILE],
    k: Vec<f32>,
    /// Samples and control values that were not finite and were replaced
    /// since the last `take_replaced` (0, or the object's previous value).
    replaced: u64,
    /// No `read_controls` yet: the first one starts every object where its
    /// controls put it.
    fresh: bool,
    /// A host's input in pieces (`set_pieces`): the pieces, the one the next
    /// tile starts in and the sample of it, how many planes are objects, and
    /// the plane that is added into scene channel 0 (usize::MAX: none).
    pieces: [Piece; PIECES],
    n_pieces: usize,
    piece_i: usize,
    piece_at: usize,
    piece_objects: usize,
    piece_w: usize,
    /// Where the next `encode` writes every tile of the scene first (`set_tile_major`).
    tm: *mut f32,
    /// With it: the scan of every channel as its tiles go into the caller's rows (`set_scan`).
    scan_bits: *mut u64,
    scan_words: usize,
    scan_max: *mut u32,
    scan_skip: u64,
    /// A host's controls to come (`schedule`), in the order they are due.
    sched: Vec<Scheduled>,
    /// The last Ramp (ms) each object was committed with.
    ramp_ms: [f64; MAX_OBJECTS],
    /// Skipped while silent: its gains are not kept up to date.
    stale: [bool; MAX_OBJECTS],
    /// How much of the distance effects (level, air) applied when the current
    /// delay glide began: the effects glide from there with the delay.
    dist_from: [f64; MAX_OBJECTS],
    /// An object played in the last `encode` (the scene is not only what was added in).
    busy: bool,
    /// A turn at rest folded into the gains (`encode_turned`): `gains[k]`
    /// and `new_gains[k]` with the turn's matrix applied, for the objects
    /// whose `turned_ok` is set, for the turn whose serial is `turned_for`;
    /// and whether this call's scene is written with them.
    turned: Vec<[f32; NCH]>,
    new_turned: Vec<[f32; NCH]>,
    turned_ok: [bool; MAX_OBJECTS],
    turned_for: u32,
    folded: bool,
    /// `gains[k]` are what a new evaluation would give: the object's ramp
    /// and glide had ended when they were computed, and nothing was
    /// committed since. Such an object costs no direction gains, and its
    /// gains do not move within a tile.
    settled: [bool; MAX_OBJECTS],
    /// An object at rest: its ramp and its glide are over, Distance is off and its gains are
    /// `settled`, so its place, its delay and its distance weight (0) are the same tile after
    /// tile and are not computed again. Until it is committed anew.
    rest: [bool; MAX_OBJECTS],
    /// An object asleep: at rest but for its gains, silent for longer than anything of it
    /// plays and its delay line all silence. A tile of it is its input looked at (not even
    /// that for an object a host's pieces do not hold) and nothing else, until the input
    /// carries signal or it is committed anew.
    asleep: [bool; MAX_OBJECTS],
    /// aarch64: the tile kernel's gains (`neon`), by channel and by the
    /// active object's place in `active` (batches of `neon::BATCH`): the
    /// gains at the tile's start and their change over it; and for which
    /// active objects `k_g0` holds settled gains (a tile in which nothing
    /// moved reuses them).
    #[cfg(target_arch = "aarch64")]
    k_g0: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    k_dg: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    k_act: [u8; MAX_OBJECTS],
    #[cfg(target_arch = "aarch64")]
    k_n: usize,
    /// aarch64: the turn `k_g0` was laid out under (0: none).
    #[cfg(target_arch = "aarch64")]
    k_fold: u32,
    /// Direction gains computed (tests: only live objects pay for them).
    #[cfg(test)]
    sh_evals: u64,
}

impl Objects {
    /// `max_distance` (m) sizes the delay rings; `r_min` (m) is where the
    /// distance level starts to fall.
    pub fn new(rate: f64, max_distance: f64, r_min: f64) -> Objects {
        Objects::with_count(MAX_OBJECTS, rate, max_distance, r_min)
    }

    /// `new` for the first `count` objects only (at most MAX_OBJECTS): the
    /// delay rings, the memory that matters, are sized for them, and the
    /// others are never read (a host with a fixed few objects: the Android
    /// port's bed positions).
    pub fn with_count(count: usize, rate: f64, max_distance: f64, r_min: f64) -> Objects {
        let count = count.clamp(1, MAX_OBJECTS);
        let interp = Interp::shared(rate);
        let half = interp.half as f64;
        let max_delay = half + max_distance.max(0.0) / SPEED_OF_SOUND * rate;
        let ring_len = (max_delay.ceil() as usize + interp.taps + block::MAX_N + TILE).next_power_of_two();
        let taps = interp.taps;
        let still = Target { pos: [0.0, 0.0, 0.0], gain: 1.0 };
        let mut o = Objects {
            rate,
            interp,
            sh: ShFast::new(),
            fresh: true,
            pieces: [Piece::default(); PIECES],
            n_pieces: 0,
            piece_i: 0,
            piece_at: 0,
            piece_objects: 0,
            piece_w: usize::MAX,
            tm: ptr::null_mut(),
            scan_bits: ptr::null_mut(),
            scan_words: 0,
            scan_max: ptr::null_mut(),
            scan_skip: 0,
            sched: Vec::with_capacity(SCHEDULE),
            ramp_ms: [0.0; MAX_OBJECTS],
            stale: [false; MAX_OBJECTS],
            dist_from: [0.0; MAX_OBJECTS],
            busy: false,
            turned: vec![[0.0; NCH]; count],
            new_turned: vec![[0.0; NCH]; count],
            turned_ok: [false; MAX_OBJECTS],
            turned_for: 0,
            folded: false,
            settled: [false; MAX_OBJECTS],
            rest: [false; MAX_OBJECTS],
            asleep: [false; MAX_OBJECTS],
            #[cfg(target_arch = "aarch64")]
            k_g0: vec![0.0; neon::gains_len(count)],
            #[cfg(target_arch = "aarch64")]
            k_dg: vec![0.0; neon::gains_len(count)],
            #[cfg(target_arch = "aarch64")]
            k_act: [0; MAX_OBJECTS],
            #[cfg(target_arch = "aarch64")]
            k_n: usize::MAX,
            #[cfg(target_arch = "aarch64")]
            k_fold: 0,
            #[cfg(test)]
            sh_evals: 0,
            r_min: r_min.max(1e-3),
            max_delay,
            ring_len,
            ring: vec![0.0; count * ring_len],
            count,
            wpos: 0,
            commit: [0.0; MAX_OBJECTS],
            from: [still; MAX_OBJECTS],
            to: [still; MAX_OBJECTS],
            ramp_len: [1; MAX_OBJECTS],
            ramp_done: [1; MAX_OBJECTS],
            distance: [false; MAX_OBJECTS],
            glide_from: [half; MAX_OBJECTS],
            glide_len: [1; MAX_OBJECTS],
            glide_done: [1; MAX_OBJECTS],
            delay: [half; MAX_OBJECTS],
            #[cfg(not(target_arch = "aarch64"))]
            dir: [(0.0, 0.0); MAX_OBJECTS],
            #[cfg(target_arch = "aarch64")]
            dir_t: [[0.0, 1.0, 1.0, 0.0]; MAX_OBJECTS],
            gains: vec![[0.0; NCH]; MAX_OBJECTS],
            shelf_z: [[[0.0; 2]; 2]; MAX_OBJECTS],
            shelf_c: [[[1.0, 0.0, 0.0, 0.0, 0.0]; 2]; MAX_OBJECTS],
            mid: [1.0; MAX_OBJECTS],
            silent: [usize::MAX / 2; MAX_OBJECTS],
            new_gains: vec![[0.0; NCH]; MAX_OBJECTS],
            rows: vec![0.0; MAX_OBJECTS * TILE],
            active: [0; MAX_OBJECTS],
            ramp: [0.0; TILE],
            k: vec![0.0; taps],
            replaced: 0,
        };
        // The delay lines are megabytes: touched here, not in the first run().
        block::prefault(&mut o.ring);
        block::prefault(&mut o.rows);
        #[cfg(target_arch = "aarch64")]
        {
            block::prefault(&mut o.k_g0);
            block::prefault(&mut o.k_dg);
        }
        o
    }

    /// How many samples and control values were not finite and were replaced
    /// since the last call (for the status); counts from 0 again.
    pub fn take_replaced(&mut self) -> u64 {
        std::mem::take(&mut self.replaced)
    }

    /// The audio state as a new instance's (a pause activates the instance
    /// again): the delay rings silent, the shelves at rest, every object
    /// counted silent. Positions, gains and glides stay. Not real time: it
    /// writes every ring (a few MB at large `object_max_distance`).
    pub fn start_over(&mut self) {
        self.ring.iter_mut().for_each(|x| *x = 0.0);
        self.shelf_z = [[[0.0; 2]; 2]; MAX_OBJECTS];
        self.silent = [self.ring_len; MAX_OBJECTS];
    }

    /// `object_min_distance` (m), as the latest design's settings say (the
    /// delay rings' `object_max_distance` stays the instance's).
    pub fn set_min_distance(&mut self, r_min: f64) {
        let r_min = r_min.max(1e-3);
        if r_min != self.r_min {
            // The distance level follows it: every object's gains are due again.
            self.settled = [false; MAX_OBJECTS];
        }
        self.r_min = r_min;
    }

    /// Whether an object played in the last `encode` (else the scene holds
    /// only the channels added in, or silence).
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// The constant latency the objects sink adds (samples).
    pub fn latency(&self) -> usize {
        self.interp.half
    }

    /// How much of the distance effects apply to object k: 0 with Distance
    /// off, 1 with it on, gliding with the delay after a switch (from wherever
    /// it was, so a switch back mid-glide does not jump either).
    fn distance_weight(&self, k: usize) -> f64 {
        let g = if self.glide_len[k] == 0 { 1.0 } else { Self::progress(self.glide_done[k], self.glide_len[k]) };
        let to = if self.distance[k] { 1.0 } else { 0.0 };
        self.dist_from[k] + (to - self.dist_from[k]) * g
    }

    fn progress(done: usize, len: usize) -> f64 {
        (done as f64 / len.max(1) as f64).min(1.0)
    }

    fn state(&self, k: usize) -> Target {
        let t = Self::progress(self.ramp_done[k], self.ramp_len[k]);
        let (a, b) = (self.from[k], self.to[k]);
        Target {
            pos: [0, 1, 2].map(|i| a.pos[i] + (b.pos[i] - a.pos[i]) * t),
            gain: a.gain + (b.gain - a.gain) * t,
        }
    }

    /// Reads the objects' controls (Commit first) from control slots another
    /// thread writes (the plugin's LADSPA control ports). Call at the start of
    /// a block. Tearing guard: the writer stores Commit last, and its stores
    /// become visible in order (x86-64: an assumption of this reader); a host
    /// without that guarantee hands the values over itself (`commit_values`).
    ///
    /// # Safety
    /// `ctrl` holds MAX_OBJECTS x CONTROLS valid pointers.
    pub unsafe fn read_controls(&mut self, ctrl: &[*mut f32]) {
        for k in 0..self.count {
            let c = &ctrl[k * CONTROLS..(k + 1) * CONTROLS];
            let commit = unsafe { ptr::read_volatile(c[6]) };
            // A Commit that is not finite never equals the last one: it counts as
            // unchanged, and is counted (user, 2026-12-10).
            if !commit.is_finite() {
                self.replaced += 1;
                continue;
            }
            if commit == self.commit[k] {
                continue;
            }
            compiler_fence(Ordering::Acquire);
            let v = c[..6].iter().map(|&p| unsafe { ptr::read_volatile(p) } as f64).collect::<ArrayVec6>();
            // A Props message that began after Commit was read may have written
            // some of these values (Commit comes last): take them next call.
            compiler_fence(Ordering::Acquire);
            if unsafe { ptr::read_volatile(c[6]) }.to_bits() != commit.to_bits() {
                continue;
            }
            self.commit_values(k, commit, v.0);
        }
        self.commits_done();
    }

    /// Object k's new controls, taken: `v` = X, Y, Z (m), Gain, Ramp (ms),
    /// Distance (on at 0.5 and above), and `commit`, the Commit value they came
    /// with (`read_controls` takes a changed, finite Commit only). Values that
    /// are not finite keep the previous ones and are counted.
    pub fn commit_values(&mut self, k: usize, commit: f32, v: [f64; 6]) {
        self.commit[k] = commit;
        self.settled[k] = false;
        (self.rest[k], self.asleep[k]) = (false, false);
        let now = self.state(k);
        // A Ramp or Distance that is not finite keeps the previous one, and
        // is counted; Ramp stays within its port's bound (60 s).
        let ramp_ms = if v[4].is_finite() {
            v[4].clamp(0.0, RAMP_MAX_MS)
        } else {
            self.replaced += 1;
            self.ramp_ms[k]
        };
        self.ramp_ms[k] = ramp_ms;
        let ramp = ((ramp_ms * 1e-3 * self.rate) as usize).max(TILE);
        // A position or gain that is not finite keeps the object's previous
        // one; the finite ones apply (user, 2026-12-10).
        let prev = self.to[k];
        let mut next = Target { pos: [v[0], v[1], v[2]], gain: v[3] };
        for (x, old) in next.pos.iter_mut().chain([&mut next.gain]).zip(prev.pos.iter().chain([&prev.gain])) {
            if !x.is_finite() {
                *x = *old;
                self.replaced += 1;
            }
        }
        let on = if v[5].is_finite() {
            v[5] >= 0.5
        } else {
            self.replaced += 1;
            self.distance[k]
        };
        if self.fresh {
            // The instance's first look at the ports: filter-graph keeps them
            // across instances, so a resume finds the object where it was.
            // It starts there: no ramp from the origin, no delay glide.
            let r = next.pos.iter().map(|x| x * x).sum::<f64>().sqrt();
            let d = if on { (self.interp.half as f64 + r / SPEED_OF_SOUND * self.rate).min(self.max_delay) } else { self.interp.half as f64 };
            (self.from[k], self.to[k], self.ramp_len[k], self.ramp_done[k]) = (next, next, TILE, TILE);
            (self.distance[k], self.delay[k], self.glide_from[k], self.glide_len[k], self.glide_done[k]) = (on, d, d, 1, 1);
            self.dist_from[k] = if on { 1.0 } else { 0.0 };
            return;
        }
        self.from[k] = now;
        self.to[k] = next;
        self.ramp_len[k] = ramp;
        self.ramp_done[k] = 0;
        // A switch of Distance, or a move quicker than GLIDE_MIN_S with it on:
        // the delay and the distance effects glide (no jump, and no delay
        // change squeezed into one tile).
        let glide_min = (GLIDE_MIN_S * self.rate) as usize;
        if on != self.distance[k] || (on && ramp < glide_min) {
            self.dist_from[k] = self.distance_weight(k);
            self.distance[k] = on;
            self.glide_from[k] = self.delay[k];
            self.glide_len[k] = ramp.max(glide_min);
            self.glide_done[k] = 0;
        }
    }

    /// For a host whose objects come in pieces (a decoder's units of planes,
    /// of which a call plays the end of one and the start of the next): the
    /// calls that follow read object k's samples from plane k of the pieces
    /// in turn, not from their `ins` (`objects` planes are objects; a call
    /// the pieces do not fill, and a plane beyond them, is silence), and add
    /// plane `w` of each piece (usize::MAX: none) into scene channel 0 as it
    /// is (an LFE at its level for the omnidirectional channel, which no
    /// turn changes). Nothing is copied: a tile is read where it lies, but
    /// one that reaches from one piece into the next, which is gathered.
    /// They are taken by the calls that play them; a new set replaces what
    /// is left. Real-time safe.
    ///
    /// # Safety
    /// Every plane of every piece is valid for `first + frames` floats until
    /// the calls that play it have returned.
    pub unsafe fn set_pieces(&mut self, pieces: &[Piece], objects: usize, w: usize) {
        let n = pieces.len().min(PIECES);
        self.pieces[..n].copy_from_slice(&pieces[..n]);
        self.n_pieces = n;
        self.piece_i = 0;
        self.piece_at = 0;
        self.piece_objects = objects.min(self.count);
        self.piece_w = w;
    }

    /// Object k's controls (`commit_values`' `v`), taken `at` samples into
    /// the calls that follow: at the first tile that starts there or later
    /// (a host that knows when within its call a control holds, as a
    /// decoder's metadata says, keeps every whole tile whole). In the order
    /// they are due: one due before the last one scheduled is taken with
    /// it. False when no more can wait (`SCHEDULE`). Real-time safe.
    pub fn schedule(&mut self, at: usize, k: usize, v: [f64; 6]) -> bool {
        if self.sched.len() == self.sched.capacity() || k >= self.count {
            return false;
        }
        let at = self.sched.last().map_or(at, |last| at.max(last.at));
        self.sched.push(Scheduled { at, k, v });
        true
    }

    /// The next `encode` writes every tile of the scene first into `base`, tile-major: tile k's
    /// channel c at `base + (k NCH + c) TILE` (the scene's 64 channels of a tile in one stretch
    /// of memory, for a caller that mixes the scene on tile by tile), and from there into the
    /// rows it is given. The same samples either way.
    ///
    /// # Safety
    /// `base` holds NCH x TILE floats for every tile of that call.
    pub unsafe fn set_tile_major(&mut self, base: *mut f32) {
        self.tm = base;
    }

    /// With `set_tile_major`, for the next `encode`: every channel is scanned as its tiles are
    /// written into the caller's rows. `bits` (`words` words a channel, zero on entry) gets bit
    /// g set where the call's samples [g SCAN_GRAN, (g + 1) SCAN_GRAN) of the channel are not
    /// all +-0; `max` (zero on entry) the largest magnitude's bits. A channel in `skip` whose
    /// tile is all +-0 is not written into its row (the row holds silence there already).
    ///
    /// # Safety
    /// `bits` holds NCH x `words` words, enough for the call's granules; `max` NCH values.
    pub unsafe fn set_scan(&mut self, bits: *mut u64, words: usize, max: *mut u32, skip: u64) {
        (self.scan_bits, self.scan_words, self.scan_max, self.scan_skip) = (bits, words, max, skip);
    }

    /// What `set_pieces` and `schedule` hold is dropped (a host's source
    /// stops: nothing of it reaches the next one). Real-time safe.
    pub fn drop_scheduled(&mut self) {
        self.n_pieces = 0;
        self.piece_w = usize::MAX;
        self.sched.clear();
    }

    /// The Commit value object k took last.
    pub fn last_commit(&self, k: usize) -> f32 {
        self.commit[k]
    }

    /// One control value that was not taken because it was not finite (a
    /// Commit), for `take_replaced`.
    pub fn count_replaced(&mut self) {
        self.replaced += 1;
    }

    /// After the controls were read for a block: the instance's first look at
    /// them (`fresh`, which starts every object where its controls put it) is over.
    pub fn commits_done(&mut self) {
        self.fresh = false;
    }

    /// Encodes `n` samples of the objects (`ins`, one per object) into the
    /// 64-channel scene (`scene[c]`, overwritten).
    ///
    /// # Safety
    /// `ins[k]` valid for `n` samples, `scene[c]` for `n` samples, n <= ring length.
    pub unsafe fn encode(&mut self, ins: &[*const f32], scene: &[*mut f32], n: usize) {
        unsafe { self.encode_plus(ins, scene, &[], n) }
    }

    /// `encode`, with `plus[c]` (ACN/SN3D channels, at most NCH; a host's own
    /// scene) added into scene channel c as it is written: no second pass
    /// over the scene.
    ///
    /// # Safety
    /// As `encode`; every `plus[c]` valid for `n` samples.
    pub unsafe fn encode_plus(&mut self, ins: &[*const f32], scene: &[*mut f32], plus: &[*const f32], n: usize) {
        unsafe { self.encode_turned(ins, scene, plus, None, n) };
    }

    /// `encode_plus` for a host that turns the whole scene by `turn` after
    /// it (`render::Instance::scene_turn_mut`). Returns whether the scene
    /// is written turned already: with the turn at rest (the same matrix
    /// throughout the call, not the identity), nothing added in and no
    /// object in motion, the matrix goes into each playing object's gains,
    /// once (680 products an object), and the scene needs no rotation (680
    /// products a sample). Else the scene is written as `encode_plus`
    /// writes it and the host turns it.
    ///
    /// # Safety
    /// As `encode_plus`.
    pub unsafe fn encode_turned(&mut self, ins: &[*const f32], scene: &[*mut f32], plus: &[*const f32], turn: Option<&crate::rotation::Turn>, n: usize) -> bool {
        let plus = &plus[..plus.len().min(NCH)];
        self.busy = false;
        // A tile-major copy for this call (`set_tile_major`): each tile is written there, the
        // channels side by side, and from there into the caller's rows.
        let tm = std::mem::replace(&mut self.tm, ptr::null_mut());
        let tm = if scene.len() >= NCH { tm } else { ptr::null_mut() };
        let (scan_bits, scan_max) = (std::mem::replace(&mut self.scan_bits, ptr::null_mut()), std::mem::replace(&mut self.scan_max, ptr::null_mut()));
        let (scan_words, scan_skip) = (self.scan_words, self.scan_skip);
        let mut tm_rows = [ptr::null_mut::<f32>(); NCH];
        if !tm.is_null() {
            for (c, p) in tm_rows.iter_mut().enumerate() {
                *p = unsafe { tm.add(c * TILE) };
            }
        }
        let fold = turn.filter(|t| {
            t.still() && plus.is_empty() && (0..self.count).all(|k| self.ramp_done[k] >= self.ramp_len[k] && self.glide_done[k] >= self.glide_len[k])
        });
        self.folded = fold.is_some();
        if let Some(t) = fold
            && self.turned_for != t.serial()
        {
            // Another turn than the turned gains were computed for.
            self.turned_ok = [false; MAX_OBJECTS];
            self.turned_for = t.serial();
        }
        let half = self.interp.half as f64;
        let mask = self.ring_len - 1;
        // A tile with samples that are not finite, cleaned (the rare path).
        let mut clean = [0f32; TILE];
        // A host's input in pieces: a tile that reaches from one piece into
        // the next (or past the last), gathered; and its plane for channel 0.
        let pieced = self.n_pieces > 0;
        let mut gathered = [0f32; TILE];
        let mut w_tile = [0f32; TILE];
        let mut taken = 0;
        let mut t0 = 0;
        while t0 < n {
            let len = TILE.min(n - t0);
            probe::count(probe::count::TILES, 1);
            // A host's controls that are due (`schedule`).
            while taken < self.sched.len() && self.sched[taken].at <= t0 {
                let c = self.sched[taken];
                self.commit_values(c.k, self.commit[c.k], c.v);
                taken += 1;
                probe::count(probe::count::CONTROLS, 1);
            }
            // Where this tile lies in the pieces: whole in one (`lies`: the
            // piece's base, stride and sample), or gathered per plane.
            let (pi, pa) = (self.piece_i, self.piece_at);
            let lies = (pieced && pi < self.n_pieces && pa + len <= self.pieces[pi].frames).then(|| {
                let p = self.pieces[pi];
                (p.base, p.stride, p.first + pa)
            });
            // (plane `plane` of the tile, gathered from the pieces it reaches into; silence past them)
            let gather = |plane: usize, out: &mut [f32; TILE], pieces: &[Piece]| {
                probe::count(probe::count::GATHERED, 1);
                let (mut i, mut at, mut done) = (pi, pa, 0);
                out[..len].fill(0.0);
                while done < len && i < pieces.len() {
                    let p = pieces[i];
                    let m = (p.frames.saturating_sub(at)).min(len - done);
                    if m > 0 {
                        let src = unsafe { std::slice::from_raw_parts((p.base as *const f32).add(plane * p.stride + p.first + at), m) };
                        out[done..done + m].copy_from_slice(src);
                    }
                    done += m;
                    at += m;
                    if at >= p.frames {
                        i += 1;
                        at = 0;
                    }
                }
            };
            // Phase A, per object: ring, state, gains, delayed and filtered tile.
            let mut n_act = 0;
            // An active object's gains were computed anew for this tile.
            let mut moved = false;
            // Objects whose turned gains were computed in this tile.
            let mut turned_now = 0u64;
            for k in 0..if pieced { self.count } else { self.count.min(ins.len()) } {
                let raw = if !pieced {
                    unsafe { std::slice::from_raw_parts(ins[k].add(t0), len) }
                } else if k >= self.piece_objects {
                    gathered[..len].fill(0.0);
                    &gathered[..len]
                } else if let Some((base, stride, at)) = lies {
                    unsafe { std::slice::from_raw_parts((base as *const f32).add(k * stride + at), len) }
                } else {
                    gather(k, &mut gathered, &self.pieces[..self.n_pieces]);
                    &gathered[..len]
                };
                if self.asleep[k] {
                    // Nothing of it changes while its input stays silent (work only on
                    // live data): an object the pieces do not hold has none to look at.
                    let silent = (pieced && k >= self.piece_objects) || {
                        let s = block::scan(raw);
                        !s.busy && !s.non_finite
                    };
                    if silent {
                        self.silent[k] = self.silent[k].saturating_add(len);
                        continue;
                    }
                    self.asleep[k] = false;
                }
                probe::count(probe::count::OBJ_SEEN, 1);
                // The whole tile (a sample that is not finite may follow a busy
                // one); such samples go into the delay ring as 0 (user, 2026-12-10).
                let mut scan = block::scan(raw);
                let src = if scan.non_finite {
                    self.replaced += block::sanitize(raw, &mut clean);
                    scan = block::scan(&clean[..len]);
                    &clean[..len]
                } else {
                    raw
                };
                let nz = scan.busy;
                // Written until a whole ring of silence is in place, the tile that
                // completes it included: skipping that tile left the last busy
                // tile's slot uncleared, and a resume could replay it.
                let was_silent = self.silent[k];
                self.silent[k] = if nz { 0 } else { was_silent.saturating_add(len) };
                if nz || was_silent < self.ring_len {
                    probe::count(probe::count::OBJ_RING, 1);
                    let ring = &mut self.ring[k * self.ring_len..(k + 1) * self.ring_len];
                    let w = self.wpos;
                    let first = (self.ring_len - w).min(len);
                    ring[w..w + first].copy_from_slice(&src[..first]);
                    ring[..len - first].copy_from_slice(&src[first..]);
                }
                // State at the end of this tile. An object at rest (`rest`) is where it was:
                // the same delay, no distance weight, and its place is not asked for (its
                // gains are settled, its shelves bypassed).
                let at_rest = self.rest[k] && self.settled[k];
                let (st, x, y, z, r, d_start, d_end);
                if at_rest {
                    st = Target { pos: [0.0; 3], gain: 0.0 };
                    (x, y, z, r) = (0.0, 0.0, 0.0, 0.0);
                    d_start = self.delay[k];
                    d_end = d_start;
                } else {
                    self.ramp_done[k] = (self.ramp_done[k] + len).min(self.ramp_len[k]);
                    self.glide_done[k] = (self.glide_done[k] + len).min(self.glide_len[k]);
                    st = self.state(k);
                    [x, y, z] = st.pos;
                    r = (x * x + y * y + z * z).sqrt();
                    let target = if self.distance[k] { (half + r / SPEED_OF_SOUND * self.rate).min(self.max_delay) } else { half };
                    let g = Self::progress(self.glide_done[k], self.glide_len[k]);
                    d_end = self.glide_from[k] + (target - self.glide_from[k]) * g;
                    d_start = self.delay[k];
                    self.delay[k] = d_end;
                }
                // Silent long enough that nothing is left to play, the shelves'
                // tails included (with Distance on): skip, before any work per
                // direction (work only on live data).
                let w = if at_rest { 0.0 } else { self.distance_weight(k) };
                // What an object at rest is: nothing of its state moves from tile to tile.
                let still = at_rest
                    || (self.ramp_done[k] >= self.ramp_len[k] && self.glide_done[k] >= self.glide_len[k] && !self.distance[k] && d_start == d_end && w == 0.0);
                if self.silent[k] >= len + d_start.max(d_end) as usize + self.interp.taps + 2 * TILE
                    && (w == 0.0 || self.shelf_z[k].iter().flatten().all(|z| z.abs() <= SHELF_REST))
                {
                    self.shelf_z[k] = [[0.0; 2]; 2];
                    self.stale[k] = true;
                    // (its delay line all silence too: asleep until it is heard from again)
                    self.asleep[k] = still && was_silent >= self.ring_len && !nz;
                    continue;
                }
                if self.settled[k] {
                    // Nothing moved since `gains[k]` were computed (and
                    // `new_gains[k]` equal them): the same values again,
                    // also after tiles skipped in silence.
                    self.stale[k] = false;
                } else {
                    probe::count(probe::count::OBJ_MOVED, 1);
                    let level = 1.0 + (if r > self.r_min { self.r_min / r } else { 1.0 } - 1.0) * w;
                    let mut sh = [0.0f32; NCH];
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        if r > 1e-6 {
                            self.dir[k] = ((-x).atan2(-z), y.atan2(x.hypot(z)));
                        }
                        self.sh.eval(self.dir[k].0, self.dir[k].1, &mut sh);
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        if r > 1e-6 {
                            // Azimuth atan2(-x, -z), elevation atan2(y, hypot(x, z)): their sines and cosines.
                            let rho = (x * x + z * z).sqrt();
                            let (ca, sa) = if rho > 1e-12 * r { (-z / rho, -x / rho) } else { (1.0, 0.0) };
                            self.dir_t[k] = [y / r, rho / r, ca, sa];
                        }
                        let [se, ce, ca, sa] = self.dir_t[k];
                        self.sh.eval_scaled(se, ce, ca, sa, st.gain * level, &mut sh);
                    }
                    #[cfg(test)]
                    {
                        self.sh_evals += 1;
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let amp = (st.gain * level) as f32;
                        for v in sh.iter_mut() {
                            *v *= amp;
                        }
                    }
                    if self.stale[k] {
                        // The first tile after skipped ones: nothing to ramp from.
                        self.gains[k] = sh;
                        self.stale[k] = false;
                    }
                    self.new_gains[k] = sh;
                    self.turned_ok[k] = false;
                    moved = true;
                    // These are the gains from here on once the ramp and the glide are over.
                    self.settled[k] = self.ramp_done[k] >= self.ramp_len[k] && self.glide_done[k] >= self.glide_len[k];
                }
                self.rest[k] = still && self.settled[k];
                if let Some(t) = fold
                    && !self.turned_ok[k]
                {
                    probe::count(probe::count::OBJ_TURNED, 1);
                    t.apply(&self.gains[k], &mut self.turned[k]);
                    t.apply(&self.new_gains[k], &mut self.new_turned[k]);
                    self.turned_ok[k] = true;
                    turned_now |= 1 << k;
                }
                // Delayed read (fractional, Doppler when the delay moves).
                let ring = &self.ring[k * self.ring_len..(k + 1) * self.ring_len];
                let row = &mut self.rows[k * TILE..k * TILE + len];
                let base = self.wpos as f64;
                if d_start == d_end && d_start.fract() == 0.0 {
                    // a whole-sample delay that holds: a copy
                    let start = (self.wpos as i64 - d_start as i64) as usize & mask;
                    let first = (self.ring_len - start).min(len);
                    row[..first].copy_from_slice(&ring[start..start + first]);
                    row[first..].copy_from_slice(&ring[..len - first]);
                } else {
                    // Read position t_i = base + i - d_i with d_i = d_start + step (i + 1),
                    // stepped in 32.32 fixed point: integer part and phase by shifts.
                    let step = (d_end - d_start) / len as f64;
                    const ONE: f64 = 4294967296.0;
                    let mut pos = ((base - d_start - step) * ONE).round() as i64;
                    let inc = ((1.0 - step) * ONE).round() as i64;
                    let taps = self.interp.taps;
                    let back = self.interp.half as i64 - 1;
                    for out in row.iter_mut() {
                        let m = pos >> 32;
                        let frac = pos as u32;
                        *out = if frac == 0 {
                            ring[(m as usize) & mask]
                        } else {
                            let start = ((m - back) as usize) & mask;
                            if start + taps <= self.ring_len {
                                self.interp.read_fixed(frac, &ring[start..start + taps])
                            } else {
                                // the window wraps (once per ring turn): gather it
                                for (j, v) in self.k.iter_mut().enumerate() {
                                    *v = ring[(start + j) & mask];
                                }
                                self.interp.read_fixed(frac, &self.k)
                            }
                        };
                        pos += inc;
                    }
                }
                // Air absorption (Distance on, or gliding): three bands as two
                // shelves around the mid gain, blended with the weight; at rest
                // while bypassed, so they start clean.
                if w == 0.0 {
                    self.shelf_z[k] = [[0.0; 2]; 2];
                } else {
                    let gb = band_gains(r).map(|g| 1.0 + (g - 1.0) * w);
                    self.mid[k] = gb[1] as f32;
                    self.shelf_c[k] = air_shelves(gb, self.rate);
                    for s in 0..2 {
                        let [b0, b1, b2, a1, a2] = self.shelf_c[k][s];
                        let [mut z1, mut z2] = self.shelf_z[k][s];
                        for v in row.iter_mut() {
                            let x = *v;
                            let out = b0 * x + z1;
                            z1 = b1 * x - a1 * out + z2;
                            z2 = b2 * x - a2 * out;
                            *v = out;
                        }
                        self.shelf_z[k][s] = [z1, z2];
                    }
                    let mg = self.mid[k];
                    for v in row.iter_mut() {
                        *v *= mg;
                    }
                }
                self.active[n_act] = k as u8;
                n_act += 1;
            }
            // Phase B, per scene channel: accumulate every active object's
            // tile with its gain ramped across the tile.
            for (i, r) in self.ramp.iter_mut().enumerate().take(len) {
                *r = (i + 1) as f32 / len as f32;
            }
            self.busy |= n_act > 0;
            probe::count(probe::count::OBJ_LIVE, n_act);
            // The pieces' plane for channel 0: added to the tile once it is
            // written (64 samples of one channel, still in the first cache level).
            let w_after = if pieced && self.piece_w != usize::MAX {
                Some(match lies {
                    Some((base, stride, at)) => unsafe { (base as *const f32).add(self.piece_w * stride + at) },
                    None => {
                        gather(self.piece_w, &mut w_tile, &self.pieces[..self.n_pieces]);
                        w_tile.as_ptr()
                    }
                })
            } else {
                None
            };
            // aarch64: the kernels sum this tile (a whole one, or one that is not: the last 32
            // samples of a 480-frame call), and the loop below has nothing left to do.
            #[cfg(target_arch = "aarch64")]
            let whole = scene.len() >= NCH;
            #[cfg(not(target_arch = "aarch64"))]
            let whole = false;
            let _ = moved;
            // Where this tile's channels are written: the caller's rows at `t0`, or the
            // tile-major copy's (64 channels x 64 samples in one stretch: four pages, where
            // the rows are a page or more apart each).
            let (dst, doff): (&[*mut f32], usize) = if tm.is_null() { (scene, t0) } else { (&tm_rows, t0 / TILE * NCH * TILE) };
            #[cfg(target_arch = "aarch64")]
            if whole {
                unsafe { self.tile_neon(dst, doff, plus, t0, n_act, moved, len) };
            }
            // The gains at the tile's start and end: turned ones when the turn is folded in.
            let (ga, gb) = if self.folded { (&self.turned, &self.new_turned) } else { (&self.gains, &self.new_gains) };
            for (c, &sp) in dst.iter().enumerate().take(if whole { 0 } else { NCH }) {
                let out = unsafe { std::slice::from_raw_parts_mut(sp.add(doff), len) };
                if len == TILE {
                    let mut acc = [0f32; TILE];
                    for &k in &self.active[..n_act] {
                        let k = k as usize;
                        let (g0, g1) = (ga[k][c], gb[k][c]);
                        if g0 == 0.0 && g1 == 0.0 {
                            continue;
                        }
                        let dg = g1 - g0;
                        let row: &[f32; TILE] = self.rows[k * TILE..(k + 1) * TILE].try_into().unwrap();
                        for i in 0..TILE {
                            acc[i] += row[i] * (g0 + dg * self.ramp[i]);
                        }
                    }
                    out.copy_from_slice(&acc);
                } else {
                    out.iter_mut().for_each(|v| *v = 0.0);
                    for &k in &self.active[..n_act] {
                        let k = k as usize;
                        let (g0, dg) = (ga[k][c], gb[k][c] - ga[k][c]);
                        for ((o, &y), &r) in out.iter_mut().zip(&self.rows[k * TILE..k * TILE + len]).zip(&self.ramp[..len]) {
                            *o += y * (g0 + dg * r);
                        }
                    }
                }
                if let Some(&p) = plus.get(c) {
                    for (o, &a) in out.iter_mut().zip(unsafe { std::slice::from_raw_parts(p.add(t0), len) }) {
                        *o += a;
                    }
                }
            }
            for &k in &self.active[..n_act] {
                self.gains[k as usize] = self.new_gains[k as usize];
            }
            while turned_now != 0 {
                let k = turned_now.trailing_zeros() as usize;
                turned_now &= turned_now - 1;
                self.turned[k] = self.new_turned[k];
            }
            if let Some(w) = w_after {
                let out = unsafe { std::slice::from_raw_parts_mut(dst[0].add(doff), len) };
                for (o, &a) in out.iter_mut().zip(unsafe { std::slice::from_raw_parts(w, len) }) {
                    *o += a;
                }
            }
            if !tm.is_null() {
                // The tile as it is, into the caller's rows; scanned on the way while it is
                // in the first cache level (`set_scan`).
                let scanned = !scan_bits.is_null();
                if scanned && n_act == 0 && plus.is_empty() && w_after.is_none() {
                    // Nothing plays: the tile is silence, and only a channel whose row does
                    // not hold silence already is written.
                    let mut left = !scan_skip;
                    while left != 0 {
                        let c = left.trailing_zeros() as usize;
                        left &= left - 1;
                        unsafe { ptr::write_bytes(scene[c].add(t0), 0, len) };
                    }
                } else if scanned && len == TILE {
                    // (a whole tile: its two granules' largest magnitudes, each a fixed 32 samples)
                    let g = t0 / SCAN_GRAN;
                    for (c, &sp) in scene.iter().enumerate().take(NCH) {
                        let tile: &[f32; TILE] = unsafe { &*tm_rows[c].add(doff).cast() };
                        let (lo, hi) = tile.split_at(SCAN_GRAN);
                        let lo: &[f32; SCAN_GRAN] = lo.try_into().unwrap();
                        let hi: &[f32; SCAN_GRAN] = hi.try_into().unwrap();
                        let (m0, m1) = (block::max_abs_bits(lo), block::max_abs_bits(hi));
                        let top = m0.max(m1);
                        if top != 0 {
                            unsafe {
                                *scan_bits.add(c * scan_words + (g >> 6)) |= ((m0 != 0) as u64) << (g & 63);
                                *scan_bits.add(c * scan_words + ((g + 1) >> 6)) |= ((m1 != 0) as u64) << ((g + 1) & 63);
                                *scan_max.add(c) = (*scan_max.add(c)).max(top);
                            }
                        } else if scan_skip >> c & 1 != 0 {
                            // (a silent tile of a channel whose row holds silence already)
                            continue;
                        }
                        unsafe { ptr::copy_nonoverlapping(tile.as_ptr(), sp.add(t0), TILE) };
                    }
                } else if scanned && len == SCAN_GRAN {
                    // (a call's last half tile, as a 480-frame call ends: one granule, a fixed 32 samples)
                    let g = t0 / SCAN_GRAN;
                    for (c, &sp) in scene.iter().enumerate().take(NCH) {
                        let tile: &[f32; SCAN_GRAN] = unsafe { &*tm_rows[c].add(doff).cast() };
                        let m = block::max_abs_bits(tile);
                        if m != 0 {
                            unsafe {
                                *scan_bits.add(c * scan_words + (g >> 6)) |= 1 << (g & 63);
                                *scan_max.add(c) = (*scan_max.add(c)).max(m);
                            }
                        } else if scan_skip >> c & 1 != 0 {
                            continue;
                        }
                        unsafe { ptr::copy_nonoverlapping(tile.as_ptr(), sp.add(t0), SCAN_GRAN) };
                    }
                } else {
                    for (c, &sp) in scene.iter().enumerate().take(NCH) {
                        let tile = unsafe { std::slice::from_raw_parts(tm_rows[c].add(doff), len) };
                        if scanned {
                            let mut top = 0u32;
                            let mut j = 0;
                            while j < len {
                                let l = SCAN_GRAN.min(len - j);
                                let m = block::max_abs_bits(&tile[j..j + l]);
                                if m != 0 {
                                    let g = (t0 + j) / SCAN_GRAN;
                                    unsafe { *scan_bits.add(c * scan_words + (g >> 6)) |= 1 << (g & 63) };
                                }
                                top = top.max(m);
                                j += l;
                            }
                            unsafe { *scan_max.add(c) = (*scan_max.add(c)).max(top) };
                            if top == 0 && scan_skip >> c & 1 != 0 {
                                continue;
                            }
                        }
                        unsafe { ptr::copy_nonoverlapping(tile.as_ptr(), sp.add(t0), len) };
                    }
                }
            }
            // The pieces: on by this tile.
            if pieced {
                let mut left = len;
                while left > 0 && self.piece_i < self.n_pieces {
                    let m = (self.pieces[self.piece_i].frames.saturating_sub(self.piece_at)).min(left);
                    left -= m;
                    self.piece_at += m;
                    if self.piece_at >= self.pieces[self.piece_i].frames {
                        self.piece_i += 1;
                        self.piece_at = 0;
                    }
                }
            }
            self.wpos = (self.wpos + len) & mask;
            t0 += len;
        }
        // The controls taken leave; the others are due that much sooner.
        if !self.sched.is_empty() {
            self.sched.drain(..taken);
            for c in &mut self.sched {
                c.at = c.at.saturating_sub(n);
            }
        }
        // The pieces played are done with (a call they did not fill ended in silence).
        if pieced && self.piece_i >= self.n_pieces {
            self.n_pieces = 0;
            self.piece_w = usize::MAX;
        }
        self.folded
    }
}

#[cfg(target_arch = "aarch64")]
impl Objects {
    /// Phase B of a tile on aarch64 (`neon`): the kernel's gains are laid out by channel,
    /// then the kernel runs per batch of active objects. A whole tile (`len == TILE`) has
    /// the kernel's own sums; one that is not has the portable loop's, to the bit
    /// (`neon::part`): a host whose calls are no whole number of tiles (480 frames, a 10 ms
    /// mix cycle, end in 32 samples) hears what it heard when those samples went through
    /// that loop, for a sixth of the cycles.
    ///
    /// # Safety
    /// `scene` holds NCH pointers valid for `len` samples from `oo`, as every `plus[c]` from `t0`.
    unsafe fn tile_neon(&mut self, scene: &[*mut f32], oo: usize, plus: &[*const f32], t0: usize, n_act: usize, moved: bool, len: usize) {
        use neon::BATCH;
        let act = &self.active[..n_act];
        let (ga, gb) = if self.folded { (&self.turned, &self.new_turned) } else { (&self.gains, &self.new_gains) };
        let fold = if self.folded { self.turned_for } else { 0 };
        // Nothing moved, the same objects and the same turn as the gains were laid out for: as they are.
        if moved || self.k_n != n_act || self.k_act[..n_act] != *act || self.k_fold != fold {
            for (b, batch) in act.chunks(BATCH).enumerate() {
                let base = b * NCH * BATCH;
                for (a, four) in batch.chunks(4).enumerate() {
                    // Up to four objects' rows; a missing one reads the first again and counts nothing.
                    let row = |j: usize, t: &[[f32; NCH]]| t[four[j.min(four.len() - 1)] as usize].as_ptr();
                    let g: [*const f32; 4] = std::array::from_fn(|j| row(j, ga));
                    let ng: [*const f32; 4] = std::array::from_fn(|j| row(j, gb));
                    unsafe { neon::turn_gains(g, ng, four.len(), self.k_g0.as_mut_ptr().add(base + 4 * a), self.k_dg.as_mut_ptr().add(base + 4 * a)) };
                }
            }
            self.k_act[..n_act].copy_from_slice(act);
            // After a tile with moving gains the start gains are stale.
            self.k_n = if moved { usize::MAX } else { n_act };
            self.k_fold = fold;
        }
        let mut pp = [ptr::null::<f32>(); NCH];
        for (q, &p) in pp.iter_mut().zip(plus) {
            *q = unsafe { p.add(t0) };
        }
        if len < TILE {
            let mut rows = [ptr::null::<f32>(); MAX_OBJECTS];
            for (r, &k) in rows.iter_mut().zip(act) {
                *r = unsafe { self.rows.as_ptr().add(k as usize * TILE) };
            }
            unsafe { neon::part(&rows[..n_act], self.k_g0.as_ptr(), self.k_dg.as_ptr(), &self.ramp, scene, oo, &pp[..plus.len()], len) };
            return;
        }
        if n_act == 0 {
            for (c, &sp) in scene.iter().enumerate().take(NCH) {
                unsafe {
                    if c < plus.len() {
                        ptr::copy_nonoverlapping(pp[c], sp.add(oo), TILE);
                    } else {
                        ptr::write_bytes(sp.add(oo), 0, TILE);
                    }
                }
            }
            return;
        }
        for (b, batch) in act.chunks(BATCH).enumerate() {
            let mut rows = [ptr::null::<f32>(); BATCH];
            for (r, &k) in rows.iter_mut().zip(batch) {
                *r = unsafe { self.rows.as_ptr().add(k as usize * TILE) };
            }
            // The first batch stores (and takes `plus` along), later ones add.
            let f = neon::KERNEL[moved as usize][if b > 0 { 1 } else if plus.is_empty() { 0 } else { 2 }][batch.len().div_ceil(4) - 1];
            let base = b * NCH * BATCH;
            unsafe { f(&rows[..batch.len()], self.k_g0.as_ptr().add(base), self.k_dg.as_ptr().add(base), &self.ramp, scene, oo, &pp[..plus.len()]) };
        }
    }
}

/// The scene's tile kernel for aarch64 (the Android port), written for the
/// phone's Cortex-A55: it runs in order and loads 8 bytes a cycle, so what
/// costs is every byte loaded, not the arithmetic. Four samples at a time,
/// every active object's four samples are loaded once and stay in registers
/// for all 64 channels; a channel loads its gains four at a time and
/// multiplies by element (one 128-bit load per 16 multiply-adds, where the
/// portable loop loads the object's samples again for every channel). Gains
/// that move across the tile take a second sum, `out = sum g0 x + ramp sum
/// dg x`, instead of a gain per sample. Multiply-adds go to independent
/// chains (the core waits 4 cycles for the sum it adds onto). Measured on
/// the phone at 192 kHz, 24 objects, 768 samples: 0.36 ms with gains at
/// rest, 0.57 ms moving, against 2.1 ms for the portable loop.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    use crate::kernel::TILE;
    use crate::sh::NCH;

    /// Objects whose samples are in registers at once (24 of the 32, the
    /// rest for the sums and the gains).
    pub const BATCH: usize = 24;

    /// Channels of a tile done together (`mix`).
    const CHANNELS: usize = 16;

    /// Floats of a gain table for `count` objects: `[batch][NCH][BATCH]`.
    pub fn gains_len(count: usize) -> usize {
        count.div_ceil(BATCH) * NCH * BATCH
    }

    pub type Kernel = unsafe fn(&[*const f32], *const f32, *const f32, &[f32; TILE], &[*mut f32], usize, &[*const f32]);

    /// Four objects' gain rows (`g`: at the tile's start, `ng`: at its end,
    /// NCH each) into the kernel's tables: `g0[c][0..4]` and `dg[c][0..4]`
    /// for every channel c (`BATCH` floats apart), turned from rows to
    /// columns four channels at a time in registers. Only the first `n`
    /// objects count: the others' slots are zero.
    ///
    /// # Safety
    /// Every row holds NCH floats; `g0` / `dg` hold `(NCH - 1) BATCH + 4`.
    pub unsafe fn turn_gains(g: [*const f32; 4], ng: [*const f32; 4], n: usize, g0: *mut f32, dg: *mut f32) {
        unsafe {
            let z = vdupq_n_f32(0.0);
            for c in (0..NCH).step_by(4) {
                let a: [float32x4_t; 4] = std::array::from_fn(|j| if j < n { vld1q_f32(g[j].add(c)) } else { z });
                let d: [float32x4_t; 4] = std::array::from_fn(|j| if j < n { vsubq_f32(vld1q_f32(ng[j].add(c)), a[j]) } else { z });
                for (v, out) in [(a, g0), (d, dg)] {
                    let (p, q) = (vtrn1q_f32(v[0], v[1]), vtrn2q_f32(v[0], v[1]));
                    let (r, s) = (vtrn1q_f32(v[2], v[3]), vtrn2q_f32(v[2], v[3]));
                    vst1q_f32(out.add(c * BATCH), vcombine_f32(vget_low_f32(p), vget_low_f32(r)));
                    vst1q_f32(out.add((c + 1) * BATCH), vcombine_f32(vget_low_f32(q), vget_low_f32(s)));
                    vst1q_f32(out.add((c + 2) * BATCH), vcombine_f32(vget_high_f32(p), vget_high_f32(r)));
                    vst1q_f32(out.add((c + 3) * BATCH), vcombine_f32(vget_high_f32(q), vget_high_f32(s)));
                }
            }
        }
    }

    /// One tile of every channel from one batch of objects: `rows[a]` (TILE
    /// samples each), gains `g0[c][a]` and their change over the tile
    /// `dg[c][a]` (`[NCH][BATCH]`, the slots up to 4 NV readable).
    /// RAMPED: `dg` counts. OUT: 0 stored, 1 added to what `outs` hold (a
    /// later batch), 2 stored with `plus[c]` (TILE samples each) added to the
    /// channels that have one.
    #[inline(always)]
    unsafe fn mix<const NV: usize, const RAMPED: bool, const OUT: u8>(rows: &[*const f32], g0: *const f32, dg: *const f32, ramp: &[f32; TILE], outs: &[*mut f32], oo: usize, plus: &[*const f32]) {
        unsafe {
            let z = vdupq_n_f32(0.0);
            // CHANNELS channels at a time through the tile: their gains,
            // outputs and `plus` (17 KB with the rows) stay in the
            // first-level cache (all 64 at once are 50 KB: every group of
            // four samples then fetched its lines again).
            for (cb, q) in (0..NCH / CHANNELS).flat_map(|cb| (0..TILE / 4).map(move |q| (cb * CHANNELS, q))) {
                let mut x = [z; BATCH];
                for (a, &p) in rows.iter().enumerate().take(4 * NV) {
                    x[a] = vld1q_f32(p.add(4 * q));
                }
                let r = vld1q_f32(ramp.as_ptr().add(4 * q));
                for c in cb..cb + CHANNELS {
                    let gp = g0.add(c * BATCH);
                    let o = outs[c].add(oo + 4 * q);
                    let mut y = if RAMPED {
                        let dp = dg.add(c * BATCH);
                        let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
                        for v in 0..NV {
                            let g = vld1q_f32(gp.add(4 * v));
                            let d = vld1q_f32(dp.add(4 * v));
                            a0 = vfmaq_laneq_f32::<0>(a0, x[4 * v], g);
                            b0 = vfmaq_laneq_f32::<0>(b0, x[4 * v], d);
                            a1 = vfmaq_laneq_f32::<1>(a1, x[4 * v + 1], g);
                            b1 = vfmaq_laneq_f32::<1>(b1, x[4 * v + 1], d);
                            a0 = vfmaq_laneq_f32::<2>(a0, x[4 * v + 2], g);
                            b0 = vfmaq_laneq_f32::<2>(b0, x[4 * v + 2], d);
                            a1 = vfmaq_laneq_f32::<3>(a1, x[4 * v + 3], g);
                            b1 = vfmaq_laneq_f32::<3>(b1, x[4 * v + 3], d);
                        }
                        vfmaq_f32(vaddq_f32(a0, a1), vaddq_f32(b0, b1), r)
                    } else {
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        for v in 0..NV {
                            let g = vld1q_f32(gp.add(4 * v));
                            a0 = vfmaq_laneq_f32::<0>(a0, x[4 * v], g);
                            a1 = vfmaq_laneq_f32::<1>(a1, x[4 * v + 1], g);
                            a2 = vfmaq_laneq_f32::<2>(a2, x[4 * v + 2], g);
                            a3 = vfmaq_laneq_f32::<3>(a3, x[4 * v + 3], g);
                        }
                        vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))
                    };
                    if OUT == 1 {
                        y = vaddq_f32(y, vld1q_f32(o));
                    } else if OUT == 2 && c < plus.len() {
                        y = vaddq_f32(y, vld1q_f32(plus[c].add(4 * q)));
                    }
                    vst1q_f32(o, y);
                }
            }
        }
    }

    unsafe fn k<const NV: usize, const RAMPED: bool, const OUT: u8>(rows: &[*const f32], g0: *const f32, dg: *const f32, ramp: &[f32; TILE], outs: &[*mut f32], oo: usize, plus: &[*const f32]) {
        unsafe { mix::<NV, RAMPED, OUT>(rows, g0, dg, ramp, outs, oo, plus) }
    }

    /// Objects whose samples are in registers at once in `part` (16 of the 32: two channels'
    /// sums and their gains take the others).
    const PART: usize = 16;

    /// One object's term of the portable sum onto `s`, for four samples: `s + x (g0 + ramp dg)`
    /// with the object's gains in lane L of `g` and `d`; two products and two sums, none of
    /// them fused, as the portable loop has them.
    #[inline(always)]
    unsafe fn term<const L: i32>(s: float32x4_t, x: float32x4_t, r: float32x4_t, g: float32x4_t, d: float32x4_t) -> float32x4_t {
        unsafe { vaddq_f32(s, vmulq_f32(x, vaddq_f32(vdupq_laneq_f32::<L>(g), vmulq_laneq_f32::<L>(r, d)))) }
    }

    /// A tile that is not whole (`len < TILE` samples) of every channel from all the active
    /// objects, with the portable loop's arithmetic to the bit: per sample
    /// `o = 0; o += x_a (g0_a + dg_a ramp)` for every object in turn, then `+= plus[c]`.
    /// `rows[a]`: the objects' tiles in their order; `g0` / `dg`: the tables of `turn_gains`
    /// (`[batch][NCH][BATCH]`, object a in batch a / BATCH); `plus[c]`: at the tile.
    ///
    /// Laid out as `mix`: four samples of up to `PART` objects are loaded once for a block
    /// of channels and stay in registers; a channel loads its gains four objects at a time.
    /// Two channels are summed side by side: each sum waits for the one before it (the
    /// order is the portable loop's), and the core, which runs in order, has the other
    /// channel's to do meanwhile. Samples past the last four go one at a time.
    ///
    /// # Safety
    /// Every row holds TILE floats; the tables as `turn_gains` wrote them for these objects;
    /// `outs[c]` (NCH of them) valid for `len` samples from `oo`, `plus[c]` for `len`.
    pub unsafe fn part(rows: &[*const f32], g0: *const f32, dg: *const f32, ramp: &[f32; TILE], outs: &[*mut f32], oo: usize, plus: &[*const f32], len: usize) {
        unsafe {
            let z = vdupq_n_f32(0.0);
            let n = rows.len();
            let quads = len / 4;
            // (object a's gains for channel c: `g0[at(a) + c BATCH]`)
            let at = |a: usize| a / BATCH * NCH * BATCH + a % BATCH;
            // Passes of up to PART objects that share a batch of the tables; the first stores,
            // the others add onto what is stored, the last takes `plus` along.
            let mut a0 = 0;
            loop {
                let m = (n - a0).min(PART).min(BATCH - a0 % BATCH);
                let (first, last) = (a0 == 0, a0 + m >= n);
                let (gt, dt) = (g0.add(at(a0)), dg.add(at(a0)));
                for (cb, q) in (0..NCH / CHANNELS).flat_map(|cb| (0..quads).map(move |q| (cb * CHANNELS, q))) {
                    let mut x = [z; PART];
                    for (v, &p) in x.iter_mut().zip(&rows[a0..a0 + m]) {
                        *v = vld1q_f32(p.add(4 * q));
                    }
                    let r = vld1q_f32(ramp.as_ptr().add(4 * q));
                    for c in (cb..cb + CHANNELS).step_by(2) {
                        let (o0, o1) = (outs[c].add(oo + 4 * q), outs[c + 1].add(oo + 4 * q));
                        let (gp0, dp0, gp1, dp1) = (gt.add(c * BATCH), dt.add(c * BATCH), gt.add((c + 1) * BATCH), dt.add((c + 1) * BATCH));
                        let (mut s0, mut s1) = if first { (z, z) } else { (vld1q_f32(o0), vld1q_f32(o1)) };
                        let mut a = 0;
                        while a + 4 <= m {
                            let (ga, da, gb, db) = (vld1q_f32(gp0.add(a)), vld1q_f32(dp0.add(a)), vld1q_f32(gp1.add(a)), vld1q_f32(dp1.add(a)));
                            s0 = term::<0>(s0, x[a], r, ga, da);
                            s1 = term::<0>(s1, x[a], r, gb, db);
                            s0 = term::<1>(s0, x[a + 1], r, ga, da);
                            s1 = term::<1>(s1, x[a + 1], r, gb, db);
                            s0 = term::<2>(s0, x[a + 2], r, ga, da);
                            s1 = term::<2>(s1, x[a + 2], r, gb, db);
                            s0 = term::<3>(s0, x[a + 3], r, ga, da);
                            s1 = term::<3>(s1, x[a + 3], r, gb, db);
                            a += 4;
                        }
                        if a < m {
                            // (one to three objects left: their slots' vector is readable whole)
                            let (ga, da, gb, db) = (vld1q_f32(gp0.add(a)), vld1q_f32(dp0.add(a)), vld1q_f32(gp1.add(a)), vld1q_f32(dp1.add(a)));
                            s0 = term::<0>(s0, x[a], r, ga, da);
                            s1 = term::<0>(s1, x[a], r, gb, db);
                            if a + 1 < m {
                                s0 = term::<1>(s0, x[a + 1], r, ga, da);
                                s1 = term::<1>(s1, x[a + 1], r, gb, db);
                            }
                            if a + 2 < m {
                                s0 = term::<2>(s0, x[a + 2], r, ga, da);
                                s1 = term::<2>(s1, x[a + 2], r, gb, db);
                            }
                        }
                        if last {
                            if c < plus.len() {
                                s0 = vaddq_f32(s0, vld1q_f32(plus[c].add(4 * q)));
                            }
                            if c + 1 < plus.len() {
                                s1 = vaddq_f32(s1, vld1q_f32(plus[c + 1].add(4 * q)));
                            }
                        }
                        vst1q_f32(o0, s0);
                        vst1q_f32(o1, s1);
                    }
                }
                // The samples past the last four: the portable loop's own statements.
                for i in 4 * quads..len {
                    let r = ramp[i];
                    for (c, &o) in outs.iter().enumerate().take(NCH) {
                        let o = o.add(oo + i);
                        let mut s = if first { 0.0 } else { *o };
                        for (j, &p) in rows[a0..a0 + m].iter().enumerate() {
                            s += *p.add(i) * (*gt.add(c * BATCH + j) + *dt.add(c * BATCH + j) * r);
                        }
                        if last && c < plus.len() {
                            s += *plus[c].add(i);
                        }
                        *o = s;
                    }
                }
                a0 += m;
                if a0 >= n {
                    break;
                }
            }
        }
    }

    macro_rules! by_count {
        ($r:literal, $o:literal) => {
            [k::<1, $r, $o>, k::<2, $r, $o>, k::<3, $r, $o>, k::<4, $r, $o>, k::<5, $r, $o>, k::<6, $r, $o>]
        };
    }

    /// `[gains move][OUT][gain vectors - 1]`: precompiled, as the fused
    /// passes' variants are.
    pub static KERNEL: [[[Kernel; 6]; 3]; 2] =
        [[by_count!(false, 0), by_count!(false, 1), by_count!(false, 2)], [by_count!(true, 0), by_count!(true, 1), by_count!(true, 2)]];
}

/// Six control values read in one go.
struct ArrayVec6([f64; 6]);

impl FromIterator<f64> for ArrayVec6 {
    fn from_iter<I: IntoIterator<Item = f64>>(it: I) -> Self {
        let mut a = [0.0; 6];
        for (d, v) in a.iter_mut().zip(it) {
            *d = v;
        }
        ArrayVec6(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sh_fast_matches_the_reference() {
        let f = ShFast::new();
        let mut out = [0f32; NCH];
        let mut worst = 0.0f64;
        for &(az, el) in &[(0.0, 0.0), (37.0, 12.0), (-81.0, -44.0), (180.0, 89.0), (123.0, -90.0), (-5.0, 60.0)] {
            f.eval(f64::to_radians(az), f64::to_radians(el), &mut out);
            let r = crate::sh::sh(az, el);
            for c in 0..NCH {
                worst = worst.max((out[c] as f64 - r[c]).abs());
            }
        }
        assert!(worst < 1e-6, "{worst}");
    }

    #[test]
    fn sh_from_sines_and_cosines_matches_the_angles() {
        let f = ShFast::new();
        let (mut a, mut b) = ([0f32; NCH], [0f32; NCH]);
        for &(x, y, z) in &[(0.3f64, 0.2f64, -1.0f64), (-2.0, 0.0, 0.5), (0.0, 1.0, 0.0), (0.0, -3.0, 1e-9), (1e-3, 2e-3, -3e-3)] {
            let r = (x * x + y * y + z * z).sqrt();
            f.eval((-x).atan2(-z), y.atan2(x.hypot(z)), &mut a);
            let rho = (x * x + z * z).sqrt();
            let (ca, sa) = if rho > 1e-12 * r { (-z / rho, -x / rho) } else { (1.0, 0.0) };
            f.eval_trig(y / r, rho / r, ca, sa, &mut b);
            for c in 0..NCH {
                assert!((a[c] - b[c]).abs() < 2e-6, "({x}, {y}, {z}) channel {c}: {} vs {}", a[c], b[c]);
            }
            // The rolling form, scaled: the same row times the gain.
            f.eval_scaled(y / r, rho / r, ca, sa, 0.7, &mut b);
            for c in 0..NCH {
                assert!((0.7 * a[c] - b[c]).abs() < 2e-6, "scaled, ({x}, {y}, {z}) channel {c}: {} vs {}", 0.7 * a[c], b[c]);
            }
        }
    }

    /// The plan: error <= -90 dB below 20 kHz at every rate, for any fraction.
    #[test]
    fn interpolator_meets_its_target_at_every_rate() {
        for rate in [44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0] {
            let ip = Interp::new(rate);
            // an independent, finer grid than the design's own check
            let mut k = vec![0f32; ip.taps];
            let mut worst = 0.0f64;
            for q in 0..200 {
                let mu = (q as f64 + 0.5) / 200.0;
                ip.taps_at(mu, &mut k);
                for f in (1..=100).map(|i| BAND_HZ * i as f64 / 100.0) {
                    let w = 2.0 * PI * f / rate;
                    let (mut re, mut im) = (0.0, 0.0);
                    for (j, &h) in k.iter().enumerate() {
                        let ph = w * (j as f64 - (ip.half as f64 - 1.0) - mu);
                        re += h as f64 * ph.cos();
                        im += h as f64 * ph.sin();
                    }
                    worst = worst.max(((re - 1.0).powi(2) + im * im).sqrt());
                }
            }
            let db = 20.0 * worst.log10();
            eprintln!("interpolator at {rate} Hz: {} taps (latency {}), worst error below 20 kHz {db:.1} dB", ip.taps, ip.half);
            assert!(db <= INTERP_DB, "{rate}: {db} dB");
        }
    }

    #[test]
    fn air_absorption_matches_iso_9613() {
        // ISO 9613-2 Table 2 (from ISO 9613-1), 20 C, 70 % RH, dB/km (rounded to
        // 0.1), computed at the exact octave midband frequencies 1000 x 10^(3k/10)
        for (f, want) in [(501.19, 2.8), (1000.0, 5.0), (1995.26, 9.0), (3981.07, 22.9), (7943.28, 76.6)] {
            let got = air_absorption(f, 70.0) * 1000.0;
            assert!((got - want).abs() <= 0.05 + 0.01 * want, "{f} Hz: {got:.2} dB/km, table {want}");
        }
        eprintln!("at 50 % RH (used): 1 kHz {:.2}, 4 kHz {:.2}, 12.65 kHz {:.1} dB/km",
            air_absorption_db_per_m(1000.0) * 1e3, air_absorption_db_per_m(4000.0) * 1e3, air_absorption_db_per_m(12650.0) * 1e3);
    }

    /// Drives `Objects` directly: controls, 64 inputs, the scene.
    struct Rig {
        o: Objects,
        ctrl: Vec<f32>,
        ins: Vec<Vec<f32>>,
        scene: Vec<Vec<f32>>,
    }

    impl Rig {
        fn new() -> Rig {
            Rig::with(100.0)
        }

        /// A rig whose delay rings reach `max_distance` (m).
        fn with(max_distance: f64) -> Rig {
            let mut ctrl = vec![0f32; MAX_OBJECTS * CONTROLS];
            for k in 0..MAX_OBJECTS {
                ctrl[k * CONTROLS + 3] = 1.0; // gain
            }
            Rig { o: Objects::new(48000.0, max_distance, 1.0), ctrl, ins: vec![vec![0.0; 1024]; MAX_OBJECTS], scene: vec![vec![0.0; 1024]; NCH] }
        }

        /// Object k: position, gain, ramp (ms), distance; commits.
        fn set(&mut self, k: usize, pos: [f32; 3], gain: f32, ramp_ms: f32, distance: bool) {
            let c = &mut self.ctrl[k * CONTROLS..(k + 1) * CONTROLS];
            c[..3].copy_from_slice(&pos);
            c[3] = gain;
            c[4] = ramp_ms;
            c[5] = if distance { 1.0 } else { 0.0 };
            c[6] += 1.0;
        }

        /// Runs `n` samples (<= 1024) with object 0 playing `x`; returns the scene.
        fn run(&mut self, x: &[f32]) -> Vec<Vec<f32>> {
            let n = x.len();
            self.ins[0][..n].copy_from_slice(x);
            let ptrs: Vec<*mut f32> = self.ctrl.iter_mut().map(|v| v as *mut f32).collect();
            unsafe { self.o.read_controls(&ptrs) };
            let ins: Vec<*const f32> = self.ins.iter().map(|v| v.as_ptr()).collect();
            let sc: Vec<*mut f32> = self.scene.iter_mut().map(|v| v.as_mut_ptr()).collect();
            unsafe { self.o.encode(&ins, &sc, n) };
            self.scene.iter().map(|v| v[..n].to_vec()).collect()
        }

        fn silence(&mut self, samples: usize) {
            let z = vec![0f32; 1024];
            let mut left = samples;
            while left > 0 {
                let n = left.min(1024);
                self.run(&z[..n]);
                left -= n;
            }
        }
    }

    fn sn3d(az: f64, el: f64) -> [f64; NCH] {
        crate::sh::sh(az, el)
    }

    /// A test signal without zeros.
    fn ramp_signal(n: usize) -> Vec<f32> {
        (0..n).map(|k| ((k * 37 + 11) % 101) as f32 / 101.0 - 0.5).collect()
    }

    /// Runs objects through `encode` in 1024-sample calls: object k plays
    /// `input(k, sample)`; returns W (ACN 0) of every call.
    fn drive(o: &mut Objects, ctrl: &mut [f32], calls: usize, input: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut ins = vec![vec![0f32; 1024]; MAX_OBJECTS];
        let mut scene = vec![vec![0f32; 1024]; NCH];
        let mut w = Vec::with_capacity(calls * 1024);
        for call in 0..calls {
            for (k, buf) in ins.iter_mut().enumerate() {
                for (i, v) in buf.iter_mut().enumerate() {
                    *v = input(k, call * 1024 + i);
                }
            }
            let ptrs: Vec<*mut f32> = ctrl.iter_mut().map(|v| v as *mut f32).collect();
            unsafe { o.read_controls(&ptrs) };
            let ip: Vec<*const f32> = ins.iter().map(|v| v.as_ptr()).collect();
            let sp: Vec<*mut f32> = scene.iter_mut().map(|v| v.as_mut_ptr()).collect();
            unsafe { o.encode(&ip, &sp, 1024) };
            w.extend_from_slice(&scene[0]);
        }
        w
    }

    #[test]
    fn skipping_a_silent_object_waits_for_its_shelves() {
        // 192 kHz, r_min 100 m, an object at 100 m with Distance on: a 100 Hz
        // sine, then silence. When the object is skipped its output must
        // already be gone, not cut off (a step).
        let rate = 192000.0;
        let mut o = Objects::new(rate, 150.0, 100.0);
        let mut ctrl = vec![0f32; MAX_OBJECTS * CONTROLS];
        ctrl[..CONTROLS].copy_from_slice(&[0.0, 0.0, -100.0, 1.0, 0.0, 1.0, 1.0]);
        let on = (rate * 0.5) as usize;
        let w = drive(&mut o, &mut ctrl, (rate * 1.5 / 1024.0) as usize, |k, i| {
            if k == 0 && i < on { 0.5 * (2.0 * PI * 100.0 * i as f64 / rate).sin() as f32 } else { 0.0 }
        });
        let peak = w.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let last = w.iter().rposition(|&v| v != 0.0).expect("the object played");
        assert!(last + 1 < w.len(), "the object was never skipped");
        let step = 20.0 * (w[last].abs() / peak).log10();
        assert!(step < -90.0, "cut off at {step:.1} dB re the peak (sample {last})");
    }

    #[test]
    fn silent_and_still_objects_cost_no_direction_gains() {
        // 4 busy objects and 60 silent ones: per tile only busy ones that
        // move get their SH row computed.
        let mut o = Objects::new(48000.0, 10.0, 1.0);
        let mut ctrl = vec![0f32; MAX_OBJECTS * CONTROLS];
        for k in 0..MAX_OBJECTS {
            ctrl[k * CONTROLS..(k + 1) * CONTROLS].copy_from_slice(&[(k as f32) - 30.0, 1.0, -2.0, 1.0, 0.0, 0.0, 1.0]);
        }
        let busy = |k: usize, i: usize| if k < 4 { ((i % 7) as f32 - 3.0) * 0.01 } else { 0.0 };
        drive(&mut o, &mut ctrl, 4, busy);
        let before = o.sh_evals;
        drive(&mut o, &mut ctrl, 4, busy);
        assert_eq!(o.sh_evals - before, 0, "objects at rest: no SH rows in 4 calls");
        // Objects 0 and 1 move for 4 calls (a 4096-sample ramp): theirs alone, every tile.
        for k in 0..2 {
            ctrl[k * CONTROLS] += 1.0;
            ctrl[k * CONTROLS + 4] = 4096.0 * 1000.0 / 48000.0;
            ctrl[k * CONTROLS + 6] += 1.0;
        }
        let before = o.sh_evals;
        drive(&mut o, &mut ctrl, 4, busy);
        assert_eq!(o.sh_evals - before, 2 * 4 * (1024 / TILE as u64), "SH rows of the moving objects in 4 calls");
        let before = o.sh_evals;
        drive(&mut o, &mut ctrl, 4, busy);
        assert_eq!(o.sh_evals - before, 0, "at rest again");
    }

    /// Whole tiles (aarch64: the tile kernel) against the sum they stand
    /// for, computed here in double precision from the encoder's own rows
    /// and gains: objects at rest, objects moving, more objects than one
    /// batch of the kernel holds, and channels added in (`encode_plus`).
    #[test]
    fn a_whole_tile_is_the_sum_of_the_objects_rows_times_their_gains() {
        for (n_obj, plus_n) in [(3usize, 0usize), (11, 0), (24, 64), (40, 9)] {
            let mut o = Objects::new(48000.0, 10.0, 1.0);
            let place = |o: &mut Objects, commit: f32, shift: f64, ramp_ms: f64| {
                for k in 0..n_obj {
                    let a = 0.3 * k as f64 + shift;
                    o.commit_values(k, commit, [2.0 * a.sin(), 0.4 * (k % 5) as f64 - 0.8, -2.0 * a.cos(), 0.4 + 0.02 * k as f64, ramp_ms, 0.0]);
                }
                o.commits_done();
            };
            place(&mut o, 1.0, 0.0, 0.0);
            let mut seed = 77u32;
            let mut noise = |v: &mut [f32]| {
                for s in v.iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *s = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
                }
            };
            let mut x = vec![vec![0.0f32; TILE]; n_obj];
            let mut plus = vec![vec![0.0f32; TILE]; plus_n];
            let mut scene = vec![vec![0.0f32; TILE]; NCH];
            for tile in 0..40 {
                x.iter_mut().for_each(|c| noise(c));
                plus.iter_mut().for_each(|c| noise(c));
                if tile == 20 {
                    // Every object moves for the next 12 tiles.
                    place(&mut o, 2.0, 0.4, 12.0 * TILE as f64 * 1000.0 / 48000.0);
                }
                let before = o.gains.clone();
                let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
                let sc: Vec<*mut f32> = scene.iter_mut().map(|v| v.as_mut_ptr()).collect();
                let pl: Vec<*const f32> = plus.iter().map(|v| v.as_ptr()).collect();
                unsafe { o.encode_plus(&ins, &sc, &pl, TILE) };
                // After the tile `gains` are its end gains; `rows` its delayed inputs.
                let moving = (0..n_obj).any(|k| before[k] != o.gains[k]);
                // A new encoder's first tile fades in from gains of zero.
                assert_eq!(moving, tile == 0 || (20..32).contains(&tile), "tile {tile}: the gains move at the start and during the ramp only");
                for c in 0..NCH {
                    for t in 0..TILE {
                        let r = (t + 1) as f64 / TILE as f64;
                        let mut want = plus.get(c).map_or(0.0, |p| p[t] as f64);
                        for k in 0..n_obj {
                            let g0 = before[k][c] as f64;
                            want += o.rows[k * TILE + t] as f64 * (g0 + (o.gains[k][c] as f64 - g0) * r);
                        }
                        let got = scene[c][t] as f64;
                        assert!((got - want).abs() < 2e-6 * (1.0 + want.abs()), "{n_obj} objects, tile {tile}, channel {c}, sample {t}: {got} vs {want}");
                    }
                }
            }
        }
    }

    /// A tile that is not whole (the last 32 samples of a 480-frame call, and lengths that
    /// are no multiple of four) is the portable loop's sum to the bit on every target: per
    /// sample 0, then `row (g0 + dg ramp)` of every active object in turn, a product and a
    /// sum each, then the channel added in (on aarch64 `neon::part` writes it).
    #[test]
    fn a_tile_that_is_not_whole_is_the_portable_sum() {
        for (n_obj, plus_n, len) in [(3usize, 0usize, 32usize), (11, 0, 32), (16, 0, 32), (17, 0, 32), (24, 64, 32), (27, 3, 30), (40, 9, 33), (1, 0, 7), (5, 64, 61), (64, 0, 32)] {
            let mut o = Objects::new(48000.0, 10.0, 1.0);
            let place = |o: &mut Objects, commit: f32, shift: f64, ramp_ms: f64| {
                for k in 0..n_obj {
                    let a = 0.3 * k as f64 + shift;
                    o.commit_values(k, commit, [2.0 * a.sin(), 0.4 * (k % 5) as f64 - 0.8, -2.0 * a.cos(), 0.4 + 0.02 * k as f64, ramp_ms, 0.0]);
                }
                o.commits_done();
            };
            place(&mut o, 1.0, 0.0, 0.0);
            let mut seed = 91u32;
            let mut noise = |v: &mut [f32]| {
                for s in v.iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *s = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
                }
            };
            let mut x = vec![vec![0.0f32; TILE]; n_obj];
            let mut plus = vec![vec![0.0f32; TILE]; plus_n];
            let mut scene = vec![vec![0.0f32; TILE]; NCH];
            let mut moved = 0;
            for call in 0..40 {
                x.iter_mut().for_each(|c| noise(c));
                plus.iter_mut().for_each(|c| noise(c));
                if call == 20 {
                    // Every object moves for the calls that follow.
                    place(&mut o, 2.0, 0.4, 12.0 * TILE as f64 * 1000.0 / 48000.0);
                }
                let before = o.gains.clone();
                let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
                let sc: Vec<*mut f32> = scene.iter_mut().map(|v| v.as_mut_ptr()).collect();
                let pl: Vec<*const f32> = plus.iter().map(|v| v.as_ptr()).collect();
                unsafe { o.encode_plus(&ins, &sc, &pl, len) };
                moved += (0..n_obj).any(|k| before[k] != o.gains[k]) as usize;
                for c in 0..NCH {
                    for t in 0..len {
                        let r = (t + 1) as f32 / len as f32;
                        let mut want = 0.0f32;
                        for k in 0..n_obj {
                            let (g0, dg) = (before[k][c], o.gains[k][c] - before[k][c]);
                            want += o.rows[k * TILE + t] * (g0 + dg * r);
                        }
                        if let Some(p) = plus.get(c) {
                            want += p[t];
                        }
                        assert_eq!(scene[c][t].to_bits(), want.to_bits(), "{n_obj} objects, {len} samples, call {call}, channel {c}, sample {t}: {} vs {want}", scene[c][t]);
                    }
                }
            }
            assert!(moved > 12, "{n_obj} objects, {len} samples: the gains moved in {moved} calls");
        }
    }

    /// A turn at rest is folded into the gains: the scene comes out as the
    /// unturned scene rotated, whole tiles and partial ones; with channels
    /// added in, a turn that moves or an object in motion it is not folded.
    #[test]
    fn a_turn_at_rest_is_folded_into_the_gains() {
        use crate::rotation::{self, COEFFS, Turn};
        let (mut m0, mut m1) = ([0.0; COEFFS], [0.0; COEFFS]);
        rotation::matrix(&rotation::from_vector([0.3, -0.5, 0.8]), &mut m0);
        rotation::matrix(&rotation::from_vector([0.35, -0.5, 0.7]), &mut m1);
        let mut turn = Turn::new();
        turn.set(&m0, &m0);
        let n_obj = 7;
        let mk = || Objects::new(48000.0, 10.0, 1.0);
        let (mut a, mut b) = (mk(), mk());
        let place = |o: &mut Objects, commit: f32, shift: f64, ramp_ms: f64| {
            for k in 0..n_obj {
                let az = 0.9 * k as f64 + shift;
                o.commit_values(k, commit, [2.0 * az.sin(), 0.3 * k as f64 - 0.9, -2.0 * az.cos(), 0.6, ramp_ms, 0.0]);
            }
            o.commits_done();
        };
        place(&mut a, 1.0, 0.0, 0.0);
        place(&mut b, 1.0, 0.0, 0.0);
        const N: usize = 1024;
        let mut seed = 5u32;
        let mut x = vec![vec![0.0f32; N]; n_obj];
        let mut extra = vec![0.0f32; N];
        let (mut ya, mut yb) = (vec![0.0f32; NCH * N], vec![0.0f32; NCH * N]);
        // (call length, channels added in, the turn moves, a commit with a ramp before it, folded)
        let calls = [
            (1024usize, false, false, false, true),
            (700, false, false, false, true),
            (64, true, false, false, false),
            (1000, false, false, false, true),
            (512, false, true, false, false),
            (300, false, false, false, true),
            (640, false, false, true, false),
            (640, false, false, false, false),
            (640, false, false, false, true),
        ];
        for (call, &(n, added, moves, commit, want)) in calls.iter().enumerate() {
            for c in x.iter_mut().chain([&mut extra]) {
                for v in c.iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
                }
            }
            if commit {
                // A ramp of 1000 samples: in motion through this call and the next.
                place(&mut a, 2.0, 0.2, 1000.0 * 1000.0 / 48000.0);
                place(&mut b, 2.0, 0.2, 1000.0 * 1000.0 / 48000.0);
            }
            if moves {
                turn.set(&m0, &m1);
            } else if call > 0 && calls[call - 1].2 {
                turn.set(&m1, &m1);
            }
            let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
            let plus: Vec<*const f32> = if added { vec![extra.as_ptr()] } else { Vec::new() };
            let (sa, sb): (Vec<*mut f32>, Vec<*mut f32>) = ((0..NCH).map(|c| ya[c * N..].as_mut_ptr()).collect(), (0..NCH).map(|c| yb[c * N..].as_mut_ptr()).collect());
            let folded = unsafe { a.encode_turned(&ins, &sa, &plus, Some(&turn), n) };
            assert_eq!(folded, want, "call {call}");
            if !folded {
                rotation::rotate_scene(&turn, 7, &mut ya, N, n);
            }
            // The reference: never folded, always rotated.
            unsafe { b.encode_plus(&ins, &sb, &plus, n) };
            rotation::rotate_scene(&turn, 7, &mut yb, N, n);
            for c in 0..NCH {
                for t in 0..n {
                    let (p, q) = (ya[c * N + t], yb[c * N + t]);
                    assert!((p - q).abs() <= 3e-6 * (1.0 + q.abs()), "call {call}, channel {c}, sample {t}: {p} vs {q}");
                }
            }
        }
    }

    /// An object at rest renders as it did when its gains were computed
    /// every tile (bit for bit): a second encoder is committed anew before
    /// every call, with a ramp of one tile to where it already is.
    #[test]
    fn settled_objects_render_what_evaluated_ones_do() {
        let mk = || Objects::new(48000.0, 10.0, 1.0);
        let (mut a, mut b) = (mk(), mk());
        let place = |o: &mut Objects, commit: f32| {
            for k in 0..6 {
                o.commit_values(k, commit, [k as f64 - 2.5, 0.3 * k as f64, -1.0 - k as f64, 0.5 + 0.1 * k as f64, 0.0, (k % 2) as f64]);
            }
            o.commits_done();
        };
        place(&mut a, 1.0);
        place(&mut b, 1.0);
        let mut seed = 9u32;
        let mut x = vec![vec![0.0f32; 1024]; 6];
        let (mut ya, mut yb) = (vec![vec![0.0f32; 1024]; NCH], vec![vec![0.0f32; 1024]; NCH]);
        for call in 0..12 {
            for c in x.iter_mut() {
                for v in c.iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
                }
            }
            let n = [1024, 700, 64, 1000][call % 4];
            if call >= 4 {
                place(&mut b, 2.0 + call as f32);
            }
            let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
            let (sa, sb): (Vec<*mut f32>, Vec<*mut f32>) = (ya.iter_mut().map(|v| v.as_mut_ptr()).collect(), yb.iter_mut().map(|v| v.as_mut_ptr()).collect());
            unsafe {
                a.encode(&ins, &sa, n);
                b.encode(&ins, &sb, n);
            }
            if call >= 6 {
                for c in 0..NCH {
                    for t in 0..n {
                        // The tile kernel of aarch64 sums in another order with moving gains.
                        let (p, q) = (ya[c][t], yb[c][t]);
                        if cfg!(target_arch = "aarch64") {
                            assert!((p - q).abs() <= 1e-6 * (1.0 + p.abs()), "call {call}, channel {c}, sample {t}: {p} vs {q}");
                        } else {
                            assert_eq!(p.to_bits(), q.to_bits(), "call {call}, channel {c}, sample {t}");
                        }
                    }
                }
            }
        }
        assert!(a.sh_evals < b.sh_evals / 4, "the settled encoder computes few SH rows: {} vs {}", a.sh_evals, b.sh_evals);
    }

    /// |H| of a biquad (b0, b1, b2, a1, a2) at `f` Hz.
    fn biquad_mag(c: &[f32; 5], f: f64, rate: f64) -> f64 {
        let w = 2.0 * PI * f / rate;
        let z1 = (w.cos(), -w.sin());
        let z2 = ((2.0 * w).cos(), -(2.0 * w).sin());
        let [b0, b1, b2, a1, a2] = c.map(|x| x as f64);
        let num = (b0 + b1 * z1.0 + b2 * z2.0, b1 * z1.1 + b2 * z2.1);
        let den = (1.0 + a1 * z1.0 + a2 * z2.0, a1 * z1.1 + a2 * z2.1);
        (num.0.hypot(num.1)) / (den.0.hypot(den.1))
    }

    #[test]
    fn far_air_filters_follow_the_band_gains() {
        // 200 m to 1 km: the low and mid band centres within 2 dB of the band
        // gains; the high band within 2 dB as far as a shelf reaches, and
        // beyond that deeply cut (a SHELF_MAX_DB shelf centred at 8 kHz has
        // reached within 8 dB of its depth at 12.65 kHz), never deeper than
        // its band.
        for rate in [48000.0, 192000.0] {
            for r in [200.0, 300.0, 500.0, 1000.0] {
                let gb = band_gains(r);
                let [lo, hi] = air_shelves(gb, rate);
                let mid_db = 20.0 * gb[1].log10();
                for (b, &f) in BAND_CENTRES.iter().enumerate() {
                    let got = 20.0 * (gb[1] * biquad_mag(&lo, f, rate) * biquad_mag(&hi, f, rate)).log10();
                    let want = 20.0 * gb[b].log10();
                    if b < 2 || want - mid_db >= -SHELF_MAX_DB {
                        assert!((got - want).abs() < 2.0, "{r} m, {f} Hz at {rate}: {got:.1} dB, band {want:.1} dB");
                    } else {
                        assert!(got - mid_db < -(SHELF_MAX_DB - 8.0) && got > want - 2.0, "{r} m, {f} Hz at {rate}: {got:.1} dB, mid {mid_db:.1} dB, band {want:.1} dB");
                    }
                }
            }
        }
    }

    /// W at each tile's end of 1024-sample calls of DC, after `prepare`.
    fn w_per_tile(r: &mut Rig, calls: usize) -> Vec<f32> {
        (0..calls).flat_map(|_| r.run(&[0.5f32; 1024])[0].iter().step_by(TILE).copied().collect::<Vec<_>>()).collect()
    }

    /// The largest change from one tile's end to the next, over the whole change.
    fn largest_step(w: &[f32]) -> f32 {
        let total = (w[0] - w[w.len() - 1]).abs();
        w.windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0, f32::max) / total
    }

    #[test]
    fn switching_distance_on_glides_the_level() {
        // 100 m away: Distance on turns it down by 40 dB. A switch glides
        // (over at least 50 ms, as the delay does), it does not jump.
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -100.0], 1.0, 0.0, false);
        // DC long enough that the ring holds it as far back as 100 m reaches.
        for _ in 0..16 {
            r.run(&[0.5f32; 1024]);
        }
        r.set(0, [0.0, 0.0, -100.0], 1.0, 0.0, true);
        let w = w_per_tile(&mut r, 8);
        assert!(w[w.len() - 1].abs() < 0.02 * w[0].abs(), "Distance on: {} -> {}", w[0], w[w.len() - 1]);
        assert!(largest_step(&w) < 0.1, "a jump of {:.0}% of the change in one tile", 100.0 * largest_step(&w));
    }

    #[test]
    fn switching_distance_off_glides_the_level() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -100.0], 1.0, 0.0, true);
        // DC long enough that the 100 m delay reads it, not the silence before.
        for _ in 0..24 {
            r.run(&[0.5f32; 1024]);
        }
        r.set(0, [0.0, 0.0, -100.0], 1.0, 0.0, false);
        let w = w_per_tile(&mut r, 8);
        assert!(w[0].abs() < 0.02 * w[w.len() - 1].abs(), "Distance off: {} -> {}", w[0], w[w.len() - 1]);
        assert!(largest_step(&w) < 0.1, "a jump of {:.0}% of the change in one tile", 100.0 * largest_step(&w));
    }

    #[test]
    fn a_quick_move_glides_its_delay() {
        // Distance on, Ramp 0, 1 m -> 11 m: ~1400 samples more delay, glided
        // over at least 50 ms, not squeezed into one tile (read 21x too fast).
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -1.0], 1.0, 0.0, true);
        for _ in 0..4 {
            r.run(&[0.5f32; 1024]);
        }
        let before = r.o.delay[0];
        r.set(0, [0.0, 0.0, -11.0], 1.0, 0.0, true);
        r.run(&[0.5f32; TILE]);
        let after_one_tile = r.o.delay[0] - before;
        let total = 10.0 / SPEED_OF_SOUND * 48000.0;
        assert!(after_one_tile < 0.1 * total, "{after_one_tile:.0} of {total:.0} samples in the first tile");
        assert!(r.o.glide_len[0] >= (GLIDE_MIN_S * 48000.0) as usize, "glide {} samples", r.o.glide_len[0]);
    }

    #[test]
    fn the_minimum_distance_follows_the_settings() {
        // object_min_distance changes with a new design, not only with a new
        // instance: an object at 5 m plays at r_min / 5 from then on.
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -5.0], 1.0, 0.0, true);
        r.silence(4096);
        let level = |r: &mut Rig| r.run(&[0.5f32; 1024])[0][1000].abs() as f64;
        let at_1 = level(&mut r);
        r.o.set_min_distance(2.5);
        r.run(&[0.5f32; 1024]);
        let at_2_5 = level(&mut r);
        assert!((at_2_5 / at_1 - 2.5).abs() < 1e-4, "level x{} for r_min 1 -> 2.5", at_2_5 / at_1);
    }

    #[test]
    fn shelves_are_stable_at_every_rate() {
        // Pole radius below 1 (|a2| < 1, |a1| < 1 + a2), even where 8 kHz is
        // at or above Nyquist (a graph at 11025 or 16000 Hz).
        for rate in [8000.0, 11025.0, 16000.0, 22050.0, 44100.0, 48000.0, 192000.0] {
            for (fc, low) in [(LOW_EDGE_HZ, true), (HIGH_EDGE_HZ, false)] {
                for g in [1e-6, 0.01, 0.5, 0.9, 1.1, 2.0, 100.0] {
                    let c = shelf(fc, g, rate, low);
                    let (a1, a2) = (c[3] as f64, c[4] as f64);
                    assert!(a2.abs() < 1.0 && a1.abs() < 1.0 + a2, "{fc} Hz at {rate}, gain {g}: a1 {a1}, a2 {a2}");
                }
            }
        }
    }

    #[test]
    fn the_interpolator_is_built_once_per_rate() {
        let (a, b) = (Objects::new(44100.0, 10.0, 1.0), Objects::new(44100.0, 10.0, 1.0));
        assert!(std::sync::Arc::ptr_eq(&a.interp, &b.interp), "a second instance designs the interpolator again");
        assert!(!std::sync::Arc::ptr_eq(&a.interp, &Objects::new(48000.0, 10.0, 1.0).interp));
    }

    #[test]
    fn a_ramp_or_distance_that_is_not_finite_keeps_the_previous_one() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -2.0], 1.0, 200.0, false);
        r.run(&[0.0f32; 64]);
        r.o.take_replaced();
        // An endless Ramp is held to the port's bound (60 s).
        r.set(0, [1.0, 0.0, -2.0], 1.0, f32::INFINITY, false);
        r.run(&[0.0f32; 64]);
        assert_eq!((r.o.take_replaced(), r.o.ramp_len[0]), (1, (0.2 * 48000.0) as usize), "an inf Ramp keeps the previous one");
        r.set(0, [2.0, 0.0, -2.0], 1.0, 1e9, false);
        r.run(&[0.0f32; 64]);
        assert_eq!(r.o.ramp_len[0], 60 * 48000, "a Ramp beyond the port's bound is held to it");
        // A NaN Distance keeps Distance as it was.
        r.set(0, [2.0, 0.0, -2.0], 1.0, 0.0, true);
        r.run(&[0.0f32; 64]);
        r.o.take_replaced();
        r.set(0, [2.0, 0.0, -3.0], 1.0, 0.0, false);
        let c = &mut r.ctrl[CONTROLS - 2];
        *c = f32::NAN;
        r.run(&[0.0f32; 64]);
        assert_eq!((r.o.take_replaced(), r.o.distance[0]), (1, true), "a NaN Distance keeps Distance on");
    }

    #[test]
    fn a_new_instance_starts_at_the_saved_controls() {
        // filter-graph keeps the control ports across instances: a resume (a
        // new instance) finds a Commit already set and must start where the
        // object is, not glide there from the origin at gain 1.
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -10.0], 0.25, 1000.0, false);
        r.set(1, [0.0, 0.0, -10.0], 1.0, 0.0, true);
        let sc = r.run(&[0.5f32; 1024]);
        let half = r.o.latency();
        for (k, &w) in sc[0][half + TILE..1024].iter().enumerate() {
            assert!((w - 0.125).abs() < 1e-6, "sample {}: W {w}, not 0.25 x 0.5", half + TILE + k);
        }
        let want = half as f64 + 10.0 / SPEED_OF_SOUND * 48000.0;
        assert!((r.o.delay[1] - want).abs() < 1e-9, "Distance on: delay {} from the start, want {want}", r.o.delay[1]);
    }

    #[test]
    fn starting_over_drops_the_sound_in_the_delay_lines() {
        // 10 m away with Distance on: ~1400 samples of travel delay still hold
        // the burst when a pause activates the instance again.
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -10.0], 1.0, 0.0, true);
        r.silence(4096);
        r.run(&vec![0.5f32; 256]);
        r.o.start_over();
        for call in 0..8 {
            let sc = r.run(&[0.0f32; 1024]);
            assert!(sc.iter().all(|ch| ch.iter().all(|&v| v == 0.0)), "call {call}: sound from before the pause");
        }
        // Positions stay: the object still plays, as far away (its travel
        // delay, ~1420 samples, puts the sound in the second call).
        r.silence(2048);
        r.run(&vec![0.5f32; 1024]);
        let sc = r.run(&vec![0.5f32; 1024]);
        assert!(sc[0].iter().any(|&v| v != 0.0), "the object plays after the pause");
    }

    #[test]
    fn far_positions_keep_the_air_filters_finite() {
        // Nothing changes while the mid band is above its floor (-160 dB): up to about 12 km.
        for r in [1.0, 100.0, 1e3, 1e4] {
            let raw = BAND_CENTRES.map(|f| 10f64.powf(-air_absorption_db_per_m(f) * r / 20.0));
            assert_eq!(band_gains(r), raw, "{r} m");
        }
        let x = ramp_signal(1024);
        for d in [1.4e5f32, 1.6e5, 1e6, 1e7, 3e38] {
            // Rings that reach 0 m: the delay is the interpolator's half, so the
            // signal goes through the far shelves at once.
            let mut r = Rig::with(0.0);
            r.set(0, [-d, 0.0, 0.0], 1.0, 0.0, true);
            r.silence(2048);
            for _ in 0..3 {
                assert!(r.run(&x).iter().flatten().all(|v| v.is_finite()), "{d} m: the scene is not finite");
            }
            assert!(r.o.shelf_z[0].iter().flatten().all(|v| v.is_finite()), "{d} m: the shelves' state is not finite");
            for c in r.o.shelf_c[0] {
                assert!(c.iter().all(|v| v.is_finite()), "{d} m: coefficients {c:?}");
            }
        }
    }

    #[test]
    fn a_resume_never_replays_the_last_tile_before_a_long_silence() {
        // The resume lines up the delayed read with the slot of the last busy tile.
        let ring = Rig::new().o.ring_len;
        for off in [-40i64, -9, 0, 10] {
            let mut r = Rig::new();
            r.set(0, [-1.0, 0.0, 0.0], 1.0, 0.0, false);
            r.silence(4096);
            r.run(&[0.5f32; 512]);
            r.silence((2 * ring as i64 + off) as usize);
            let w = r.run(&[0.0005f32; 1024])[0].clone();
            let loud = w.iter().filter(|v| v.abs() > 0.001).count();
            assert_eq!(loud, 0, "resume at 2 ring lengths {off:+}: {loud} samples of the old tile replayed");
        }
    }

    #[test]
    fn a_commit_that_is_not_finite_changes_nothing() {
        let x = ramp_signal(512);
        let (mut a, mut b) = (Rig::new(), Rig::new());
        for r in [&mut a, &mut b] {
            r.set(0, [1.0, 0.0, 0.0], 0.5, 0.0, false);
            r.silence(2048);
        }
        // New values with a NaN Commit: not applied, and counted on every read.
        a.ctrl[0] = -1.0;
        a.ctrl[6] = f32::NAN;
        for _ in 0..3 {
            assert_eq!(a.run(&x), b.run(&x));
        }
        assert_eq!(a.o.take_replaced(), 3);
    }

    #[test]
    fn non_finite_samples_play_as_zeros() {
        // Distance on: the air-absorption shelves are where a NaN used to stay.
        let (mut a, mut b) = (Rig::new(), Rig::new());
        for r in [&mut a, &mut b] {
            r.set(0, [-1.0, 0.0, 0.0], 0.5, 0.0, true);
            r.silence(2048);
        }
        let (mut xa, mut xb) = (ramp_signal(1024), ramp_signal(1024));
        for (k, v) in [(3, f32::NAN), (500, f32::INFINITY), (1023, f32::NEG_INFINITY)] {
            xa[k] = v;
            xb[k] = 0.0;
        }
        assert_eq!(a.run(&xa), b.run(&xb));
        let x = ramp_signal(1024);
        for _ in 0..4 {
            assert_eq!(a.run(&x), b.run(&x), "the tail and what follows");
        }
        assert_eq!(a.o.take_replaced(), 3);
        assert_eq!(a.o.take_replaced(), 0, "taken");
    }

    #[test]
    fn a_whole_tile_of_nan_is_silence() {
        let (mut a, mut b) = (Rig::new(), Rig::new());
        for r in [&mut a, &mut b] {
            r.set(0, [-1.0, 0.0, 0.0], 0.5, 0.0, true);
            r.silence(2048);
        }
        let mut xa = vec![0f32; 1024];
        xa[..TILE].fill(f32::NAN);
        assert_eq!(a.run(&xa), b.run(&[0.0; 1024]));
        for _ in 0..40 {
            assert!(a.run(&[0.0; 1024]).iter().all(|c| c.iter().all(|&v| v == 0.0)), "silent afterwards");
        }
        assert_eq!(a.o.take_replaced(), TILE as u64);
    }

    #[test]
    fn non_finite_props_keep_the_previous_values() {
        let x = ramp_signal(512);
        let (mut a, mut b) = (Rig::new(), Rig::new());
        for r in [&mut a, &mut b] {
            r.set(0, [1.0, 0.0, 0.0], 0.5, 0.0, false);
            r.silence(2048);
        }
        a.set(0, [f32::NAN, 2.0, f32::INFINITY], f32::NAN, 0.0, false);
        b.set(0, [1.0, 2.0, 0.0], 0.5, 0.0, false);
        a.silence(2048);
        b.silence(2048);
        assert_eq!(a.run(&x), b.run(&x), "the finite Y applies, X, Z and Gain keep theirs");
        assert_eq!(a.o.take_replaced(), 3);
        // The first Commit: the previous values are the still start (0, 0, 0), gain 1.
        let (mut c, mut d) = (Rig::new(), Rig::new());
        c.set(0, [f32::NAN, 0.0, -1.0], 1.0, 0.0, false);
        d.set(0, [0.0, 0.0, -1.0], 1.0, 0.0, false);
        c.silence(2048);
        d.silence(2048);
        assert_eq!(c.run(&x), d.run(&x));
        assert_eq!(c.o.take_replaced(), 1);
    }

    #[test]
    fn a_still_object_is_its_direction_half_a_kernel_late() {
        let mut r = Rig::new();
        r.set(0, [-1.0, 0.0, 0.0], 0.5, 0.0, false); // 1 m to the left (Windows: x right)
        r.silence(2048);
        let mut x = vec![0f32; 256];
        x[0] = 1.0;
        let s = r.run(&x);
        let h = r.o.latency();
        let y = sn3d(90.0, 0.0);
        for c in 0..NCH {
            for (t, &v) in s[c].iter().enumerate() {
                let want = if t == h { 0.5 * y[c] } else { 0.0 };
                assert!((v as f64 - want).abs() < 1e-6, "ACN {c} sample {t}: {v} vs {want}");
            }
        }
    }

    #[test]
    fn values_apply_only_when_commit_changes() {
        let mut r = Rig::new();
        r.set(0, [-1.0, 0.0, 0.0], 1.0, 0.0, false);
        r.silence(2048);
        // write a new position without bumping Commit: nothing changes
        r.ctrl[0] = 1.0; // x = +1 (right)
        r.silence(2048);
        let mut x = vec![0f32; 256];
        x[0] = 1.0;
        let s = r.run(&x);
        let h = r.o.latency();
        assert!((s[1][h] as f64 - sn3d(90.0, 0.0)[1]).abs() < 1e-6, "moved without a commit");
        r.ctrl[6] += 1.0; // commit
        r.silence(2048);
        let s = r.run(&x);
        assert!((s[1][h] as f64 - sn3d(-90.0, 0.0)[1]).abs() < 1e-6, "commit not applied");
    }

    #[test]
    fn a_jump_is_ramped_without_a_step() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -1.0], 0.5, 0.0, false);
        let sine = |t: usize| (0.5 * (2.0 * PI * 1000.0 * t as f64 / 48000.0).sin()) as f32;
        let x: Vec<f32> = (0..1024).map(sine).collect();
        r.run(&x);
        r.set(0, [-1.0, 0.0, 0.0], 0.5, 0.0, false); // front -> left at once: one-tile ramp
        let x: Vec<f32> = (1024..2048).map(sine).collect();
        let s = r.run(&x);
        // ACN 1 (left-right) goes from 0 to full: no sample-to-sample step beyond
        // the sine's own slope plus the ramp's
        let worst = s[1].windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        let bound = 0.5 * 2.0 * PI as f32 * 1000.0 / 48000.0 + 0.5 / TILE as f32 + 1e-3;
        assert!(worst <= bound, "step {worst} > {bound}");
    }

    #[test]
    fn distance_sets_level_and_travel_time() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -4.0], 1.0, 0.0, true); // 4 m ahead
        r.silence(48000); // the 50 ms glide and more
        let mut x = vec![0f32; 1024];
        x[0] = 1.0;
        let s = r.run(&x);
        let w: Vec<f64> = s[0].iter().map(|&v| v as f64).collect();
        let sum: f64 = w.iter().sum();
        let centre: f64 = w.iter().enumerate().map(|(t, v)| t as f64 * v).sum::<f64>() / sum;
        let want = r.o.latency() as f64 + 4.0 / SPEED_OF_SOUND * 48000.0;
        assert!((sum - 0.25).abs() < 2e-3, "level {sum}, want 1/4");
        // the absorption shelves (minimum phase) add a fraction of a sample
        assert!((centre - want).abs() < 0.25, "delay {centre}, want {want}");
    }

    #[test]
    fn a_receding_source_drops_in_pitch() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -1.0], 1.0, 0.0, true);
        let f0 = 1000.0;
        let mut t = 0usize;
        let chunk = |r: &mut Rig, t: &mut usize| {
            let x: Vec<f32> = (*t..*t + 1024).map(|k| (0.5 * (2.0 * PI * f0 * k as f64 / 48000.0).sin()) as f32).collect();
            *t += 1024;
            r.run(&x)[0].clone()
        };
        for _ in 0..12 {
            chunk(&mut r, &mut t); // glide to 1 m
        }
        // recede at v = c / 10 for 2 s: 1 m -> 69.6 m
        let v = SPEED_OF_SOUND / 10.0;
        r.set(0, [0.0, 0.0, -(1.0 + v * 2.0) as f32], 1.0, 2000.0, true);
        let mut w = Vec::new();
        for _ in 0..90 {
            w.extend(chunk(&mut r, &mut t));
        }
        // zero crossings over 0.5 s - 1.5 s of the motion
        let seg = &w[24000..72000];
        let ups = seg.windows(2).filter(|p| p[0] <= 0.0 && p[1] > 0.0).count() as f64;
        let f = ups / 1.0;
        let want = f0 * (1.0 - v / SPEED_OF_SOUND);
        assert!((f / want - 1.0).abs() < 0.002, "pitch {f} Hz, want {want}");
    }

    #[test]
    fn far_sources_lose_highs() {
        let mut r = Rig::new();
        r.set(0, [0.0, 0.0, -100.0], 1.0, 0.0, true);
        r.silence(96000);
        let mut x = vec![0f32; 1024];
        x[0] = 1.0;
        let mut w: Vec<f64> = Vec::new();
        for _ in 0..20 {
            w.extend(r.run(&x)[0].iter().map(|&v| v as f64));
            x[0] = 0.0;
        }
        let mag = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (t, &v) in w.iter().enumerate() {
                let p = 2.0 * PI * f * t as f64 / 48000.0;
                re += v * p.cos();
                im -= v * p.sin();
            }
            20.0 * re.hypot(im).log10()
        };
        let level = 20.0 * (1.0f64 / 100.0).log10();
        let low = mag(200.0) - level;
        let high = mag(16000.0) - mag(1000.0);
        assert!(low.abs() < 0.5, "low band {low} dB re 1/r");
        // bands: high (12.65 kHz) -24 dB, mid (2.53 kHz) -1.6 dB per 100 m
        let want = 100.0 * (air_absorption_db_per_m(BAND_CENTRES[2]) - air_absorption_db_per_m(BAND_CENTRES[1]));
        assert!((high + want).abs() < 3.0, "16 kHz vs 1 kHz at 100 m: {high:.1} dB, bands say {:.1}", -want);
    }

    /// `cargo test --release bench_encode -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_encode() {
        for rate in [48000.0, 192000.0] {
            for dist in [false, true] {
                let mut line = format!("{rate} Hz, distance {dist}:");
                for n in [4096usize, 1024, 128] {
                    let mut o = Objects::new(rate, 100.0, 1.0);
                    let mut ctrl = vec![0f32; MAX_OBJECTS * CONTROLS];
                    for k in 0..MAX_OBJECTS {
                        let c = &mut ctrl[k * CONTROLS..(k + 1) * CONTROLS];
                        c.copy_from_slice(&[(k as f32).sin() * 20.0, (k as f32 * 0.7).cos() * 5.0, -(k as f32).cos() * 30.0, 0.5, 60000.0, dist as u8 as f32, 1.0]);
                    }
                    let ptrs: Vec<*mut f32> = ctrl.iter_mut().map(|v| v as *mut f32).collect();
                    unsafe { o.read_controls(&ptrs) };
                    let ins: Vec<Vec<f32>> = (0..MAX_OBJECTS).map(|k| (0..n).map(|t| ((t * 7 + k * 3) % 97) as f32 / 97.0 - 0.5).collect()).collect();
                    let ip: Vec<*const f32> = ins.iter().map(|v| v.as_ptr()).collect();
                    let mut scene = vec![vec![0f32; n]; NCH];
                    let sp: Vec<*mut f32> = scene.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    let calls = (rate as usize * 2 / n).max(10);
                    for _ in 0..calls / 4 {
                        unsafe { o.encode(&ip, &sp, n) };
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..calls {
                        unsafe { o.encode(&ip, &sp, n) };
                    }
                    let per = t0.elapsed().as_secs_f64() / calls as f64;
                    line += &format!("  n={n}: {:.0} us ({:.1}%)", per * 1e6, 100.0 * per / (n as f64 / rate));
                }
                println!("{line}");
            }
        }
    }

    #[test]
    fn shelves_have_the_right_gains() {
        for (low, fc) in [(true, LOW_EDGE_HZ), (false, HIGH_EDGE_HZ)] {
            let [b0, b1, b2, a1, a2] = shelf(fc, 0.25, 48000.0, low);
            let dc = (b0 + b1 + b2) / (1.0 + a1 + a2);
            let ny = (b0 - b1 + b2) / (1.0 - a1 + a2);
            let (want_dc, want_ny) = if low { (0.25, 1.0) } else { (1.0, 0.25) };
            // f32 coefficients: the 800 Hz shelf's poles sit near z = 1 (relative 1e-5)
            assert!((dc / want_dc - 1.0).abs() < 1e-4 && (ny / want_ny - 1.0).abs() < 1e-4, "{low}: {dc} {ny}");
        }
    }
    /// A host's input in pieces is the same input: three pieces of two
    /// units, cut where no tile ends, give the scene the planes in one
    /// stretch give, sample for sample; and the pieces' plane for channel 0
    /// is added to it as it is.
    #[test]
    fn an_input_in_pieces_is_the_same_input() {
        const N: usize = 480;
        let mut whole = Objects::with_count(3, 48000.0, 0.0, 1.0);
        let mut pieced = Objects::with_count(3, 48000.0, 0.0, 1.0);
        for o in [&mut whole, &mut pieced] {
            o.commit_values(0, 1.0, [1.0, 0.5, -1.0, 0.7, 0.0, 0.0]);
            o.commit_values(1, 1.0, [-2.0, 0.0, 0.3, 0.4, 0.0, 0.0]);
            o.commit_values(2, 1.0, [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]);
            o.commits_done();
        }
        let mut x = 0x2545_f491u32;
        let mut noise = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / 8_388_608.0 - 1.0
        };
        // Two objects and a plane for channel 0, 2 x N samples each.
        let planes: Vec<Vec<f32>> = (0..3).map(|_| (0..2 * N).map(|_| noise()).collect()).collect();
        // The same samples as two units of planes: 300 and 660 long.
        let unit = |from: usize, len: usize| -> Vec<f32> { planes.iter().flat_map(|p| p[from..from + len].iter().copied()).collect() };
        let (a, b) = (unit(0, 300), unit(300, 660));
        let silent = vec![0.0f32; 2 * N];
        let run = |o: &mut Objects, call: usize, with_pieces: bool| -> Vec<f32> {
            let mut scene = vec![0.0f32; NCH * N];
            let rows: Vec<*mut f32> = (0..NCH).map(|c| unsafe { scene.as_mut_ptr().add(c * N) }).collect();
            if with_pieces {
                let pieces = if call == 0 {
                    vec![Piece { base: a.as_ptr() as usize, stride: 300, first: 0, frames: 300 }, Piece { base: b.as_ptr() as usize, stride: 660, first: 0, frames: 180 }]
                } else {
                    vec![Piece { base: b.as_ptr() as usize, stride: 660, first: 180, frames: 480 }]
                };
                unsafe { o.set_pieces(&pieces, 2, 2) };
                let ins = [silent.as_ptr(); 3];
                unsafe { o.encode(&ins, &rows, N) };
            } else {
                let ins: Vec<*const f32> = (0..2).map(|k| unsafe { planes[k].as_ptr().add(call * N) }).chain([silent.as_ptr()]).collect();
                let plus = [unsafe { planes[2].as_ptr().add(call * N) }];
                unsafe { o.encode_plus(&ins, &rows, &plus, N) };
            }
            scene
        };
        for call in 0..2 {
            let (want, got) = (run(&mut whole, call, false), run(&mut pieced, call, true));
            let worst = want.iter().zip(&got).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1e-6, "call {call}: {worst} apart");
            assert!(want.iter().any(|v| *v != 0.0));
        }
        // What the pieces do not fill is silence, and they are taken: the next call reads its `ins`.
        let mut scene = vec![9.0f32; NCH * N];
        let rows: Vec<*mut f32> = (0..NCH).map(|c| unsafe { scene.as_mut_ptr().add(c * N) }).collect();
        unsafe { pieced.set_pieces(&[Piece { base: a.as_ptr() as usize, stride: 300, first: 0, frames: 64 }], 2, usize::MAX) };
        unsafe { pieced.encode(&[silent.as_ptr(); 3], &rows, N) };
        unsafe { pieced.encode(&[silent.as_ptr(); 3], &rows, N) };
        assert!(scene.iter().all(|v| v.abs() < 1e-6), "silence once the pieces and the delay are through");
    }

    /// A scheduled control is taken at the first tile that starts at its
    /// sample or later, also in a later call, and not before.
    #[test]
    fn a_scheduled_control_is_taken_at_its_tile() {
        const N: usize = 256;
        let mut o = Objects::with_count(1, 48000.0, 0.0, 1.0);
        o.commit_values(0, 1.0, [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        o.commits_done();
        // To the right at sample 100 (the tile from 128 on), and back at 300 (the next call's tile from 64 on).
        assert!(o.schedule(100, 0, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
        assert!(o.schedule(300, 0, [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0]));
        assert!(!o.schedule(0, 1, [0.0; 6]), "no such object");
        let ones = vec![1.0f32; N];
        let half = o.latency();
        let mut y = Vec::new();
        for _ in 0..3 {
            let mut scene = vec![0.0f32; NCH * N];
            let rows: Vec<*mut f32> = (0..NCH).map(|c| unsafe { scene.as_mut_ptr().add(c * N) }).collect();
            unsafe { o.encode(&[ones.as_ptr()], &rows, N) };
            // ACN 1 is Y: +1 to the left, -1 to the right.
            y.extend_from_slice(&scene[N..2 * N]);
        }
        // (the first tile's gains come in from zero)
        // Left until the tile from 128, right from its end (a tile's ramp), left again from 256 + 64 + 64.
        assert!(y[TILE + half..128].iter().all(|v| (*v - 1.0).abs() < 1e-5), "left before its tile");
        assert!(y[192..256 + 64].iter().all(|v| (*v + 1.0).abs() < 1e-5), "right from the tile after 100");
        assert!(y[256 + 128..].iter().all(|v| (*v - 1.0).abs() < 1e-5), "left again from the tile after 300");
        o.schedule(10, 0, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        o.drop_scheduled();
        let mut scene = vec![0.0f32; NCH * N];
        let rows: Vec<*mut f32> = (0..NCH).map(|c| unsafe { scene.as_mut_ptr().add(c * N) }).collect();
        unsafe { o.encode(&[ones.as_ptr()], &rows, N) };
        assert!(scene[N..2 * N].iter().all(|v| (*v - 1.0).abs() < 1e-5), "a dropped control is not taken");
    }
}
