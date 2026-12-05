//! A design: what one plugin instance needs to render one configuration,
//! computed off the audio thread (in `instantiate` or on the worker). M1a
//! renders by gains only:
//!
//! - beds (`master`): a channel the device has goes 1:1 to it, any other is
//!   panned with VBAP over the device's speakers, LFE-type channels go to an
//!   LFE output, else to the front pair at -6 dB each (else equally);
//! - the scene (`master_decoder`): AllRAD (max-rE) over the device's speakers.
//!
//! Headphones (M4): every non-LFE bed channel gets the HRTF pair of its
//! direction (`cfg.angles`: the standard one unless overridden for the
//! device); LFE-type channels go diotic to both ears at -6 dB, delayed by the
//! filters' onset margin; the scene gets the SH headphone filters, with a
//! mirror-symmetric set rendered as L = A + B, R = A - B (A from the channels
//! even in azimuth, B from the odd ones: half the filters).
//! Virtual speakers arrive with M5; until then speakers mode renders like
//! pass-through. Ports of `generate.py`'s `bed_matrix` and `scene_matrix`,
//! its test references.

use std::sync::{Arc, Mutex};

use crate::config::{Config, Mode};
use crate::hrtf;
use crate::engine::{self, Fir, Pair, Timing};
use crate::geometry::Hull;
use crate::positions::{IS_LFE, NAMES, N_POS, ZERO};
use crate::sh::{self, NCH, ORDER};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Channel beds: the 35 positions.
    Master,
    /// The Ambisonics scene: 64 ACN channels.
    Decoder,
}

impl Kind {
    pub fn n_in(self) -> usize {
        match self {
            Kind::Master => N_POS,
            Kind::Decoder => NCH,
        }
    }
}

pub struct Design {
    /// Row-major `[N_POS outputs][n_in]`.
    pub gains: Vec<f32>,
    /// Outputs that can carry signal: the device's speakers and LFE outputs
    /// (and every filter output).
    pub live: u64,
    /// Filters added on top of the gains (the convolution engine), if any.
    pub fir: Option<Fir>,
    /// The gain path reads its inputs this many samples late, so it lines up
    /// with filters run at a fixed latency.
    pub gain_delay: usize,
    /// Added latency in samples, reported on the `latency` port.
    pub latency: u32,
    /// After the filters: outputs FL, FR hold A and B; replace them with
    /// A + B and A - B (mirror-symmetric headphone filters).
    pub sum_diff: bool,
    /// A stand-in (panning with the final latency) while the HRTF tables are
    /// built: the worker builds the real design at once.
    pub pending: bool,
    /// What is actually rendered, for the status file.
    pub rendering: String,
    pub imaginary: Vec<(f64, f64)>,
}

/// The device's real speakers (not LFE) in enum order; FL/FR if it has none
/// (a MONO or AUX-only device: PipeWire's channel mixer folds them).
pub fn speakers(cfg: &Config) -> Vec<usize> {
    let real: Vec<usize> = (0..N_POS).filter(|&i| cfg.positions >> i & 1 != 0 && !IS_LFE[i]).collect();
    if real.is_empty() { vec![0, 1] } else { real }
}

fn lfe_outputs(cfg: &Config) -> Vec<usize> {
    (0..N_POS).filter(|&i| cfg.positions >> i & 1 != 0 && IS_LFE[i]).collect()
}

fn clean(x: f64) -> f64 {
    if x.abs() > ZERO { x } else { 0.0 }
}

/// Beds: gains `[N_POS outputs][N_POS inputs]`.
pub fn bed_matrix(cfg: &Config) -> (Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let dirs: Vec<(f64, f64)> = real.iter().map(|&i| cfg.angles[i]).collect();
    let hull = Hull::new(&dirs);
    let lfe_outs = lfe_outputs(cfg);
    let lfe_g = 10f64.powf(cfg.lfe_gain_db / 20.0);
    let lfe_main = NAMES.iter().position(|n| *n == "LFE").unwrap();
    let (fl, fr) = (0usize, 1usize);
    let mut g = vec![0.0; N_POS * N_POS];
    let mut set = |o: usize, i: usize, v: f64| g[o * N_POS + i] = v;
    for i in 0..N_POS {
        if IS_LFE[i] {
            if lfe_outs.contains(&i) {
                set(i, i, lfe_g);
            } else if !lfe_outs.is_empty() {
                set(if lfe_outs.contains(&lfe_main) { lfe_main } else { lfe_outs[0] }, i, lfe_g);
            } else if real.contains(&fl) && real.contains(&fr) {
                set(fl, i, 0.5 * lfe_g);
                set(fr, i, 0.5 * lfe_g);
            } else {
                for &r in &real {
                    set(r, i, lfe_g / real.len() as f64);
                }
            }
        } else if real.contains(&i) {
            set(i, i, 1.0);
        } else {
            // Unmatched beds are panned from their standard direction.
            let p = hull.pan(crate::positions::AZ[i], crate::positions::EL[i]);
            for (&r, &v) in real.iter().zip(&p) {
                set(r, i, clean(v));
            }
        }
    }
    (g, hull.imag)
}

/// AllRAD (max-rE) decoder: one row per real speaker, energy-normalised so the
/// mean output energy over the sphere is 1.
fn allrad_decoder(dirs: &[(f64, f64)]) -> (Vec<[f64; NCH]>, Vec<(f64, f64)>) {
    let hull = Hull::new(dirs);
    let grid = sh::sphere_grid(2 * ORDER + 7);
    let a = sh::max_re_weights();
    let mut d = vec![[0.0; NCH]; dirs.len()];
    let pi4 = 4.0 * std::f64::consts::PI;
    for &(az, el, w) in &grid {
        let g = hull.pan(az, el);
        let y = sh::sh(az, el);
        let mut row = [0.0; NCH];
        for n in 0..=ORDER {
            for k in 0..2 * n + 1 {
                let c = n * n + k;
                row[c] = w / pi4 * (2 * n + 1) as f64 * a[n] * y[c];
            }
        }
        for (r, &gs) in g.iter().enumerate() {
            if gs == 0.0 {
                continue;
            }
            for c in 0..NCH {
                d[r][c] += gs * row[c];
            }
        }
    }
    let (mut e_sum, mut w_sum) = (0.0, 0.0);
    for &(az, el, w) in &grid {
        let y = sh::sh(az, el);
        let e: f64 = d.iter().map(|r| r.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>().powi(2)).sum();
        e_sum += w * e;
        w_sum += w;
    }
    let scale = 1.0 / (e_sum / w_sum).sqrt();
    for r in &mut d {
        for x in r.iter_mut() {
            *x *= scale;
        }
    }
    (d, hull.imag)
}

/// Scene: gains `[N_POS outputs][NCH inputs]`; LFE outputs stay silent.
pub fn scene_matrix(cfg: &Config) -> (Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let dirs: Vec<(f64, f64)> = real.iter().map(|&i| cfg.angles[i]).collect();
    let (d, imag) = allrad_decoder(&dirs);
    let mut g = vec![0.0; N_POS * NCH];
    for (&r, row) in real.iter().zip(&d) {
        for c in 0..NCH {
            g[r * NCH + c] = clean(row[c]);
        }
    }
    (g, imag)
}

/// The block size with the least work per sample for these filters: FFT work
/// (about 5 log2(2B) per input and output channel) against complex
/// multiply-adds (8 per partition and pair).
pub(crate) fn best_block(n_in: usize, n_out: usize, n_pairs: usize, taps: usize) -> usize {
    let (mut best, mut best_b) = (f64::INFINITY, engine::MIN_B);
    let mut b = engine::MIN_B;
    while b <= engine::MAX_B {
        let fft = (n_in + n_out) as f64 * 5.0 * (2.0 * b as f64).log2();
        let mac = n_pairs as f64 * taps.div_ceil(b) as f64 * 8.0 * (b + 1) as f64 / b as f64;
        if fft + mac < best {
            best = fft + mac;
            best_b = b;
        }
        b *= 2;
    }
    best_b
}

/// The hidden `test_fir` file: one filter per line, `input output tap0 tap1 ...`.
fn load_test_fir(path: &str, n_in: usize) -> Result<Vec<Pair>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("test_fir {path}: {e}"))?;
    let mut pairs = Vec::new();
    for (k, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Vec<&str> = line.split_whitespace().collect();
        let bad = || format!("test_fir {path}:{}: expected `input output taps...`", k + 1);
        let input: usize = v.first().and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        let output: usize = v.get(1).and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        let taps: Result<Vec<f32>, _> = v[2..].iter().map(|s| s.parse::<f32>()).collect();
        let taps = taps.map_err(|_| bad())?;
        if input >= n_in || output >= N_POS || taps.is_empty() {
            return Err(bad());
        }
        pairs.push(Pair { input, output, taps });
    }
    Ok(pairs)
}

/// Filters with the configured latency applied: D = latency_ms at this rate.
/// D >= MIN_B: whole blocks of the largest power of two <= D (delay B) plus
/// D - B leading zeros; 0 < D < MIN_B: zero-latency blocks and D leading
/// zeros. Returns the filters, their timing and D.
fn latency_samples(latency_ms: f64, rate: u32) -> usize {
    (latency_ms * rate as f64 / 1000.0).round() as usize
}

/// The gain path's delay is this plus the latency, so keep D below the history.
const MAX_GAIN_EXTRA: usize = 64;

fn with_latency(mut pairs: Vec<Pair>, latency_ms: f64, rate: u32) -> Result<(Vec<Pair>, Timing, usize), String> {
    let d = latency_samples(latency_ms, rate);
    let max_d = engine::RING - engine::MAX_N - MAX_GAIN_EXTRA;
    if d > max_d {
        return Err(format!("latency_ms {latency_ms} is more than the {max_d} samples supported"));
    }
    let (timing, pad) = if d >= engine::MIN_B {
        let b = 1usize << (usize::BITS - 1 - d.min(engine::MAX_B).leading_zeros());
        (Timing::Fixed(b), d - b)
    } else {
        (Timing::ZeroLatency, d)
    };
    if pad > 0 {
        for p in &mut pairs {
            let mut taps = vec![0.0f32; pad];
            taps.extend_from_slice(&p.taps);
            p.taps = taps;
        }
    }
    Ok((pairs, timing, d))
}

/// The HRTF filters' onset margin, in whole samples (the gain path is delayed
/// by as much so LFE stays aligned with the filtered channels).
const MARGIN: usize = hrtf::ONSET_MARGIN_SAMPLES as usize;

/// Headphones: HRTF filter pairs (beds) or SH filters (scene). With
/// `allow_slow` false and the HRTF tables not built yet, returns the pending
/// stand-in instead of building them.
fn headphones(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Design, String> {
    let lfe_g = 10f64.powf(cfg.lfe_gain_db / 20.0);
    let mut gains = vec![0f32; N_POS * kind.n_in()];
    let mut pairs = Vec::new();
    let mut sum_diff = false;
    let what;
    match kind {
        Kind::Master => {
            let set = if allow_slow { Some(hrtf::set(&cfg.hrtf)?) } else { hrtf::set_if_cached(&cfg.hrtf) };
            let Some(set) = set else { return Ok(stand_in(kind, cfg, rate)) };
            let beds: Vec<usize> = (0..N_POS).filter(|&i| !IS_LFE[i]).collect();
            let dirs: Vec<(f64, f64)> = beds.iter().map(|&i| cfg.angles[i]).collect();
            let (taps, f) = hrtf::filters_at(&set, &dirs, rate as f64);
            for (k, &i) in beds.iter().enumerate() {
                for ear in 0..2 {
                    let o = (k * 2 + ear) * taps;
                    pairs.push(Pair { input: i, output: ear, taps: f[o..o + taps].to_vec() });
                }
            }
            for i in (0..N_POS).filter(|&i| IS_LFE[i]) {
                gains[i] = (0.5 * lfe_g) as f32; // FL row
                gains[N_POS + i] = (0.5 * lfe_g) as f32; // FR row
            }
            what = format!(
                "HRTF pairs for {} bed channels, {taps} taps, from {} directions measured at {} Hz",
                beds.len(),
                set.n_measured,
                set.source_rate
            );
        }
        Kind::Decoder => {
            let hp = if allow_slow { Some(hrtf::headphone_sh(&cfg.hrtf, rate)?) } else { hrtf::headphone_sh_if_cached(&cfg.hrtf, rate) };
            let Some(hp) = hp else { return Ok(stand_in(kind, cfg, rate)) };
            let taps = hp.taps;
            let filter = |ear: usize, c: usize| hp.filters[(ear * NCH + c) * taps..(ear * NCH + c + 1) * taps].to_vec();
            for c in 0..NCH {
                let n = (c as f64).sqrt().floor() as usize;
                if hp.symmetric {
                    // even in azimuth (m >= 0) -> A on FL, odd -> B on FR
                    let out = if c < n * n + n { 1 } else { 0 };
                    pairs.push(Pair { input: c, output: out, taps: filter(0, c) });
                } else {
                    pairs.push(Pair { input: c, output: 0, taps: filter(0, c) });
                    pairs.push(Pair { input: c, output: 1, taps: filter(1, c) });
                }
            }
            sum_diff = hp.symmetric;
            what = format!(
                "SH filters, {taps} taps{}, MagLS 4-16 kHz mean error {:.2} dB after {} passes (least squares {:.2} dB)",
                if sum_diff { ", mirror-symmetric (L = A + B, R = A - B)" } else { "" },
                hp.fit.magls_db,
                hp.fit.passes,
                hp.fit.ls_db
            );
        }
    }
    let (pairs, timing, d) = with_latency(pairs, cfg.latency_ms, rate)?;
    let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1);
    let n_in = pairs.iter().map(|p| p.input).collect::<std::collections::BTreeSet<_>>().len();
    let b_max = best_block(n_in, 2, pairs.len(), taps);
    let fir = Fir::new(pairs, timing, b_max)?;
    Ok(Design {
        gains,
        live: 0b11,
        fir: Some(fir),
        gain_delay: MARGIN + d,
        latency: (MARGIN + d) as u32,
        sum_diff,
        pending: false,
        rendering: format!("headphones: {what} from {} ({:?}, blocks up to {b_max})", cfg.hrtf, timing),
        imaginary: Vec::new(),
    })
}

/// While the HRTF tables are built: panning to the front pair, with the gain
/// path delayed to the final design's latency (so the latency PipeWire reads
/// at activation is already right).
fn stand_in(kind: Kind, cfg: &Config, rate: u32) -> Design {
    let stereo = Config { positions: 0b11, ..cfg.clone() };
    let (g, imaginary) = match kind {
        Kind::Master => bed_matrix(&stereo),
        Kind::Decoder => scene_matrix(&stereo),
    };
    let d = MARGIN + latency_samples(cfg.latency_ms, rate).min(engine::RING - engine::MAX_N - MAX_GAIN_EXTRA);
    Design {
        gains: g.iter().map(|&x| x as f32).collect(),
        live: 0b11,
        fir: None,
        gain_delay: d,
        latency: d as u32,
        sum_diff: false,
        pending: true,
        rendering: "headphones: panning while the HRTF tables are built".to_string(),
        imaginary,
    }
}

fn compute(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Design, String> {
    if cfg.mode == Mode::Headphones && cfg.test_fir.is_empty() {
        return headphones(kind, cfg, rate, allow_slow);
    }
    let (g, imaginary) = match kind {
        Kind::Master => bed_matrix(cfg),
        Kind::Decoder => scene_matrix(cfg),
    };
    let mut live = speakers(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    if kind == Kind::Master {
        live |= lfe_outputs(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    }
    let mut rendering = "panning (virtual speakers arrive with M5)".to_string();
    let (mut fir, mut gain_delay) = (None, 0);
    if !cfg.test_fir.is_empty() {
        let pairs = load_test_fir(&cfg.test_fir, kind.n_in())?;
        let (pairs, timing, d) = with_latency(pairs, cfg.latency_ms, rate)?;
        let n_in = pairs.iter().map(|p| p.input).collect::<std::collections::BTreeSet<_>>().len();
        let n_out = pairs.iter().map(|p| p.output).collect::<std::collections::BTreeSet<_>>().len();
        let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1);
        let b_max = best_block(n_in, n_out, pairs.len(), taps);
        for p in &pairs {
            live |= 1 << p.output;
        }
        let f = Fir::new(pairs, timing, b_max)?;
        rendering = format!("{rendering} + test filters ({:?}, up to {b_max}-sample blocks)", f.timing);
        fir = Some(f);
        gain_delay = d;
    }
    Ok(Design {
        gains: g.iter().map(|&x| x as f32).collect(),
        live,
        fir,
        gain_delay,
        latency: gain_delay as u32,
        sum_diff: false,
        pending: false,
        rendering,
        imaginary,
    })
}

/// The part of a configuration a design depends on (the rate is keyed apart).
fn design_key(cfg: &Config) -> Config {
    Config { serial: 0, device: String::new(), warnings: Vec::new(), ..cfg.clone() }
}

const CACHE_SIZE: usize = 8;
static CACHE: Mutex<Vec<(Kind, u32, Config, Arc<Design>)>> = Mutex::new(Vec::new());

/// The design for a configuration, from the in-process cache when possible
/// (plugin instances are recreated on every suspend/resume). Never called on
/// the audio thread.
/// The design for a configuration at a rate (cached). `allow_slow` false
/// (in `instantiate`): never builds HRTF tables, returns a pending stand-in
/// instead, which is not cached.
pub fn get(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Arc<Design>, String> {
    let key = design_key(cfg);
    {
        let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = c.iter().position(|(k, r, kc, _)| *k == kind && *r == rate && *kc == key) {
            let e = c.remove(pos);
            let d = e.3.clone();
            c.push(e);
            return Ok(d);
        }
    }
    let d = Arc::new(compute(kind, &key, rate, allow_slow)?);
    if d.pending {
        return Ok(d);
    }
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    c.push((kind, rate, key, d.clone()));
    if c.len() > CACHE_SIZE {
        c.remove(0);
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(positions: &str) -> Config {
        Config::from_text(&format!("[spatial-audio-active]\npositions={positions}\n"), "")
    }

    #[test]
    fn matched_beds_are_one_to_one() {
        let c = cfg("FL,FR,FC,LFE,RL,RR,SL,SR");
        let (g, _) = bed_matrix(&c);
        for name in ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"] {
            let i = NAMES.iter().position(|n| *n == name).unwrap();
            for o in 0..N_POS {
                assert_eq!(g[o * N_POS + i], if o == i { 1.0 } else { 0.0 }, "{name} -> {}", NAMES[o]);
            }
        }
    }

    #[test]
    fn panned_beds_have_unit_power() {
        let c = cfg("FL,FR");
        let (g, _) = bed_matrix(&c);
        for i in 0..N_POS {
            if IS_LFE[i] {
                continue;
            }
            let p: f64 = (0..N_POS).map(|o| g[o * N_POS + i].powi(2)).sum();
            assert!((p - 1.0).abs() < 1e-12, "{}: power {p}", NAMES[i]);
        }
    }
}
