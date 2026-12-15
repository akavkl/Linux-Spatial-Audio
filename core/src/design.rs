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
use crate::virt::{self, Virtualization};
use crate::ctc;
use crate::crossover::{self, Biquad};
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
    /// Speakers mode with virtual speakers: the inputs are mixed into one feed
    /// per virtual speaker (`gains`, `[V][n_in]`), and the filters run on the
    /// feeds (filter input k = feed k).
    pub feeds: Option<Feeds>,
    /// The hidden `test_no_headroom` setting.
    pub no_headroom: bool,
    /// `[N_POS][n_in]`: energy of input i's whole response at output o (gain
    /// path plus filters, added in time). The headroom gain of the beds is
    /// 1 / sqrt(max over outputs of the sum over inputs carrying signal).
    pub energy: Vec<f32>,
    /// What is actually rendered, for the status file.
    pub rendering: String,
    pub imaginary: Vec<(f64, f64)>,
    /// Where the HRTF tables came from when this design was built (memory,
    /// disk cache, built now); `None` if it uses none.
    pub tables: Option<hrtf::Source>,
    /// Speakers mode's distance and level correction, already in `gains`, the
    /// filters and `latency`: the gain path of output o reads its inputs
    /// `gain_delay + comp.delay[o]` samples late. None in every other mode.
    pub comp: Compensation,
    /// Bass management (a device section's `crossover`): None when no live
    /// speaker has a crossover, in headphones mode and with test filters.
    pub bass: Option<Bass>,
    /// `Config::listener_turns`, headphones, `master`: what the filters of a
    /// turned listener are made of. `fir` is then replaceable
    /// (`Fir::new_for_replaceable`) and holds the filters of a listener who
    /// faces the stage.
    pub track: Option<Track>,
}

/// What a headphones design's filters follow the listener with
/// (`render::Instance::set_listener`).
pub struct Track {
    pub set: Arc<hrtf::HrtfSet>,
    pub bank: Arc<hrtf::Bank>,
    /// Each bed position's direction (unit vector; the configuration's angles).
    pub dirs: [crate::geometry::Vec3; N_POS],
    /// Zeros before every filter (the latency setting).
    pub pad: usize,
}

/// Bass rows at most: the gain path renders them as outputs N_POS.., and the
/// live mask is 64 bits.
pub const BUS_MAX: usize = 28;
/// With virtual speakers the crosstalk filters pan only below ~168 Hz
/// (`ctc.rs`), which approach A needs below the crossover.
pub const CROSSOVER_MAX_VIRTUAL: f64 = 120.0;

/// One bass row: a crossover group's bus for one bass speaker, with that
/// speaker's delay (the gain path's own plus its distance compensation).
#[derive(Clone, Debug, PartialEq)]
pub struct BusRow {
    pub group: usize,
    pub target: u8,
    pub delay: u32,
}

/// Bass management for a design (approach A, user 2026-12-10).
#[derive(Clone, Debug)]
pub struct Bass {
    /// Crossover frequency (Hz) of each group.
    pub groups: Vec<f64>,
    pub rows: Vec<BusRow>,
    /// rows x n_in: each input's low-band gain onto the group's small
    /// speakers, times the target's compensation gain / the bass speakers.
    pub bus_gains: Vec<f32>,
    /// (output, group): high-passed.
    pub small: Vec<(u8, usize)>,
    /// (output, group): the group's allpass.
    pub full: Vec<(u8, usize)>,
    /// The bass speakers (the subs, else the full-range speakers).
    pub targets: Vec<u8>,
    pub lp: Vec<[Biquad; 2]>,
    pub hp: Vec<[Biquad; 2]>,
    pub ap: Vec<Biquad>,
    /// No speaker can play the bass (every speaker small, no sub).
    pub dropped: bool,
    /// The crossovers were held to CROSSOVER_MAX_VIRTUAL (virtual speakers).
    pub capped: bool,
}

/// Speakers mode's correction per output: each real speaker is delayed and
/// turned down as if it stood at the farthest one's distance, then trimmed by
/// its level setting.
pub struct Compensation {
    /// Samples.
    pub delay: [u32; N_POS],
    /// Linear, 1 or less.
    pub gain: [f64; N_POS],
}

impl Compensation {
    pub fn none() -> Compensation {
        Compensation { delay: [0; N_POS], gain: [1.0; N_POS] }
    }

    pub fn max_delay(&self) -> u32 {
        self.delay.iter().copied().max().unwrap_or(0)
    }

    pub fn is_none(&self) -> bool {
        self.delay.iter().all(|&d| d == 0) && self.gain.iter().all(|&g| g == 1.0)
    }

    /// For the status file and the rendering text: nothing, the level trims,
    /// or the largest delay.
    fn note(&self, rate: u32) -> String {
        if self.max_delay() > 0 {
            format!("; distance compensation up to {:.2} ms", self.max_delay() as f64 * 1000.0 / rate as f64)
        } else if !self.is_none() {
            "; level trims".to_string()
        } else {
            String::new()
        }
    }

    /// Scales every output's row of `gains` (`[N_POS][n_in]`) by its gain.
    fn scale_rows(&self, gains: &mut [f32], n_in: usize) {
        for (row, &g) in gains.chunks_exact_mut(n_in).zip(&self.gain) {
            if g != 1.0 {
                row.iter_mut().for_each(|x| *x = (*x as f64 * g) as f32);
            }
        }
    }
}

/// The correction for the positions the device has (its speakers and LFE
/// outputs): delay_i = round((d_max - d_i) / c x rate) samples and gain_i =
/// d_i / d_max x 10^(level_i / 20), d_max the largest distance set among
/// them; a position without a distance counts as standing at d_max. Settings
/// for positions the device lacks are ignored, so a device without any known
/// position (MONO, AUX only: `speakers` falls back to FL/FR, which PipeWire
/// folds down) gets none.
pub fn compensation(cfg: &Config, rate: u32) -> Compensation {
    let mut k = Compensation::none();
    let has = |i: &usize| cfg.positions >> *i & 1 != 0;
    let d_max = (0..N_POS).filter(has).filter_map(|i| cfg.distances[i]).fold(0.0, f64::max);
    for i in (0..N_POS).filter(has) {
        let mut g = 10f64.powf(cfg.levels[i] / 20.0);
        if let Some(d) = cfg.distances[i] {
            k.delay[i] = ((d_max - d) / crate::objects::SPEED_OF_SOUND * rate as f64).round() as u32;
            g *= d / d_max;
        }
        k.gain[i] = g;
    }
    k
}

/// A crosstalk filter with its speaker's delay as leading zeros must fit the
/// engine. Checked before the zeros are allocated: an absurd distance is
/// refused, not reserved (a refused allocation would abort the process).
pub(crate) fn check_filter_limit(taps: usize, comp: &Compensation) -> Result<(), String> {
    let total = taps + comp.max_delay() as usize;
    if total > engine::MAX_TAPS {
        return Err(format!(
            "the speaker distances delay the {taps}-tap crosstalk filters by up to {} samples: {total} taps are more than the {} supported",
            comp.max_delay(),
            engine::MAX_TAPS
        ));
    }
    Ok(())
}

/// The direct sound of the most delayed output is read `gain_delay` plus its
/// compensation delay late, in calls of up to MAX_N samples: all of it must
/// lie inside the input history.
pub(crate) fn check_direct_limit(gain_delay: usize, comp: &Compensation) -> Result<(), String> {
    let (total, limit) = (gain_delay + comp.max_delay() as usize, engine::RING - engine::MAX_N);
    if total > limit {
        return Err(format!(
            "the direct sound's delay of {total} samples (latency, modelling delay, speaker distances up to {}) is more than the {limit} supported",
            comp.max_delay()
        ));
    }
    Ok(())
}

/// The device's real speakers (not LFE) in enum order; FL/FR if it has none
/// (a MONO or AUX-only device: PipeWire's channel mixer folds them).
pub struct Feeds {
    /// Position index of each virtual speaker.
    pub virt: Vec<usize>,
    /// `[V][n_in]`.
    pub gains: Vec<f32>,
}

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
    let (g, _, imag) = bed_matrix_v(cfg, &Virtualization { virt: vec![], pairs: vec![], dropped: vec![] });
    (g, imag)
}

/// Beds over the device's speakers plus virtual ones: gains to the real
/// outputs `[N_POS][N_POS]`, gains to the virtual feeds `[V][N_POS]`.
/// Virtual targets without a pair are imaginary speakers.
pub fn bed_matrix_v(cfg: &Config, v: &Virtualization) -> (Vec<f64>, Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let n_real = real.len();
    let dirs: Vec<(f64, f64)> = real.iter().chain(&v.virt).map(|&i| cfg.angles[i]).collect();
    let extra: Vec<(f64, f64)> = v.dropped.iter().map(|&i| cfg.angles[i]).collect();
    let hull = Hull::with_imaginary(&dirs, &extra);
    let mut gv = vec![0.0; v.virt.len() * N_POS];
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
        } else if let Some(k) = v.virt.iter().position(|&x| x == i) {
            gv[k * N_POS + i] = 1.0;
        } else {
            // Unmatched beds are panned from their standard direction.
            let p = hull.pan(crate::positions::AZ[i], crate::positions::EL[i]);
            for (&r, &x) in real.iter().zip(&p) {
                set(r, i, clean(x));
            }
            for k in 0..v.virt.len() {
                gv[k * N_POS + i] = clean(p[n_real + k]);
            }
        }
    }
    (g, gv, hull.imag)
}

/// AllRAD (max-rE) decoder: one row per real speaker, energy-normalised so the
/// mean output energy over the sphere is 1.
fn allrad_decoder(dirs: &[(f64, f64)], extra_imag: &[(f64, f64)]) -> (Vec<[f64; NCH]>, Vec<(f64, f64)>) {
    let hull = Hull::with_imaginary(dirs, extra_imag);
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
    let (g, _, imag) = scene_matrix_v(cfg, &Virtualization { virt: vec![], pairs: vec![], dropped: vec![] });
    (g, imag)
}

/// The scene by AllRAD over the device's speakers plus virtual ones: gains
/// to the real outputs `[N_POS][NCH]`, to the virtual feeds `[V][NCH]`.
pub fn scene_matrix_v(cfg: &Config, v: &Virtualization) -> (Vec<f64>, Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let dirs: Vec<(f64, f64)> = real.iter().chain(&v.virt).map(|&i| cfg.angles[i]).collect();
    let extra: Vec<(f64, f64)> = v.dropped.iter().map(|&i| cfg.angles[i]).collect();
    let (d, imag) = allrad_decoder(&dirs, &extra);
    let mut g = vec![0.0; N_POS * NCH];
    for (&r, row) in real.iter().zip(&d) {
        for c in 0..NCH {
            g[r * NCH + c] = clean(row[c]);
        }
    }
    let mut gv = vec![0.0; v.virt.len() * NCH];
    for (k, row) in d[real.len()..].iter().enumerate() {
        for c in 0..NCH {
            gv[k * NCH + c] = clean(row[c]);
        }
    }
    (g, gv, imag)
}

/// Energy of every input's response at every output, `[N_POS][n_in]`: the
/// gain (a delta `delay` samples late) plus the filters from that input,
/// summed in time, so a gain and a filter of the same input add coherently.
/// `direct`: filters from plugin inputs (with `sum_diff`, outputs 0 / 1 are
/// A / B and the result is L = A + B, R = A - B). `feeds`: per-feed gains
/// `[V][n_in]` and filters from feeds.
fn path_energy(n_in: usize, gains: &[f32], delay: usize, direct: &[Pair], feeds: Option<(&[f32], &[Pair])>, sum_diff: bool) -> Vec<f32> {
    let mut resp: std::collections::BTreeMap<(usize, usize), Vec<f64>> = std::collections::BTreeMap::new();
    let mut add = |o: usize, i: usize, taps: &[f32], g: f64| {
        let r = resp.entry((o, i)).or_default();
        if r.len() < taps.len().max(delay + 1) {
            r.resize(taps.len().max(delay + 1), 0.0);
        }
        for (d, &x) in r.iter_mut().zip(taps) {
            *d += g * x as f64;
        }
    };
    for p in direct {
        if sum_diff {
            add(0, p.input, &p.taps, 1.0);
            add(1, p.input, &p.taps, if p.output == 0 { 1.0 } else { -1.0 });
        } else {
            add(p.output, p.input, &p.taps, 1.0);
        }
    }
    if let Some((gv, pairs)) = feeds {
        for p in pairs {
            for i in 0..n_in {
                let g = gv[p.input * n_in + i] as f64;
                if g != 0.0 {
                    add(p.output, i, &p.taps, g);
                }
            }
        }
    }
    let mut e = vec![0f32; N_POS * n_in];
    for o in 0..N_POS {
        for i in 0..n_in {
            let g = gains[o * n_in + i] as f64;
            e[o * n_in + i] = match resp.get_mut(&(o, i)) {
                Some(r) => {
                    r[delay] += g;
                    r.iter().map(|x| x * x).sum::<f64>() as f32
                }
                None => (g * g) as f32,
            };
        }
    }
    e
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

/// The status's words for a filter set's block sizes: the largest one worth
/// using, or the one block of a host with a fixed call (`Fir::new_for`).
fn fir_blocks(cfg: &Config, rate: u32, timing: Timing, fir: &Fir, b_max: usize) -> String {
    match (timing, cfg.fixed_quantum.then(|| engine::call_block(cfg.smallest_quantum(rate))).flatten()) {
        (Timing::ZeroLatency, Some(_)) => format!("blocks of {}", fir.small_block()),
        _ => format!("blocks up to {b_max}"),
    }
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
/// D >= 2 MIN_B: pipelined blocks of the largest power of two B <= D / 2
/// (each block's work spread over the next block's calls, delay 2B) plus
/// D - 2B leading zeros; 0 < D < 2 MIN_B: zero-latency blocks and D leading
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
    let (timing, pad) = if d >= 2 * engine::MIN_B {
        let b = 1usize << (usize::BITS - 1 - (d / 2).min(engine::MAX_B).leading_zeros());
        (Timing::Fixed(b), d - 2 * b)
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
    let mut track = None;
    // The positions' own filters' longest tail point and their taps (Kind::Master).
    let mut own_tail: Option<(usize, usize)> = None;
    let mut energy = None;
    let what;
    let tables;
    match kind {
        Kind::Master => {
            let set = if allow_slow { Some(hrtf::set_with_source(&cfg.hrtf)?) } else { hrtf::set_if_cached(&cfg.hrtf) };
            let Some((set, source)) = set else { return Ok(stand_in(kind, cfg, rate)) };
            tables = source;
            if cfg.listener_turns {
                let bank = if allow_slow { Some(hrtf::bank_with_source(&cfg.hrtf, rate)?) } else { hrtf::bank_if_cached(&cfg.hrtf, rate) };
                let Some((bank, _)) = bank else { return Ok(stand_in(kind, cfg, rate)) };
                let dirs = std::array::from_fn(|i| crate::geometry::unit(cfg.angles[i].0, cfg.angles[i].1));
                track = Some(Track { set: set.clone(), bank, dirs, pad: 0 });
            }
            let beds: Vec<usize> = (0..N_POS).filter(|&i| !IS_LFE[i]).collect();
            let dirs: Vec<(f64, f64)> = beds.iter().map(|&i| cfg.angles[i]).collect();
            let (taps, f) = hrtf::filters_at(&set, &dirs, rate as f64);
            // What the positions in use need of those taps, each ear's filter to its own tail
            // point (the set's length is its worst direction's): a fixed call's block may be
            // cut to it (`Fir::new_for_cut`).
            own_tail = Some((f.chunks_exact(taps).map(engine::tail_point).max().unwrap_or(taps), taps));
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
            let mut folded = String::new();
            if cfg.mirror_pairs && !cfg.listener_turns && set.symmetric {
                // The energies are the ears' own, of the positions' own filters.
                energy = Some(path_energy(kind.n_in(), &gains, MARGIN, &pairs, None, false));
                let (m, n) = mirrored(&beds, &dirs, taps, &f);
                pairs = m;
                // A = (L + R) / 2 on FL, B = (L - R) / 2 on FR: an LFE's two equal halves are A alone.
                for i in (0..N_POS).filter(|&i| IS_LFE[i]) {
                    gains[N_POS + i] = 0.0;
                }
                sum_diff = true;
                folded = format!(", {n} mirrored pairs of positions folded (L = A + B, R = A - B)");
            }
            what = format!(
                "HRTF pairs for {} bed channels, {taps} taps, from {} directions measured at {} Hz{folded}",
                beds.len(),
                set.n_measured,
                set.source_rate
            );
        }
        Kind::Decoder => {
            let hp = if allow_slow {
                Some(hrtf::headphone_sh_with_source(&cfg.hrtf, rate)?)
            } else {
                hrtf::headphone_sh_if_cached(&cfg.hrtf, rate)
            };
            let Some((hp, source)) = hp else { return Ok(stand_in(kind, cfg, rate)) };
            tables = source;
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
    let energy = energy.unwrap_or_else(|| path_energy(kind.n_in(), &gains, MARGIN, &pairs, None, sum_diff));
    let (pairs, timing, d) = with_latency(pairs, cfg.latency_ms, rate)?;
    let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1);
    let n_in = pairs.iter().map(|p| p.input).collect::<std::collections::BTreeSet<_>>().len();
    let b_max = best_block(n_in, 2, pairs.len(), taps);
    let fir = match &mut track {
        // The filters follow the listener: every pair can be replaced in place.
        Some(t) => {
            t.pad = d;
            Fir::new_for_replaceable(pairs, timing, b_max, cfg.smallest_quantum(rate), cfg.fixed_quantum)?
        }
        None => {
            let fade = hrtf::fade_taps(f64::from(rate));
            // (the latency's leading zeros are before every filter)
            let need = own_tail.map_or(usize::MAX, |(tail, own)| taps - own + tail + fade);
            Fir::new_for_cut(pairs, timing, b_max, cfg.smallest_quantum(rate), cfg.fixed_quantum, need, fade)?
        }
    };
    let blocks = fir_blocks(cfg, rate, timing, &fir, b_max);
    let fir_cut = fir.cut();
    Ok(Design {
        energy,
        gains,
        live: 0b11,
        fir: Some(fir),
        gain_delay: MARGIN + d,
        latency: (MARGIN + d) as u32,
        sum_diff,
        pending: false,
        no_headroom: false,
        tables: Some(tables),
        feeds: None,
        rendering: format!("headphones: {what} from {} ({:?}, {blocks}{})", cfg.hrtf, timing, cut_note(&fir_cut)),
        imaginary: Vec::new(),
        comp: Compensation::none(),
        bass: None,
        track,
    })
}

/// A design's status: the taps a fixed call's block took off its filters
/// (`Fir::cut`), nothing when they are whole.
fn cut_note(cut: &usize) -> String {
    if *cut == 0 { String::new() } else { format!(", the filters' last {cut} taps cut for the call: under -40 dB of each one's energy") }
}

/// The headphones' filters with mirrored positions folded
/// (`Config::mirror_pairs`), for a mirror-symmetric HRTF set: `f` holds
/// `[position][ear][taps]` for the bed positions `beds` at `dirs`. Outputs 0
/// and 1 are A = (L + R) / 2 and B = (L - R) / 2 (`Design::sum_diff` turns
/// them into the ears). Returns the pairs and how many couples of positions
/// were folded.
/// - Two positions at opposite azimuths (x at the one, y at the other), with
///   n the filter to the ear on a position's own side and r the one to the
///   far ear: L = x n + y r and R = x r + y n, so A = (x + y) (n + r) / 2
///   and B = (x - y) (n - r) / 2: two filters on the positions' sum and
///   difference (`engine::coupled`) where four were. n and r are each the
///   mean of the two sides' (the set's sides agree to rounding).
/// - A position in the median plane hears the same in both ears: A alone,
///   with the mean of its two filters.
/// - A position without a mirror image among the others (angles set by
///   hand): its own A and B, two filters as before.
fn mirrored(beds: &[usize], dirs: &[(f64, f64)], taps: usize, f: &[f32]) -> (Vec<Pair>, usize) {
    let h = |k: usize, ear: usize| &f[(k * 2 + ear) * taps..(k * 2 + ear + 1) * taps];
    let mix = |a: &[f32], b: &[f32], s: f64| -> Vec<f32> { a.iter().zip(b).map(|(&x, &y)| (0.5 * (x as f64 + s * y as f64)) as f32).collect() };
    let same = |a: f64, b: f64| ((a - b).rem_euclid(360.0) - 180.0).abs() > 180.0 - 1e-9;
    let mut pairs = Vec::new();
    let mut couples = 0;
    // (each position is folded with one other at most: two positions in one
    // direction take one image each)
    let mut folded = vec![false; beds.len()];
    for k in 0..beds.len() {
        if folded[k] {
            continue;
        }
        if same(dirs[k].0, -dirs[k].0) {
            pairs.push(Pair { input: beds[k], output: 0, taps: mix(h(k, 0), h(k, 1), 1.0) });
            continue;
        }
        let image = (k + 1..beds.len()).find(|&m| !folded[m] && same(dirs[m].0, -dirs[k].0) && (dirs[m].1 - dirs[k].1).abs() < 1e-9);
        match image {
            Some(m) => {
                let (near, far) = (mix(h(k, 0), h(m, 1), 1.0), mix(h(k, 1), h(m, 0), 1.0));
                pairs.push(Pair { input: engine::coupled(beds[k], beds[m], false), output: 0, taps: mix(&near, &far, 1.0) });
                pairs.push(Pair { input: engine::coupled(beds[k], beds[m], true), output: 1, taps: mix(&near, &far, -1.0) });
                folded[m] = true;
                couples += 1;
            }
            None => {
                pairs.push(Pair { input: beds[k], output: 0, taps: mix(h(k, 0), h(k, 1), 1.0) });
                pairs.push(Pair { input: beds[k], output: 1, taps: mix(h(k, 0), h(k, 1), -1.0) });
            }
        }
    }
    (pairs, couples)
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
    let gains: Vec<f32> = g.iter().map(|&x| x as f32).collect();
    Design {
        energy: path_energy(kind.n_in(), &gains, 0, &[], None, false),
        gains,
        live: 0b11,
        fir: None,
        gain_delay: d,
        latency: d as u32,
        sum_diff: false,
        pending: true,
        no_headroom: false,
        tables: None,
        feeds: None,
        rendering: "headphones: panning while the HRTF tables are built".to_string(),
        imaginary,
        comp: Compensation::none(),
        bass: None,
        track: None,
    }
}

fn compute(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Design, String> {
    if cfg.mode == Mode::Headphones && cfg.test_fir.is_empty() {
        return headphones(kind, cfg, rate, allow_slow);
    }
    if cfg.mode == Mode::Speakers && cfg.test_fir.is_empty() {
        return speakers_mode(kind, cfg, rate, allow_slow);
    }
    let (g, imaginary) = match kind {
        Kind::Master => bed_matrix(cfg),
        Kind::Decoder => scene_matrix(cfg),
    };
    let mut live = speakers(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    if kind == Kind::Master {
        live |= lfe_outputs(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    }
    let mut rendering = "panning (pass-through)".to_string();
    let (mut fir, mut gain_delay) = (None, 0);
    let gains: Vec<f32> = g.iter().map(|&x| x as f32).collect();
    let mut energy = path_energy(kind.n_in(), &gains, 0, &[], None, false);
    if !cfg.test_fir.is_empty() {
        let pairs = load_test_fir(&cfg.test_fir, kind.n_in())?;
        energy = path_energy(kind.n_in(), &gains, 0, &pairs, None, false);
        let (pairs, timing, d) = with_latency(pairs, cfg.latency_ms, rate)?;
        let n_in = pairs.iter().map(|p| p.input).collect::<std::collections::BTreeSet<_>>().len();
        let n_out = pairs.iter().map(|p| p.output).collect::<std::collections::BTreeSet<_>>().len();
        let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1);
        let b_max = best_block(n_in, n_out, pairs.len(), taps);
        for p in &pairs {
            live |= 1 << p.output;
        }
        let f = Fir::new_for(pairs, timing, b_max, cfg.smallest_quantum(rate), cfg.fixed_quantum)?;
        rendering = format!("{rendering} + test filters ({:?}, up to {b_max}-sample blocks)", f.timing);
        fir = Some(f);
        gain_delay = d;
    }
    Ok(Design {
        energy,
        gains,
        live,
        fir,
        gain_delay,
        latency: gain_delay as u32,
        sum_diff: false,
        pending: false,
        no_headroom: false,
        tables: None,
        feeds: None,
        rendering,
        imaginary,
        comp: Compensation::none(),
        bass: None,
        track: None,
    })
}

/// Speakers mode: the device's speakers play what they cover (1:1, VBAP /
/// AllRAD over real + virtual speakers); each virtual speaker's feed goes
/// through crosstalk-cancellation filters to its pair; everything direct is
/// delayed by the filters' modelling delay. No virtual speaker: panning.
fn speakers_mode(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Design, String> {
    let v = virt::choose(cfg)?;
    let n_in = kind.n_in();
    let (g, gv, imaginary) = match kind {
        Kind::Master => bed_matrix_v(cfg, &v),
        Kind::Decoder => scene_matrix_v(cfg, &v),
    };
    let mut live = speakers(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    if kind == Kind::Master {
        live |= lfe_outputs(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    }
    let dropped = if v.dropped.is_empty() { String::new() } else { format!("; no speaker pair for {}: imaginary", virt::names(&v.dropped)) };
    // Distance and level correction: gains and filters scaled here (before
    // their energies are taken), delays in `comp` and as the filters' leading
    // zeros. With nothing set every branch below is exactly what it was.
    let comp = compensation(cfg, rate);
    let note = comp.note(rate);
    let mut gains: Vec<f32> = g.iter().map(|&x| x as f32).collect();
    comp.scale_rows(&mut gains, n_in);
    if v.virt.is_empty() {
        check_direct_limit(0, &comp)?;
        return Ok(Design {
            energy: path_energy(n_in, &gains, 0, &[], None, false),
            gains,
            live,
            fir: None,
            gain_delay: 0,
            latency: comp.max_delay(),
            sum_diff: false,
            pending: false,
            no_headroom: false,
            tables: None,
            feeds: None,
            rendering: format!("speakers: panning, no virtual speaker needed{dropped}{note}"),
            imaginary,
            comp,
            bass: None,
            track: None,
        });
    }
    if cfg.test_virtual_out {
        // Test hook: virtual feed k plays, as plain gains, on the k-th output
        // the device doesn't have (so the gains can be measured).
        let spare: Vec<usize> = (0..N_POS).filter(|&i| cfg.positions >> i & 1 == 0).collect();
        for (k, &o) in spare.iter().take(v.virt.len()).enumerate() {
            for i in 0..n_in {
                gains[o * n_in + i] = gv[k * n_in + i] as f32;
            }
            live |= 1 << o;
        }
        check_direct_limit(0, &comp)?;
        return Ok(Design {
            energy: path_energy(n_in, &gains, 0, &[], None, false),
            gains,
            live,
            fir: None,
            gain_delay: 0,
            latency: comp.max_delay(),
            sum_diff: false,
            pending: false,
            no_headroom: false,
            tables: None,
            feeds: None,
            rendering: format!("speakers (test): virtual {} on spare outputs{note}", virt::names(&v.virt)),
            imaginary,
            comp,
            bass: None,
            track: None,
        });
    }
    let tau = ctc::tau_samples(rate as f64);
    let set = if allow_slow { Some(hrtf::set_with_source(&cfg.hrtf)?) } else { hrtf::set_if_cached(&cfg.hrtf) };
    let Some((set, tables)) = set else {
        // Stand-in: the real speakers only, with the final latency.
        let (g0, imag0) = match kind {
            Kind::Master => bed_matrix(cfg),
            Kind::Decoder => scene_matrix(cfg),
        };
        let d = tau + latency_samples(cfg.latency_ms, rate).min(engine::RING - engine::MAX_N - MAX_GAIN_EXTRA);
        check_direct_limit(d, &comp)?;
        let mut g0: Vec<f32> = g0.iter().map(|&x| x as f32).collect();
        comp.scale_rows(&mut g0, n_in);
        return Ok(Design {
            energy: path_energy(n_in, &g0, 0, &[], None, false),
            gains: g0,
            live,
            fir: None,
            gain_delay: d,
            latency: d as u32 + comp.max_delay(),
            sum_diff: false,
            pending: true,
            no_headroom: false,
            tables: None,
            feeds: None,
            rendering: format!("speakers: panning while the HRTF tables are built{note}"),
            imaginary: imag0,
            comp,
            bass: None,
            track: None,
        });
    };
    // The limits a speaker's delay must keep, before anything is computed or
    // allocated for it (the latency's share is checked again below).
    check_filter_limit(ctc::taps(&set, rate as f64), &comp)?;
    check_direct_limit(tau, &comp)?;
    let mut pairs = Vec::new();
    let mut taps = 0;
    for (k, (&t, &(a, b))) in v.virt.iter().zip(&v.pairs).enumerate() {
        if hrtf::build_cancelled() {
            return Err(hrtf::CANCELLED.to_string());
        }
        let w = ctc::filters(&set, rate as f64, [cfg.angles[a], cfg.angles[b]], cfg.angles[t]);
        taps = w[0].len();
        for (out, mut taps) in [a, b].into_iter().zip(w) {
            if comp.gain[out] != 1.0 {
                taps.iter_mut().for_each(|x| *x = (*x as f64 * comp.gain[out]) as f32);
            }
            pairs.push(Pair { input: k, output: out, taps });
        }
    }
    let gvf: Vec<f32> = gv.iter().map(|&x| x as f32).collect();
    // The energies before the delays: a speaker's delay shifts its gain path
    // and its filters alike, so their alignment at that speaker is unchanged.
    let energy = path_energy(n_in, &gains, tau, &[], Some((&gvf, &pairs)), false);
    // Each filter carries its speaker's delay as leading zeros (the engine
    // stores and multiplies only the non-zero partitions).
    for p in &mut pairs {
        let zeros = comp.delay[p.output] as usize;
        if zeros > 0 {
            let mut taps = vec![0.0f32; zeros];
            taps.extend_from_slice(&p.taps);
            p.taps = taps;
        }
    }
    let (pairs, timing, d) = with_latency(pairs, cfg.latency_ms, rate)?;
    check_direct_limit(tau + d, &comp)?;
    let n_pairs = pairs.len();
    let b_max = best_block(v.virt.len(), 2, n_pairs, taps + d);
    // What the crosstalk filters and the direct feeds need of their taps: each to its own tail
    // point, and the fade-out after it (`Fir::new_for_cut`).
    let fade = hrtf::fade_taps(f64::from(rate));
    let need = pairs.iter().map(|p| engine::tail_point(&p.taps)).max().unwrap_or(0) + fade;
    let fir = Fir::new_for_cut(pairs, timing, b_max, cfg.smallest_quantum(rate), cfg.fixed_quantum, need, fade).map_err(|e| {
        if comp.max_delay() > 0 { format!("{e} (with the speaker distances' delay of up to {} samples)", comp.max_delay()) } else { e }
    })?;
    let fir_cut = fir.cut();
    let pair_names: Vec<String> = v.pairs.iter().map(|&(a, b)| format!("{}/{}", NAMES[a], NAMES[b])).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    Ok(Design {
        energy,
        gains,
        live,
        fir: Some(fir),
        gain_delay: tau + d,
        latency: (tau + d) as u32 + comp.max_delay(),
        sum_diff: false,
        pending: false,
        no_headroom: false,
        tables: Some(tables),
        feeds: Some(Feeds { virt: v.virt.clone(), gains: gvf }),
        rendering: format!(
            "speakers: virtual {} by crosstalk cancellation on {} ({taps} taps, {:.1} ms modelling delay, {:?}{}){dropped}{note}",
            virt::names(&v.virt),
            pair_names.join(", "),
            tau as f64 * 1000.0 / rate as f64,
            timing,
            cut_note(&fir_cut)
        ),
        imaginary,
        comp,
        bass: None,
        track: None,
    })
}

/// Bass management (approach A): the small speakers (a crossover), the
/// bass speakers (the subs, else the full-range speakers), and per crossover
/// group a bus row for each bass speaker: every input's low-band gain onto
/// the group's small speakers (the direct gains before compensation, plus
/// the virtual feeds through the crosstalk filters' low-band pan), summed
/// coherently, at the bass speaker's compensation gain / their number and
/// with its delay. Without a sub, LFE-type inputs go to the full-range
/// speakers too. The bus counts nothing in the energies (user, 2026-12-10: no
/// speaker turned down for the sub's bass; an overload of it is the
/// limiter's).
fn bass_plan(kind: Kind, cfg: &Config, rate: u32, d: &mut Design) -> Result<Option<Bass>, String> {
    if cfg.mode == Mode::Headphones || !cfg.test_fir.is_empty() {
        return Ok(None);
    }
    let n_in = kind.n_in();
    let live = |o: usize| d.live >> o & 1 != 0;
    let virtual_speakers = d.feeds.as_ref().is_some_and(|f| !f.virt.is_empty());
    let mut capped = false;
    let mut small_f = Vec::new();
    for o in (0..N_POS).filter(|&o| live(o) && !IS_LFE[o]) {
        if let Some(mut f) = cfg.crossover[o] {
            if virtual_speakers && f > CROSSOVER_MAX_VIRTUAL {
                f = CROSSOVER_MAX_VIRTUAL;
                capped = true;
            }
            small_f.push((o, f));
        }
    }
    if small_f.is_empty() {
        return Ok(None);
    }
    let mut groups: Vec<f64> = small_f.iter().map(|&(_, f)| f).collect();
    groups.sort_by(f64::total_cmp);
    groups.dedup();
    let small: Vec<(u8, usize)> = small_f.iter().map(|&(o, f)| (o as u8, groups.iter().position(|&g| g == f).unwrap())).collect();
    // The device's LFE-type channels (the scene's design never feeds them,
    // so they are not live there until a bass row targets them).
    let subs: Vec<usize> = (0..N_POS).filter(|&o| cfg.positions >> o & 1 != 0 && IS_LFE[o]).collect();
    let fulls: Vec<usize> = (0..N_POS).filter(|&o| live(o) && !IS_LFE[o] && cfg.crossover[o].is_none()).collect();
    // Without a sub, LFE-type inputs go to the full-range speakers (split, coherent).
    if kind == Kind::Master && subs.is_empty() && !fulls.is_empty() {
        let lfe_g = 10f64.powf(cfg.lfe_gain_db / 20.0);
        for i in (0..N_POS).filter(|&i| IS_LFE[i]) {
            for o in 0..N_POS {
                d.gains[o * n_in + i] = 0.0;
                d.energy[o * n_in + i] = 0.0;
            }
            for &t in &fulls {
                let g = (lfe_g / fulls.len() as f64 * d.comp.gain[t]) as f32;
                d.gains[t * n_in + i] = g;
                d.energy[t * n_in + i] = g * g;
            }
        }
    }
    // Low-band gains onto every output, before compensation.
    let mut low = vec![0f64; N_POS * n_in];
    for o in (0..N_POS).filter(|&o| d.comp.gain[o] > 0.0) {
        for i in 0..n_in {
            low[o * n_in + i] = d.gains[o * n_in + i] as f64 / d.comp.gain[o];
        }
    }
    if let Some(feeds) = d.feeds.as_ref().filter(|f| !f.virt.is_empty()) {
        let v = virt::choose(cfg)?;
        for (k, (&t, &(a, b))) in v.virt.iter().zip(&v.pairs).enumerate() {
            let (pl, pr) = ctc::pan(cfg.angles[t].0, cfg.angles[a].0, cfg.angles[b].0);
            for i in 0..n_in {
                let x = feeds.gains[k * n_in + i] as f64;
                low[a * n_in + i] += x * pl;
                low[b * n_in + i] += x * pr;
            }
        }
    }
    let targets = if subs.is_empty() { fulls.clone() } else { subs };
    let n_rows = if targets.is_empty() { 0 } else { groups.len() * targets.len() };
    if n_rows > BUS_MAX {
        return Err(format!("bass management needs {n_rows} bus rows (crossover groups x bass speakers), more than the {BUS_MAX} supported"));
    }
    let (mut rows, mut bus_gains) = (Vec::new(), Vec::new());
    for g in 0..groups.len() {
        if targets.is_empty() {
            break;
        }
        let bus: Vec<f64> = (0..n_in).map(|i| small.iter().filter(|s| s.1 == g).map(|&(o, _)| low[o as usize * n_in + i]).sum()).collect();
        for &t in &targets {
            d.live |= 1 << t;
            let k = d.comp.gain[t] / targets.len() as f64;
            rows.push(BusRow { group: g, target: t as u8, delay: d.gain_delay as u32 + d.comp.delay[t] });
            bus_gains.extend(bus.iter().map(|&b| (b * k) as f32));
        }
    }
    // Each full-range speaker: the allpass of the group whose small speakers
    // share most of its sources (group 0 when it shares none).
    let full = fulls
        .iter()
        .map(|&f| {
            let share = |g: usize| -> f64 {
                (0..n_in).map(|i| low[f * n_in + i].abs() * small.iter().filter(|s| s.1 == g).map(|&(o, _)| low[o as usize * n_in + i].abs()).sum::<f64>()).sum()
            };
            let best = (0..groups.len()).max_by(|&a, &b| share(a).total_cmp(&share(b))).unwrap_or(0);
            (f as u8, if share(best) > 0.0 { best } else { 0 })
        })
        .collect();
    let r = rate as f64;
    Ok(Some(Bass {
        lp: groups.iter().map(|&f| crossover::lr4_lowpass(f, r)).collect(),
        hp: groups.iter().map(|&f| crossover::lr4_highpass(f, r)).collect(),
        ap: groups.iter().map(|&f| crossover::lr4_allpass(f, r)).collect(),
        dropped: targets.is_empty(),
        targets: targets.iter().map(|&t| t as u8).collect(),
        groups,
        rows,
        bus_gains,
        small,
        full,
        capped,
    }))
}

impl Bass {
    /// For the status: what is high-passed and where its bass goes.
    pub fn describe(&self) -> String {
        let names = |v: &mut dyn Iterator<Item = u8>| v.map(|o| NAMES[o as usize]).collect::<Vec<_>>().join(",");
        let hz = self.groups.iter().map(|f| format!("{f} Hz")).collect::<Vec<_>>().join(", ");
        let to = if self.dropped { "dropped (no speaker plays it)".to_string() } else { names(&mut self.targets.iter().copied()) };
        let cap = if self.capped { format!("; crossover held to {CROSSOVER_MAX_VIRTUAL} Hz with virtual speakers") } else { String::new() };
        format!("{} -> {to} ({hz}){cap}", names(&mut self.small.iter().map(|s| s.0)))
    }
}

/// The part of a configuration a design depends on (the rate is keyed apart).
fn design_key(cfg: &Config) -> Config {
    Config { serial: 0, device: String::new(), allowed_rates: Vec::new(), warnings: Vec::new(), ..cfg.clone() }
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
    if !cfg!(feature = "scene") && kind == Kind::Decoder {
        return Err("built without the scene (the cargo feature `scene`)".to_string());
    }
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
    let mut d = compute(kind, &key, rate, allow_slow)?;
    d.no_headroom = key.test_no_headroom;
    d.bass = bass_plan(kind, &key, rate, &mut d)?;
    // lfe_gain_db is the LFE's own level, not a fold: the beds' headroom counts
    // an LFE-type input at no more than unity level, so a boost turns no other
    // input down while LFE plays (user, 2026-12-10: "volume should match for
    // all types of input"); a cut counts as it is.
    let boost = 10f64.powf(key.lfe_gain_db / 20.0);
    if kind == Kind::Master && boost > 1.0 {
        let scale = (1.0 / (boost * boost)) as f32;
        for o in 0..N_POS {
            for i in (0..N_POS).filter(|&i| IS_LFE[i]) {
                d.energy[o * N_POS + i] *= scale;
            }
        }
    }
    let d = Arc::new(d);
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
    use crate::config::position_index;

    fn cfg(positions: &str) -> Config {
        Config::from_text(&format!("[spatial-audio-active]\npositions={positions}\n"), "")
    }

    /// Built without the cargo feature `scene` (`cargo test --no-default-features
    /// --features mysofa the_scene`): the Master's designs as ever, the scene's refused.
    #[cfg(not(feature = "scene"))]
    #[test]
    fn the_scene_is_refused_without_its_feature() {
        let c = cfg("FL,FR");
        assert!(get(Kind::Master, &c, 48000, false).is_ok());
        let e = get(Kind::Decoder, &c, 48000, false).err().expect("no scene design");
        assert!(e.contains("scene"), "{e}");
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

    const ATMOS: &str = "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR";

    fn with(positions: &str, global: &str, device: &str) -> Config {
        Config::from_text(
            &format!("[spatial-audio-active]\ndevice=dev\npositions={positions}\ntype=speakers\n"),
            &format!("[global]\n{global}\n[device \"dev\"]\n{device}\n"),
        )
    }

    fn spk(device: &str) -> Config {
        with(ATMOS, "mode = speakers\nvirtual = none", device)
    }

    #[test]
    fn compensation_follows_the_formula() {
        let c = spk("distances = FL:2, FR:3\nlevels = FR:-6");
        let k = compensation(&c, 48000);
        assert_eq!(k.delay[0], ((1.0 / 343.0) * 48000.0f64).round() as u32); // 140
        assert_eq!(k.delay[1], 0);
        assert!((k.gain[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((k.gain[1] - 10f64.powf(-6.0 / 20.0)).abs() < 1e-12);
        let fc = position_index("FC").unwrap();
        assert_eq!((k.delay[fc], k.gain[fc]), (0, 1.0)); // unset: as if at d_max
    }

    #[test]
    fn only_positions_the_device_has_count() {
        // FLW is not in the layout: it neither sets d_max nor gets a correction.
        let a = compensation(&spk("distances = FLW:9, FL:2, FR:3\nlevels = FLW:-5"), 48000);
        let b = compensation(&spk("distances = FL:2, FR:3"), 48000);
        assert_eq!((a.delay, a.gain), (b.delay, b.gain));
        // No known position at all: the FL/FR pair the design falls back to gets none.
        let mono = with("MONO", "mode = speakers", "distances = FL:1, FR:3\nlevels = FL:-3");
        assert!(compensation(&mono, 48000).is_none());
        assert!(get(Kind::Master, &mono, 48000, false).unwrap().comp.is_none());
    }

    #[test]
    fn equal_or_single_distance_changes_nothing() {
        for s in ["", "distances = FL:2.5, FR:2.5, FC:2.5", "distances = SL:1.7"] {
            let d = get(Kind::Master, &spk(s), 48000, false).unwrap();
            let base = get(Kind::Master, &spk(""), 48000, false).unwrap();
            assert!(d.comp.is_none(), "{s}");
            assert_eq!((&d.gains, d.latency, d.gain_delay), (&base.gains, base.latency, base.gain_delay), "{s}");
        }
    }

    #[test]
    fn compensation_scales_rows_and_adds_latency() {
        let d = get(Kind::Decoder, &spk("distances = FL:2, FR:3"), 48000, false).unwrap();
        let base = get(Kind::Decoder, &spk(""), 48000, false).unwrap();
        let n = Kind::Decoder.n_in();
        for i in 0..n {
            assert_eq!(d.gains[i], (base.gains[i] as f64 * 2.0 / 3.0) as f32);
            assert_eq!(d.gains[n + i], base.gains[n + i]);
            // The beds' headroom sees the corrected outputs: FL's energy falls by (2/3)^2.
            assert!((d.energy[i] - base.energy[i] * 4.0 / 9.0).abs() <= 1e-5 * base.energy[i]);
            assert_eq!(d.energy[n + i], base.energy[n + i]);
        }
        assert_eq!(d.latency, base.latency + 140);
    }

    #[test]
    fn compensation_only_in_speakers_mode() {
        for mode in ["passthrough", "headphones"] {
            let c = with("FL,FR", &format!("mode = {mode}"), "distances = FL:1, FR:3");
            let d = get(Kind::Master, &c, 48000, false).unwrap();
            assert!(d.comp.is_none(), "{mode}");
        }
    }

    #[test]
    fn levels_alone_add_no_delay() {
        let d = get(Kind::Master, &spk("levels = FL:-3"), 48000, false).unwrap();
        assert_eq!((d.comp.max_delay(), d.gain_delay, d.latency), (0, 0, 0));
        assert!((d.comp.gain[0] - 10f64.powf(-3.0 / 20.0)).abs() < 1e-12);
    }

    #[test]
    fn folded_lfe_follows_its_speakers() {
        // A device without LFE: LFE folds into FL/FR at -6 dB each; FL's row is scaled by FL's gain.
        let c = with("FL,FR,FC,SL,SR,RL,RR,TFL,TFR,TRL,TRR", "mode = speakers\nvirtual = none", "distances = FL:2, FR:3");
        let d = get(Kind::Master, &c, 48000, false).unwrap();
        let lfe = position_index("LFE").unwrap();
        assert_eq!(d.gains[lfe], (0.5f64 * 2.0 / 3.0) as f32); // FL row
        assert_eq!(d.gains[N_POS + lfe], 0.5f32); // FR row
    }

    #[test]
    fn oversized_spread_is_an_error() {
        let mut delay = [0; N_POS];
        delay[0] = (engine::RING - engine::MAX_N) as u32;
        let k = Compensation { delay, gain: [1.0; N_POS] };
        assert!(check_direct_limit(0, &k).is_ok());
        assert!(check_direct_limit(1, &k).is_err());
    }

    #[test]
    fn a_filter_with_its_delay_must_fit_the_engine() {
        let delayed = |d: usize| {
            let mut delay = [0; N_POS];
            delay[0] = d as u32;
            Compensation { delay, gain: [1.0; N_POS] }
        };
        assert!(check_filter_limit(597, &delayed(engine::MAX_TAPS - 597)).is_ok());
        assert!(check_filter_limit(597, &delayed(engine::MAX_TAPS - 596)).is_err());
        assert!(check_filter_limit(597, &delayed(u32::MAX as usize)).is_err());
    }

    #[test]
    fn a_design_at_the_direct_limit_builds() {
        // 7.1.4 without virtual speakers at 48 kHz: the history holds RING - MAX_N samples of delay.
        let limit = engine::RING - engine::MAX_N;
        let metres = limit as f64 * crate::objects::SPEED_OF_SOUND / 48000.0;
        let at = |fr: f64| get(Kind::Master, &spk(&format!("distances = FL:0.2, FR:{fr}")), 48000, false);
        let d = at(0.2 + metres).unwrap();
        assert_eq!((d.comp.max_delay() as usize, d.latency as usize), (limit, limit));
        let e = at(0.2 + metres + crate::objects::SPEED_OF_SOUND / 48000.0).err().unwrap(); // one sample more
        assert!(e.contains("speaker distances"), "{e}");
    }

    #[test]
    fn direct_sound_never_reads_past_the_history() {
        // Regression for the overread that was there before: speakers mode with virtual
        // speakers (stereo; the stand-in without cached tables) at 88.2-192 kHz,
        // latency_ms at its maximum.
        for rate in [88200u32, 96000, 176400, 192000] {
            let max_ms = (engine::RING - engine::MAX_N) as f64 * 1000.0 / rate as f64;
            let c = with("FL,FR", &format!("mode = speakers\nlatency_ms = {max_ms}"), "");
            if let Ok(d) = get(Kind::Master, &c, rate, false) {
                assert!(d.gain_delay + d.comp.max_delay() as usize + engine::MAX_N <= engine::RING, "{rate}");
            }
        }
    }

    fn bass_cfg(positions: &str, settings: &str) -> Config {
        Config::from_text(&format!("[a]\nserial=1\ndevice=d\npositions={positions}\ntype=speakers\n"), &format!("[device \"d\"]\n{settings}"))
    }

    fn pos(n: &str) -> usize {
        NAMES.iter().position(|m| *m == n).unwrap()
    }

    #[test]
    fn no_crossover_means_no_bass_plan() {
        for (p, mode) in [("FL,FR,FC,LFE,RL,RR,SL,SR", "passthrough"), ("FL,FR,FC,LFE,RL,RR,SL,SR", "speakers\nvirtual = none")] {
            assert!(get(Kind::Master, &bass_cfg(p, &format!("mode = {mode}\n")), 48000, true).unwrap().bass.is_none());
        }
    }

    #[test]
    fn small_mains_send_their_bass_to_the_sub() {
        let c = bass_cfg("FL,FR,FC,LFE,RL,RR,SL,SR", "mode = passthrough\ncrossover = FL:80, FR:80, FC:80, RL:80, RR:80, SL:80, SR:80\n");
        let d = get(Kind::Master, &c, 48000, true).unwrap();
        let b = d.bass.as_ref().expect("a bass plan");
        assert_eq!((b.groups.clone(), b.rows.len(), b.small.len(), b.full.len()), (vec![80.0], 1, 7, 0));
        assert_eq!(b.rows[0].target as usize, pos("LFE"));
        let g = |n: &str| b.bus_gains[pos(n)];
        assert_eq!((g("FL"), g("FC"), g("LFE")), (1.0, 1.0, 0.0));
    }

    #[test]
    fn bass_without_a_sub_goes_to_the_full_range_speakers() {
        let c = bass_cfg("FL,FR,FC,SL,SR", "mode = passthrough\ncrossover = SL:80, SR:80\n");
        let b = get(Kind::Master, &c, 48000, true).unwrap().bass.clone().expect("a bass plan");
        let targets: Vec<usize> = b.rows.iter().map(|r| r.target as usize).collect();
        assert_eq!(targets, vec![pos("FL"), pos("FR"), pos("FC")]);
        for r in 0..3 {
            assert!((b.bus_gains[r * N_POS + pos("SL")] - 1.0 / 3.0).abs() < 1e-6, "row {r}");
        }
    }

    #[test]
    fn lfe_without_a_sub_goes_to_the_full_range_speakers() {
        let d = get(Kind::Master, &bass_cfg("FL,FR,FC,SL,SR", "mode = passthrough\ncrossover = SL:80, SR:80\n"), 48000, true).unwrap();
        let lfe = pos("LFE");
        for n in ["FL", "FR", "FC"] {
            assert!((d.gains[pos(n) * N_POS + lfe] - 1.0 / 3.0).abs() < 1e-6, "{n}: {}", d.gains[pos(n) * N_POS + lfe]);
        }
        for n in ["SL", "SR"] {
            assert_eq!(d.gains[pos(n) * N_POS + lfe], 0.0, "{n}");
        }
    }

    #[test]
    fn all_small_no_sub_drops_the_bass() {
        let b = get(Kind::Master, &bass_cfg("FL,FR", "mode = passthrough\ncrossover = FL:80, FR:80\n"), 48000, true).unwrap().bass.clone().expect("a bass plan");
        assert!(b.dropped && b.rows.is_empty() && b.small.len() == 2);
    }

    #[test]
    fn rows_carry_the_bass_speakers_timing() {
        let c = bass_cfg("FL,FR,FC,LFE,RL,RR,SL,SR", "mode = speakers\nvirtual = none\ncrossover = FL:80, FR:80\ndistances = FL:2, FR:2, LFE:1, FC:3\n");
        let d = get(Kind::Master, &c, 48000, true).unwrap();
        let b = d.bass.as_ref().expect("a bass plan");
        assert!(d.comp.delay[pos("LFE")] > 0);
        assert_eq!(b.rows, vec![BusRow { group: 0, target: pos("LFE") as u8, delay: d.gain_delay as u32 + d.comp.delay[pos("LFE")] }]);
    }

    #[test]
    fn virtual_speakers_cap_the_crossover() {
        let d = get(Kind::Master, &bass_cfg("FL,FR,LFE", "mode = speakers\ncrossover = FL:200, FR:200\n"), 48000, true).unwrap();
        let b = d.bass.as_ref().expect("a bass plan");
        assert_eq!((b.groups.clone(), b.capped), (vec![CROSSOVER_MAX_VIRTUAL], true));
    }

    #[test]
    fn the_scene_follows_the_same_routing() {
        let c = bass_cfg("FL,FR,FC,LFE,RL,RR,SL,SR", "mode = passthrough\ncrossover = FL:80, FR:80, SL:80, SR:80\n");
        let d = get(Kind::Decoder, &c, 48000, true).unwrap();
        let b = d.bass.as_ref().expect("a bass plan");
        for k in 0..NCH {
            let want: f32 = ["FL", "FR", "SL", "SR"].iter().map(|n| d.gains[pos(n) * NCH + k]).sum();
            assert!((b.bus_gains[k] - want).abs() < 1e-6, "ACN {k}");
        }
    }

    #[test]
    fn too_many_bus_rows_are_refused() {
        let c = bass_cfg("FL,FR,FC,SL,SR,RL,RR,TFL,TFR,TRL,TRR,TFC,TRC,FLW,FRW,RLC,RRC", "mode = passthrough\ncrossover = RLC:80, RRC:100\n");
        let e = get(Kind::Master, &c, 48000, true).err().expect("refused: 2 groups x 15 speakers");
        assert!(e.contains("bus rows"), "{e}");
    }

    #[test]
    fn full_range_speakers_get_the_allpass_of_their_group() {
        let b = get(Kind::Master, &bass_cfg("FL,FR,FC,LFE,SL,SR", "mode = passthrough\ncrossover = SL:80, SR:80\n"), 48000, true).unwrap().bass.clone().expect("a bass plan");
        assert!(b.full.contains(&(pos("FL") as u8, 0)), "{:?}", b.full);
    }

    #[test]
    fn an_lfe_boost_turns_no_other_input_down() {
        // lfe_gain_db is the LFE's own level (user, 2026-12-10: "volume should
        // match for all types of input"): the beds' headroom does not count a
        // boost, so no other input dips while LFE plays; a cut counts as it is.
        // A 7.1 stream: its eight inputs busy.
        let busy: Vec<usize> = ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"].iter().map(|n| NAMES.iter().position(|m| m == n).unwrap()).collect();
        let worst = |d: &Design| (0..N_POS).map(|o| busy.iter().map(|&i| d.energy[o * N_POS + i] as f64).sum::<f64>()).fold(0.0, f64::max);
        let s71 = |db: &str| Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,RL,RR,SL,SR\ntype=speakers\n", &format!("[global]\nmode = passthrough\nlfe_gain_db = {db}\n"));
        let d = get(Kind::Master, &s71("10"), 48000, true).unwrap();
        assert!(worst(&d) <= 1.0 + 1e-6, "7.1 into 7.1 with LFE +10 dB: energy {} (a headroom dip)", worst(&d));
        // Folded into FL/FR (stereo): the LFE's share counts at unity level, not boosted.
        let st = |db: &str| Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", &format!("[global]\nmode = passthrough\nlfe_gain_db = {db}\n"));
        let lfe = NAMES.iter().position(|n| *n == "LFE").unwrap();
        let e = |db: &str| get(Kind::Master, &st(db), 48000, true).unwrap().energy[lfe];
        assert!((e("10") - e("0")).abs() < 1e-6, "LFE +10 dB folded into FL: {} vs {}", e("10"), e("0"));
        assert!((e("-10") - 0.1 * e("0")).abs() < 1e-6, "a cut counts at its level: {} vs {}", e("-10"), 0.1 * e("0"));
    }

    #[test]
    fn an_asymmetric_pair_silences_no_direction() {
        // Speakers mode on stereo with FR at -28: no mirrored pair, so every
        // virtual target is dropped into the hull as an imaginary speaker. Every
        // bed input still has unit power and no scene direction falls silent.
        let c = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[global]\nmode=speakers\nangles = FR:-28\n");
        let v = crate::virt::choose(&c).unwrap();
        assert!(v.virt.is_empty() && !v.dropped.is_empty());
        let (g, _, _) = bed_matrix_v(&c, &v);
        for i in (0..N_POS).filter(|&i| !IS_LFE[i]) {
            let p: f64 = (0..N_POS).map(|o| g[o * N_POS + i].powi(2)).sum();
            assert!((p - 1.0).abs() < 1e-9, "{}: power {p}", NAMES[i]);
        }
        let (d, _, _) = scene_matrix_v(&c, &v);
        let power = |az: f64, el: f64| {
            let y = crate::sh::sh(az, el);
            (0..N_POS).map(|o| (0..NCH).map(|k| d[o * NCH + k] * y[k]).sum::<f64>().powi(2)).sum::<f64>()
        };
        let front = power(0.0, 0.0);
        for el in [-60.0, -30.0, 0.0, 30.0, 60.0, 90.0] {
            for az in (-6..6).map(|k| 30.0 * k as f64) {
                let rel = 10.0 * (power(az, el) / front).log10();
                assert!(rel > -12.0, "({az}, {el}): {rel:.1} dB below the front");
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
