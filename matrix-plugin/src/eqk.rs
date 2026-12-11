//! The kernelizer (per-speaker EQ, v3 item 9; the user's idea, 2026-12-10):
//! on the worker, a device's EQ curves become what the audio thread runs.
//! A ParametricEQ becomes biquad chains packed into blocks of 8 lanes (SoA:
//! one vector per coefficient and state), each block run by the precompiled
//! fused kernel specialized to its section count (`PEQ_TILE`, 1 to 32
//! sections, the section loop unrolled), chosen by table lookup; the
//! coefficients are data (the user chose precompiled variants over machine
//! code generated at run time).

use std::ptr;
use std::sync::{Arc, Mutex, Weak};

use crate::config::{ALL, Config};
use crate::engine::{self, Fir, History, Pair, Timing};
use crate::eq::{self, Kind};
use crate::fused::{Bits, GWORDS, Silence, section};
use crate::kernel::TILE;
use crate::CHUNK;
use crate::positions::{NAMES, N_POS};

/// Lanes per block: two AVX2 vectors of f64 per coefficient and state (the
/// bass stage's lanes: the two share `fused::section`).
pub const LANES: usize = crate::fused::LANES;

/// One section's coefficients for the lanes: b0, b1, b2, a1, a2.
pub type Coefs = [[f64; LANES]; 5];
/// One section's state for the lanes: z1, z2.
pub type State = [[f64; LANES]; 2];

/// A precompiled kernel: one tile of `tl` samples at `t` of the block's
/// channels, in place in `outs`; returns how many lanes it reset (state not
/// finite).
pub type PeqFn = unsafe fn(&mut PeqBlock, &[*mut f32], usize, usize) -> u64;

/// Up to LANES channels' biquad chains, `s` sections each (shorter chains
/// padded with identity sections, which pass the signal unchanged).
pub struct PeqBlock {
    pub n: usize,
    pub ch: [u8; LANES],
    pub s: usize,
    pub c: Vec<Coefs>,
    pub z: Vec<State>,
    pub f: PeqFn,
}

impl PeqBlock {
    /// Back to silence.
    pub fn clear(&mut self) {
        self.z.iter_mut().for_each(|z| *z = [[0.0; LANES]; 2]);
    }
}

macro_rules! peq_table {
    ($($s:literal)*) => {
        [peq_none, $(peq_tile::<$s>),*]
    };
}

/// `PEQ_TILE[s]`: the kernel for `s` sections (index 0 unused), every one
/// compiled ahead of time.
pub static PEQ_TILE: [PeqFn; 33] = peq_table!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);

unsafe fn peq_none(_: &mut PeqBlock, _: &[*mut f32], _: usize, _: usize) -> u64 {
    0
}

/// The kernel for S sections: the block's channels gathered into a tile of
/// vectors, each sample through the S sections (unrolled; one multiply-add
/// on each recursive path, the sections' recursions overlapping), scattered
/// back in place. A lane whose input tile is silent and whose state is
/// exactly zero is skipped: its output is already what the chain gives, so
/// skipping it changes no bit, in any call size. A lane whose state is not
/// finite after the tile (an input that overflowed in the mix) starts over
/// from silence, its tile silenced, and is counted: one check per tile.
#[allow(clippy::needless_range_loop)]
unsafe fn peq_tile<const S: usize>(b: &mut PeqBlock, outs: &[*mut f32], t: usize, tl: usize) -> u64 {
    debug_assert!(b.s == S && b.c.len() >= S && b.z.len() >= S && tl <= TILE);
    // The block was built with S sections (`kernelize_peq`): no checks here.
    let (cs, zs) = unsafe { (&*(b.c.as_ptr() as *const [Coefs; S]), &mut *(b.z.as_mut_ptr() as *mut [State; S])) };
    let mut v = [[0.0f64; LANES]; TILE];
    let mut live = 0u32;
    for l in 0..b.n {
        let x = unsafe { std::slice::from_raw_parts(outs[b.ch[l] as usize].add(t), tl) };
        let at_rest = zs.iter().all(|z| z[0][l] == 0.0 && z[1][l] == 0.0);
        if at_rest && x.iter().fold(0u32, |m, v| m | (v.to_bits() & 0x7fff_ffff)) == 0 {
            continue;
        }
        live |= 1 << l;
        for k in 0..tl {
            v[k][l] = x[k] as f64;
        }
    }
    if live == 0 {
        return 0;
    }
    let mut z = *zs;
    for vk in v[..tl].iter_mut() {
        let mut x = *vk;
        for s in 0..S {
            x = section(&cs[s], &mut z[s], &x);
        }
        *vk = x;
    }
    let mut reset = 0;
    if z.iter().flatten().flatten().fold(false, |bad, v| bad | !v.is_finite()) {
        for l in 0..b.n {
            if z.iter().any(|zs| !(zs[0][l].is_finite() && zs[1][l].is_finite())) {
                for zs in z.iter_mut() {
                    zs[0][l] = 0.0;
                    zs[1][l] = 0.0;
                }
                for vk in v[..tl].iter_mut() {
                    vk[l] = 0.0;
                }
                reset += 1;
            }
        }
    }
    *zs = z;
    for l in (0..b.n).filter(|l| live >> l & 1 != 0) {
        let y = unsafe { std::slice::from_raw_parts_mut(outs[b.ch[l] as usize].add(t), tl) };
        for k in 0..tl {
            y[k] = v[k][l] as f32;
        }
    }
    reset
}

/// The identity section: passes the signal unchanged (exactly: y = 1 x + 0).
const IDENTITY: [f64; 5] = [1.0, 0.0, 0.0, 0.0, 0.0];

/// Channels' chains (`(channel, sections)`, at most 32 sections) packed into
/// blocks of LANES: the longest chains together (less padding), each block's
/// section count its longest chain's, the others padded with identities.
pub fn kernelize_peq(chains: &[(u8, Vec<[f64; 5]>)]) -> Vec<PeqBlock> {
    let mut order: Vec<&(u8, Vec<[f64; 5]>)> = chains.iter().filter(|c| !c.1.is_empty()).collect();
    order.sort_by_key(|c| std::cmp::Reverse(c.1.len()));
    order
        .chunks(LANES)
        .map(|ch| {
            let s = ch.iter().map(|c| c.1.len()).max().unwrap_or(1).min(32);
            let mut b = PeqBlock { n: ch.len(), ch: [0; LANES], s, c: vec![[[0.0; LANES]; 5]; s], z: vec![[[0.0; LANES]; 2]; s], f: PEQ_TILE[s] };
            for (l, (channel, secs)) in ch.iter().enumerate() {
                b.ch[l] = *channel;
                for (k, c) in b.c.iter_mut().enumerate() {
                    let sec = secs.get(k).copied().unwrap_or(IDENTITY);
                    for (cj, &x) in c.iter_mut().zip(&sec) {
                        cj[l] = x;
                    }
                }
            }
            b
        })
        .collect()
}

/// The radius of a section's poles (the roots of z^2 + a1 z + a2).
fn pole_radius(a1: f64, a2: f64) -> f64 {
    let disc = a1 * a1 - 4.0 * a2;
    if disc < 0.0 {
        a2.max(0.0).sqrt()
    } else {
        let r = disc.sqrt();
        ((-a1 + r) / 2.0).abs().max(((-a1 - r) / 2.0).abs())
    }
}

/// Samples a chain started from silence needs before its output is the one
/// it would have had all along, to 1e-8 of the signal: x / ln(1/r) for its
/// slowest pole r (x = 21.5, as bass management's settle-in).
pub fn settle_samples(sections: &[[f64; 5]]) -> usize {
    let r = sections.iter().map(|c| pole_radius(c[3], c[4])).fold(0.0, f64::max);
    if r <= 0.0 { 0 } else { (21.5 / -r.ln()).ceil() as usize }
}

/// A GraphicEQ's minimum-phase FIR at `rate` (real cepstrum, f64): the
/// curve on a fine grid, designed at the engine's longest filter, then cut
/// to the shortest length within 0.05 dB of the curve (see below); and the
/// largest deviation (dB) of the FIR's magnitude from the curve between
/// max(20 Hz, the lowest point) and min(20 kHz, 0.45 x rate).
pub fn graphic_fir(points: &[(f64, f64)], rate: f64) -> (Vec<f32>, f64) {
    use realfft::RealFftPlanner;
    use realfft::num_complex::Complex64;
    let n_max = crate::engine::MAX_TAPS;
    let m = (4 * n_max).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let (fwd, inv) = (planner.plan_fft_forward(m), planner.plan_fft_inverse(m));
    let bin_hz = rate / m as f64;
    let ln_gain = std::f64::consts::LN_10 / 20.0;
    // The real cepstrum of the log magnitude (even), folded onto its causal
    // half, exponentiated: the minimum-phase spectrum with that magnitude.
    let mut spec: Vec<Complex64> = (0..m / 2 + 1).map(|k| Complex64::new(crate::eq::graphic_db(points, k as f64 * bin_hz) * ln_gain, 0.0)).collect();
    let mut cep = vec![0.0f64; m];
    let _ = inv.process(&mut spec, &mut cep);
    cep.iter_mut().for_each(|x| *x /= m as f64);
    cep[1..m / 2].iter_mut().for_each(|x| *x *= 2.0);
    cep[m / 2 + 1..].iter_mut().for_each(|x| *x = 0.0);
    let mut min = fwd.make_output_vec();
    let _ = fwd.process(&mut cep, &mut min);
    min.iter_mut().for_each(|c| *c = c.exp());
    let mut h = vec![0.0f64; m];
    let _ = inv.process(&mut min, &mut h);
    h.iter_mut().for_each(|x| *x /= m as f64);
    // The engine's longest filter, then as short as the curve allows: of the
    // lengths where the tail falls below -60, -70, -80, -90 or -120 dB of
    // the energy, the shortest whose deviation stays within 0.05 dB (half
    // the 0.1 dB target); else the whole length, its last taps tapered (less
    // ripple where the curve needs more time than the engine has).
    h.truncate(n_max);
    let (lo, hi) = (points.first().map_or(20.0, |p| p.0).max(20.0), 20000.0f64.min(0.45 * rate));
    let mut padded = vec![0.0f64; m];
    let mut sp = fwd.make_output_vec();
    let mut deviation = |taps: &[f64]| -> f64 {
        padded.iter_mut().for_each(|x| *x = 0.0);
        padded[..taps.len()].copy_from_slice(taps);
        let _ = fwd.process(&mut padded, &mut sp);
        (1..m / 2 + 1)
            .map(|k| k as f64 * bin_hz)
            .zip(&sp[1..])
            .filter(|(f, _)| (lo..=hi).contains(f))
            .map(|(f, c)| (20.0 * c.norm().log10() - crate::eq::graphic_db(points, f)).abs())
            .fold(0.0f64, f64::max)
    };
    let total: f64 = h.iter().map(|x| x * x).sum();
    let trimmed = |floor: f64| {
        let (mut len, mut tail) = (h.len(), 0.0);
        while len > 1 && tail + h[len - 1] * h[len - 1] <= floor * total {
            tail += h[len - 1] * h[len - 1];
            len -= 1;
        }
        len
    };
    let mut chosen = None;
    for floor in [1e-6, 1e-7, 1e-8, 1e-9, 1e-12] {
        let len = trimmed(floor);
        if len < n_max {
            let dev = deviation(&h[..len]);
            if dev <= 0.05 {
                chosen = Some((len, dev));
                break;
            }
        }
    }
    let (len, dev) = chosen.unwrap_or_else(|| {
        let w = 256.min(n_max / 8);
        for i in 0..w {
            h[n_max - w + i] *= 0.5 * (1.0 + (std::f64::consts::PI * (i as f64 + 1.0) / (w as f64 + 1.0)).cos());
        }
        (n_max, deviation(&h))
    });
    h.truncate(len);
    (h.iter().map(|&x| x as f32).collect(), dev)
}

/// A GraphicEQ at run time: the project's convolution engine (zero latency)
/// on the EQ's own inputs, the device's channels after the crossfade; dense
/// slots, one per channel with a curve.
pub struct Geq {
    /// Shared by every EqRun of the process with the same pairs and layout
    /// (`shared_fir`).
    fir: Arc<Fir>,
    st: engine::State,
    hist: History<EQ_RING>,
    ch: Vec<u8>,
    /// The chunk each slot reads (dense x CHUNK) and its granule bits.
    x: Vec<f32>,
    bits: Vec<Bits>,
    now: u64,
    /// Samples its state has run since it started mid-signal (its stored
    /// past before that is silence, not the signal); u64::MAX when it
    /// started with the instance's signal (at instantiate, or after a pause
    /// starts the signal over), whose past was silence.
    pub age: u64,
}

impl Geq {
    /// One chunk of `len` samples, in place: each channel's samples copied
    /// out, pushed into the history, its output cleared, then the filters
    /// added back, the engine's block following `want_n` (the call's length,
    /// capped at the chunk).
    unsafe fn chunk(&mut self, outs: &[*mut f32], len: usize, want_n: usize) -> u64 {
        let n = self.ch.len();
        let mut replaced = 0;
        let mut ins = [ptr::null::<f32>(); N_POS];
        let mut dst = [ptr::null_mut::<f32>(); N_POS];
        for k in 0..n {
            let o = outs[self.ch[k] as usize];
            let x = &mut self.x[k * CHUNK..k * CHUNK + len];
            x.copy_from_slice(unsafe { std::slice::from_raw_parts(o, len) });
            if self.hist.push_scan(k, x, &mut self.bits[k]).non_finite {
                // A sample that is not finite (an overflow in the mix) is zeroed
                // and counted, as the NaN guard does (push_scan wrote nothing).
                for v in x.iter_mut().filter(|v| !v.is_finite()) {
                    *v = 0.0;
                    replaced += 1;
                }
                self.hist.push_scan(k, x, &mut self.bits[k]);
            }
            unsafe { ptr::write_bytes(o, 0, len) };
            ins[k] = x.as_ptr();
            dst[k] = o;
        }
        self.hist.advance(len);
        let silence = Silence { bits: &self.bits[..n], g0: 0 };
        unsafe { self.st.render(&self.fir, &ins[..n], &dst[..n], len, &silence, &self.hist, 0, self.now, want_n, None) };
        self.now += len as u64;
        self.age = self.age.saturating_add(len as u64);
        replaced
    }

    /// As `chunk`, a second filter of the same layout (an edit's) rendered
    /// from the same input transforms into `outs2`: the old filter into
    /// `outs`, the new one into `outs2` (`can_take_over`).
    unsafe fn chunk_pair(&mut self, fir2: &Fir, outs: &[*mut f32], outs2: &[*mut f32], len: usize, want_n: usize) -> u64 {
        let n = self.ch.len();
        let mut replaced = 0;
        let mut ins = [ptr::null::<f32>(); N_POS];
        let (mut dst, mut dst2) = ([ptr::null_mut::<f32>(); N_POS], [ptr::null_mut::<f32>(); N_POS]);
        for k in 0..n {
            let (o, o2) = (outs[self.ch[k] as usize], outs2[self.ch[k] as usize]);
            let x = &mut self.x[k * CHUNK..k * CHUNK + len];
            x.copy_from_slice(unsafe { std::slice::from_raw_parts(o, len) });
            if self.hist.push_scan(k, x, &mut self.bits[k]).non_finite {
                for v in x.iter_mut().filter(|v| !v.is_finite()) {
                    *v = 0.0;
                    replaced += 1;
                }
                self.hist.push_scan(k, x, &mut self.bits[k]);
            }
            unsafe { ptr::write_bytes(o, 0, len) };
            unsafe { ptr::write_bytes(o2, 0, len) };
            ins[k] = x.as_ptr();
            (dst[k], dst2[k]) = (o, o2);
        }
        self.hist.advance(len);
        let silence = Silence { bits: &self.bits[..n], g0: 0 };
        unsafe { self.st.render_pair(&self.fir, &dst[..n], fir2, &dst2[..n], &ins[..n], len, &silence, &self.hist, 0, self.now, want_n) };
        self.now += len as u64;
        self.age = self.age.saturating_add(len as u64);
        replaced
    }

    /// At the end of a takeover: this (the new) GraphicEQ continues on the
    /// state `from` (the old one) ran, the second filter's sums becoming the
    /// playing ones; `from` keeps this one's unused state, to be freed with
    /// it. Swaps only (no allocation).
    pub fn take_state(&mut self, from: &mut Geq) {
        std::mem::swap(&mut self.st, &mut from.st);
        std::mem::swap(&mut self.hist, &mut from.hist);
        std::mem::swap(&mut self.now, &mut from.now);
        std::mem::swap(&mut self.age, &mut from.age);
        self.st.switch_to_second();
    }
}

/// Starts a takeover if `new` can take over `running`'s state: the running
/// state forgets any earlier second filter, and the samples its crossfade
/// waits come back; None for an edit that starts from silence.
pub fn start_takeover(running: &mut EqRun, new: &EqRun) -> Option<usize> {
    if !can_take_over(running, new) {
        return None;
    }
    let g = running.geq.as_deref_mut()?;
    g.st.forget_second();
    Some(takeover_wait(new.ready_after, g.age))
}

/// A takeover is over: `new`'s GraphicEQ continues on the state `old` ran
/// (`Geq::take_state`).
pub fn finish_takeover(new: &mut EqRun, old: &mut EqRun) {
    if let (Some(n), Some(o)) = (new.geq.as_deref_mut(), old.geq.as_deref_mut()) {
        n.take_state(o);
    }
}

/// Samples a takeover's crossfade waits: the part of the new filter's
/// length (`longest` taps) its state has not run yet.
pub fn takeover_wait(longest: usize, age: u64) -> usize {
    (longest as u64).saturating_sub(age) as usize
}

/// An edit `new` can take over `running`'s state: both a GraphicEQ alone,
/// on the same channels, of the same layout (block sizes and lanes), the
/// running one complete.
pub fn can_take_over(running: &EqRun, new: &EqRun) -> bool {
    match (running.geq.as_ref(), new.geq.as_ref()) {
        (Some(a), Some(b)) => running.peq.is_empty() && new.peq.is_empty() && !running.pending && !new.pending && a.ch == b.ch && a.fir.same_layout(&b.fir),
        _ => false,
    }
}

/// A device's EQ as one plugin instance runs it (built on the worker with
/// every design, kept by the instance while `key` stays the same).
pub struct EqRun {
    /// The curves, the active type, the toggle, the rate and the channels.
    pub key: u64,
    /// The channels it changes.
    pub chans: u64,
    pub peq: Vec<PeqBlock>,
    pub geq: Option<Box<Geq>>,
    /// Samples it needs, started from silence, before it is exact (an edit's
    /// new EQ fades in after them): its chains' settle-in, or its longest FIR.
    pub ready_after: usize,
    /// Its curves' warnings and what it plays, for the status.
    pub warnings: Vec<String>,
    pub describe: String,
    /// A GraphicEQ was left out because its FIR was not built yet (a new
    /// instance never designs one on PipeWire's main thread): the worker
    /// builds it and publishes the whole EQ, which then fades in.
    pub pending: bool,
}

impl EqRun {
    /// Back to silence (a new start of the instance's signal). Not on the
    /// audio thread: a GraphicEQ's engine state is rebuilt.
    pub fn reset(&mut self) {
        self.peq.iter_mut().for_each(PeqBlock::clear);
        if let Some(g) = self.geq.as_mut() {
            g.st = engine::State::new_pair(&g.fir);
            g.hist.restart();
            g.now = engine::CLOCK_START;
            g.age = u64::MAX;
        }
    }
}

/// The EQ of `cfg` (its active type's curves, read by `Config::load`) over
/// the design's live outputs `live` at `rate`; None without one. Without
/// `allow_slow` a GraphicEQ whose FIR is neither in memory nor on disk is
/// left out (`EqRun::pending`).
pub fn build(cfg: &Config, rate: u32, live: u64, allow_slow: bool) -> Option<Box<EqRun>> {
    let kind = cfg.eq?;
    if cfg.eq_text.is_empty() {
        return None;
    }
    let r = rate as f64;
    let mut warnings = Vec::new();
    let mut per: Vec<(u8, eq::Curve)> = Vec::new();
    for (pos, text) in &cfg.eq_text {
        let curve = eq::parse(kind, text);
        let name = if *pos == ALL { "all" } else { NAMES[*pos as usize] };
        warnings.extend(curve.warnings.iter().map(|w| format!("eq {name}: {w}")));
        if curve.is_empty() {
            warnings.push(format!("eq {name}: nothing in it plays"));
        } else if *pos == ALL {
            per.extend((0..N_POS).filter(|&c| live >> c & 1 != 0).map(|c| (c as u8, curve.clone())));
        } else if live >> *pos & 1 != 0 {
            per.push((*pos, curve));
        }
    }
    let (mut chans, mut ready_after, mut peq, mut geq, mut pending) = (0u64, 0usize, Vec::new(), None, false);
    match kind {
        Kind::Parametric => {
            let mut chains = Vec::new();
            for (ch, c) in &per {
                let mut secs = Vec::new();
                for f in &c.filters {
                    match eq::biquad(f, r) {
                        Some(b) if pole_radius(b[3], b[4]) >= 1.0 => {
                            warnings.push(format!("eq {}: the filter at {} Hz does not decay (its poles are on the unit circle): dropped", NAMES[*ch as usize], f.fc))
                        }
                        Some(b) => secs.push(b),
                        None => warnings.push(format!("eq {}: the filter at {} Hz is at or above half the rate ({rate} Hz): dropped", NAMES[*ch as usize], f.fc)),
                    }
                }
                if !secs.is_empty() {
                    ready_after = ready_after.max(settle_samples(&secs));
                    chans |= 1 << ch;
                    chains.push((*ch, secs));
                }
            }
            peq = kernelize_peq(&chains);
        }
        Kind::Graphic if !per.is_empty() => {
            let (mut pairs, mut chs, mut longest) = (Vec::new(), Vec::new(), 0);
            for (ch, c) in &per {
                let Some(designed) = cached_fir(&c.points, rate, allow_slow) else {
                    pending = true;
                    warnings.push(format!("eq {}: the GraphicEQ is being built", NAMES[*ch as usize]));
                    continue;
                };
                let (h, dev) = (designed.0.clone(), designed.1);
                if dev > 0.1 {
                    warnings.push(format!(
                        "eq {}: plays within {dev:.2} dB of the curve (it needs more time than the engine's {} taps at {rate} Hz)",
                        NAMES[*ch as usize],
                        engine::MAX_TAPS
                    ));
                }
                longest = longest.max(h.len());
                pairs.push(Pair { input: chs.len(), output: chs.len(), taps: h });
                chs.push(*ch);
                chans |= 1 << ch;
            }
            let n = chs.len();
            // Per chunk (`Geq::chunk`): the block follows the call, from the
            // larger of PipeWire's smallest quantum and 64 (a smaller lane
            // kept current beside the playing one costs more than it saves)
            // up to the chunk; the lanes hold the engine's longest filter, so
            // every GraphicEQ of the instance has one layout.
            match (n > 0).then(|| shared_fir(pairs, cfg.smallest_quantum(rate).max(TILE))).unwrap_or(Err(String::new())) {
                Ok(fir) => {
                    ready_after = longest;
                    let st = engine::State::new_pair(&fir);
                    // A chunk per channel (32 KB on 7.1): touched here, not
                    // first on the audio thread (`engine::prefault`).
                    let mut x = vec![0.0; n * CHUNK];
                    engine::prefault(&mut x);
                    geq = Some(Box::new(Geq { fir, st, hist: History::new(n), ch: chs, x, bits: vec![[0; GWORDS]; n], now: engine::CLOCK_START, age: 0 }));
                }
                Err(e) => {
                    if !e.is_empty() {
                        warnings.push(format!("eq: {e}"));
                    }
                    chans = 0;
                }
            }
        }
        Kind::Graphic => {}
    }
    let mut key_bytes = format!("{}|{}|{rate}|{live:x}|{pending}|", kind.name(), cfg.eq_all).into_bytes();
    for (pos, text) in &cfg.eq_text {
        key_bytes.push(*pos);
        key_bytes.extend_from_slice(text.as_bytes());
        key_bytes.push(0);
    }
    let names: Vec<&str> = (0..N_POS).filter(|&c| chans >> c & 1 != 0).map(|c| NAMES[c]).collect();
    let describe = format!("{}{} {}", kind.name(), if cfg.eq_all { " (all)" } else { "" }, if names.is_empty() { "none".to_string() } else { names.join(",") });
    Some(Box::new(EqRun { key: crate::hash::xxh64(&key_bytes), chans, peq, geq, ready_after, warnings, describe, pending }))
}

/// A GraphicEQ's input history (per channel): the engine's rule (the longest
/// filter, three of the largest blocks and the longest push) with the EQ's
/// chunk for both, its largest block and its push; its lanes never read
/// further back.
pub const EQ_RING: usize = engine::MAX_TAPS + 4 * CHUNK;

/// GraphicEQ filter sets in use in this process (every plugin, every EqRun):
/// one per pairs (channels and taps) and layout. The EqRuns hold them; the
/// last one dropped (on a worker or PipeWire's main thread, never the audio
/// thread) frees its set.
static GEQ_SETS: Mutex<Vec<(u64, Weak<Fir>)>> = Mutex::new(Vec::new());

/// The GraphicEQ filter set of these pairs (`small_b`: the small lane's
/// block): the one in use if any, else built (outside the lock: no plugin
/// waits for another's transforms) and shared from then on.
fn shared_fir(pairs: Vec<Pair>, small_b: usize) -> Result<Arc<Fir>, String> {
    let mut key = Vec::with_capacity(32 + pairs.iter().map(|p| 24 + 4 * p.taps.len()).sum::<usize>());
    for v in [small_b, CHUNK, engine::MAX_TAPS] {
        key.extend_from_slice(&(v as u64).to_le_bytes());
    }
    for p in &pairs {
        for v in [p.input, p.output, p.taps.len()] {
            key.extend_from_slice(&(v as u64).to_le_bytes());
        }
        key.extend(p.taps.iter().flat_map(|t| t.to_bits().to_le_bytes()));
    }
    let h = crate::hash::xxh64(&key);
    let lock = || GEQ_SETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(f) = lock().iter().find(|e| e.0 == h).and_then(|e| e.1.upgrade()) {
        return Ok(f);
    }
    let fir = Arc::new(Fir::new_lanes(pairs, Timing::ZeroLatency, CHUNK, small_b, engine::MAX_TAPS)?);
    let mut sets = lock();
    sets.retain(|e| e.1.strong_count() > 0);
    if let Some(f) = sets.iter().find(|e| e.0 == h).and_then(|e| e.1.upgrade()) {
        // Built meanwhile by another thread: that one is shared.
        return Ok(f);
    }
    sets.push((h, Arc::downgrade(&fir)));
    Ok(fir)
}

/// One chunk of `run`, in place on the device's channels: a ParametricEQ's
/// kernels per tile, a GraphicEQ once; returns how many values it reset or
/// replaced (not finite).
pub unsafe fn eq_run(run: &mut EqRun, outs: &[*mut f32], len: usize, want_n: usize) -> u64 {
    let mut replaced = 0;
    let mut t = 0;
    while t < len {
        let tl = TILE.min(len - t);
        for b in run.peq.iter_mut() {
            replaced += unsafe { (b.f)(b, outs, t, tl) };
        }
        t += tl;
    }
    if let Some(g) = run.geq.as_mut() {
        replaced += unsafe { g.chunk(outs, len, want_n) };
    }
    replaced
}

/// The EQ step of the output pass (per-speaker EQ, after the crossfade):
/// the EQ playing, and an edit's new one (or turning it off) running on a
/// copy of the same tile until it is ready, then a crossfade to it over
/// `fade_len` samples. The weight of every sample is counted from the edit
/// (`pos`), so it is the same in any call size.
pub struct EqCall<'a> {
    pub run: Option<&'a mut EqRun>,
    pub next: Option<&'a mut EqRun>,
    pub off: bool,
    pub pos: &'a mut usize,
    pub fade_len: usize,
    /// N_POS x CHUNK: the chunk before the EQ, for the new one.
    pub scratch: &'a mut [f32],
    /// The new EQ runs on the running one's state (`can_take_over`).
    pub takeover: bool,
    /// Samples from the edit before the crossfade: the new EQ's settle-in
    /// (`EqRun::ready_after`), or a takeover's `takeover_wait`.
    pub wait: usize,
}

/// The EQ over a chunk of `len` samples, between the output pass's two
/// phases (`fused::OutPass::pre` / `post`): per tile; `want_n`: the
/// caller's block size (the engine's, capped at the chunk). Returns how many
/// values were reset or replaced.
///
/// # Safety
/// `outs[c]` valid for `len` samples for every channel either EQ names.
#[inline(never)]
pub unsafe fn eq_chunk(e: &mut EqCall, outs: &[*mut f32], len: usize, want_n: usize) -> u64 {
    if e.next.is_none() && !e.off {
        return match e.run.as_deref_mut() {
            Some(r) => unsafe { eq_run(r, outs, len, want_n) },
            None => 0,
        };
    }
    let union = e.run.as_ref().map_or(0, |r| r.chans) | e.next.as_ref().map_or(0, |n| n.chans);
    let mut sp = [ptr::null_mut::<f32>(); N_POS];
    for c in (0..N_POS).filter(|&c| union >> c & 1 != 0) {
        sp[c] = e.scratch[c * CHUNK..].as_mut_ptr();
        unsafe { ptr::copy_nonoverlapping(outs[c], sp[c], len) };
    }
    let mut replaced = 0;
    let pair = match (e.takeover, e.run.as_deref_mut(), e.next.as_deref()) {
        (true, Some(r), Some(n)) => r.geq.as_deref_mut().zip(n.geq.as_deref()),
        _ => None,
    };
    if let Some((old, new)) = pair {
        // Both filters from the running state's input transforms.
        replaced += unsafe { old.chunk_pair(&new.fir, outs, &sp, len, want_n) };
    } else {
        if let Some(r) = e.run.as_deref_mut() {
            replaced += unsafe { eq_run(r, outs, len, want_n) };
        }
        if let Some(n) = e.next.as_deref_mut() {
            replaced += unsafe { eq_run(n, &sp, len, want_n) };
        }
    }
    let (pos, fade) = (*e.pos as isize - e.wait as isize, e.fade_len as f32);
    if pos + len as isize > 0 {
        for c in (0..N_POS).filter(|&c| union >> c & 1 != 0) {
            let (y, z) = unsafe { (std::slice::from_raw_parts_mut(outs[c], len), std::slice::from_raw_parts(sp[c], len)) };
            for k in 0..len {
                let w = ((pos + k as isize + 1) as f32 / fade).clamp(0.0, 1.0);
                y[k] = y[k] * (1.0 - w) + z[k] * w;
            }
        }
    }
    *e.pos += len;
    replaced
}

type Designed = std::sync::Arc<(Vec<f32>, f64)>;

/// GraphicEQ FIRs designed in this process: (the points' hash, rate, FIR).
static FIRS: std::sync::Mutex<Vec<(u64, u32, Designed)>> = std::sync::Mutex::new(Vec::new());
const FIRS_KEPT: usize = 32;

/// The XXH64 of a GraphicEQ's points (the key of its FIRs).
pub fn points_hash(points: &[(f64, f64)]) -> u64 {
    let bytes: Vec<u8> = points.iter().flat_map(|&(f, g)| f.to_le_bytes().into_iter().chain(g.to_le_bytes())).collect();
    crate::hash::xxh64(&bytes)
}

/// A GraphicEQ's FIR at `rate` and its deviation: from memory, else from
/// the disk cache, else designed (only with `allow_slow`: on a worker, never
/// on PipeWire's main thread) and kept in both, as the HRTF filters are.
pub fn cached_fir(points: &[(f64, f64)], rate: u32, allow_slow: bool) -> Option<Designed> {
    let h = points_hash(points);
    let lock = || FIRS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = lock().iter().find(|e| e.0 == h && e.1 == rate).map(|e| e.2.clone()) {
        return Some(v);
    }
    let dir = crate::cache::dir();
    let key = crate::cache::geq_key(h);
    let found = dir.as_ref().and_then(|d| crate::cache::load_geq(d, &key, rate));
    let v: Designed = std::sync::Arc::new(match found {
        Some(v) => v,
        None if allow_slow => {
            let v = graphic_fir(points, rate as f64);
            if let Some(d) = &dir {
                let _ = crate::cache::save_geq(d, &key, rate, &v.0, v.1);
            }
            v
        }
        None => return None,
    });
    let mut firs = lock();
    if firs.len() >= FIRS_KEPT {
        firs.remove(0);
    }
    firs.push((h, rate, v.clone()));
    Some(v)
}

/// Whether a GraphicEQ's FIR at `rate` is on disk (the prebuild's test).
pub fn fir_on_disk(points: &[(f64, f64)], rate: u32) -> bool {
    crate::cache::dir().is_some_and(|d| crate::cache::load_geq(&d, &crate::cache::geq_key(points_hash(points)), rate).is_some())
}

/// The transition is over: the new EQ alone plays.
pub fn eq_done(wait: usize, pos: usize, fade_len: usize) -> bool {
    pos >= wait + fade_len
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eq::{biquad, Filter, Type};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A stable biquad from the cookbook: a peaking filter somewhere.
    fn random_section(r: &mut Rng) -> [f64; 5] {
        let f = Filter { ty: Type::Pk, fc: 30.0 * 600f64.powf(r.next()), gain_db: 24.0 * r.next() - 12.0, q: Some(0.3 + 6.0 * r.next()), bw_oct: None, slope_db: None };
        biquad(&f, 48000.0).unwrap()
    }

    /// The scalar reference: transposed direct form II per section, in f64.
    fn reference(chain: &[[f64; 5]], x: &[f32]) -> Vec<f32> {
        let mut z = vec![[0.0f64; 2]; chain.len()];
        x.iter()
            .map(|&v| {
                let mut v = v as f64;
                for (c, z) in chain.iter().zip(z.iter_mut()) {
                    let y = c[0] * v + z[0];
                    z[0] = c[1] * v - c[3] * y + z[1];
                    z[1] = c[2] * v - c[4] * y;
                    v = y;
                }
                v as f32
            })
            .collect()
    }

    /// Runs the blocks over `n` samples of `bufs` in tiles (the last partial).
    fn run(blocks: &mut [PeqBlock], bufs: &mut [Vec<f32>], n: usize) {
        let outs: Vec<*mut f32> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        let mut t = 0;
        while t < n {
            let tl = TILE.min(n - t);
            for b in blocks.iter_mut() {
                unsafe { (b.f)(b, &outs, t, tl) };
            }
            t += tl;
        }
    }

    #[test]
    fn every_section_count_matches_the_scalar_chain() {
        let mut r = Rng(7);
        let n = 300;
        for s in 1..=32 {
            let chains: Vec<(u8, Vec<[f64; 5]>)> = (0..LANES as u8).map(|ch| (ch, (0..s).map(|_| random_section(&mut r)).collect())).collect();
            let input: Vec<Vec<f32>> = (0..LANES).map(|_| (0..n).map(|_| (r.next() - 0.5) as f32).collect()).collect();
            let mut bufs = input.clone();
            let mut blocks = kernelize_peq(&chains);
            assert_eq!((blocks.len(), blocks[0].s, blocks[0].n), (1, s, LANES));
            run(&mut blocks, &mut bufs, n);
            for (ch, chain) in &chains {
                let want = reference(chain, &input[*ch as usize]);
                for (k, (&a, &b)) in bufs[*ch as usize].iter().zip(&want).enumerate() {
                    assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{s} sections, channel {ch}, sample {k}: {a} against {b}");
                }
            }
        }
    }

    #[test]
    fn identity_padding_is_exact() {
        let mut r = Rng(3);
        let short: Vec<[f64; 5]> = (0..3).map(|_| random_section(&mut r)).collect();
        let long: Vec<[f64; 5]> = (0..7).map(|_| random_section(&mut r)).collect();
        let x: Vec<f32> = (0..200).map(|_| (r.next() - 0.5) as f32).collect();
        let mut alone = vec![x.clone()];
        run(&mut kernelize_peq(&[(0, short.clone())]), &mut alone, 200);
        let mut padded = vec![x.clone(), x.clone()];
        let mut blocks = kernelize_peq(&[(0, short), (1, long)]);
        assert_eq!(blocks[0].s, 7, "one block, the longer chain's sections");
        run(&mut blocks, &mut padded, 200);
        assert!(alone[0] == padded[0], "a chain padded with identity sections plays as it does alone");
    }

    #[test]
    fn channels_beyond_eight_take_another_block() {
        let mut r = Rng(5);
        let chains: Vec<(u8, Vec<[f64; 5]>)> = (0..11).map(|ch| (ch, (0..1 + ch as usize % 4).map(|_| random_section(&mut r)).collect())).collect();
        let blocks = kernelize_peq(&chains);
        assert_eq!(blocks.iter().map(|b| b.n).sum::<usize>(), 11);
        assert!(blocks.iter().all(|b| b.n <= LANES && b.f as usize == PEQ_TILE[b.s] as usize));
        assert!(kernelize_peq(&[(0, Vec::new())]).is_empty(), "a channel without sections takes no lane");
    }

    #[test]
    fn kernel_table_holds_every_count() {
        for s in 1..=32 {
            for t in s + 1..=32 {
                assert_ne!(PEQ_TILE[s] as usize, PEQ_TILE[t] as usize, "{s} and {t} sections share a kernel");
            }
        }
    }

    /// An AutoEQ-like curve: its 127 frequencies, a smooth bass shelf, a
    /// presence dip and a treble lift.
    fn autoeq_like() -> Vec<(f64, f64)> {
        (0..127)
            .map(|k| {
                let f = (20.0 * 1.0563f64.powi(k)).round();
                let bass = 5.0 / (1.0 + (f / 90.0).powi(2));
                let dip = -3.5 * (-((f / 3000.0).ln() / 0.35).powi(2)).exp();
                let air = 2.0 / (1.0 + (9000.0 / f).powi(2));
                (f, ((bass + dip + air) * 10.0).round() / 10.0)
            })
            .collect()
    }

    #[test]
    fn an_autoeq_curve_is_met_within_0_1_db_at_every_rate() {
        let p = autoeq_like();
        for rate in [44100.0, 48000.0, 96000.0, 192000.0] {
            let (h, dev) = graphic_fir(&p, rate);
            assert!(dev < 0.1, "{rate}: deviation {dev} dB");
            // Measured here, by a direct DFT of the taps, not taken from `dev`.
            for f in [30.0, 100.0, 1000.0, 3000.0, 10000.0, 19000.0] {
                let w = 2.0 * std::f64::consts::PI * f / rate;
                let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(re, im), (k, &x)| (re + x as f64 * (w * k as f64).cos(), im - x as f64 * (w * k as f64).sin()));
                let got = 10.0 * (re * re + im * im).log10();
                assert!((got - crate::eq::graphic_db(&p, f)).abs() < 0.1, "{rate}, {f} Hz: {got} against {}", crate::eq::graphic_db(&p, f));
            }
            assert!(h.len() <= crate::engine::MAX_TAPS, "{rate}: {} taps", h.len());
            if rate == 48000.0 {
                assert!(h.len() < crate::engine::MAX_TAPS / 2, "trimmed: {} taps", h.len());
            }
        }
    }

    #[test]
    fn the_filter_is_minimum_phase() {
        let (h, _) = graphic_fir(&autoeq_like(), 48000.0);
        let e: f64 = h.iter().map(|&x| (x as f64).powi(2)).sum();
        let head: f64 = h[..h.len() / 10].iter().map(|&x| (x as f64).powi(2)).sum();
        assert!(head > 0.99 * e, "energy in the first tenth: {}", head / e);
        let peak = h.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!(h[0].abs() > 0.1 * peak, "it starts at sample 0: {} of {peak}", h[0]);
    }

    #[test]
    fn a_narrow_25_hz_feature_at_192k_reports_its_deviation() {
        let p = [(20.0, 0.0), (24.0, 0.0), (25.0, 10.0), (26.0, 0.0), (20000.0, 0.0)];
        let (h, dev) = graphic_fir(&p, 192000.0);
        assert!(dev > 0.1, "deviation {dev} dB");
        assert_eq!(h.len(), crate::engine::MAX_TAPS, "the longest filter, untrimmed");
        let (_, dev48) = graphic_fir(&p, 48000.0);
        assert!(dev48 < dev, "longer in time at 48 kHz: {dev48} against {dev}");
    }

    #[test]
    fn flat_curve_is_a_unit_impulse() {
        let (h, dev) = graphic_fir(&[(20.0, 0.0), (20000.0, 0.0)], 48000.0);
        assert!((h[0] - 1.0).abs() < 1e-9 && h[1..].iter().all(|x| x.abs() < 1e-9), "{:?}", &h[..h.len().min(4)]);
        assert!(dev < 1e-6);
        let (g, _) = graphic_fir(&[(20.0, 6.0), (20000.0, 6.0)], 48000.0);
        assert!((g[0] - 10f32.powf(6.0 / 20.0)).abs() < 1e-5, "a flat gain is a scaled impulse: {}", g[0]);
    }

    #[test]
    fn the_fir_cache_serves_what_it_designed() {
        let p = [(20.0, 3.0), (180.0, 3.0), (200.0, 0.0), (20000.0, 0.0)];
        assert!(cached_fir(&p, 44100, false).is_none(), "not designed yet, and no slow work allowed");
        let a = cached_fir(&p, 44100, true).expect("designed");
        let b = cached_fir(&p, 44100, false).expect("now from memory");
        assert!(std::sync::Arc::ptr_eq(&a, &b));
        assert!(cached_fir(&p, 88200, false).is_none(), "per rate");
    }

    /// A takeover's crossfade waits the part of the new filter's length its
    /// state has not run yet: none once old enough, none after the
    /// instance's start (its past was silence).
    #[test]
    fn takeover_wait_is_the_rest_of_the_new_filters_length() {
        assert_eq!(takeover_wait(15643, 8192), 7451);
        assert_eq!(takeover_wait(2859, 9000), 0);
        assert_eq!(takeover_wait(1000, u64::MAX), 0);
    }

    /// A second takeover within the first's crossfade (reachable when the
    /// first waits: the design's own crossfade holds an instance's next
    /// design back until it ends): the transition restarts from the filter
    /// that plays to the newest one, exact, also within a block (calls of
    /// 700, blocks of 512: the new second filter's sums are computed afresh);
    /// then the hand-over, and the newest filter alone carries on exactly.
    #[test]
    fn a_second_takeover_restarts_from_the_playing_filter() {
        let p = autoeq_like();
        let geq = |db: f64| -> Box<EqRun> {
            let line = format!("GraphicEQ: {}\n", p.iter().map(|(f, g)| format!("{f} {:.1}", g + db)).collect::<Vec<_>>().join("; "));
            let mut cfg = Config::from_text("[spatial-audio-active]\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[device \"d\"]\neq = graphic\n");
            cfg.eq_text = vec![(0, line.clone()), (1, line)];
            build(&cfg, 48000, 0b11, true).unwrap()
        };
        let (mut run, mut b, mut c) = (geq(0.0), geq(2.0), geq(-3.0));
        let mut refs = [geq(0.0), geq(2.0), geq(-3.0)];
        run.geq.as_mut().unwrap().age = u64::MAX;
        let (call, chunks) = (700usize, 12usize);
        let total = call * chunks;
        let mut seed = 7u32;
        let x: Vec<Vec<f32>> = (0..2)
            .map(|_| {
                (0..total)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
                    })
                    .collect()
            })
            .collect();
        let chunk_of = |at: usize| -> Vec<Vec<f32>> { (0..N_POS).map(|ch| if ch < 2 { x[ch][at..at + call].to_vec() } else { vec![0.0; call] }).collect() };
        let mut want = vec![vec![vec![0.0f32; total]; 2]; 3];
        let mut out = vec![vec![0.0f32; total]; 2];
        let mut scratch = vec![0.0f32; N_POS * CHUNK];
        let mut pos = 0usize;
        for k in 0..chunks {
            let at = k * call;
            for (r, w) in refs.iter_mut().zip(want.iter_mut()) {
                let mut bufs = chunk_of(at);
                let ptrs: Vec<*mut f32> = bufs.iter_mut().map(|v| v.as_mut_ptr()).collect();
                unsafe { eq_run(r, &ptrs, call, call) };
                for ch in 0..2 {
                    w[ch][at..at + call].copy_from_slice(&bufs[ch]);
                }
            }
            let mut bufs = chunk_of(at);
            let ptrs: Vec<*mut f32> = bufs.iter_mut().map(|v| v.as_mut_ptr()).collect();
            if k == 4 {
                assert_eq!(start_takeover(&mut run, &b), Some(0), "the same channels and layout, a state as old as the signal");
                pos = 0;
            }
            if k == 5 {
                assert_eq!(start_takeover(&mut run, &c), Some(0));
                pos = 0;
            }
            if k == 8 {
                finish_takeover(&mut c, &mut run);
            }
            if k >= 8 {
                unsafe { eq_run(&mut c, &ptrs, call, call) };
            } else {
                let next = match k {
                    4 => Some(&mut *b),
                    5..=7 => Some(&mut *c),
                    _ => None,
                };
                let mut e = EqCall { run: Some(&mut *run), takeover: next.is_some(), next, off: false, pos: &mut pos, fade_len: 960, scratch: &mut scratch, wait: 0 };
                unsafe { eq_chunk(&mut e, &ptrs, call, call) };
            }
            for ch in 0..2 {
                out[ch][at..at + call].copy_from_slice(&bufs[ch]);
            }
        }
        let blend = |old: &[f32], new: &[f32], fade: usize, j: usize| -> f64 {
            let w = if j + 1 < fade { 0.0 } else { (((j + 1 - fade) as f32) / 960.0).min(1.0) as f64 };
            (1.0 - w) * old[j] as f64 + w * new[j] as f64
        };
        for ch in 0..2 {
            for j in 0..total {
                let expect = match j {
                    _ if j < 2800 => want[0][ch][j] as f64,
                    _ if j < 3500 => blend(&want[0][ch], &want[1][ch], 2800, j),
                    _ => blend(&want[0][ch], &want[2][ch], 3500, j),
                };
                assert!((out[ch][j] as f64 - expect).abs() < 1e-6, "channel {ch}, sample {j}: {} against {expect}", out[ch][j]);
            }
        }
    }

    /// The GraphicEQ's engine follows PipeWire's call: blocks from the larger
    /// of the smallest quantum and 64 up to the chunk's 1024, lanes for the
    /// engine's longest filter (18432 taps); in calls of 1024 it plays blocks
    /// of 1024.
    #[test]
    fn a_graphic_eq_follows_the_call() {
        let p = autoeq_like();
        let line = format!("GraphicEQ: {}\n", p.iter().map(|(f, g)| format!("{f} {g}")).collect::<Vec<_>>().join("; "));
        let mut cfg = Config::from_text("[spatial-audio-active]\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[device \"d\"]\neq = graphic\n");
        cfg.eq_text = vec![(0, line.clone()), (1, line)];
        for (rate, blocks, parts) in [
            (48000u32, vec![64usize, 128, 256, 512, 1024], vec![288usize, 144, 72, 36, 18]),
            (44100, vec![64, 128, 256, 512, 1024], vec![288, 144, 72, 36, 18]),
            (192000, vec![128, 256, 512, 1024], vec![144, 72, 36, 18]),
        ] {
            let run = build(&cfg, rate, 0b11, true).unwrap();
            let g = run.geq.as_ref().expect("a GraphicEQ");
            assert_eq!(g.fir.blocks(), blocks, "{rate} Hz: blocks");
            assert_eq!(g.fir.lane_parts(), parts, "{rate} Hz: lanes for 18432 taps");
        }
        let mut run = build(&cfg, 48000, 0b11, true).unwrap();
        let g = run.geq.as_mut().unwrap();
        let mut outs = vec![vec![0.0f32; 1024]; N_POS];
        let mut seed = 1u32;
        for _ in 0..3 * 48000 / 1024 {
            for c in [0, 1] {
                for v in outs[c].iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
                }
            }
            let ptrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
            unsafe { g.chunk(&ptrs, 1024, 1024) };
        }
        assert_eq!(g.st.playing_b(), 1024, "in calls of 1024 its engine plays blocks of 1024");
    }

    /// The same GraphicEQ built again (by another design of the instance, or
    /// another plugin: same curves, rate and channels) uses the filter set
    /// already built: one copy per process.
    #[test]
    fn equal_graphic_eqs_share_one_filter_set() {
        // A curve no other test uses (they run in parallel, in one process).
        let line = format!("GraphicEQ: {}\n", (0..40).map(|k| format!("{:.1} {:.2}", 25.0 * 1.19f64.powi(k), 2.0 * (k as f64 * 0.7).cos())).collect::<Vec<_>>().join("; "));
        let mut cfg = Config::from_text("[spatial-audio-active]\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n", "[device \"d\"]\neq = graphic\neq_all = on\n");
        cfg.eq_text = vec![(crate::config::ALL, line)];
        let (a, b) = (build(&cfg, 48000, 0xFF, true).unwrap(), build(&cfg, 48000, 0xFF, true).unwrap());
        let fir = |e: &EqRun| -> *const Fir {
            let f: &Fir = &e.geq.as_ref().expect("a GraphicEQ").fir;
            f
        };
        assert_eq!(fir(&a), fir(&b), "one filter set for both");
        let c = build(&cfg, 44100, 0xFF, true).unwrap();
        assert_ne!(fir(&a), fir(&c), "another rate: another filter set");
    }

    /// A GraphicEQ's input history holds what its lanes read (the engine's
    /// longest filter, three of its largest blocks and a chunk: the engine's
    /// rule with the EQ's chunk for its largest call), not the instance's
    /// 32768 samples per channel.
    #[test]
    fn a_graphic_eq_history_holds_what_its_lanes_read() {
        let run = built(Kind::Graphic, "GraphicEQ: 20 0; 1000 3; 20000 0\n");
        let g = run.geq.as_ref().expect("a GraphicEQ");
        assert_eq!(g.hist.bytes(), g.ch.len() * (engine::MAX_TAPS + 4 * CHUNK + 16) * 4);
    }

    /// The EQ `build` makes of one curve on FL of a stereo device.
    fn built(kind: Kind, text: &str) -> Box<EqRun> {
        let mut cfg = Config::from_text("[spatial-audio-active]\ndevice=d\npositions=FL,FR\ntype=speakers\n", &format!("[device \"d\"]\neq = {}\n", kind.name()));
        cfg.eq_text = vec![(0, text.to_string())];
        build(&cfg, 48000, 0b11, true).unwrap()
    }

    #[test]
    fn a_filter_that_does_not_decay_is_dropped() {
        // Q so large that alpha vanishes in f64: poles on the unit circle.
        let run = built(Kind::Parametric, "Filter 1: ON PK Fc 1000 Hz Gain 3 dB Q 1e300\nFilter 2: ON PK Fc 300 Hz Gain 2 dB Q 1\n");
        assert!(run.warnings.iter().any(|w| w.contains("does not decay")), "{:?}", run.warnings);
        assert_eq!(run.peq.iter().map(|b| b.s).max(), Some(1), "only the filter that decays plays");
        assert!(run.ready_after > 0 && run.ready_after < 48000, "{}", run.ready_after);
    }

    #[test]
    fn settle_covers_the_slowest_pole() {
        let pk = |fc: f64, q: f64| biquad(&Filter { ty: Type::Pk, fc, gain_db: 6.0, q: Some(q), bw_oct: None, slope_db: None }, 48000.0).unwrap();
        let narrow = settle_samples(&[pk(25.0, 10.0)]);
        let wide = settle_samples(&[pk(1000.0, 0.7)]);
        assert!(narrow > 100 * wide, "{narrow} against {wide}");
        assert_eq!(settle_samples(&[pk(1000.0, 0.7), pk(25.0, 10.0)]), narrow, "the slowest pole sets it");
        assert!((3.0..6.0).contains(&(narrow as f64 / 48000.0)), "PK 25 Hz Q 10: {} s", narrow as f64 / 48000.0);
        assert_eq!(settle_samples(&[[1.0, 0.0, 0.0, 0.0, 0.0]]), 0, "an identity settles at once");
    }
}
