//! Precompiled fused kernels: one function per combination of the flags and
//! channel counts that change a kernel's work, as a game precompiles its
//! shader permutations. Each kernel is generic over const parameters, every
//! combination is instantiated into a table at compile time, and `run()`
//! picks one per sub-block or chunk by table lookup: nothing is compiled
//! while audio plays.
//!
//! - Input pass (`input_pass::<N_IN, HIST>`, 4 variants): one pass over every
//!   input of a sub-block. Per `GRAN`-sample granule it records whether the
//!   granule carries signal (`Bits`), and with `HIST` writes the history ring
//!   in the same pass; it also gives the active mask and the quiet counters.
//!   The same scan finds samples that are not finite (NaN, inf): such an
//!   input is copied for the sub-block with them set to 0 (`sanitize`) and
//!   everything after the pass reads that copy (user, 2026-12-10).
//!   Later stages read the bits instead of the samples (`Silence`): the
//!   engine skips silent segments without copying or scanning them, and so
//!   never has to shift a silent input's window at a block end.
//! - Output pass (`out_pass::<N_OUT, SD, FADE, SDO, HR>`, 36 x 18 variants):
//!   per `TILE`-sample tile of a chunk, over the live outputs, in this order
//!   per sample: sum_diff of the current (SD) and the old (SDO) set, bass
//!   management's stage of each set that has one (`bass_tile`, one call per
//!   tile and set, not a variant flag), the crossfade (FADE), the beds'
//!   headroom (HR: unity, steady, gliding) and the limiter (its peak over the
//!   live outputs as one 64-wide maximum; a bass stage's bass speakers have
//!   their own, `limit_split`).
//!
//! Data layout: granule bits are `[u64; GWORDS]` per channel (bit g: samples
//! [g GRAN, (g + 1) GRAN) of the sub-block); the output pass works tile-major
//! (every live output's tile, then the next tile), so a tile's samples stay in
//! L1 across all its steps.

use std::ptr;

use crate::crossover::Biquad;
use crate::design::Bass;
use crate::engine::{History, MAX_N};
use crate::kernel::TILE;
use crate::limiter::Limiter;
use crate::positions::{IS_LFE, N_POS};
use crate::sh::NCH;

/// Samples per granule: the engine's smallest block (`engine::MIN_B`), so a
/// segment of any block size tests whole granules.
pub const GRAN: usize = 32;
/// Words of granule bits per channel: a whole sub-block (`MAX_N`).
pub const GWORDS: usize = MAX_N / GRAN / 64;
const _: () = assert!(GRAN == crate::engine::MIN_B && GWORDS * 64 * GRAN == MAX_N);

/// Granule bits of one channel over a sub-block.
pub type Bits = [u64; GWORDS];

/// Floats `clean` keeps per input: a sub-block, padded off a power-of-two
/// spacing (that would put every input's copy in the same cache sets).
pub const CLEAN_STRIDE: usize = MAX_N + 16;

// What a scan finds (`Scan`), the scan of a run of samples (`scan`), the copy
// without samples that are not finite (`sanitize`), and what they rest on:
// `block`, which the encoder shares.
use crate::block::{NON_FINITE, max_abs_bits};
pub use crate::block::{Scan, sanitize, scan};

/// A whole granule's largest |x| bits, eight lanes (one vector), not reduced:
/// tested lane-wise for signal and kept lane-wise for the channel's maximum.
// Whole `[f32; 8]` rows, so the lanes live in one register: indexed `a[k % 8]`,
// LLVM kept them on the stack and went through memory per row (3.4x slower
// measured).
#[inline(always)]
fn gran_max(x: &[f32; GRAN]) -> [u32; 8] {
    let mut a = [0u32; 8];
    for row in x.as_chunks::<8>().0 {
        for (l, &v) in a.iter_mut().zip(row) {
            *l = (*l).max(v.to_bits() & 0x7fff_ffff);
        }
    }
    a
}

/// Granule bits of `x` (at most MAX_N samples, granules from its start), and
/// what the samples hold.
// `chunks_exact` + `take`, not `as_chunks`: over a slice of known length LLVM
// vectorises across granules (a shuffle-heavy reduction, 4x slower measured);
// here each granule is one vector maximum and test, and its bit stays in a
// register.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn scan_channel(x: &[f32], bits: &mut Bits) -> Scan {
    debug_assert!(x.len() <= MAX_N);
    *bits = [0; GWORDS];
    let mut chunks = x.chunks_exact(GRAN);
    let mut any = 0u64;
    let mut top = [0u32; 8];
    for (w, word) in bits.iter_mut().enumerate() {
        let mut m = 0u64;
        for (gi, s) in (&mut chunks).take(64).enumerate() {
            let g = gran_max(s.try_into().unwrap());
            for (t, &v) in top.iter_mut().zip(&g) {
                *t = (*t).max(v);
            }
            m |= (g.iter().any(|&v| v != 0) as u64) << gi;
        }
        *word = m;
        any |= m;
        if (w + 1) * 64 * GRAN >= x.len() {
            break;
        }
    }
    let rest = chunks.remainder();
    let rest_max = max_abs_bits(rest);
    if rest_max != 0 {
        let g = x.len() / GRAN;
        bits[g >> 6] |= 1 << (g & 63);
        any = 1;
    }
    let max = top.iter().fold(rest_max, |a, &b| a.max(b));
    Scan { busy: any != 0, non_finite: max >= NON_FINITE }
}

/// One sub-block's inputs: `n` samples of each of the first N_IN `ins`.
pub struct InputPass<'a> {
    /// Redirected to `clean` for an input that held a sample that is not finite.
    pub ins: &'a mut [*const f32],
    pub n: usize,
    pub hist: &'a mut History,
    pub bits: &'a mut [Bits; 64],
    /// Samples since each input last carried signal (the beds' headroom).
    pub quiet: &'a mut [u32; 64],
    /// The clean copies: N_IN equal parts, input c's the c-th (CLEAN_STRIDE
    /// floats each, or as many as the host's longest call and 16).
    pub clean: &'a mut [f32],
    /// Bit c: input c may carry signal. An input outside it is silent by the
    /// host's word (`render::Instance::set_live_inputs`) and is not read: no
    /// scan, zeros for its history. All ones when the host says nothing.
    pub live: u64,
    /// Out: samples that were not finite and were set to 0.
    pub replaced: u64,
}

/// The input pass: with HIST, granule bits of every input and the history
/// ring written while each input is in L1; the quiet counters; returns the
/// active mask (bit i: input i carries signal in this sub-block). Without a
/// history nothing reads granule bits (no filters, no delayed gain path), so
/// that variant only finds which inputs carry signal (reading each busy input
/// whole, for samples that are not finite) and leaves `bits` as they were.
/// An input holding a sample that is not finite is copied into `clean` with
/// those samples set to 0 (counted in `replaced`) and its pointer redirected
/// there, before the history sees it: the host's buffers are never written.
///
/// # Safety
/// `ins[i]` valid for `n` samples for i < N_IN; `n <= MAX_N`.
pub unsafe fn input_pass<const N_IN: usize, const HIST: bool>(p: &mut InputPass) -> u64 {
    // An input's clean copy: `clean` in N_IN equal parts (CLEAN_STRIDE each,
    // or less for a host whose calls are shorter: `render::HostCalls`).
    let stride = p.clean.len() / N_IN;
    debug_assert!(p.ins.len() >= N_IN && p.n <= MAX_N && p.n <= stride);
    let n = p.n;
    let mut active = 0u64;
    let clean_base = p.clean.as_mut_ptr();
    for c in 0..N_IN {
        if p.live >> c & 1 == 0 {
            // Silent by the host's word: as an input of zeros, without reading it.
            if HIST {
                p.hist.push_silence(c, n, &mut p.bits[c]);
            }
            p.quiet[c] = p.quiet[c].saturating_add(n as u32);
            continue;
        }
        let x = unsafe { std::slice::from_raw_parts(p.ins[c], n) };
        let mut s = if HIST { p.hist.push_scan(c, x, &mut p.bits[c]) } else { scan(x) };
        if s.non_finite {
            // The rare path: `push_scan` wrote nothing; the clean copy goes in.
            // Its region comes from one base pointer: re-borrowing the whole
            // `clean` slice per input would invalidate the pointers kept in
            // `ins` for the inputs before it.
            assert!(n <= stride && (c + 1) * stride <= p.clean.len());
            let dst = unsafe { std::slice::from_raw_parts_mut(clean_base.add(c * stride), n) };
            p.replaced += sanitize(x, dst);
            s = if HIST { p.hist.push_scan(c, dst, &mut p.bits[c]) } else { scan(dst) };
            p.ins[c] = dst.as_ptr();
        }
        active |= (s.busy as u64) << c;
        p.quiet[c] = if s.busy { 0 } else { p.quiet[c].saturating_add(n as u32) };
    }
    if HIST {
        p.hist.advance(n);
    }
    active
}

pub type InputFn = unsafe fn(&mut InputPass) -> u64;

/// What a host that writes its inputs into the history itself found in them
/// (`render::Instance::render_written`): the inputs it wrote (bit i), and for
/// each of those its samples' granule bits (as `scan_channel` gives them)
/// and their largest |x| as bits.
pub struct Written<'a> {
    pub mask: u64,
    pub bits: &'a [Bits],
    pub max: &'a [u32],
}

/// The input pass for inputs the host wrote into the history's rings where
/// `History::next_run` said (`at`, `n` samples): nothing is read. The host's
/// scan of each input it wrote becomes the granule bits, the active mask
/// (returned) and the quiet counters; an input it did not write is silence
/// (`push_silence`); then the history moves on. The one exception: an input
/// whose largest sample is not finite is read here, its samples that are not
/// finite set to 0 where they lie (counted in `replaced`) and scanned again.
///
/// # Safety
/// The host wrote `n` samples of every input in `w.mask` at `at`; `w.bits`
/// and `w.max` hold `n_in` entries.
pub unsafe fn accept_written(n_in: usize, at: usize, n: usize, w: &Written, hist: &mut History, bits: &mut [Bits; 64], quiet: &mut [u32; 64], replaced: &mut u64) -> u64 {
    debug_assert!(n <= MAX_N && w.bits.len() >= n_in && w.max.len() >= n_in);
    let mut active = 0u64;
    for c in 0..n_in {
        if w.mask >> c & 1 == 0 {
            hist.push_silence(c, n, &mut bits[c]);
            quiet[c] = quiet[c].saturating_add(n as u32);
            continue;
        }
        let busy = if w.max[c] >= NON_FINITE {
            let row = unsafe { std::slice::from_raw_parts_mut(hist.base_mut(c).add(at), n) };
            for v in row.iter_mut() {
                if v.to_bits() & 0x7fff_ffff >= NON_FINITE {
                    *v = 0.0;
                    *replaced += 1;
                }
            }
            scan_channel(row, &mut bits[c]).busy
        } else {
            bits[c] = w.bits[c];
            w.max[c] != 0
        };
        hist.pushed(c, n, busy);
        active |= (busy as u64) << c;
        quiet[c] = if busy { 0 } else { quiet[c].saturating_add(n as u32) };
    }
    hist.advance(n);
    active
}

/// `[N_IN is NCH][HIST]`. The scene's row (64 inputs) only with the cargo
/// feature `scene`.
#[cfg(feature = "scene")]
static INPUT_PASS: [[InputFn; 2]; 2] = [
    [input_pass::<N_POS, false>, input_pass::<N_POS, true>],
    [input_pass::<NCH, false>, input_pass::<NCH, true>],
];
#[cfg(not(feature = "scene"))]
static INPUT_PASS: [[InputFn; 2]; 1] = [[input_pass::<N_POS, false>, input_pass::<N_POS, true>]];

/// The input pass for `n_in` inputs (N_POS: beds; NCH: scenes) and whether
/// the history is kept.
pub fn input_fn(n_in: usize, hist: bool) -> InputFn {
    debug_assert!(n_in == N_POS || n_in == NCH);
    INPUT_PASS[(n_in == NCH) as usize][hist as usize]
}

/// Which samples of a call may carry signal, per channel: `bits` from the
/// input pass (or derived from it), the call starting `g0` granules into
/// them. Conservative at granule edges: a granule with any signal counts as
/// busy throughout.
pub struct Silence<'a> {
    pub bits: &'a [Bits],
    pub g0: usize,
}

impl Silence<'_> {
    /// True when channel `c` may carry signal in samples [t, t + len) of the call.
    #[inline]
    pub fn any(&self, c: usize, t: usize, len: usize) -> bool {
        debug_assert!(len > 0);
        let b = &self.bits[c];
        let (g0, g1) = (self.g0 + t / GRAN, self.g0 + (t + len - 1) / GRAN);
        let (w0, w1) = (g0 >> 6, g1 >> 6);
        let lo = u64::MAX << (g0 & 63);
        let hi = u64::MAX >> (63 - (g1 & 63));
        if w0 == w1 {
            b[w0] & lo & hi != 0
        } else {
            b[w0] & lo != 0 || b[w0 + 1..w1].iter().any(|&w| w != 0) || b[w1] & hi != 0
        }
    }
}

// ------------------------------------------------------------- output pass

pub const HR_UNITY: u8 = 0;
pub const HR_STEADY: u8 = 1;
pub const HR_GLIDE: u8 = 2;

/// The beds' headroom gain: current, target, per-sample step while gliding.
#[derive(Clone, Copy, Debug)]
pub struct Headroom {
    pub gain: f32,
    pub target: f32,
    pub step: f32,
}

/// One sample of the headroom's glide towards its target; the gain to apply.
/// A step too small to change the gain in f32 (under half an ulp; then at
/// most ~0.03 dB remain) ends the glide at the target instead of stalling.
#[inline(always)]
fn glide(h: &mut Headroom) -> f32 {
    if h.gain != h.target {
        let next = h.gain + h.step;
        h.gain = if (h.step > 0.0 && next >= h.target) || (h.step < 0.0 && next <= h.target) || next == h.gain {
            h.target
        } else {
            next
        };
    }
    h.gain
}

/// The output pass's headroom variant: unity (outputs untouched), steady
/// (one gain, not 1) or gliding towards the target.
pub fn hr_mode(h: &Headroom) -> u8 {
    if h.gain != h.target {
        HR_GLIDE
    } else if h.gain == 1.0 {
        HR_UNITY
    } else {
        HR_STEADY
    }
}

/// One chunk's outputs after both sets rendered: `outs` (current set) and
/// `old` (the fading set's, used with FADE / SDO) at the chunk's start, the
/// live outputs (N_OUT of them), the crossfade position and step.
pub struct OutPass<'a> {
    pub outs: &'a [*mut f32],
    pub old: &'a [*mut f32],
    pub live: &'a [u8],
    pub len: usize,
    pub fade_pos: usize,
    pub fade_step: f32,
    /// The fade's first samples in which the new set only settles its bass
    /// stage: it weighs 0 until then (0 without a stage).
    pub fade_lead: usize,
    pub hr: &'a mut Headroom,
    /// The limiter of the first `n_lim` live outputs, and the bass speakers'
    /// own for the rest (`n_lim` = N_OUT without a bass stage).
    pub lim: &'a mut Limiter,
    pub n_lim: usize,
    pub lim_bass: &'a mut Limiter,
    /// Bass management's stage of the current set and of the fading one,
    /// and how many of their filters were reset (state not finite).
    pub bass: Option<Stage<'a>>,
    pub bass_old: Option<Stage<'a>>,
    /// The phases this call runs: `pre` the steps before the per-speaker EQ
    /// (sum/difference, bass stages, crossfade), `post` those after it (the
    /// beds' headroom, the limiters). Both without an EQ; with one, a call
    /// with `pre`, the EQ over the chunk (`eqk::eq_chunk`), a call with `post`.
    pub pre: bool,
    pub post: bool,
    pub replaced: u64,
}

/// A set's bass stage and its bus rows (chunk-relative, as the outputs).
pub struct Stage<'a> {
    pub st: &'a mut BassState,
    pub rows: &'a [*mut f32],
}

/// Filters run in lockstep: one vector (two with AVX2) per coefficient and state.
pub const LANES: usize = 8;

/// Up to LANES filters of two biquad sections each (transposed direct form
/// II, in f64), run in lockstep: lane l reads `src[l]` (an output, or bus row
/// r as N_POS + r) and writes `dst[l]`, or adds into it where `add` has bit
/// l (the bus into its bass speaker). A full-range speaker's allpass is one
/// section and an identity. Lanes that write come before lanes that add: a
/// bass speaker without a sub gets its allpass before the bus is added.
pub struct Lanes {
    n: usize,
    src: [u8; LANES],
    dst: [u8; LANES],
    add: u8,
    /// Per section: b0, b1, b2, a1, a2, a value per lane (zeros in unused lanes).
    c: [[[f64; LANES]; 5]; 2],
    /// Per section: z1, z2.
    z: [[[f64; LANES]; 2]; 2],
}

impl Lanes {
    fn pack(filters: &[(u8, u8, bool, [Biquad; 2])]) -> Vec<Lanes> {
        filters
            .chunks(LANES)
            .map(|ch| {
                let mut b = Lanes { n: ch.len(), src: [0; LANES], dst: [0; LANES], add: 0, c: [[[0.0; LANES]; 5]; 2], z: [[[0.0; LANES]; 2]; 2] };
                for (l, (src, dst, add, secs)) in ch.iter().enumerate() {
                    b.src[l] = *src;
                    b.dst[l] = *dst;
                    b.add |= (*add as u8) << l;
                    for (c, sec) in b.c.iter_mut().zip(secs) {
                        for (cj, &v) in c.iter_mut().zip(sec) {
                            cj[l] = v;
                        }
                    }
                }
                b
            })
            .collect()
    }

    fn clear(&mut self) {
        self.z = [[[0.0; LANES]; 2]; 2];
    }
}

/// Bass management's run-time state for one set (approach A, user
/// 2026-12-10), SoA by filter: full-range speakers through their group's
/// allpass, small speakers high-passed, bus rows low-passed into their bass
/// speakers, all in blocks of LANES. Built on the worker (`RenderSet::boxed`).
pub struct BassState {
    blocks: Vec<Lanes>,
    /// Samples a state started from zero needs before its output is the one
    /// it would have had all along (to 1e-8 of the signal): a new set fades
    /// in only after them.
    pub settle: usize,
    /// The subs the bus is added into: they have their own limiter (user,
    /// 2026-12-10). Without a sub the full-range speakers carry the bus and
    /// keep the joint limiter (user, 2026-12-10: the image stays put).
    pub subs: u64,
}

impl BassState {
    pub fn new(b: &Bass) -> BassState {
        const IDENTITY: Biquad = [1.0, 0.0, 0.0, 0.0, 0.0];
        let mut filters: Vec<(u8, u8, bool, [Biquad; 2])> = Vec::new();
        filters.extend(b.full.iter().map(|&(o, g)| (o, o, false, [b.ap[g], IDENTITY])));
        filters.extend(b.small.iter().map(|&(o, g)| (o, o, false, b.hp[g])));
        filters.extend(b.rows.iter().enumerate().map(|(r, row)| ((N_POS + r) as u8, row.target, true, b.lp[row.group])));
        // The slowest group's poles: radius sqrt(a2), double in LR4, so a
        // fresh state's error is within (1 + x) e^-x of the signal after
        // x / ln(1/r) samples; x = 21.5 gives 1e-8.
        let settle = b.ap.iter().map(|c| (21.5 / (-0.5 * c[4].ln())).ceil() as usize).max().unwrap_or(0);
        let subs = b.rows.iter().filter(|r| IS_LFE[r.target as usize]).fold(0u64, |m, r| m | 1 << r.target);
        BassState { blocks: Lanes::pack(&filters), settle, subs }
    }

    /// Back to silence (a new start of the instance's signal).
    pub fn reset(&mut self) {
        self.blocks.iter_mut().for_each(Lanes::clear);
    }
}

#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        a * b + c
    }
}

/// One section on every lane for one sample: y = b0 x + z1, then the state.
/// Only one multiply-add on each recursive path (z1 -> y -> z1, y -> z2 ->
/// z1): the terms in x are added off them.
#[inline(always)]
pub(crate) fn section(c: &[[f64; LANES]; 5], z: &mut [[f64; LANES]; 2], x: &[f64; LANES]) -> [f64; LANES] {
    let mut y = [0.0f64; LANES];
    for l in 0..LANES {
        y[l] = fma(c[0][l], x[l], z[0][l]);
        z[0][l] = fma(-c[3][l], y[l], fma(c[1][l], x[l], z[1][l]));
        z[1][l] = fma(-c[4][l], y[l], c[2][l] * x[l]);
    }
    y
}

/// One block of lanes over `tl` samples at `t`: gathered into a tile of
/// vectors, filtered sample by sample (both sections in one pass, so their
/// recursions overlap), scattered back. A lane whose input tile is silent
/// and whose state is exactly zero is skipped: its output is already what
/// the filter would give (zeros, the state staying zero), so skipping it
/// changes no bit, in any call size. Returns how many of its filters were
/// reset (state not finite).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn lanes(b: &mut Lanes, rows: &[*mut f32], outs: &[*mut f32], t: usize, tl: usize) -> u64 {
    let mut v = [[0.0f64; LANES]; TILE];
    let mut live = 0u32;
    for l in 0..b.n {
        let s = b.src[l] as usize;
        let p = if s < N_POS { outs[s] } else { rows[s - N_POS] };
        let x = unsafe { std::slice::from_raw_parts(p.add(t), tl) };
        let at_rest = b.z.iter().flatten().all(|z| z[l] == 0.0);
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
    let c = &b.c;
    let [mut z0, mut z1] = b.z;
    for vk in v[..tl].iter_mut() {
        let y = section(&c[0], &mut z0, vk);
        *vk = section(&c[1], &mut z1, &y);
    }
    // A state that is not finite (an input that overflowed in the mix) would
    // stay so: that filter starts over from silence, its tile is silenced,
    // and it is counted. One check of the state per tile, not per sample.
    let mut reset = 0;
    if z0.iter().chain(&z1).flatten().fold(false, |bad, v| bad | !v.is_finite()) {
        for l in 0..b.n {
            if [z0[0][l], z0[1][l], z1[0][l], z1[1][l]].iter().any(|v| !v.is_finite()) {
                for z in [&mut z0, &mut z1] {
                    z[0][l] = 0.0;
                    z[1][l] = 0.0;
                }
                for vk in v[..tl].iter_mut() {
                    vk[l] = 0.0;
                }
                reset += 1;
            }
        }
    }
    b.z = [z0, z1];
    for l in (0..b.n).filter(|l| live >> l & 1 != 0) {
        let y = unsafe { std::slice::from_raw_parts_mut(outs[b.dst[l] as usize].add(t), tl) };
        if b.add >> l & 1 != 0 {
            for k in 0..tl {
                y[k] += v[k][l] as f32;
            }
        } else {
            for k in 0..tl {
                y[k] = v[k][l] as f32;
            }
        }
    }
    reset
}

/// Bass management's stage for one tile (`tl` samples at `t`) of one set:
/// the full-range speakers through their allpass, the small ones
/// high-passed, then the bus rows low-passed and added into the bass
/// speakers (after the allpass: without a sub they are full-range ones).
/// Returns how many filters it reset because their state was not finite.
///
/// # Safety
/// `outs[o]` valid at `t` for `tl` samples for every output the stage names,
/// `rows[r]` likewise for its bus rows.
#[inline(never)]
pub unsafe fn bass_tile(st: &mut BassState, rows: &[*mut f32], outs: &[*mut f32], t: usize, tl: usize) -> u64 {
    let mut reset = 0;
    for b in st.blocks.iter_mut() {
        reset += unsafe { lanes(b, rows, outs, t, tl) };
    }
    reset
}

/// FL, FR hold A, B: replace them with A + B, A - B.
#[inline(always)]
unsafe fn sum_diff(l: *mut f32, r: *mut f32, n: usize) {
    let (l, r) = unsafe { (std::slice::from_raw_parts_mut(l, n), std::slice::from_raw_parts_mut(r, n)) };
    for (a, b) in l.iter_mut().zip(r.iter_mut()) {
        let (x, y) = (*a, *b);
        *a = x + y;
        *b = x - y;
    }
}

/// One tile of `tl` samples at `t` (`tl == TILE` except a chunk's last).
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn out_tile<const N_OUT: usize, const SD: bool, const FADE: bool, const SDO: bool, const HR: u8>(
    p: &mut OutPass,
    y: &[*mut f32; N_OUT],
    x: &[*const f32; N_OUT],
    t: usize,
    tl: usize,
) {
    if p.pre {
        unsafe { out_tile_pre::<N_OUT, SD, FADE, SDO>(p, y, x, t, tl) };
    }
    if p.post {
        unsafe { out_tile_post::<N_OUT, HR>(p, y, t, tl) };
    }
}

/// A tile's steps before the per-speaker EQ.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn out_tile_pre<const N_OUT: usize, const SD: bool, const FADE: bool, const SDO: bool>(
    p: &mut OutPass,
    y: &[*mut f32; N_OUT],
    x: &[*const f32; N_OUT],
    t: usize,
    tl: usize,
) {
    if SD {
        unsafe { sum_diff(p.outs[0].add(t), p.outs[1].add(t), tl) };
    }
    if FADE && SDO {
        unsafe { sum_diff(p.old[0].add(t), p.old[1].add(t), tl) };
    }
    if let Some(b) = p.bass.as_mut() {
        p.replaced += unsafe { bass_tile(b.st, b.rows, p.outs, t, tl) };
    }
    if FADE && let Some(b) = p.bass_old.as_mut() {
        p.replaced += unsafe { bass_tile(b.st, b.rows, p.old, t, tl) };
    }
    if FADE {
        let mut w = [0.0f32; TILE];
        for k in 0..tl {
            w[k] = ((p.fade_pos + t + k).saturating_sub(p.fade_lead) as f32 * p.fade_step).min(1.0);
        }
        for j in 0..N_OUT {
            let (yy, xx) = unsafe { (std::slice::from_raw_parts_mut(y[j].add(t), tl), std::slice::from_raw_parts(x[j].add(t), tl)) };
            for k in 0..tl {
                yy[k] = yy[k] * w[k] + xx[k] * (1.0 - w[k]);
            }
        }
    }
}

/// A tile's steps after the per-speaker EQ.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn out_tile_post<const N_OUT: usize, const HR: u8>(p: &mut OutPass, y: &[*mut f32; N_OUT], t: usize, tl: usize) {
    if HR == HR_STEADY {
        let g = p.hr.gain;
        for j in 0..N_OUT {
            let yy = unsafe { std::slice::from_raw_parts_mut(y[j].add(t), tl) };
            for v in yy.iter_mut() {
                *v *= g;
            }
        }
    } else if HR == HR_GLIDE {
        let h = &mut *p.hr;
        let mut gs = [0.0f32; TILE];
        for gk in gs[..tl].iter_mut() {
            *gk = glide(h);
        }
        for j in 0..N_OUT {
            let yy = unsafe { std::slice::from_raw_parts_mut(y[j].add(t), tl) };
            for k in 0..tl {
                yy[k] *= gs[k];
            }
        }
    }
    // Limiter: one joint gain over the live outputs, except the bass
    // speakers of a set with a bass stage, which sit last in the live list
    // and have their own (user, 2026-12-10).
    if p.n_lim == N_OUT {
        unsafe { limit(p.lim, &y[..], t, tl) };
    } else {
        unsafe { limit_split(p.lim, p.lim_bass, &y[..], p.n_lim, t, tl) };
    }
}

/// One limiter over the live outputs `y` of a tile. At unity, one integer
/// max of |x| over the tile decides that nothing exceeds the threshold (the
/// order of |x| bits is that of |x|); only otherwise the per-sample peaks
/// over those outputs, then gains.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
unsafe fn limit(lim: &mut Limiter, y: &[*mut f32], t: usize, tl: usize) {
    if lim.at_unity() {
        let mut m = 0u32;
        for &yj in y {
            let yy = unsafe { std::slice::from_raw_parts(yj.add(t), tl) };
            for &v in yy {
                m = m.max(v.to_bits() & 0x7fff_ffff);
            }
        }
        if m <= lim.threshold_bits() {
            return;
        }
    }
    let mut peak = [0.0f32; TILE];
    for &yj in y {
        let yy = unsafe { std::slice::from_raw_parts(yj.add(t), tl) };
        for k in 0..tl {
            peak[k] = peak[k].max(yy[k].abs());
        }
    }
    let mut g = [1.0f32; TILE];
    if lim.tile_gains(&peak[..tl], &mut g[..tl]) {
        for &yj in y {
            let yy = unsafe { std::slice::from_raw_parts_mut(yj.add(t), tl) };
            for k in 0..tl {
                yy[k] *= g[k];
            }
        }
    }
}

/// The limiters of a set with a bass stage: the first `n_lim` live outputs
/// share one, the bass speakers after them have their own. Out of line, one
/// copy for all the output pass's variants (inlined, the split tripled the
/// limiter's code in each of them: +10.6 MB).
#[inline(never)]
unsafe fn limit_split(lim: &mut Limiter, lim_bass: &mut Limiter, y: &[*mut f32], n_lim: usize, t: usize, tl: usize) {
    unsafe { limit(lim, &y[..n_lim], t, tl) };
    unsafe { limit(lim_bass, &y[n_lim..], t, tl) };
}

/// The output pass for one chunk (see the module doc).
///
/// # Safety
/// `outs[o]` valid for `len` samples for every live o, and for FL, FR with SD;
/// `old` likewise with FADE / SDO; `live` holds N_OUT distinct outputs.
pub unsafe fn out_pass<const N_OUT: usize, const SD: bool, const FADE: bool, const SDO: bool, const HR: u8>(p: &mut OutPass) {
    debug_assert_eq!(p.live.len(), N_OUT);
    let mut y = [ptr::null_mut::<f32>(); N_OUT];
    let mut x = [ptr::null::<f32>(); N_OUT];
    for j in 0..N_OUT {
        let o = p.live[j] as usize;
        y[j] = p.outs[o];
        if FADE {
            x[j] = p.old[o];
        }
    }
    let len = p.len;
    let mut t = 0;
    while t + TILE <= len {
        unsafe { out_tile::<N_OUT, SD, FADE, SDO, HR>(p, &y, &x, t, TILE) };
        t += TILE;
    }
    if t < len {
        unsafe { out_tile::<N_OUT, SD, FADE, SDO, HR>(p, &y, &x, t, len - t) };
    }
}

pub type OutFn = unsafe fn(&mut OutPass);

/// The 18 flag combinations of one N_OUT, in `out_index` order.
macro_rules! out_row {
    ($n:literal) => {
        [
            out_pass::<$n, false, false, false, 0>,
            out_pass::<$n, false, false, false, 1>,
            out_pass::<$n, false, false, false, 2>,
            out_pass::<$n, true, false, false, 0>,
            out_pass::<$n, true, false, false, 1>,
            out_pass::<$n, true, false, false, 2>,
            out_pass::<$n, false, true, false, 0>,
            out_pass::<$n, false, true, false, 1>,
            out_pass::<$n, false, true, false, 2>,
            out_pass::<$n, true, true, false, 0>,
            out_pass::<$n, true, true, false, 1>,
            out_pass::<$n, true, true, false, 2>,
            out_pass::<$n, false, true, true, 0>,
            out_pass::<$n, false, true, true, 1>,
            out_pass::<$n, false, true, true, 2>,
            out_pass::<$n, true, true, true, 0>,
            out_pass::<$n, true, true, true, 1>,
            out_pass::<$n, true, true, true, 2>,
        ]
    };
}

/// With `out-rows-12` (Android): the rows compiled for 0..=OUT_ROWS_MAX live
/// outputs; more play the N_POS row, padded (`render`).
#[cfg(feature = "out-rows-12")]
pub const OUT_ROWS_MAX: usize = 12;

#[cfg(feature = "out-rows-12")]
static OUT_PASS: [[OutFn; 18]; OUT_ROWS_MAX + 1] = [
    out_row!(0),
    out_row!(1),
    out_row!(2),
    out_row!(3),
    out_row!(4),
    out_row!(5),
    out_row!(6),
    out_row!(7),
    out_row!(8),
    out_row!(9),
    out_row!(10),
    out_row!(11),
    out_row!(12)
];

#[cfg(feature = "out-rows-12")]
static OUT_PASS_ALL: [OutFn; 18] = out_row!(35);

/// `[N_OUT][out_index]`: every variant, compiled ahead of time.
#[cfg(not(feature = "out-rows-12"))]
static OUT_PASS: [[OutFn; 18]; N_POS + 1] = [
    out_row!(0),
    out_row!(1),
    out_row!(2),
    out_row!(3),
    out_row!(4),
    out_row!(5),
    out_row!(6),
    out_row!(7),
    out_row!(8),
    out_row!(9),
    out_row!(10),
    out_row!(11),
    out_row!(12),
    out_row!(13),
    out_row!(14),
    out_row!(15),
    out_row!(16),
    out_row!(17),
    out_row!(18),
    out_row!(19),
    out_row!(20),
    out_row!(21),
    out_row!(22),
    out_row!(23),
    out_row!(24),
    out_row!(25),
    out_row!(26),
    out_row!(27),
    out_row!(28),
    out_row!(29),
    out_row!(30),
    out_row!(31),
    out_row!(32),
    out_row!(33),
    out_row!(34),
    out_row!(35)
];

fn out_index(sd: bool, fade: bool, sdo: bool, hr: u8) -> usize {
    let h = hr as usize;
    if fade { 6 + ((sdo as usize) * 2 + sd as usize) * 3 + h } else { (sd as usize) * 3 + h }
}

/// The output pass for `n_live` live outputs and these flags (`sdo` only
/// matters with `fade`).
pub fn out_fn(n_live: usize, sd: bool, fade: bool, sdo: bool, hr: u8) -> OutFn {
    debug_assert!(hr <= HR_GLIDE);
    #[cfg(feature = "out-rows-12")]
    if n_live > OUT_ROWS_MAX {
        debug_assert_eq!(n_live, N_POS, "more than OUT_ROWS_MAX outputs are padded to every position");
        return OUT_PASS_ALL[out_index(sd, fade, sdo && fade, hr)];
    }
    OUT_PASS[n_live][out_index(sd, fade, sdo && fade, hr)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_glide_too_fine_for_f32_still_ends_at_its_target() {
        // 0.9995 -> 1.0 over 0.5 s at 48 kHz: each step is below half an ulp
        // of the gain, so adding it changes nothing.
        let mut h = Headroom { gain: 0.9995, target: 1.0, step: 5e-4 / 24000.0 };
        for _ in 0..48000 {
            glide(&mut h);
        }
        assert_eq!((h.gain, hr_mode(&h)), (1.0, HR_UNITY));
        let mut h = Headroom { gain: 0.25, target: 0.2504, step: 4e-4 / 96000.0 };
        for _ in 0..192000 {
            glide(&mut h);
        }
        assert_eq!(h.gain, 0.2504f32);
    }
    use crate::engine::{History, RING};
    use crate::limiter::Limiter;
    use crate::positions::N_POS;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        }
        fn below(&mut self, n: usize) -> usize {
            ((self.next() * 0.5 + 0.5) * n as f32) as usize % n
        }
    }

    /// Granule bits by definition: granule g is set when any sample in it is
    /// not +-0.
    fn ref_bits(x: &[f32]) -> Bits {
        let mut b = [0u64; GWORDS];
        for (g, gr) in x.chunks(GRAN).enumerate() {
            if gr.iter().any(|v| v.to_bits() & 0x7fff_ffff != 0) {
                b[g / 64] |= 1 << (g % 64);
            }
        }
        b
    }

    /// One sub-block of `n` samples per channel: some always silent, some
    /// always busy, some with silent stretches aligned and unaligned to
    /// granules, -0.0, and lone samples at granule edges.
    fn signal(r: &mut Rng, ch: usize, n: usize, call: usize) -> Vec<f32> {
        let mut x: Vec<f32> = (0..n).map(|_| r.next()).collect();
        match ch % 7 {
            0 => x.iter_mut().for_each(|v| *v = 0.0),
            1 => {}
            2 => {
                let a = r.below(n);
                let b = (a + r.below(n)).min(n);
                x[a..b].iter_mut().for_each(|v| *v = 0.0);
            }
            3 => {
                for (k, v) in x.iter_mut().enumerate() {
                    if (k / GRAN) % 3 != 1 {
                        *v = 0.0;
                    }
                }
            }
            4 => {
                x.iter_mut().for_each(|v| *v = -0.0);
                if call % 3 == 1 {
                    let k = r.below(n);
                    x[k] = 1e-30;
                }
            }
            5 => {
                x.iter_mut().for_each(|v| *v = 0.0);
                if call.is_multiple_of(2) {
                    x[n - 1] = 0.5;
                    x[(n / 2 / GRAN) * GRAN] = -0.25;
                }
            }
            _ => {
                if call % 4 == 3 {
                    x.iter_mut().for_each(|v| *v = 0.0);
                }
            }
        }
        x
    }

    fn input_pass_case<const N: usize, const HIST: bool>() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ N as u64 ^ (HIST as u64) << 9);
        let mut hist = History::new(N);
        let mut want_hist = History::new(N);
        let mut bits = [[0u64; GWORDS]; 64];
        let mut quiet = [u32::MAX; 64];
        let mut want_quiet = [u32::MAX; 64];
        let mut clean = vec![0f32; N * CLEAN_STRIDE];
        let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc0_1234), -f32::NAN];
        // Wraps the ring several times; lengths 1, odd, partial and full granules, MAX_N.
        let lens = [1024, 1, 31, 32, 33, 100, 8192, 5000, 8192, 8192, 777, 8192, 8192, 64, 4096, 8192, 8192];
        for (call, &n) in lens.iter().enumerate() {
            if call == 9 {
                hist.restart();
                want_hist.restart();
            }
            let mut x: Vec<Vec<f32>> = (0..N).map(|c| signal(&mut r, c, n, call)).collect();
            // Non-finite samples in about a quarter of the inputs of two calls in
            // three (the first and last sample among them); the reference is the
            // same signal with zeros in their place.
            let mut x_clean = x.clone();
            let (mut injected, mut flagged) = (0u64, 0u64);
            for c in (0..N).filter(|_| call % 3 != 0) {
                if r.below(4) != 0 {
                    continue;
                }
                for j in 0..1 + r.below(5) {
                    let k = match j {
                        0 => 0,
                        1 => n - 1,
                        _ => r.below(n),
                    };
                    if x[c][k].is_finite() {
                        x[c][k] = bad[r.below(bad.len())];
                        x_clean[c][k] = 0.0;
                        injected += 1;
                        flagged |= 1 << c;
                    }
                }
            }
            let mut ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
            let ins_clean: Vec<*const f32> = x_clean.iter().map(|c| c.as_ptr()).collect();
            let mut want_active = 0u64;
            for (c, xc) in x_clean.iter().enumerate() {
                let b = ref_bits(xc);
                if b.iter().any(|&w| w != 0) {
                    want_active |= 1 << c;
                }
            }
            for (c, q) in want_quiet.iter_mut().enumerate().take(N) {
                *q = if want_active >> c & 1 != 0 { 0 } else { q.saturating_add(n as u32) };
            }
            if HIST {
                unsafe { want_hist.push(&ins_clean, want_active, n) };
            }
            let (active, replaced) = {
                let mut p = InputPass { ins: &mut ins, n, hist: &mut hist, bits: &mut bits, quiet: &mut quiet, clean: &mut clean, live: u64::MAX, replaced: 0 };
                let a = unsafe { input_pass::<N, HIST>(&mut p) };
                (a, p.replaced)
            };
            assert_eq!(active, want_active, "N={N} HIST={HIST} call {call}: active mask");
            assert_eq!(replaced, injected, "N={N} HIST={HIST} call {call}: samples replaced");
            for (c, xc) in x_clean.iter().enumerate() {
                let got = unsafe { std::slice::from_raw_parts(ins[c], n) };
                assert!(got.iter().zip(xc).all(|(a, b)| a.to_bits() == b.to_bits()), "N={N} HIST={HIST} call {call} channel {c}: what later stages read");
                let redirected = clean.as_ptr_range().contains(&ins[c]);
                assert_eq!(redirected, flagged >> c & 1 != 0, "N={N} HIST={HIST} call {call} channel {c}: redirected iff it held a non-finite sample");
                assert!(redirected || ins[c] == x[c].as_ptr());
            }
            // Without a history nothing reads the granule bits (no filters, no
            // delayed gain path): that variant computes only the active mask.
            for (c, xc) in x_clean.iter().enumerate().filter(|_| HIST) {
                assert_eq!(bits[c], ref_bits(xc), "N={N} call {call} channel {c}: granule bits");
            }
            assert_eq!(&quiet[..N], &want_quiet[..N], "N={N} HIST={HIST} call {call}: quiet counters");
            if HIST && let Err(e) = hist.same_as(&want_hist) {
                panic!("N={N} call {call}: history differs: {e}");
            }
        }
        assert!(lens.iter().sum::<usize>() > 2 * RING, "the test must wrap the ring");
    }

    #[test]
    fn scan_flags_exactly_non_finite() {
        let mut r = Rng(21);
        let specials = [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(0x7fc0_1234), f32::from_bits(0x7f80_0001)];
        let edges = [f32::MAX, -f32::MAX, f32::from_bits(0x7f7f_ffff), f32::MIN_POSITIVE, 1e-45, -0.0];
        for n in 1..=100 {
            for case in 0..6 {
                let mut x: Vec<f32> = match case % 3 {
                    0 => vec![0.0; n],
                    1 => vec![-0.0; n],
                    _ => (0..n).map(|_| r.next()).collect(),
                };
                if case >= 3 {
                    let k = r.below(n);
                    x[k] = specials[r.below(specials.len())];
                }
                if case == 4 || case == 1 {
                    let k = r.below(n);
                    x[k] = edges[r.below(edges.len())];
                }
                let want = Scan {
                    busy: x.iter().any(|v| v.to_bits() & 0x7fff_ffff != 0),
                    non_finite: x.iter().any(|v| v.to_bits() & 0x7fff_ffff >= 0x7f80_0000),
                };
                assert_eq!(scan(&x), want, "n={n} case {case}: scan");
                let mut bits = [0u64; GWORDS];
                assert_eq!(scan_channel(&x, &mut bits), want, "n={n} case {case}: scan_channel");
                assert_eq!(bits, ref_bits(&x), "n={n} case {case}: granule bits");
            }
        }
        // Next to the edge: finite. Negative zero: neither busy nor non-finite.
        assert_eq!(scan(&[f32::MAX, -f32::MAX, f32::from_bits(0x7f7f_ffff)]), Scan { busy: true, non_finite: false });
        assert_eq!(scan(&[-0.0; 40]), Scan { busy: false, non_finite: false });
        assert_eq!(scan(&[0.0, 0.0, f32::INFINITY]), Scan { busy: true, non_finite: true });
    }

    #[test]
    fn sanitize_zeroes_exactly_the_non_finite() {
        let x = [1.0, f32::NAN, -2.0, f32::INFINITY, f32::MAX, f32::NEG_INFINITY, -0.0, f32::from_bits(0x7fc0_1234)];
        let mut out = [9.0f32; 10];
        assert_eq!(sanitize(&x, &mut out), 4);
        let want = [1.0, 0.0, -2.0, 0.0, f32::MAX, 0.0, -0.0, 0.0, 9.0, 9.0];
        assert!(out.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{out:?}");
    }

    #[test]
    fn input_pass_matches_scan_and_push() {
        input_pass_case::<35, false>();
        input_pass_case::<35, true>();
        input_pass_case::<64, false>();
        input_pass_case::<64, true>();
    }

    /// The host's live mask (`InputPass::live`): an input outside it is not
    /// read (here it holds signal and samples that are not finite), and the
    /// pass leaves what it leaves for an input of zeros.
    fn live_mask_case<const N: usize, const HIST: bool>() {
        let mut r = Rng(0x51ed_270b_1f0c_93a7 ^ N as u64 ^ (HIST as u64) << 9);
        let (mut hist, mut want_hist) = (History::new(N), History::new(N));
        let (mut bits, mut want_bits) = ([[0u64; GWORDS]; 64], [[0u64; GWORDS]; 64]);
        let (mut quiet, mut want_quiet) = ([u32::MAX; 64], [u32::MAX; 64]);
        let (mut clean, mut want_clean) = (vec![0f32; N * CLEAN_STRIDE], vec![0f32; N * CLEAN_STRIDE]);
        let lens = [1024, 1, 33, 8192, 5000, 8192, 8192, 777, 8192, 64, 8192, 8192, 8192, 100, 8192];
        for (call, &n) in lens.iter().enumerate() {
            // Changes between calls: an input goes in and out of the mask with a signal in its ring.
            let live = match call % 4 {
                0 => 0,
                1 => u64::MAX,
                _ => (0..4).fold(0u64, |m, _| m << 16 | r.below(1 << 16) as u64),
            };
            let x: Vec<Vec<f32>> = (0..N).map(|c| signal(&mut r, c, n, call)).collect();
            let mut masked = x.clone();
            let mut zeroed = x.clone();
            for c in (0..N).filter(|&c| live >> c & 1 == 0) {
                masked[c][r.below(n)] = f32::NAN;
                zeroed[c].iter_mut().for_each(|v| *v = 0.0);
            }
            let mut ins: Vec<*const f32> = masked.iter().map(|c| c.as_ptr()).collect();
            let mut want_ins: Vec<*const f32> = zeroed.iter().map(|c| c.as_ptr()).collect();
            let (active, replaced) = {
                let mut p = InputPass { ins: &mut ins, n, hist: &mut hist, bits: &mut bits, quiet: &mut quiet, clean: &mut clean, live, replaced: 0 };
                (unsafe { input_pass::<N, HIST>(&mut p) }, p.replaced)
            };
            let (want_active, want_replaced) = {
                let mut p = InputPass {
                    ins: &mut want_ins,
                    n,
                    hist: &mut want_hist,
                    bits: &mut want_bits,
                    quiet: &mut want_quiet,
                    clean: &mut want_clean,
                    live: u64::MAX,
                    replaced: 0,
                };
                (unsafe { input_pass::<N, HIST>(&mut p) }, p.replaced)
            };
            assert_eq!(active, want_active, "N={N} HIST={HIST} call {call}: active mask");
            assert_eq!(active & !live & (u64::MAX >> (64 - N)), 0, "N={N} HIST={HIST} call {call}: no input outside the mask is active");
            assert_eq!(replaced, want_replaced, "N={N} HIST={HIST} call {call}: samples replaced");
            assert_eq!(&quiet[..N], &want_quiet[..N], "N={N} HIST={HIST} call {call}: quiet counters");
            for c in (0..N).filter(|&c| live >> c & 1 == 0) {
                assert!(ins[c] == masked[c].as_ptr(), "N={N} HIST={HIST} call {call} channel {c}: not redirected");
            }
            if HIST {
                assert_eq!(&bits[..N], &want_bits[..N], "N={N} call {call}: granule bits");
                if let Err(e) = hist.same_as(&want_hist) {
                    panic!("N={N} call {call}: history differs: {e}");
                }
            }
        }
        assert!(lens.iter().sum::<usize>() > 2 * RING, "the test must wrap the ring");
    }

    #[test]
    fn an_input_outside_the_live_mask_is_silence_unread() {
        live_mask_case::<35, false>();
        live_mask_case::<35, true>();
        live_mask_case::<64, false>();
        live_mask_case::<64, true>();
    }

    /// The input pass against the old path (an early-exit scan per input,
    /// then `History::push`), per call: `cargo test --release bench_input_pass -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_input_pass() {
        fn old_scan(x: &[f32]) -> bool {
            x.chunks(64).any(|t| t.iter().fold(0u32, |a, v| a | (v.to_bits() & 0x7fff_ffff)) != 0)
        }
        fn case<const N: usize>(name: &str, busy: usize, n: usize) {
            let mut r = Rng(5);
            let x: Vec<Vec<f32>> = (0..N).map(|c| (0..n).map(|_| if c < busy { r.next() } else { 0.0 }).collect()).collect();
            let ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
            let mut ins_new = ins.clone();
            let mut clean = vec![0f32; N * CLEAN_STRIDE];
            let (mut h_old, mut h_new): (History, History) = (History::new(N), History::new(N));
            let mut bits = [[0u64; GWORDS]; 64];
            let mut quiet = [0u32; 64];
            let reps = 4_000_000 / (n * N) + 200;
            let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let mut active = 0u64;
                    for (c, v) in x.iter().enumerate() {
                        if old_scan(v) {
                            active |= 1 << c;
                        }
                    }
                    unsafe { h_old.push(&ins, std::hint::black_box(active), n) };
                }
                t_old = t_old.min(t0.elapsed().as_secs_f64() / reps as f64);
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let mut p = InputPass { ins: &mut ins_new, n, hist: &mut h_new, bits: &mut bits, quiet: &mut quiet, clean: &mut clean, live: u64::MAX, replaced: 0 };
                    std::hint::black_box(unsafe { input_pass::<N, true>(&mut p) });
                }
                t_new = t_new.min(t0.elapsed().as_secs_f64() / reps as f64);
            }
            // Without a history: the old scan alone against the no-history variant.
            let (mut s_old, mut s_new) = (f64::MAX, f64::MAX);
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let mut active = 0u64;
                    for (c, v) in x.iter().enumerate() {
                        if old_scan(std::hint::black_box(v)) {
                            active |= 1 << c;
                        }
                    }
                    std::hint::black_box(active);
                }
                s_old = s_old.min(t0.elapsed().as_secs_f64() / reps as f64);
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    let mut p = InputPass { ins: &mut ins_new, n, hist: &mut h_new, bits: &mut bits, quiet: &mut quiet, clean: &mut clean, live: u64::MAX, replaced: 0 };
                    std::hint::black_box(unsafe { input_pass::<N, false>(&mut p) });
                }
                s_new = s_new.min(t0.elapsed().as_secs_f64() / reps as f64);
            }
            println!(
                "{name:<28} n={n:<5} old {:7.2} us   fused {:7.2} us   (no history: old {:5.2} us, fused {:5.2} us)",
                t_old * 1e6,
                t_new * 1e6,
                s_old * 1e6,
                s_new * 1e6
            );
        }
        for n in [1024, 128] {
            case::<64>("64 inputs, all busy", 64, n);
            case::<35>("35 inputs, 8 busy", 8, n);
            case::<35>("35 inputs, all silent", 0, n);
        }
    }

    #[test]
    fn input_pass_table_holds_every_variant() {
        for (n_in, hist) in [(35, false), (35, true), (64, false), (64, true)] {
            let f = input_fn(n_in, hist);
            let want: InputFn = match (n_in, hist) {
                (35, false) => input_pass::<35, false>,
                (35, true) => input_pass::<35, true>,
                (64, false) => input_pass::<64, false>,
                _ => input_pass::<64, true>,
            };
            assert!(std::ptr::fn_addr_eq(f, want), "n_in {n_in} hist {hist}");
        }
    }

    #[test]
    fn silence_tests_the_granules_a_segment_covers() {
        let mut bits = [[0u64; GWORDS]; 2];
        // Channel 0: granules 3 and 64 (the second word) carry signal.
        bits[0][0] |= 1 << 3;
        bits[0][1] |= 1;
        let s = Silence { bits: &bits, g0: 0 };
        assert!(!s.any(0, 0, 96)); // granules 0..=2
        assert!(s.any(0, 0, 97)); // reaches granule 3
        assert!(s.any(0, 127, 1)); // inside granule 3
        assert!(!s.any(0, 128, 32 * 60)); // granules 4..=63
        assert!(s.any(0, 128, 32 * 60 + 1)); // reaches granule 64
        assert!(!s.any(1, 0, 8192));
        // A chunk 2048 samples into the sub-block: granule 64 is its granule 0.
        let s = Silence { bits: &bits, g0: 64 };
        assert!(s.any(0, 0, 1));
        assert!(!s.any(0, 32, 1000));
    }

    // ------------------------------------------------------------ output pass

    /// Today's order, per sample: sum_diff of each set, crossfade, headroom
    /// (as `apply_headroom` did before the output pass), limiter (`Limiter::process`).
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn reference(
        outs: &mut [Vec<f32>],
        old: &mut [Vec<f32>],
        live: &[u8],
        len: usize,
        sd: bool,
        fade: bool,
        sdo: bool,
        fade_pos: usize,
        step: f32,
        hr: &mut Headroom,
        lim: &mut Limiter,
    ) {
        let sum_diff = |v: &mut [Vec<f32>]| {
            let (l, r) = v.split_at_mut(1);
            for (a, b) in l[0][..len].iter_mut().zip(r[0][..len].iter_mut()) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        };
        if sd {
            sum_diff(outs);
        }
        if fade {
            if sdo {
                sum_diff(old);
            }
            for &o in live {
                for k in 0..len {
                    let w = ((fade_pos + k) as f32 * step).min(1.0);
                    let x = old[o as usize][k];
                    let y = &mut outs[o as usize][k];
                    *y = *y * w + x * (1.0 - w);
                }
            }
        }
        if !(hr.gain == 1.0 && hr.target == 1.0) {
            for k in 0..len {
                if hr.gain != hr.target {
                    hr.gain += hr.step;
                    if (hr.step > 0.0 && hr.gain >= hr.target) || (hr.step < 0.0 && hr.gain <= hr.target) || hr.step == 0.0 {
                        hr.gain = hr.target;
                    }
                }
                let g = hr.gain;
                if g != 1.0 {
                    for &o in live {
                        outs[o as usize][k] *= g;
                    }
                }
            }
        }
        let ptrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
        unsafe { lim.process(&ptrs, live, len) };
    }

    /// `out-rows-12`'s fallback: 13 live outputs padded with the 22 silent
    /// positions and played by the 35-output row equal the 13-output row,
    /// bit for bit, and the padding stays silent.
    #[cfg(not(feature = "out-rows-12"))]
    #[test]
    fn padding_to_every_position_renders_as_the_exact_row() {
        let mut r = Rng(0x5eed_0012);
        for &(sd, fade, sdo) in &[(false, false, false), (true, false, false), (false, true, false), (true, true, true)] {
            // FL and FR live, as in every design (the sum/difference pair of
            // headphones' mirror-symmetric sets is outputs 0 and 1).
            let live: Vec<u8> = [0u8, 1].into_iter().chain((3..N_POS as u8).step_by(2).take(11)).collect();
            let mut padded = live.clone();
            padded.extend((0..N_POS as u8).filter(|o| !live.contains(o)));
            let (mut hr_a, mut hr_b) = (Headroom { gain: 0.8, target: 0.5, step: -0.0005 }, Headroom { gain: 0.8, target: 0.5, step: -0.0005 });
            let (mut lim_a, mut lim_b) = (Limiter::new(48000.0), Limiter::new(48000.0));
            let mut fade_pos = 100;
            for (call, &len) in [700usize, 64, 37, 1024, 1, 63].iter().enumerate() {
                let loud = if call % 2 == 0 { 2.5 } else { 0.6 };
                let mk = |r: &mut Rng| -> Vec<Vec<f32>> {
                    (0..N_POS).map(|o| (0..len).map(|_| if live.contains(&(o as u8)) { r.next() * loud } else { 0.0 }).collect()).collect()
                };
                let (outs, old) = (mk(&mut r), mk(&mut r));
                let (mut oa, mut ola, mut ob, mut olb) = (outs.clone(), old.clone(), outs, old);
                let mode = hr_mode(&hr_a);
                for (o, ol, l, hr, lim) in [(&mut oa, &mut ola, &live, &mut hr_a, &mut lim_a), (&mut ob, &mut olb, &padded, &mut hr_b, &mut lim_b)] {
                    let po: Vec<*mut f32> = o.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    let pol: Vec<*mut f32> = ol.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    let f = out_fn(l.len(), sd, fade, sdo, mode);
                    let mut p = OutPass { outs: &po, old: &pol, live: l, len, fade_pos, fade_step: 1.0 / 960.0, fade_lead: 0, hr, lim, n_lim: l.len(), lim_bass: &mut Limiter::new(48000.0), bass: None, bass_old: None, pre: true, post: true, replaced: 0 };
                    unsafe { f(&mut p) };
                }
                for o in 0..N_POS {
                    for k in 0..len {
                        assert_eq!(oa[o][k].to_bits(), ob[o][k].to_bits(), "sd {sd} fade {fade} call {call}: output {o} sample {k}");
                    }
                }
                fade_pos += len;
            }
        }
    }

    /// `split`: the pass runs as its two phases (before the EQ, then after
    /// it), as with an EQ playing.
    fn out_case(r: &mut Rng, n_live: usize, sd: bool, fade: bool, sdo: bool, hr0: Headroom, split: bool) {
        let mut idx: Vec<u8> = (0..N_POS as u8).collect();
        for k in (1..idx.len()).rev() {
            idx.swap(k, r.below(k + 1));
        }
        let mut live: Vec<u8> = idx[..n_live].to_vec();
        live.sort_unstable();
        let lens = [700usize, 64, 37, 1024, 1, 63, 129];
        let (mut hr_a, mut hr_b) = (hr0, hr0);
        let (mut lim_a, mut lim_b) = (Limiter::new(48000.0), Limiter::new(48000.0));
        let step = 1.0 / 960.0;
        let mut fade_pos = 100;
        for (call, &len) in lens.iter().enumerate() {
            // Loud enough that the limiter engages on some tiles.
            let loud = if call % 2 == 0 { 2.5 } else { 0.6 };
            let outs: Vec<Vec<f32>> = (0..N_POS).map(|_| (0..len).map(|_| r.next() * loud).collect()).collect();
            let old: Vec<Vec<f32>> = (0..N_POS).map(|_| (0..len).map(|_| r.next() * loud).collect()).collect();
            let (mut oa, mut ola) = (outs.clone(), old.clone());
            let (mut ob, mut olb) = (outs, old);
            let mode = hr_mode(&hr_a);
            reference(&mut oa, &mut ola, &live, len, sd, fade, sdo, fade_pos, step, &mut hr_a, &mut lim_a);
            let pb: Vec<*mut f32> = ob.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let pob: Vec<*mut f32> = olb.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let f = out_fn(n_live, sd, fade, sdo, mode);
            let mut p = OutPass { outs: &pb, old: &pob, live: &live, len, fade_pos, fade_step: step, fade_lead: 0, hr: &mut hr_b, lim: &mut lim_b, n_lim: live.len(), lim_bass: &mut Limiter::new(48000.0), bass: None, bass_old: None, pre: true, post: !split, replaced: 0 };
            unsafe { f(&mut p) };
            if split {
                (p.pre, p.post) = (false, true);
                unsafe { f(&mut p) };
            }
            for o in 0..N_POS {
                for k in 0..len {
                    assert_eq!(
                        oa[o][k].to_bits(),
                        ob[o][k].to_bits(),
                        "n_live {n_live} sd {sd} fade {fade} sdo {sdo} hr {mode} call {call}: output {o} sample {k}: {} vs {}",
                        oa[o][k],
                        ob[o][k]
                    );
                }
            }
            assert_eq!(hr_a.gain.to_bits(), hr_b.gain.to_bits(), "headroom gain after call {call}");
            fade_pos += len;
        }
    }

    /// A filter state that is not finite (an input that overflowed in the
    /// mix) would stay so: the stage resets it, silences that filter's tile
    /// and counts it (user's NaN/inf rule: zero only the bad values, count them).
    #[test]
    fn a_non_finite_filter_state_is_reset_and_counted() {
        use crate::crossover::{lr4_allpass, lr4_highpass, lr4_lowpass};
        use crate::design::{Bass, BusRow};
        let r = 48000.0;
        let b = Bass {
            groups: vec![80.0],
            rows: vec![BusRow { group: 0, target: 3, delay: 0 }],
            bus_gains: Vec::new(),
            small: vec![(0, 0)],
            full: vec![(1, 0)],
            targets: vec![3],
            lp: vec![lr4_lowpass(80.0, r)],
            hp: vec![lr4_highpass(80.0, r)],
            ap: vec![lr4_allpass(80.0, r)],
            dropped: false,
            capped: false,
        };
        let mut st = BassState::new(&b);
        // Lanes: FR's allpass, FL's high-pass, then the bus (lane 2).
        st.blocks[0].z[1][0][2] = f64::INFINITY;
        let mut outs = vec![[0.25f32; TILE]; N_POS];
        let mut row = [0.5f32; TILE];
        let o: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let rows = [row.as_mut_ptr()];
        let n = unsafe { bass_tile(&mut st, &rows, &o, 0, TILE) };
        assert_eq!(n, 1, "one filter reset");
        assert!(outs.iter().all(|v| v.iter().all(|x| x.is_finite())), "the outputs are finite");
        assert!(outs[3].iter().all(|&x| x == 0.25), "the reset filter's tile is silent: LFE keeps its own signal");
        assert!(st.blocks[0].z.iter().flatten().all(|z| z[2] == 0.0), "its state is reset");
        assert!(outs[0][TILE - 1] != 0.25 && outs[1][TILE - 1] != 0.25, "the other filters ran");
        assert_eq!(unsafe { bass_tile(&mut st, &rows, &o, 0, TILE) }, 0, "nothing more to reset");
        assert!(outs[3][TILE - 1] != 0.25, "the bus plays again");
    }

    #[test]
    fn output_pass_matches_reference_for_every_variant() {
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        let glide_down = Headroom { gain: 1.0, target: 0.4, step: -0.6 / 300.0 };
        let glide_up = Headroom { gain: 0.5, target: 1.0, step: 0.5 / 1500.0 };
        let steady = Headroom { gain: 0.6, target: 0.6, step: 0.0 };
        let unity = Headroom { gain: 1.0, target: 1.0, step: 0.0 };
        for n_live in compiled_rows() {
            for sd in [false, true] {
                for (fade, sdo) in [(false, false), (true, false), (true, true)] {
                    for hr in [unity, steady, glide_down, glide_up] {
                        out_case(&mut r, n_live, sd, fade, sdo, hr, false);
                    }
                }
            }
        }
    }

    /// With an EQ the pass runs in two phases (sum/difference, bass stages
    /// and crossfade over the chunk; then headroom and limiters): every
    /// variant gives what one pass gives, bit for bit, the limiters and the
    /// headroom's glide carried the same.
    #[test]
    fn two_phases_equal_one_pass_for_every_variant() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let glide_down = Headroom { gain: 1.0, target: 0.4, step: -0.6 / 300.0 };
        let steady = Headroom { gain: 0.6, target: 0.6, step: 0.0 };
        let unity = Headroom { gain: 1.0, target: 1.0, step: 0.0 };
        for n_live in compiled_rows() {
            for sd in [false, true] {
                for (fade, sdo) in [(false, false), (true, false), (true, true)] {
                    for hr in [unity, steady, glide_down] {
                        out_case(&mut r, n_live, sd, fade, sdo, hr, true);
                    }
                }
            }
        }
    }

    #[test]
    fn output_pass_table_picks_the_variant() {
        // (Identical machine code may be merged, so slots are compared, not
        // counted; `output_pass_matches_reference_for_every_variant` runs them all.)
        let eq = |f: OutFn, g: OutFn| std::ptr::fn_addr_eq(f, g);
        assert!(eq(out_fn(0, false, false, false, HR_UNITY), out_pass::<0, false, false, false, HR_UNITY>));
        assert!(eq(out_fn(2, true, false, false, HR_UNITY), out_pass::<2, true, false, false, HR_UNITY>));
        assert!(eq(out_fn(8, false, true, false, HR_GLIDE), out_pass::<8, false, true, false, HR_GLIDE>));
        assert!(eq(out_fn(2, true, true, true, HR_STEADY), out_pass::<2, true, true, true, HR_STEADY>));
        assert!(eq(out_fn(35, false, true, true, HR_GLIDE), out_pass::<35, false, true, true, HR_GLIDE>));
        #[cfg(not(feature = "out-rows-12"))]
        assert!(eq(out_fn(17, true, false, false, HR_STEADY), out_pass::<17, true, false, false, HR_STEADY>));
        #[cfg(feature = "out-rows-12")]
        assert!(eq(out_fn(12, true, false, false, HR_STEADY), out_pass::<12, true, false, false, HR_STEADY>));
    }

    /// The live-output counts the output pass is compiled for: every one, or
    /// with `out-rows-12` 0..=12 and all 35 (render pads 13-34 to 35).
    fn compiled_rows() -> Vec<usize> {
        if cfg!(feature = "out-rows-12") { (0..=OUT_ROWS_MAX_OR_ALL).chain([N_POS]).collect() } else { (0..=N_POS).collect() }
    }

    #[cfg(feature = "out-rows-12")]
    const OUT_ROWS_MAX_OR_ALL: usize = OUT_ROWS_MAX;
    #[cfg(not(feature = "out-rows-12"))]
    const OUT_ROWS_MAX_OR_ALL: usize = N_POS;

    #[test]
    fn headroom_mode_from_gain_and_target() {
        assert_eq!(hr_mode(&Headroom { gain: 1.0, target: 1.0, step: 0.0 }), HR_UNITY);
        assert_eq!(hr_mode(&Headroom { gain: 0.5, target: 0.5, step: 0.0 }), HR_STEADY);
        assert_eq!(hr_mode(&Headroom { gain: 1.0, target: 0.5, step: -0.1 }), HR_GLIDE);
        assert_eq!(hr_mode(&Headroom { gain: 0.5, target: 1.0, step: 0.1 }), HR_GLIDE);
    }
}
