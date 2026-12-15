//! Convolution engine: uniformly partitioned overlap-save (UPOLS) from many
//! inputs to many outputs, for the HRTF and crosstalk-cancellation filters.
//!
//! Times are absolute sample positions of the instance (from `CLOCK_START`).
//! For blocks of B, W(T) is the spectrum of the 2B-sample input window ending
//! at T, and H(j) the spectrum of taps [jB, (j+1)B) zero-padded to 2B. The
//! output of the block [T, T+B) is the last B samples of
//! IFFT(W(T+B) H(0) + sum over j >= 1 of W(T-(j-1)B) H(j)).
//! (A host's fixed call can have a block whose transform is not 2B points:
//! longer, `transform_len`, or as short as its filters allow, `fitted_len`.
//! The window is the transform's N samples, and a filter's last partition
//! holds up to N - B + 1 taps, `last_taps`.)
//! A pair's input can be two channels at once (`coupled`): their spectra are
//! added or subtracted where the filter multiplies them.
//!
//! - A lane holds, per input, the spectra W of the last P-1 block boundaries
//!   of one block size, in a ring indexed by (T / B) mod (P-1) and tagged with
//!   T. Slots can be filled in any order: at block ends from the live input,
//!   from the input history (`Windows`), or copied from another design's lane
//!   of the same block size and phase.
//! - Zero added latency (default): the current window W(T+B) is transformed
//!   on every call, zero-padded where not yet filled, so an output sample
//!   depends only on input up to that sample. The block size follows the
//!   caller's (the largest B <= the call, up to b_max) with three lanes:
//!   `small`, at PipeWire's smallest quantum for the rate, complete at all
//!   times (while a larger lane plays it follows the live input with its own
//!   windows, one transform per input per small block), so a smaller block
//!   size is switched to at once; `big`, the larger
//!   block size in use; `rise`, a larger block size being filled a bounded
//!   slice per call (after two calls of that size) and switched to once
//!   complete.
//! - A new design (`prepare`) fills its small lane a bounded slice per call
//!   while the current design plays, copying slots from the current design
//!   for the input channels both filter; it renders once complete. While both
//!   render (the crossfade), it copies the old design's spectra of those
//!   channels instead of transforming them again.
//! - Fixed latency (`Timing::Fixed(B)`): whole blocks. The work of the block
//!   ending at T (transforms, multiply-adds, inverse transforms) is spread
//!   evenly over the calls of the block after it, and its output played during
//!   the next one: delay 2B (the design adds leading zeros for more).
//! - Bounded work per call: preparation and rising spend at most `PREP_RATE`
//!   window transforms per input per block of the call's length; nothing
//!   rebuilds a lane in one call.
//!
//! - Silence: `render` takes the input pass's granule bits (`fused::Silence`);
//!   at zero latency the new samples of a segment those bits mark silent are
//!   neither copied nor scanned (the window there already holds zeros), and a
//!   window known silent is not shifted at its block's end (`shift_window`).
//!
//! Data layout (SoA): filter spectra [pair][partition][bin] in separate re/im
//! planes, per pair only the partitions from its first to its last non-zero
//! tap (leading zeros, i.e. a delay, and a shorter filter's tail are neither
//! stored nor multiplied; the lanes still hold every window back to the
//! oldest one read, and preparation fills them all: a delayed filter reads
//! windows that are younger than its first partition when it takes over);
//! lanes [input][slot][bin]; nonzero flags per window and slot, so
//! silent inputs skip transforms and multiplies. The input history keeps each
//! channel's ring one cache line further than a power of two (`STRIDE`). Filter spectra are pre-scaled
//! by 1/(2B), the factor the inverse FFT leaves out. `Fir::new` and
//! `State::new` allocate (worker thread); `render` and `prepare` never do.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::fused::{self, Bits, Silence};
use crate::probe;

pub const MIN_B: usize = 32;
pub const MAX_B: usize = 2048;
// (the longest call `render` / `History::push` take: `block`, which the encoder shares)
pub use crate::block::MAX_N;
/// Input history per channel (power of two): enough for the longest filter's
/// windows up to MAX_N samples back.
pub const RING: usize = 32768;
/// Longest filter supported: taps + 3B + MAX_N <= RING.
pub const MAX_TAPS: usize = RING - MAX_N - 3 * MAX_B;
/// Where an instance's sample clock starts, so block boundaries before its
/// first sample never underflow.
pub const CLOCK_START: u64 = 1 << 40;
/// Preparation (a new design, a larger block size): at most this much work
/// per call, in window transforms per input per block of the call's length.
/// A transform of a 2B window costs 1, a slot copied from another design
/// COST_COPY, a silent window COST_SILENT.
pub const PREP_RATE: f32 = 1.25;
const COST_COPY: f32 = 0.125;
const COST_SILENT: f32 = 1.0 / 32.0;

const NONE: usize = usize::MAX;
const NO_TAG: u64 = u64::MAX;
const NO_DONOR: u16 = u16::MAX;

pub struct Pair {
    /// The input channel, or two of them at once (`coupled`).
    pub input: usize,
    pub output: usize,
    pub taps: Vec<f32>,
}

const COUPLED: usize = 1 << 21;

/// A pair's `input` for two channels at once: its filter runs on `a + b`,
/// or on `a - b` (`minus`). The channels are transformed once each, as any
/// input (a silent one not at all), and their spectra are added or
/// subtracted where the filter multiplies them (`cmac2`): one product for
/// what two filters of the two channels would take two for. For filters
/// that mirror each other: with h the filter of `a` into a left output and of
/// `b` into the right one, and g the filter of `a` into the right and of `b`
/// into the left, (a + b) (h + g) / 2 and (a - b) (h - g) / 2 are half the
/// outputs' sum and half their difference, in two products where the four
/// filters take four.
pub fn coupled(a: usize, b: usize, minus: bool) -> usize {
    assert!(a < 1 << 10 && b < 1 << 10 && a != b, "coupled: two different channels below 1024");
    COUPLED | (minus as usize) << 20 | a << 10 | b
}

/// A pair's input as channels: the first, and the second with its sign if
/// the input is `coupled`.
fn uncouple(input: usize) -> (usize, Option<(usize, bool)>) {
    if input & COUPLED == 0 {
        return (input, None);
    }
    (input >> 10 & 0x3ff, Some((input & 0x3ff, input >> 20 & 1 == 1)))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Timing {
    ZeroLatency,
    /// Whole blocks of this size, each block's work spread over the next
    /// block's calls; output delayed by twice the block size.
    Fixed(usize),
}

struct Level {
    b: usize,
    /// The transform's length: 2b for every block size but a fixed call's
    /// (`transform_len(b)` where that is no power of two or three times
    /// one, `fitted_len` where the filters are short). It is also the input
    /// window's length: the newest n samples.
    n: usize,
    /// The most taps a filter's last partition holds (the others hold b):
    /// b, or n - b + 1 where the transform is not 2b points (`last_taps`).
    tail: usize,
    /// Partitions of the longest filter, zeros included (at least 1), or of
    /// `new_lanes`'s length if longer: the lanes hold the last `parts - 1`
    /// windows.
    parts: usize,
    /// Partitions up to the last non-zero one of any filter (at least 1):
    /// the ones the per-block sums read (`compute_pre`).
    used: usize,
    /// Per pair: its first partition with a non-zero tap, how many partitions
    /// there are from that one to its last non-zero one (0: the filter is all
    /// zeros), and where their spectra start in `hre` / `him`. Only these are
    /// stored and multiplied: leading zeros (a delay) and a shorter filter's
    /// tail cost neither memory nor arithmetic. Pairs with the same taps (one
    /// curve on several channels) share one copy of the spectra.
    first: Vec<u32>,
    count: Vec<u32>,
    off: Vec<usize>,
    hre: Vec<f32>,
    him: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    /// aarch64: the forward transform of the input windows (`fft`: written
    /// for the Android port's phone), for the block sizes it covers (every
    /// power of two and three times one from 32). The filters' own spectra
    /// and the inverse stay realfft's.
    #[cfg(target_arch = "aarch64")]
    own: Option<crate::fft::Plan>,
}

impl Level {
    /// Bins of a spectrum: n/2 + 1.
    #[inline(always)]
    fn bins(&self) -> usize {
        self.n / 2 + 1
    }

    /// The window's samples from before the block in progress: n - b. The
    /// block's own samples follow them, and its output is the inverse
    /// transform's samples from there on.
    #[inline(always)]
    fn old(&self) -> usize {
        self.n - self.b
    }

    /// The blocks a window reaches into (2, or 3 where the transform is
    /// longer than 2b; 1 for a transform of a block alone): the bits of a
    /// window's `nz`, the newest block's the highest.
    #[inline(always)]
    fn blocks(&self) -> usize {
        self.n.div_ceil(self.b)
    }
}

/// The most taps the last partition of a filter holds, for blocks of `b` on a
/// transform of `n` points. Overlap-save reads the block's output from the
/// last b samples of the circular convolution of the n-sample window with a
/// partition: sample m there reads window samples m - k for every tap k, so a
/// partition of up to n - b + 1 taps never wraps. Where n is 2b (every block
/// size a PipeWire host has) that is one tap more than a block, and the
/// partitions stay b taps each, as they always were. Where the transform is
/// padded (a fixed call's block that is no power of two or three times one)
/// the last partition takes all of it: a 501-tap filter in blocks of 480 on
/// 1024 points is one partition (545 fit), where partitions of 480 made it
/// two, the second with 21 taps and a lane of past spectra summed per block
/// for it. A partition before the last cannot be longer than b: partition j
/// reads the window that ended j blocks ago, so it starts at tap j b.
/// A transform shorter than 2b (`fitted_len`: every filter is one partition
/// of at most n - b + 1 taps) has no partition before the last.
fn last_taps(b: usize, n: usize) -> usize {
    if n == 2 * b { b } else { n - b + 1 }
}

/// The transform's length for blocks of `b` when no filter is longer than
/// `taps` and a shorter transform than `transform_len(b)` holds them all in
/// one partition: the smallest fast length of at least b + taps - 1 points
/// (the window's n - b old samples are all a block's output reads of a
/// filter of n - b + 1 taps: twice the block is only needed for partitions
/// of b taps). None when that is no shorter than `transform_len(b)`. A
/// 501-tap filter in blocks of 960 (a 20 ms cycle at 48 kHz) runs on 1536
/// points where twice the block took 2048.
fn fitted_len(b: usize, taps: usize) -> Option<usize> {
    let n = fast_len(b + taps.max(2) - 1);
    (n < transform_len(b)).then_some(n)
}

/// Where a filter's tail holds less than `hrtf::TAIL_DB` of its energy: the
/// taps before it are the filter (the set's own rule for a direction's
/// length, applied to one filter).
pub fn tail_point(taps: &[f32]) -> usize {
    let total: f64 = taps.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let lim = total * 10f64.powf(crate::hrtf::TAIL_DB / 10.0);
    let (mut t, mut tail) = (taps.len(), 0.0f64);
    while t > 0 && tail + f64::from(taps[t - 1]) * f64::from(taps[t - 1]) <= lim {
        t -= 1;
        tail += f64::from(taps[t]) * f64::from(taps[t]);
    }
    t
}

/// What a block of `b` costs with filters of up to `taps` taps: its
/// transform's length and the partitions of the longest filter.
fn block_shape(b: usize, taps: usize) -> (usize, usize) {
    let n = fitted_len(b, taps).unwrap_or_else(|| transform_len(b));
    (n, last_part(b, last_taps(b, n), taps.saturating_sub(1)) + 1)
}

/// The length a fixed call's filters are cut to, when none of them needs
/// more than `need` taps (the design measured them: each one's taps to its
/// `tail_point` and a fade-out after it; for the two ears of a position, on
/// the position's own filters, also where the set holds their sums and
/// differences). Where that is shorter than the filters are built (a set's
/// length is its worst direction's; the positions in use end sooner) and a
/// block of `b` gets a shorter transform or fewer partitions for it, they
/// are cut to all the taps that cheaper block holds. None: nothing gets
/// cheaper. The default set at 48 kHz, measured: the speakers' crosstalk
/// filters are built with 597 taps and need 482, so a block of 960 runs on
/// 1536 points (577 taps) where 597 took 2048, and a block of 480 in one
/// partition of 1024 points (545 taps) where 597 took two; the headphones'
/// filters are built with 501 and need 349, which no shorter transform
/// holds for a block of 480 (768 points hold 289) or of 960.
fn fitted_cut(b: usize, pairs: &[Pair], need: usize) -> Option<usize> {
    let reach = pairs.iter().map(|p| p.taps.iter().rposition(|&x| x != 0.0).map_or(0, |hi| hi + 1)).max()?;
    if need >= reach {
        return None;
    }
    let (n, parts) = block_shape(b, need);
    (block_shape(b, reach) > (n, parts)).then(|| (last_taps(b, n) + (parts - 1) * b).min(reach))
}

/// `taps` cut to `len` with a fade-out over its last `fade` taps
/// (`hrtf::Synth::filter`'s), and what the cut took from the filter's sum
/// put back as a smooth bump over those taps. The sum is the filter's gain
/// at 0 Hz, and a tail is the slow end of a response: without it the lowest
/// octaves' level moves (measured on the speakers' crosstalk filters at
/// 48 kHz, 20 taps cut of 597: -1.0 dB in the 63 Hz octave of the worst
/// path and -0.3 dB at 125 Hz; with the sum kept +0.04 and +0.06 dB.
/// `render`'s test measures every path).
fn cut_taps(taps: &mut Vec<f32>, len: usize, fade: usize) {
    if taps.len() <= len {
        return;
    }
    let whole: f64 = taps.iter().map(|&x| f64::from(x)).sum();
    taps.truncate(len);
    let fade = fade.min(len);
    for t in 0..fade {
        let c = (std::f64::consts::FRAC_PI_2 * (t + 1) as f64 / fade as f64).cos();
        taps[len - fade + t] = (f64::from(taps[len - fade + t]) * c * c) as f32;
    }
    let lost = whole - taps.iter().map(|&x| f64::from(x)).sum::<f64>();
    // sin^2 over the fade's taps: its sum is half their number
    for t in 0..fade {
        let w = (std::f64::consts::PI * (t as f64 + 0.5) / fade as f64).sin().powi(2);
        taps[len - fade + t] = (f64::from(taps[len - fade + t]) + lost * w * 2.0 / fade as f64) as f32;
    }
}

/// The partition that holds tap `hi` as a filter's last one: the first j with
/// hi below j b + tail (hi / b where tail is b).
fn last_part(b: usize, tail: usize, hi: usize) -> usize {
    hi.saturating_sub(tail - 1).div_ceil(b)
}

/// A filter set, built off the audio thread.
pub struct Fir {
    /// Distinct input / output channels; dense slot = index here.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pair_in: Vec<usize>,
    /// Per pair: the dense slot of its second input channel (`coupled`),
    /// else NONE, and whether that one is subtracted.
    pair_in2: Vec<usize>,
    pair_neg: Vec<bool>,
    pair_out: Vec<usize>,
    /// Per dense output: its pairs' range (pairs are sorted by output).
    out_pairs: Vec<(usize, usize)>,
    pub timing: Timing,
    levels: Vec<Level>,
    /// Zero latency: the level of the small lane (kept complete at all times):
    /// the first one, block sizes below it are not built.
    small: usize,
    scratch_len: usize,
    max_parts: usize,
    fdl_stride: usize,
    /// Built for a host with a fixed call (`new_for`): a call of whole
    /// blocks reads each block's windows from the input history
    /// (`State::render_zl`), where a block is exactly what the windows held.
    whole_calls: bool,
    /// Per pair: the length of the taps it was built with; with
    /// `replaceable`, the longest filter `set_pair` can put in its place.
    pair_len: Vec<usize>,
    /// Built by `new_for_replaceable`.
    replaceable: bool,
    /// The taps a fixed call's block took off the longest filter
    /// (`fitted_cut`); 0: the filters are whole.
    cut: usize,
}

/// Buffers for `Fir::set_pair` (one per thread that replaces filters).
pub struct Replace {
    time: Vec<f32>,
    spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    #[cfg(target_arch = "aarch64")]
    work: crate::fft::Work,
}

impl Fir {
    /// The block sizes of the levels built (tests).
    #[cfg(test)]
    pub(crate) fn blocks(&self) -> Vec<usize> {
        self.levels.iter().map(|l| l.b).collect()
    }

    /// The taps a fixed call's block took off the longest filter
    /// (`fitted_cut`), 0 when the filters are whole: for the design's status.
    pub fn cut(&self) -> usize {
        self.cut
    }

    /// The transform lengths of the levels built (tests).
    #[cfg(test)]
    pub(crate) fn transforms(&self) -> Vec<usize> {
        self.levels.iter().map(|l| l.n).collect()
    }

    /// `b_max`: the largest block size (zero-latency) worth using; `small_b`:
    /// PipeWire's smallest quantum at this rate (the small lane's block is the
    /// largest power of two <= it).
    pub fn new(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize) -> Result<Fir, String> {
        Fir::new_lanes(pairs, timing, b_max, small_b, 0)
    }

    /// As `new`, for a host that may call with `small_b` samples every time
    /// (`fixed`: `Config::fixed_quantum`, an Android mixer thread). Zero
    /// latency then has one block size, `call_block(small_b)`: a call is a
    /// whole number of blocks, so every input is transformed once per block
    /// and nothing is transformed again mid-block (with power-of-two blocks a
    /// 768-sample call of 512-sample blocks transformed every input twice).
    /// Calls of another length still render exactly, in partial blocks.
    pub fn new_for(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize, fixed: bool) -> Result<Fir, String> {
        Fir::new_for_cut(pairs, timing, b_max, small_b, fixed, usize::MAX, 0)
    }

    /// As `new_for`, for filters the design made from an HRTF set and
    /// measured: none needs more than `need` taps (`fitted_cut`). A fixed
    /// call's are cut, with a fade-out over the last `fade` taps, when the
    /// call's block gets cheaper for it. A host that is not called with a
    /// fixed length renders them as they are.
    pub fn new_for_cut(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize, fixed: bool, need: usize, fade: usize) -> Result<Fir, String> {
        match (timing, fixed.then(|| call_block(small_b)).flatten()) {
            (Timing::ZeroLatency, Some(b)) => Fir::build(pairs, timing, vec![b], 0, false, true, (need, fade)).map(|f| Fir { whole_calls: true, ..f }),
            _ => Fir::new(pairs, timing, b_max, small_b),
        }
    }

    /// As `new_for`, for filters that are replaced while they play
    /// (`set_pair`, `copy_pair`: the Android port's head tracking): every
    /// pair stores all the partitions a filter of its length has, from its
    /// first tap, and shares no other pair's spectra, so any filter of up to
    /// that length fits in its place. Every filter set built so from pairs
    /// of the same channels and lengths has one layout (`same_layout`).
    pub fn new_for_replaceable(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize, fixed: bool) -> Result<Fir, String> {
        match (timing, fixed.then(|| call_block(small_b)).flatten()) {
            (Timing::ZeroLatency, Some(b)) => Fir::build(pairs, timing, vec![b], 0, true, true, (usize::MAX, 0)).map(|f| Fir { whole_calls: true, ..f }),
            _ => Fir::build(pairs, timing, Fir::lane_sizes(timing, b_max, small_b)?, 0, true, false, (usize::MAX, 0)),
        }
    }

    /// The same filters and layout with spectra of its own (allocates).
    pub fn copy(&self) -> Fir {
        let levels = self
            .levels
            .iter()
            .map(|l| {
                let (mut hre, mut him) = (l.hre.clone(), l.him.clone());
                prefault(&mut hre);
                prefault(&mut him);
                Level {
                    b: l.b,
                    n: l.n,
                    tail: l.tail,
                    parts: l.parts,
                    used: l.used,
                    first: l.first.clone(),
                    count: l.count.clone(),
                    off: l.off.clone(),
                    hre,
                    him,
                    fwd: l.fwd.clone(),
                    inv: l.inv.clone(),
                    #[cfg(target_arch = "aarch64")]
                    own: crate::fft::Plan::new(l.n / 2),
                }
            })
            .collect();
        Fir {
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            pair_in: self.pair_in.clone(),
            pair_in2: self.pair_in2.clone(),
            pair_neg: self.pair_neg.clone(),
            pair_out: self.pair_out.clone(),
            out_pairs: self.out_pairs.clone(),
            timing: self.timing,
            levels,
            small: self.small,
            scratch_len: self.scratch_len,
            max_parts: self.max_parts,
            fdl_stride: self.fdl_stride,
            whole_calls: self.whole_calls,
            pair_len: self.pair_len.clone(),
            replaceable: self.replaceable,
            cut: self.cut,
        }
    }

    /// Pairs, in the order `set_pair` counts them (by output, then input).
    pub fn pairs(&self) -> usize {
        self.pair_in.len()
    }

    /// Pair `p`'s input and output channels and the length it was built with
    /// (of a `coupled` input: its first channel).
    pub fn pair(&self, p: usize) -> (usize, usize, usize) {
        (self.inputs[self.pair_in[p]], self.outputs[self.pair_out[p]], self.pair_len[p])
    }

    /// Buffers for `set_pair` (allocates).
    pub fn replace_scratch(&self) -> Replace {
        let km = self.k_top();
        let mut r = Replace {
            time: vec![0.0; 2 * km],
            spec: vec![Complex::new(0.0, 0.0); km + 1],
            scratch: vec![Complex::new(0.0, 0.0); self.scratch_len.max(1)],
            #[cfg(target_arch = "aarch64")]
            work: crate::fft::Work::new(km),
        };
        prefault(&mut r.time);
        r
    }

    /// Replaces pair `p`'s filter (a `new_for_replaceable` set) by `taps`,
    /// at most the length it was built with: its partitions are transformed
    /// into place at every block size. Real-time safe.
    pub fn set_pair(&mut self, p: usize, taps: &[f32], s: &mut Replace) {
        assert!(self.replaceable && taps.len() <= self.pair_len[p], "set_pair: a replaceable set, a filter no longer than the pair's");
        for lv in &mut self.levels {
            let (b, n, bins) = (lv.b, lv.n, lv.bins());
            let scale = 1.0 / n as f32;
            let (parts, last) = (lv.count[p] as usize, lv.tail);
            let Level {
                hre,
                him,
                fwd,
                off,
                count,
                #[cfg(target_arch = "aarch64")]
                own,
                ..
            } = lv;
            for k in 0..count[p] as usize {
                let lo = (k * b).min(taps.len());
                let hi = (k * b + if k + 1 == parts { last } else { b }).min(taps.len());
                let o = off[p] + k * bins;
                let (re, im) = (&mut hre[o..o + bins], &mut him[o..o + bins]);
                if !taps[lo..hi].iter().any(|&x| x != 0.0) {
                    re.iter_mut().for_each(|x| *x = 0.0);
                    im.iter_mut().for_each(|x| *x = 0.0);
                    continue;
                }
                s.time[..hi - lo].copy_from_slice(&taps[lo..hi]);
                s.time[hi - lo..n].iter_mut().for_each(|x| *x = 0.0);
                #[cfg(target_arch = "aarch64")]
                if let Some(plan) = own.as_ref() {
                    plan.forward(&s.time[..n], &mut s.work, re, im);
                    re.iter_mut().for_each(|x| *x *= scale);
                    im.iter_mut().for_each(|x| *x *= scale);
                    continue;
                }
                let _ = fwd.process_with_scratch(&mut s.time[..n], &mut s.spec[..bins], &mut s.scratch);
                for (bin, c) in s.spec[..bins].iter().enumerate() {
                    re[bin] = c.re * scale;
                    im[bin] = c.im * scale;
                }
            }
        }
    }

    /// Replaces pair `p`'s filter by the one `from` has in its place (the
    /// same layout). Real-time safe.
    pub fn copy_pair(&mut self, from: &Fir, p: usize) {
        debug_assert!(self.replaceable && self.same_layout(from));
        for (lv, src) in self.levels.iter_mut().zip(&from.levels) {
            let (o, len) = (lv.off[p], lv.count[p] as usize * lv.bins());
            lv.hre[o..o + len].copy_from_slice(&src.hre[src.off[p]..src.off[p] + len]);
            lv.him[o..o + len].copy_from_slice(&src.him[src.off[p]..src.off[p] + len]);
        }
    }

    /// The block size of the small lane (zero latency: the smallest one built).
    pub fn small_block(&self) -> usize {
        self.levels[self.small].b
    }

    /// Built for a host with a fixed call (`new_for`): its one block size.
    pub fn call_block(&self) -> Option<usize> {
        self.whole_calls.then(|| self.levels[0].b)
    }

    /// As `new`, its lanes holding the windows of a filter of `lane_taps`
    /// taps (at least): every filter of the same channels and block sizes
    /// built so has one layout (`same_layout`), and a state built for one
    /// renders any of them (`State::render_pair`). Only the filters' own
    /// partitions are stored and multiplied: longer lanes cost memory, not
    /// work per block.
    pub fn new_lanes(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize, lane_taps: usize) -> Result<Fir, String> {
        Fir::with_sizes(pairs, timing, Fir::lane_sizes(timing, b_max, small_b)?, lane_taps)
    }

    /// The block sizes of `new`'s lanes.
    fn lane_sizes(timing: Timing, b_max: usize, small_b: usize) -> Result<Vec<usize>, String> {
        let sizes: Vec<usize> = match timing {
            Timing::ZeroLatency => {
                let top = b_max.clamp(MIN_B, MAX_B).next_power_of_two().min(MAX_B);
                // From the small lane's block up: a smaller one is never used
                // (`level_for` never goes below the small lane).
                let low = (1usize << small_b.max(1).ilog2()).clamp(MIN_B, top);
                (0..).map(|k| low << k).take_while(|&b| b <= top).collect()
            }
            Timing::Fixed(b) => {
                if !b.is_power_of_two() || !(MIN_B..=MAX_B).contains(&b) {
                    return Err(format!("fixed block {b} must be a power of two in {MIN_B}..={MAX_B}"));
                }
                vec![b]
            }
        };
        Ok(sizes)
    }

    /// The filter set with these block sizes (ascending; the first is the
    /// small lane's).
    fn with_sizes(pairs: Vec<Pair>, timing: Timing, sizes: Vec<usize>, lane_taps: usize) -> Result<Fir, String> {
        Fir::build(pairs, timing, sizes, lane_taps, false, false, (usize::MAX, 0))
    }

    /// `with_sizes`; `replaceable`: every pair with all its partitions and
    /// spectra of its own (`new_for_replaceable`). `fit`: the transform as
    /// short as the filters allow (`fitted_len`: a fixed call's one block).
    /// `cut`: the taps no filter needs more than, and a fade-out's: the
    /// filters are cut where that block gets cheaper (`fitted_cut`; never a
    /// replaceable set's: any filter may take a pair's place).
    fn build(mut pairs: Vec<Pair>, timing: Timing, sizes: Vec<usize>, lane_taps: usize, replaceable: bool, fit: bool, cut: (usize, usize)) -> Result<Fir, String> {
        pairs.sort_by_key(|p| (p.output, p.input));
        let mut cut_off = 0;
        if fit && !replaceable && lane_taps == 0 {
            if let Some(len) = sizes.first().and_then(|&b| fitted_cut(b, &pairs, cut.0)) {
                cut_off = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(0).saturating_sub(len);
                pairs.iter_mut().for_each(|p| cut_taps(&mut p.taps, len, cut.1));
            }
        }
        let mut inputs: Vec<usize> = pairs.iter().flat_map(|p| {
            let (a, b) = uncouple(p.input);
            [Some(a), b.map(|(b, _)| b)]
        }).flatten().collect();
        inputs.sort_unstable();
        inputs.dedup();
        let mut outputs: Vec<usize> = pairs.iter().map(|p| p.output).collect();
        outputs.sort_unstable();
        outputs.dedup();
        if inputs.len() >= NO_DONOR as usize {
            return Err(format!("{} filter inputs is more than supported", inputs.len()));
        }
        let pair_in: Vec<usize> = pairs.iter().map(|p| inputs.binary_search(&uncouple(p.input).0).unwrap()).collect();
        let pair_in2: Vec<usize> = pairs.iter().map(|p| uncouple(p.input).1.map_or(NONE, |(b, _)| inputs.binary_search(&b).unwrap())).collect();
        let pair_neg: Vec<bool> = pairs.iter().map(|p| uncouple(p.input).1.is_some_and(|(_, minus)| minus)).collect();
        let pair_out: Vec<usize> = pairs.iter().map(|p| outputs.binary_search(&p.output).unwrap()).collect();
        let out_pairs: Vec<(usize, usize)> = outputs
            .iter()
            .map(|o| {
                let s = pairs.iter().position(|p| p.output == *o).unwrap();
                let e = pairs.iter().rposition(|p| p.output == *o).unwrap() + 1;
                (s, e)
            })
            .collect();
        let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1).max(1);
        if taps.max(lane_taps) > MAX_TAPS {
            return Err(format!("filter of {} taps is longer than the {MAX_TAPS} supported", taps.max(lane_taps)));
        }
        // A pair with the same taps as an earlier one reads that one's spectra
        // (the same values a copy of its own would hold): stored and
        // transformed once.
        let twin: Vec<Option<usize>> = (0..pairs.len())
            .map(|p| {
                let t = &pairs[p].taps;
                (0..p).filter(|_| !replaceable).find(|&q| pairs[q].taps.len() == t.len() && pairs[q].taps.iter().zip(t).all(|(a, b)| a.to_bits() == b.to_bits()))
            })
            .collect();
        let pair_len: Vec<usize> = pairs.iter().map(|p| p.taps.len()).collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let mut levels = Vec::with_capacity(sizes.len());
        let (mut scratch_len, mut max_parts, mut fdl_stride) = (0, 0, 0);
        // The longest filter, to its last non-zero tap (a replaceable one: to
        // its end, whatever it holds now).
        let reach = pairs.iter().map(|p| if replaceable { p.taps.len() } else { p.taps.iter().rposition(|&x| x != 0.0).map_or(0, |hi| hi + 1) }).max().unwrap_or(0).max(lane_taps);
        for b in sizes {
            let n = fit.then(|| fitted_len(b, reach)).flatten().unwrap_or_else(|| transform_len(b));
            let tail = last_taps(b, n);
            let fwd = planner.plan_fft_forward(n);
            let inv = planner.plan_fft_inverse(n);
            let bins = n / 2 + 1;
            // Each pair's partitions from its first to its last non-zero tap
            // (b taps each, the last one up to `tail`).
            let (mut first, mut count, mut off) = (Vec::with_capacity(pairs.len()), Vec::with_capacity(pairs.len()), Vec::with_capacity(pairs.len()));
            let mut stored = 0;
            for (pi, p) in pairs.iter().enumerate() {
                if let Some(q) = twin[pi] {
                    first.push(first[q]);
                    count.push(count[q]);
                    off.push(off[q]);
                    continue;
                }
                let (f, c) = match p.taps.iter().position(|&x| x != 0.0) {
                    _ if replaceable => (0, last_part(b, tail, p.taps.len().saturating_sub(1)) + 1),
                    Some(lo) => {
                        let hi = p.taps.iter().rposition(|&x| x != 0.0).unwrap_or(lo);
                        (lo / b, last_part(b, tail, hi).max(lo / b) - lo / b + 1)
                    }
                    None => (0, 0),
                };
                first.push(f as u32);
                count.push(c as u32);
                off.push(stored * bins);
                stored += c;
            }
            let used = first.iter().zip(&count).map(|(f, c)| (f + c) as usize).max().unwrap_or(0).max(1);
            let parts = used.max(lane_taps.div_ceil(b));
            let mut hre = vec![0.0f32; stored * bins];
            let mut him = vec![0.0f32; stored * bins];
            let mut time = vec![0.0f32; n];
            let mut spec = vec![Complex::new(0.0f32, 0.0); bins];
            let scale = 1.0 / n as f32;
            for (pi, p) in pairs.iter().enumerate().filter(|(pi, _)| twin[*pi].is_none()) {
                for k in 0..count[pi] as usize {
                    let j = first[pi] as usize + k;
                    time.iter_mut().for_each(|x| *x = 0.0);
                    let lo = (j * b).min(p.taps.len());
                    let hi = (j * b + if k + 1 == count[pi] as usize { tail } else { b }).min(p.taps.len());
                    time[..hi - lo].copy_from_slice(&p.taps[lo..hi]);
                    fwd.process(&mut time, &mut spec).map_err(|e| e.to_string())?;
                    let o = off[pi] + k * bins;
                    for (bin, c) in spec.iter().enumerate() {
                        hre[o + bin] = c.re * scale;
                        him[o + bin] = c.im * scale;
                    }
                }
            }
            scratch_len = scratch_len.max(fwd.get_scratch_len()).max(inv.get_scratch_len());
            max_parts = max_parts.max(parts);
            fdl_stride = fdl_stride.max(parts * bins);
            levels.push(Level {
                b,
                n,
                tail,
                parts,
                used,
                first,
                count,
                off,
                hre,
                him,
                fwd,
                inv,
                #[cfg(target_arch = "aarch64")]
                own: crate::fft::Plan::new(n / 2),
            });
        }
        // Zero latency: the small lane's level is the first one built.
        let small = 0;
        Ok(Fir {
            inputs,
            outputs,
            pair_in,
            pair_in2,
            pair_neg,
            pair_out,
            out_pairs,
            timing,
            levels,
            small,
            scratch_len,
            max_parts,
            fdl_stride,
            whole_calls: false,
            pair_len,
            replaceable,
            cut: cut_off,
        })
    }

    /// The same timing, channels, block sizes, transforms and lane lengths: a
    /// state built for one can render the other (`State::render_pair`).
    pub fn same_layout(&self, other: &Fir) -> bool {
        self.timing == other.timing
            && self.inputs == other.inputs
            && self.outputs == other.outputs
            && self.small == other.small
            && self.levels.len() == other.levels.len()
            && self.levels.iter().zip(&other.levels).all(|(a, b)| a.b == b.b && a.n == b.n && a.parts == b.parts)
    }

    /// Each level's lane length in partitions.
    #[cfg(test)]
    pub(crate) fn lane_parts(&self) -> Vec<usize> {
        self.levels.iter().map(|l| l.parts).collect()
    }

    /// Floats of filter spectra held, over all block sizes (one of two planes).
    #[cfg(test)]
    fn spectra_floats(&self) -> usize {
        self.levels.iter().map(|l| l.hre.len()).sum()
    }

    fn b_top(&self) -> usize {
        self.levels.last().map_or(MIN_B, |l| l.b)
    }

    /// The longest input window a block reads: the longest transform (twice
    /// the largest block, unless a transform is padded).
    pub fn window(&self) -> usize {
        2 * self.k_top()
    }

    /// Half the longest transform of any level: spectra have at most this
    /// many bins plus one (the largest block, unless a transform is padded).
    fn k_top(&self) -> usize {
        self.levels.iter().map(|l| l.n / 2).max().unwrap_or(MIN_B)
    }

    /// The level for calls of n samples: the largest B <= n, never below the
    /// small lane's.
    fn level_for(&self, n: usize) -> usize {
        match self.timing {
            Timing::Fixed(_) => 0,
            Timing::ZeroLatency => self.levels.iter().rposition(|l| l.b <= n).unwrap_or(0).max(self.small),
        }
    }

}

/// The largest block of a fixed call: its transform is 2048 points. Past
/// that a block's working set leaves the Cortex-A55's first-level cache and a
/// sample costs half as much again and more (measured on the phone, 22
/// filters of 2004 taps at 192 kHz, us a sample: 0.67 in blocks of 512, 0.58
/// at 768, 0.51 at 1024, then 0.88 at 1536, 1.03 at 1920 and 0.87 at 2048;
/// 501 taps at 48 kHz: 0.63 at 240, 0.53 at 480, 0.42 at 960).
pub const CALL_MAX_B: usize = 1024;

/// The block for a host that calls with `call` samples every time: the call
/// divided into the fewest whole blocks of at most `CALL_MAX_B`, when one is
/// at least MIN_B (960 for a call of 960, 1920 or 3840; 1024 for 2048 or
/// 4096; 882 for 1764). None for any other call: the blocks are then the
/// powers of two. Whatever the block, its transform is a fast one
/// (`transform_len`).
pub fn call_block(call: usize) -> Option<usize> {
    (call.div_ceil(CALL_MAX_B).max(1)..=call / MIN_B).find(|k| call % k == 0).map(|k| call / k)
}

/// The transform's length for blocks of `b`: the smallest power of two or
/// three times one that is at least 2b. Those are the lengths rustfft runs in
/// radix 4 from a small butterfly and the port's own transform covers
/// (measured on the phone's Cortex-A55 with rustfft: 9.8 ns a sample at 768
/// points and 10.8 at 1536, 10.0 at 1024; 15.5 at 1920, 16.2 at 640, 26 at
/// 882). Overlap-save needs 2b - 1 points for partitions of b taps, not
/// exactly 2b: a block of 960 (a phone's mixer cycle) transforms the newest
/// 2048 samples, once per call, where blocks of 512 under a call of 960
/// transformed every input twice; what the longer window is good for:
/// `last_taps`. A fixed call's filters that are short enough take a
/// shorter transform still (`fitted_len`).
pub fn transform_len(b: usize) -> usize {
    fast_len(2 * b)
}

/// The smallest power of two or three times one that is at least `x`.
fn fast_len(x: usize) -> usize {
    let two = x.next_power_of_two();
    // (three times a power of two between x and the next power of two, if any)
    let three = 3 * (two / 4);
    if three >= x { three } else { two }
}

/// Where the engine reads past input from when it fills lane slots: the
/// instance's input history, or signals mixed from it (virtual speaker feeds).
pub trait Windows {
    /// The channels are stored as they are (the input history): a window is
    /// one copy. Not so for signals mixed on demand.
    const DIRECT: bool = false;
    /// Copies the `dst.len()` samples of channel `c` that end `back` samples
    /// before now into `dst`.
    fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]);
    /// True when channel `c` is known to be silent over the `len` samples that
    /// end `back` samples before now (no need to copy it).
    fn is_zero(&self, c: usize, back: usize, len: usize) -> bool;
    /// Those samples where they lie, if they lie in one piece (`copy_window`
    /// otherwise): a transform that reads its input without changing it
    /// reads them there.
    fn window(&self, _c: usize, _back: usize, _len: usize) -> Option<&[f32]> {
        None
    }
}

impl<const R: usize> Windows for History<R> {
    const DIRECT: bool = true;
    fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]) {
        History::copy_window(self, c, back, dst)
    }
    fn window(&self, c: usize, back: usize, len: usize) -> Option<&[f32]> {
        History::window(self, c, back, len)
    }
    fn is_zero(&self, c: usize, back: usize, len: usize) -> bool {
        History::is_zero(self, c, back, len)
    }
}

/// Signals mixed from the input history on demand: channel k is
/// sum over inputs i of `gains[k][i]` x input i (virtual speaker feeds).
/// Inputs silent over the window are skipped. `scratch` holds at least the
/// longest window the engine copies (2 x MAX_B).
pub struct Mixed<'a> {
    pub hist: &'a History,
    pub gains: &'a [f32],
    pub n_in: usize,
    pub scratch: &'a std::cell::RefCell<Vec<f32>>,
}

impl Windows for Mixed<'_> {
    fn copy_window(&self, k: usize, back: usize, dst: &mut [f32]) {
        dst.iter_mut().for_each(|x| *x = 0.0);
        let mut s = self.scratch.borrow_mut();
        let tmp = &mut s[..dst.len()];
        for (i, &g) in self.gains[k * self.n_in..(k + 1) * self.n_in].iter().enumerate() {
            if g == 0.0 || self.hist.is_zero(i, back, dst.len()) {
                continue;
            }
            self.hist.copy_window(i, back, tmp);
            for (d, &x) in dst.iter_mut().zip(tmp.iter()) {
                *d += g * x;
            }
        }
    }
    fn is_zero(&self, k: usize, back: usize, len: usize) -> bool {
        self.gains[k * self.n_in..(k + 1) * self.n_in]
            .iter()
            .enumerate()
            .all(|(i, &g)| g == 0.0 || self.hist.is_zero(i, back, len))
    }
}

/// Input history: the last R samples of every input (an instance's: RING; a
/// GraphicEQ's: what its lanes read, `eqk::EQ_RING`). Silent channels stop
/// being written once their history is all zeros.
pub struct History<const R: usize = RING> {
    data: Vec<f32>,
    zero_run: Vec<usize>,
    pos: usize,
    /// How many of the newest samples are valid: older ones read as silence
    /// (after `restart`, the ring still holds samples from before the pause).
    filled: usize,
    /// `new_untouched`: a channel's ring is written only while it has to be
    /// (`dirty`), so the ring of a channel that never carried signal is
    /// never written and its pages never hold memory.
    lazy: bool,
    /// Per channel: its ring may hold a sample that is not zero.
    dirty: Vec<bool>,
}

impl<const R: usize> History<R> {
    /// Distance between two channels' rings in `data`: one cache line more
    /// than R, so the same position of every channel falls in a different
    /// cache set. (At exactly RING, a power of two, a tile of every input
    /// mapped to the same few sets: the gain kernel reading delayed inputs in
    /// place lost them to conflict misses, measured +30 % on 64 inputs.)
    ///
    /// On aarch64 one page more (1024 floats): at R + 16 the rings of an instance's 64 inputs
    /// lie 32 pages apart, which is 8 sets of a 4-way second-level TLB of 1024 entries (the
    /// phone's Cortex-A55): a pass that reads a tile of every ring walks the page table for
    /// most of them (measured: 1171 second-level TLB refills a 20 ms cycle in Master Objects'
    /// gain path alone). At 33 pages every ring has a set of its own.
    const STRIDE: usize = R + 16 + if cfg!(target_arch = "aarch64") { 1024 } else { 0 };

    pub fn new(n_ch: usize) -> Self {
        let mut data = vec![0.0; n_ch * Self::STRIDE];
        prefault(&mut data);
        Self { data, zero_run: vec![R; n_ch], pos: 0, filled: R, lazy: false, dirty: vec![false; n_ch] }
    }

    /// As `new`, without touching the samples' pages: a channel's ring holds
    /// no memory until it is written, and it is written only from the first
    /// block in which the channel carries signal (a silent block is stored
    /// only while the ring still holds something else; `restart` leaves a
    /// ring of zeros known as one). For a host that says which channels it
    /// may write (`render::HostCalls::lazy_history`): those channels' pages
    /// are touched off the audio thread before they are written
    /// (`channel_memory`, `populate_write`).
    pub fn new_untouched(n_ch: usize) -> Self {
        Self { data: vec![0.0; n_ch * Self::STRIDE], zero_run: vec![R; n_ch], pos: 0, filled: R, lazy: true, dirty: vec![false; n_ch] }
    }

    /// The samples' memory: where channel 0's ring starts, the floats from
    /// one channel's ring to the next, and the floats of a ring.
    pub fn channel_memory(&mut self) -> (*mut f32, usize, usize) {
        (self.data.as_mut_ptr(), Self::STRIDE, R)
    }

    /// True when channel `c` is silent over the `len` samples ending `back`
    /// samples before now (its trailing run of pushed zeros covers them).
    pub fn is_silent(&self, c: usize, back: usize, len: usize) -> bool {
        self.zero_run[c] >= back + len
    }

    /// `is_silent`, or the window lies wholly before the valid samples.
    pub fn is_zero(&self, c: usize, back: usize, len: usize) -> bool {
        self.is_silent(c, back, len) || back >= self.filled
    }

    /// Starts over after pushes were paused: everything before the next push
    /// reads as silence. O(channels), no allocation.
    pub fn restart(&mut self) {
        self.filled = 0;
        // (a lazy history's ring of zeros stays known as one: nothing has to be written to it)
        let lazy = self.lazy;
        for (z, d) in self.zero_run.iter_mut().zip(&self.dirty) {
            *z = if lazy && !*d { R } else { 0 };
        }
    }

    /// Appends n samples of every input (`active`: bit c set when input c has
    /// signal this block): the reference for `push_scan` (`fused` tests).
    ///
    /// # Safety
    /// Every `ins[c]` must be valid for `n` samples.
    #[cfg(test)]
    pub unsafe fn push(&mut self, ins: &[*const f32], active: u64, n: usize) {
        for (c, &src) in ins.iter().enumerate() {
            let silent = active >> c & 1 == 0;
            if silent && self.zero_run[c] >= R {
                continue;
            }
            let base = c * Self::STRIDE;
            let mut p = self.pos;
            let mut k = 0;
            while k < n {
                let run = (R - p).min(n - k);
                let dst = &mut self.data[base + p..base + p + run];
                if silent {
                    dst.iter_mut().for_each(|x| *x = 0.0);
                } else {
                    dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src.add(k), run) });
                }
                p = (p + run) % R;
                k += run;
            }
            self.zero_run[c] = if silent { (self.zero_run[c] + n).min(R) } else { 0 };
            self.dirty[c] = self.zero_run[c] < R;
        }
        self.pos = (self.pos + n) % R;
        self.filled = (self.filled + n).min(R);
    }

    /// The fused input pass's history write (`fused::input_pass`): the
    /// granule bits of channel `c`'s next `x.len()` samples (bit g: samples
    /// [g GRAN, (g + 1) GRAN) of `x`), then, while they are in L1, the samples
    /// into the ring with one bulk copy per contiguous run (a cold ring is
    /// written in whole lines, never read first). A silent block is stored as
    /// zeros, or not at all when the channel's whole ring is already silent.
    /// Returns what the samples hold; when one is not finite nothing is
    /// written (neither the ring nor the zero run), for the caller to push a
    /// clean copy. Call for every channel, then `advance`.
    pub fn push_scan(&mut self, c: usize, x: &[f32], bits: &mut Bits) -> fused::Scan {
        let n = x.len();
        debug_assert!(n <= MAX_N);
        let scan = fused::scan_channel(x, bits);
        if scan.non_finite {
            // Nothing written: the caller pushes a clean copy (`fused::input_pass`).
            return scan;
        }
        let any = scan.busy;
        let ring_silent = self.zero_run[c] >= R;
        if any || !ring_silent {
            let ring = &mut self.data[c * Self::STRIDE..c * Self::STRIDE + R];
            // At most two contiguous runs: up to the ring's end, then from its start.
            let first = (R - self.pos).min(n);
            let (a, b) = (&mut ring[self.pos..self.pos + first], 0..n - first);
            if any {
                a.copy_from_slice(&x[..first]);
                ring[b].copy_from_slice(&x[first..]);
            } else {
                a.fill(0.0);
                ring[b].fill(0.0);
            }
        }
        self.zero_run[c] = if any { 0 } else { (self.zero_run[c] + n).min(R) };
        self.dirty[c] = self.zero_run[c] < R;
        scan
    }

    /// `push_scan` of `n` zeros that nobody has to read: the same ring, zero
    /// run and granule bits after it.
    pub fn push_silence(&mut self, c: usize, n: usize, bits: &mut Bits) {
        debug_assert!(n <= MAX_N);
        *bits = [0; fused::GWORDS];
        if self.zero_run[c] < R {
            let ring = &mut self.data[c * Self::STRIDE..c * Self::STRIDE + R];
            let first = (R - self.pos).min(n);
            ring[self.pos..self.pos + first].fill(0.0);
            ring[..n - first].fill(0.0);
        }
        self.zero_run[c] = (self.zero_run[c] + n).min(R);
        self.dirty[c] = self.zero_run[c] < R;
    }

    /// Channel `c`'s whole ring holds silence: `push_scan` writes nothing of a silent block.
    pub fn ring_silent(&self, c: usize) -> bool {
        self.zero_run[c] >= R
    }

    /// For a host that writes the samples itself (`fused::accept_written`):
    /// where every channel's next `n` samples go, an index from the
    /// channel's `base_mut`. None when they would wrap around the ring's
    /// end: such a call's inputs go through `push_scan`.
    pub fn next_run(&self, n: usize) -> Option<usize> {
        (self.pos + n <= R).then_some(self.pos)
    }

    /// The start of channel `c`'s ring (R samples), to write `next_run`'s samples.
    pub fn base_mut(&mut self, c: usize) -> *mut f32 {
        self.data[c * Self::STRIDE..].as_mut_ptr()
    }

    /// After the host wrote channel `c`'s next `n` samples at `next_run`
    /// (`busy`: one of them is not +-0): what `push_scan` keeps beside the
    /// samples. Every channel (`push_silence` for one not written), then
    /// `advance`.
    pub fn pushed(&mut self, c: usize, n: usize, busy: bool) {
        self.zero_run[c] = if busy { 0 } else { (self.zero_run[c] + n).min(R) };
        self.dirty[c] = self.zero_run[c] < R;
    }

    /// After `push_scan` of every channel: the ring position moves on by `n`.
    pub fn advance(&mut self, n: usize) {
        self.pos = (self.pos + n) % R;
        self.filled = (self.filled + n).min(R);
    }

    /// The `len` samples of channel `c` that end `back` samples before now, in
    /// place: None when they wrap around the ring's end or reach back before
    /// the valid samples (use `copy_window`).
    pub fn window(&self, c: usize, back: usize, len: usize) -> Option<&[f32]> {
        if back + len > self.filled {
            return None;
        }
        let start = (self.pos + 2 * R - back - len) % R;
        if start + len > R {
            return None;
        }
        Some(&self.data[c * Self::STRIDE + start..c * Self::STRIDE + start + len])
    }

    /// How many of the newest samples are valid (the rest read as silence).
    pub fn filled(&self) -> usize {
        self.filled
    }

    /// Where the `len` samples that end `back` samples before now start in
    /// every channel's ring (an index from `base`): None when they reach back
    /// before the valid samples. The window may cross the ring's end (index +
    /// `len` > R): the caller splits or copies. One answer for all
    /// channels, so a caller reading many of them in place asks once.
    pub fn span(&self, back: usize, len: usize) -> Option<usize> {
        if back + len > self.filled {
            return None;
        }
        Some((self.pos + 2 * R - back - len) % R)
    }

    /// The start of channel `c`'s ring (R samples).
    pub fn base(&self, c: usize) -> *const f32 {
        self.data[c * Self::STRIDE..].as_ptr()
    }

    /// Same samples (by value: -0.0 equals 0.0), runs, position and fill.
    /// Bytes of samples held (tests).
    #[cfg(test)]
    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
    }

    #[cfg(test)]
    pub fn same_as(&self, o: &Self) -> Result<(), String> {
        if (self.pos, self.filled) != (o.pos, o.filled) {
            return Err(format!("pos/filled {:?} vs {:?}", (self.pos, self.filled), (o.pos, o.filled)));
        }
        if self.zero_run != o.zero_run {
            return Err(format!("zero runs {:?} vs {:?}", self.zero_run, o.zero_run));
        }
        match self.data.iter().zip(&o.data).position(|(a, b)| a != b) {
            Some(k) => Err(format!("sample {} of channel {}: {} vs {}", k % Self::STRIDE, k / Self::STRIDE, self.data[k], o.data[k])),
            None => Ok(()),
        }
    }

    /// Copies the `dst.len()` samples of channel `c` that end `back` samples
    /// before now into `dst`.
    pub fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]) {
        let len = dst.len();
        debug_assert!(back + len <= R);
        // dst[j] is back + len - j samples old: older than `filled` is silence.
        let stale = (back + len).saturating_sub(self.filled).min(len);
        dst[..stale].iter_mut().for_each(|x| *x = 0.0);
        let (len, dst) = (len - stale, &mut dst[stale..]);
        let start = (self.pos + 2 * R - back - len) % R;
        let base = c * Self::STRIDE;
        let first = (R - start).min(len);
        dst[..first].copy_from_slice(&self.data[base + start..base + start + first]);
        dst[first..].copy_from_slice(&self.data[base..base + len - first]);
    }
}

/// The plugin's code and read-only data, and libm's (which `run()` calls
/// into), mapped now: the kernel maps a library's pages on first use, so the
/// first call of `run()` that runs a precompiled variant not used before in
/// the process (or a libm function whose table nothing has read) would map
/// its pages on the audio thread (`docs/notes.md`, "Page-fault audit"). Once
/// per process, when PipeWire loads the plugin (`ladspa_descriptor`, on its
/// main thread): `MADV_POPULATE_READ` over each read-only loaded segment
/// (about 26 MB; 6 ms from the page cache). Pages the kernel drops later
/// under memory pressure are mapped again on their next use. Best effort: a
/// kernel without `MADV_POPULATE_READ` (before 5.14) maps them on first use.
pub fn map_code() {
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
    unsafe {
        dl_iterate_phdr(map_object, std::ptr::null_mut());
    }
}

#[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
#[repr(C)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

/// The leading fields of glibc's (and bionic's) `struct dl_phdr_info`.
#[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
#[repr(C)]
struct DlPhdrInfo {
    addr: usize,
    name: *const std::ffi::c_char,
    phdr: *const Elf64Phdr,
    phnum: u16,
}

#[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
unsafe extern "C" {
    fn getauxval(kind: std::ffi::c_ulong) -> std::ffi::c_ulong;
    fn dl_iterate_phdr(cb: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut std::ffi::c_void) -> i32, data: *mut std::ffi::c_void) -> i32;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}

/// `map_code`'s visit of one loaded object: its read-only segments mapped
/// when it holds the plugin's code, or it is libm.
#[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
unsafe extern "C" fn map_object(info: *mut DlPhdrInfo, _size: usize, _data: *mut std::ffi::c_void) -> i32 {
    const PT_LOAD: u32 = 1;
    const PF_W: u32 = 2;
    const MADV_POPULATE_READ: i32 = 22;
    // The kernel's page size (4 KB here; 16 KB kernels exist on Android): madvise wants it aligned.
    const AT_PAGESZ: std::ffi::c_ulong = 6;
    let page = unsafe { getauxval(AT_PAGESZ) } as usize;
    let page = if page.is_power_of_two() { page } else { 4096 };
    let info = unsafe { &*info };
    if info.phdr.is_null() {
        return 0;
    }
    let phdrs = unsafe { std::slice::from_raw_parts(info.phdr, info.phnum as usize) };
    let span = |p: &Elf64Phdr| (info.addr + p.p_vaddr as usize, info.addr + (p.p_vaddr + p.p_memsz) as usize);
    let me = map_code as fn() as usize;
    let ours = phdrs.iter().any(|p| p.p_type == PT_LOAD && (span(p).0..span(p).1).contains(&me));
    let name = if info.name.is_null() { &[][..] } else { unsafe { std::ffi::CStr::from_ptr(info.name) }.to_bytes() };
    let libm = name.rsplit(|&c| c == b'/').next().is_some_and(|f| f.starts_with(b"libm.so"));
    if ours || libm {
        for p in phdrs.iter().filter(|p| p.p_type == PT_LOAD && p.p_flags & PF_W == 0) {
            let (a, b) = span(p);
            let (start, end) = (a & !(page - 1), b.next_multiple_of(page));
            unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_POPULATE_READ) };
        }
    }
    0
}

/// Makes the pages of `floats` floats at `p` hold memory without changing
/// what they hold (`MADV_POPULATE_WRITE`, Linux 5.14: safe beside a thread
/// that writes them), so their first use on the audio thread takes no page
/// fault. Where the kernel has no such call each page's first float within
/// the range is written back as it is: only for memory nobody else writes
/// meanwhile (a history channel its host has not started writing).
pub(crate) fn populate_write(p: *mut f32, floats: usize) {
    if p.is_null() || floats == 0 {
        return;
    }
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
    {
        const MADV_POPULATE_WRITE: i32 = 23;
        const AT_PAGESZ: std::ffi::c_ulong = 6;
        let page = unsafe { getauxval(AT_PAGESZ) } as usize;
        let page = if page.is_power_of_two() { page } else { 4096 };
        let (a, b) = (p as usize, p as usize + 4 * floats);
        let (start, end) = (a & !(page - 1), b.next_multiple_of(page));
        if unsafe { madvise(start as *mut std::ffi::c_void, end - start, MADV_POPULATE_WRITE) } == 0 {
            return;
        }
    }
    let mut k = 0;
    while k < floats {
        unsafe { p.add(k).write_volatile(p.add(k).read_volatile()) };
        // (to the first float of the next 4 KB page)
        k += 1024 - (p as usize / 4 + k) % 1024;
    }
}

// (every page of a buffer touched before the audio thread uses it: `block`, which the
// encoder shares)
pub use crate::block::prefault;

/// The last block boundary at or before `t` for blocks of `b` with this phase.
fn boundary(phase: u64, b: usize, t: u64) -> u64 {
    let b = b as u64;
    t - (t + b - phase % b) % b
}

/// Ring position of the window ending at `tag` (blocks of `b`, ring of `r`).
fn slot(b: usize, r: usize, tag: u64) -> usize {
    ((tag / b as u64) % r as u64) as usize
}

/// Cost-model work of one transform of a 2B window (as `design::best_block`).
fn work_fft(b: usize) -> f32 {
    5.0 * b as f32 * ((2 * b) as f32).log2()
}

/// Cost-model work of one partition's complex multiply-add.
fn work_mac(b: usize) -> f32 {
    8.0 * (b + 1) as f32
}

/// One block size's spectra of past input windows, per input.
#[derive(Default)]
struct Lane {
    level: usize,
    b: usize,
    /// Bins per slot: the level's.
    bins: usize,
    /// Ring length: partitions - 1 (0: one partition, no ring).
    r: usize,
    /// Block boundaries are the times congruent to this modulo b.
    phase: u64,
    stride: usize,
    mp: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    nz: Vec<bool>,
    tag: Vec<u64>,
}

impl Lane {
    fn new(ni: usize, stride: usize, mp: usize) -> Lane {
        let mut l = Lane {
            level: NONE,
            b: 0,
            bins: 1,
            r: 0,
            phase: 0,
            stride,
            mp,
            re: vec![0.0; ni * stride],
            im: vec![0.0; ni * stride],
            nz: vec![false; ni * mp],
            tag: vec![NO_TAG; ni * mp],
        };
        prefault(&mut l.re);
        prefault(&mut l.im);
        prefault(&mut l.nz);
        l
    }

    /// As `Lane::new` left it, without allocating (`State::reset`).
    fn clear(&mut self) {
        (self.level, self.b, self.bins, self.r, self.phase) = (NONE, 0, 1, 0, 0);
        self.re.fill(0.0);
        self.im.fill(0.0);
        self.nz.fill(false);
        self.tag.fill(NO_TAG);
    }

    fn reset(&mut self, fir: &Fir, level: usize, phase: u64) {
        let lv = &fir.levels[level];
        self.level = level;
        self.b = lv.b;
        self.bins = lv.bins();
        self.r = lv.parts - 1;
        self.phase = phase % lv.b as u64;
        self.tag.iter_mut().for_each(|t| *t = NO_TAG);
    }

    /// Holds the `count` windows ending at `top`, `top - b`, ... for every input.
    fn has(&self, top: u64, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        let ni = self.tag.len() / self.mp.max(1);
        (0..count).all(|j| {
            let tag = top - (j * self.b) as u64;
            let p = slot(self.b, self.r, tag);
            (0..ni).all(|i| self.tag[i * self.mp + p] == tag)
        })
    }
}

/// A window `w[..n]` at its block's end: it moves on by a block, the last b
/// samples zeroed (for n = 2b: the second half becomes the first). `nz` has a
/// bit per block the window reaches into (`Level::blocks`: bit 0 the oldest,
/// of which the window holds the last n - (blocks - 1) b samples, the
/// highest bit the block in progress), never clear for a block that holds
/// signal, so a window known silent is left alone, and one with signal in
/// its oldest block alone only has that block's samples zeroed: silent
/// inputs cost no copies at block ends.
#[inline(always)]
fn shift_window(w: &mut [f32], b: usize, n: usize, nz: &mut u8) {
    match *nz {
        0 => {}
        1 => w[..n - (n.div_ceil(b) - 1) * b].iter_mut().for_each(|x| *x = 0.0),
        _ => {
            w.copy_within(b..n, 0);
            w[n - b..n].iter_mut().for_each(|x| *x = 0.0);
        }
    }
    *nz >>= 1;
}

/// Transform buffers.
struct Fft {
    time: Vec<f32>,
    spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    #[cfg(target_arch = "aarch64")]
    work: crate::fft::Work,
}

impl Fft {
    /// Forward transform of the window `time[..n]` into `re`, `im` (n/2 + 1
    /// bins).
    fn forward(&mut self, lv: &Level, re: &mut [f32], im: &mut [f32]) {
        let (n, bins) = (lv.n, lv.bins());
        #[cfg(target_arch = "aarch64")]
        if let Some(plan) = &lv.own {
            plan.forward(&self.time[..n], &mut self.work, &mut re[..bins], &mut im[..bins]);
            return;
        }
        let _ = lv.fwd.process_with_scratch(&mut self.time[..n], &mut self.spec[..bins], &mut self.scratch);
        for (k, c) in self.spec[..bins].iter().enumerate() {
            re[k] = c.re;
            im[k] = c.im;
        }
    }

    /// Forward transform of the window `x` (n samples) into `re`, `im`. The
    /// port's own transform (aarch64) reads `x` where it lies; realfft works
    /// in its input, so there `x` goes through `time` first.
    fn forward_of(&mut self, lv: &Level, x: &[f32], re: &mut [f32], im: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        if let Some(plan) = &lv.own {
            let bins = lv.bins();
            plan.forward(&x[..lv.n], &mut self.work, &mut re[..bins], &mut im[..bins]);
            return;
        }
        self.time[..lv.n].copy_from_slice(&x[..lv.n]);
        self.forward(lv, re, im);
    }

    /// Inverse transform of `re`, `im` into `time[..n]`: the block's output
    /// is its last b samples, `time[n - b..n]`.
    fn inverse(&mut self, lv: &Level, re: &[f32], im: &[f32]) {
        let (n, bins) = (lv.n, lv.bins());
        for (k, c) in self.spec[..bins].iter_mut().enumerate() {
            *c = Complex::new(re[k], im[k]);
        }
        self.spec[0].im = 0.0;
        self.spec[bins - 1].im = 0.0;
        let _ = lv.inv.process_with_scratch(&mut self.spec[..bins], &mut self.time[..n], &mut self.scratch);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn cmac(ar: &mut [f32], ai: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    for (((((ar, ai), &a), &b), &c), &d) in ar.iter_mut().zip(ai.iter_mut()).zip(xr).zip(xi).zip(hr).zip(hi) {
        *ar += a * c - b * d;
        *ai += a * d + b * c;
    }
}

/// aarch64 (the Android port): the same sum with fused multiply-adds,
/// `ar = (ar + a c) - b d`, `ai = (ai + a d) + b c`, in an order written for
/// the phone's Cortex-A55. That core runs in order, loads 8 bytes a cycle (a
/// 128-bit load takes two), and stalls a multiply-add issued right behind
/// the load it reads or behind the one it accumulates onto (4 cycles): so
/// 16 bins a step, every load of the step first, then four independent
/// chains of multiply-adds, then the stores, with the four streams
/// prefetched 256 bytes ahead (measured on the phone, 769 bins, 192 terms:
/// 7.5 cycles a bin against 9.7 for the loop above as compiled).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn cmac(ar: &mut [f32], ai: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    let n = ar.len().min(ai.len()).min(xr.len()).min(xi.len()).min(hr.len()).min(hi.len());
    let steps = n / 16;
    if steps > 0 {
        // Safety: every pointer is read (and `ar`, `ai` written) for 64
        // bytes a step, `steps` x 16 floats <= each slice's length; v8-v15
        // (callee-saved) are not used; a prefetch never faults.
        unsafe {
            std::arch::asm!(
                "2:",
                "ldp q0, q1, [{ar}]",
                "ldp q2, q3, [{ar}, #32]",
                "ldp q4, q5, [{ai}]",
                "ldp q6, q7, [{ai}, #32]",
                "ldp q16, q17, [{xr}]",
                "ldp q18, q19, [{xr}, #32]",
                "ldp q20, q21, [{hr}]",
                "ldp q22, q23, [{hr}, #32]",
                "ldp q24, q25, [{hi}]",
                "ldp q26, q27, [{hi}, #32]",
                "ldp q28, q29, [{xi}]",
                "ldp q30, q31, [{xi}, #32]",
                "prfm pldl1keep, [{xr}, #256]",
                "prfm pldl1keep, [{hr}, #256]",
                "prfm pldl1keep, [{hi}, #256]",
                "prfm pldl1keep, [{xi}, #256]",
                "add {xr}, {xr}, #64",
                "add {hr}, {hr}, #64",
                "add {hi}, {hi}, #64",
                "add {xi}, {xi}, #64",
                "fmla v0.4s, v16.4s, v20.4s",
                "fmla v1.4s, v17.4s, v21.4s",
                "fmla v2.4s, v18.4s, v22.4s",
                "fmla v3.4s, v19.4s, v23.4s",
                "fmla v4.4s, v16.4s, v24.4s",
                "fmla v5.4s, v17.4s, v25.4s",
                "fmla v6.4s, v18.4s, v26.4s",
                "fmla v7.4s, v19.4s, v27.4s",
                "fmls v0.4s, v28.4s, v24.4s",
                "fmls v1.4s, v29.4s, v25.4s",
                "fmls v2.4s, v30.4s, v26.4s",
                "fmls v3.4s, v31.4s, v27.4s",
                "fmla v4.4s, v28.4s, v20.4s",
                "fmla v5.4s, v29.4s, v21.4s",
                "fmla v6.4s, v30.4s, v22.4s",
                "fmla v7.4s, v31.4s, v23.4s",
                "stp q0, q1, [{ar}]",
                "stp q2, q3, [{ar}, #32]",
                "add {ar}, {ar}, #64",
                "stp q4, q5, [{ai}]",
                "stp q6, q7, [{ai}, #32]",
                "add {ai}, {ai}, #64",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                ar = inout(reg) ar.as_mut_ptr() => _,
                ai = inout(reg) ai.as_mut_ptr() => _,
                xr = inout(reg) xr.as_ptr() => _,
                xi = inout(reg) xi.as_ptr() => _,
                hr = inout(reg) hr.as_ptr() => _,
                hi = inout(reg) hi.as_ptr() => _,
                n = inout(reg) steps => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
    }
    for k in steps * 16..n {
        let (a, b, c, d) = (xr[k], xi[k], hr[k], hi[k]);
        ar[k] = (-b).mul_add(d, a.mul_add(c, ar[k]));
        ai[k] = b.mul_add(c, a.mul_add(d, ai[k]));
    }
}

/// `ar + j ai += (x + s y) h` with s = -1 if `minus`, else 1: the product of
/// a `coupled` input, its two channels' spectra added where they are read.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac2(ar: &mut [f32], ai: &mut [f32], xr: &[f32], xi: &[f32], yr: &[f32], yi: &[f32], minus: bool, hr: &[f32], hi: &[f32]) {
    let s = if minus { -1.0f32 } else { 1.0 };
    for (((((((ar, ai), &a), &b), &u), &v), &c), &d) in ar.iter_mut().zip(ai.iter_mut()).zip(xr).zip(xi).zip(yr).zip(yi).zip(hr).zip(hi) {
        let (a, b) = (a + s * u, b + s * v);
        *ar += a * c - b * d;
        *ai += a * d + b * c;
    }
}

/// aarch64: as `cmac`, 16 bins a step: the two spectra are loaded and added
/// first (the second one's sign flipped by a mask when it is subtracted),
/// then the filter and the sums are loaded and the multiply-adds run in four
/// independent chains.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cmac2(ar: &mut [f32], ai: &mut [f32], xr: &[f32], xi: &[f32], yr: &[f32], yi: &[f32], minus: bool, hr: &[f32], hi: &[f32]) {
    let n = ar.len().min(ai.len()).min(xr.len()).min(xi.len()).min(yr.len()).min(yi.len()).min(hr.len()).min(hi.len());
    let steps = n / 16;
    let sign: u32 = if minus { 0x8000_0000 } else { 0 };
    if steps > 0 {
        // Safety: every pointer is read (and `ar`, `ai` written) for 64
        // bytes a step, `steps` x 16 floats <= each slice's length; v8-v15
        // (callee-saved) are not used; a prefetch never faults.
        unsafe {
            std::arch::asm!(
                "2:",
                "ldp q16, q17, [{xr}]",
                "ldp q18, q19, [{xr}, #32]",
                "ldp q20, q21, [{yr}]",
                "ldp q22, q23, [{yr}, #32]",
                "ldp q28, q29, [{xi}]",
                "ldp q30, q31, [{xi}, #32]",
                "ldp q24, q25, [{yi}]",
                "ldp q26, q27, [{yi}, #32]",
                "dup v7.4s, {sign:w}",
                "prfm pldl1keep, [{xr}, #256]",
                "prfm pldl1keep, [{yr}, #256]",
                "prfm pldl1keep, [{xi}, #256]",
                "prfm pldl1keep, [{yi}, #256]",
                "add {xr}, {xr}, #64",
                "add {yr}, {yr}, #64",
                "add {xi}, {xi}, #64",
                "add {yi}, {yi}, #64",
                "eor v20.16b, v20.16b, v7.16b",
                "eor v21.16b, v21.16b, v7.16b",
                "eor v22.16b, v22.16b, v7.16b",
                "eor v23.16b, v23.16b, v7.16b",
                "eor v24.16b, v24.16b, v7.16b",
                "eor v25.16b, v25.16b, v7.16b",
                "eor v26.16b, v26.16b, v7.16b",
                "eor v27.16b, v27.16b, v7.16b",
                "fadd v16.4s, v16.4s, v20.4s",
                "fadd v17.4s, v17.4s, v21.4s",
                "fadd v18.4s, v18.4s, v22.4s",
                "fadd v19.4s, v19.4s, v23.4s",
                "fadd v28.4s, v28.4s, v24.4s",
                "fadd v29.4s, v29.4s, v25.4s",
                "fadd v30.4s, v30.4s, v26.4s",
                "fadd v31.4s, v31.4s, v27.4s",
                "ldp q20, q21, [{hr}]",
                "ldp q22, q23, [{hr}, #32]",
                "ldp q24, q25, [{hi}]",
                "ldp q26, q27, [{hi}, #32]",
                "ldp q0, q1, [{ar}]",
                "ldp q2, q3, [{ar}, #32]",
                "ldp q4, q5, [{ai}]",
                "ldp q6, q7, [{ai}, #32]",
                "prfm pldl1keep, [{hr}, #256]",
                "prfm pldl1keep, [{hi}, #256]",
                "add {hr}, {hr}, #64",
                "add {hi}, {hi}, #64",
                "fmla v0.4s, v16.4s, v20.4s",
                "fmla v1.4s, v17.4s, v21.4s",
                "fmla v2.4s, v18.4s, v22.4s",
                "fmla v3.4s, v19.4s, v23.4s",
                "fmla v4.4s, v16.4s, v24.4s",
                "fmla v5.4s, v17.4s, v25.4s",
                "fmla v6.4s, v18.4s, v26.4s",
                "fmla v7.4s, v19.4s, v27.4s",
                "fmls v0.4s, v28.4s, v24.4s",
                "fmls v1.4s, v29.4s, v25.4s",
                "fmls v2.4s, v30.4s, v26.4s",
                "fmls v3.4s, v31.4s, v27.4s",
                "fmla v4.4s, v28.4s, v20.4s",
                "fmla v5.4s, v29.4s, v21.4s",
                "fmla v6.4s, v30.4s, v22.4s",
                "fmla v7.4s, v31.4s, v23.4s",
                "stp q0, q1, [{ar}]",
                "stp q2, q3, [{ar}, #32]",
                "add {ar}, {ar}, #64",
                "stp q4, q5, [{ai}]",
                "stp q6, q7, [{ai}, #32]",
                "add {ai}, {ai}, #64",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                ar = inout(reg) ar.as_mut_ptr() => _,
                ai = inout(reg) ai.as_mut_ptr() => _,
                xr = inout(reg) xr.as_ptr() => _,
                xi = inout(reg) xi.as_ptr() => _,
                yr = inout(reg) yr.as_ptr() => _,
                yi = inout(reg) yi.as_ptr() => _,
                hr = inout(reg) hr.as_ptr() => _,
                hi = inout(reg) hi.as_ptr() => _,
                sign = in(reg) sign,
                n = inout(reg) steps => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                options(nostack),
            );
        }
    }
    let s = if minus { -1.0f32 } else { 1.0 };
    for k in steps * 16..n {
        let (a, b, c, d) = (s.mul_add(yr[k], xr[k]), s.mul_add(yi[k], xi[k]), hr[k], hi[k]);
        ar[k] = (-b).mul_add(d, a.mul_add(c, ar[k]));
        ai[k] = b.mul_add(c, a.mul_add(d, ai[k]));
    }
}

/// A pair's product into `ar`, `ai`: `x` its input's spectrum and `y` its
/// second input's with its sign (`coupled`), either one None when that
/// channel's window is silent (`zero`: a spectrum of zeros in its place when
/// only a subtracted one carries signal). False when both are silent:
/// nothing was added.
#[inline(always)]
#[allow(clippy::type_complexity)]
fn pair_mac(ar: &mut [f32], ai: &mut [f32], x: Option<(&[f32], &[f32])>, y: Option<(&[f32], &[f32], bool)>, zero: &[f32], hr: &[f32], hi: &[f32]) -> bool {
    match (x, y) {
        (Some((xr, xi)), None) => cmac(ar, ai, xr, xi, hr, hi),
        (Some((xr, xi)), Some((yr, yi, minus))) => cmac2(ar, ai, xr, xi, yr, yi, minus, hr, hi),
        (None, Some((yr, yi, false))) => cmac(ar, ai, yr, yi, hr, hi),
        (None, Some((yr, yi, true))) => cmac2(ar, ai, zero, zero, yr, yi, true, hr, hi),
        (None, None) => return false,
    }
    true
}

/// Fills `lane`'s slots for the `count` windows ending at `top`, `top - b`,
/// ... that it lacks, newest first, while `budget` lasts: copied from
/// `donor` (a lane of the same block size and phase, with this lane's input ->
/// donor input map) where it holds them, else transformed from `hist`
/// (`hist_end`: the time just after the newest sample in it). True when all
/// are there.
#[allow(clippy::too_many_arguments)]
fn backfill<W: Windows + ?Sized>(
    lane: &mut Lane,
    fft: &mut Fft,
    fir: &Fir,
    hist: &W,
    top: u64,
    count: usize,
    hist_end: u64,
    budget: &mut f32,
    donor: Option<(&Lane, &[u16])>,
    work: &mut f32,
) -> bool {
    if count == 0 || lane.r == 0 {
        return true;
    }
    let lv = &fir.levels[lane.level];
    let (b, bins, r, n) = (lane.b, lane.bins, lane.r, lv.n);
    for j in 0..count {
        let tag = top - (j * b) as u64;
        let p = slot(b, r, tag);
        for (i, &ch) in fir.inputs.iter().enumerate() {
            let k = i * lane.mp + p;
            if lane.tag[k] == tag {
                continue;
            }
            if *budget <= 0.0 {
                return false;
            }
            if let Some((dl, map)) = donor {
                let dj = map[i];
                if dj != NO_DONOR && dl.r > 0 {
                    let dj = dj as usize;
                    let dp = slot(b, dl.r, tag);
                    let dk = dj * dl.mp + dp;
                    if dl.tag[dk] == tag {
                        let (src, dst) = (dj * dl.stride + dp * bins, i * lane.stride + p * bins);
                        lane.re[dst..dst + bins].copy_from_slice(&dl.re[src..src + bins]);
                        lane.im[dst..dst + bins].copy_from_slice(&dl.im[src..src + bins]);
                        lane.nz[k] = dl.nz[dk];
                        lane.tag[k] = tag;
                        *budget -= COST_COPY;
                        *work += 2.0 * bins as f32;
                        continue;
                    }
                }
            }
            let back = (hist_end - tag) as usize;
            lane.tag[k] = tag;
            lane.nz[k] = false;
            if hist.is_zero(ch, back, n) {
                *budget -= COST_SILENT;
                continue;
            }
            hist.copy_window(ch, back, &mut fft.time[..n]);
            *work += 2.0 * b as f32;
            if !fft.time[..n].iter().any(|&x| x != 0.0) {
                *budget -= COST_SILENT;
                continue;
            }
            let off = i * lane.stride + p * bins;
            fft.forward(lv, &mut lane.re[off..off + bins], &mut lane.im[off..off + bins]);
            lane.nz[k] = true;
            *budget -= 1.0;
            *work += work_fft(b);
        }
    }
    true
}

/// The per-instance state of one filter set (sized for its largest level).
pub struct State {
    small: Lane,
    big: Lane,
    rise: Lane,
    /// Which lane plays (zero latency): `big`, else `small`.
    on_big: bool,
    /// Lanes set up (block phase chosen).
    started: bool,
    /// Complete enough to render: the small lane (zero latency) or the
    /// output being played (fixed latency).
    ready: bool,
    /// The playing lane's windows are set up (zero latency).
    live: bool,
    /// The windows were not kept up: the last call read its blocks' windows
    /// from the input history (`Fir::whole_calls`). A call that needs them
    /// sets them up again from the history first.
    win_stale: bool,
    rise_want: (usize, u8),
    rise_ready: bool,
    zero_latency: bool,
    /// The small lane's windows while a larger lane plays (as `win`).
    swin: Vec<f32>,
    swin_nz: Vec<u8>,
    sfill: usize,
    /// Ring positions of partitions 1..P for the block in progress (zero
    /// latency) or the running job (fixed latency).
    pre_slot: Vec<usize>,
    job_slot: Vec<usize>,
    fill: usize,
    bm: usize,
    /// Half the longest transform (`Fir::k_top`): the spectra's stride less
    /// one, and half the stride of the windows in `win` (a level's window is
    /// its transform's n samples).
    km: usize,
    inputs: Vec<usize>,
    win: Vec<f32>,
    win_nz: Vec<u8>,
    cur_re: Vec<f32>,
    cur_im: Vec<f32>,
    cur_nz: Vec<bool>,
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    pre_nz: Vec<bool>,
    /// A second filter's sums (`render_pair`; empty without `new_pair`), and
    /// the block (its start, the level) they were computed for.
    pre2_re: Vec<f32>,
    pre2_im: Vec<f32>,
    pre2_nz: Vec<bool>,
    pre2_key: (u64, usize),
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
    /// Zeros, a spectrum long (`pair_mac`).
    zero: Vec<f32>,
    fft: Fft,
    /// Fixed latency: the outputs of two blocks (the one playing, `emit`, and
    /// the one being computed), the running job (the block ending at `job_t`)
    /// and whether the output playing and the one computed are valid.
    fifo: Vec<f32>,
    emit: usize,
    emit_valid: bool,
    job_t: u64,
    job_done: usize,
    job_valid: bool,
    /// The design this one was prepared beside: its input index for each of
    /// ours (NO_DONOR: not filtered there).
    donor_map: Vec<u16>,
    has_donor: bool,
    /// Work done by the last call (cost-model units), for tests.
    pub work: f32,
}

impl State {
    /// What `State::new(fir)` (or `new_pair`) gave, without allocating or
    /// freeing: every buffer zeroed, every lane, flag and position as new (a
    /// second filter's sums too). For a host that starts its signal
    /// over on the audio thread (the Android port; the plugin's
    /// `render::start_over` builds new states on the host's main thread).
    /// `fir` is the filter set this state was made for.
    pub fn reset(&mut self, fir: &Fir) {
        let zl = fir.timing == Timing::ZeroLatency;
        self.small.clear();
        if zl {
            self.big.clear();
            self.rise.clear();
        } else {
            // Never allocated without zero latency (`Lane::default`): nothing to free.
            self.big = Lane::default();
            self.rise = Lane::default();
        }
        (self.on_big, self.started, self.ready, self.live, self.win_stale) = (false, false, false, false, false);
        (self.rise_want, self.rise_ready, self.zero_latency) = ((NONE, 0), false, zl);
        self.swin.fill(0.0);
        self.swin_nz.fill(0);
        self.sfill = 0;
        self.pre_slot.fill(0);
        self.job_slot.fill(0);
        (self.fill, self.bm, self.km) = (0, fir.b_top(), fir.k_top());
        self.win.fill(0.0);
        self.win_nz.fill(0);
        self.cur_re.fill(0.0);
        self.cur_im.fill(0.0);
        self.cur_nz.fill(false);
        self.pre_re.fill(0.0);
        self.pre_im.fill(0.0);
        self.pre_nz.fill(false);
        // (a state from `new_pair` stays one: its second sums are as new)
        self.pre2_re.fill(0.0);
        self.pre2_im.fill(0.0);
        self.pre2_nz.fill(false);
        self.pre2_key = (NO_TAG, NONE);
        self.acc_re.fill(0.0);
        self.acc_im.fill(0.0);
        self.fft.time.fill(0.0);
        #[cfg(target_arch = "aarch64")]
        self.fft.work.clear();
        self.fft.spec.fill(Complex::new(0.0, 0.0));
        self.fft.scratch.fill(Complex::new(0.0, 0.0));
        self.fifo.fill(0.0);
        (self.emit, self.emit_valid, self.job_t, self.job_done, self.job_valid) = (0, false, 0, 0, false);
        self.donor_map.fill(NO_DONOR);
        (self.has_donor, self.work) = (false, 0.0);
    }

    pub fn new(fir: &Fir) -> State {
        let (bm, km) = (fir.b_top(), fir.k_top());
        let (ni, no) = (fir.inputs.len(), fir.outputs.len());
        let zl = fir.timing == Timing::ZeroLatency;
        let lane = || Lane::new(ni, fir.fdl_stride, fir.max_parts);
        State {
            small: lane(),
            big: if zl { lane() } else { Lane::default() },
            rise: if zl { lane() } else { Lane::default() },
            on_big: false,
            started: false,
            ready: false,
            live: false,
            win_stale: false,
            rise_want: (NONE, 0),
            rise_ready: false,
            zero_latency: zl,
            swin: vec![0.0; if zl { ni * fir.levels[fir.small].n } else { 0 }],
            swin_nz: vec![0; ni],
            sfill: 0,
            pre_slot: vec![0; fir.max_parts.max(1)],
            job_slot: vec![0; fir.max_parts.max(1)],
            fill: 0,
            bm,
            km,
            inputs: fir.inputs.clone(),
            win: vec![0.0; if zl { ni * 2 * km } else { 0 }],
            win_nz: vec![0; ni],
            cur_re: vec![0.0; ni * (km + 1)],
            cur_im: vec![0.0; ni * (km + 1)],
            cur_nz: vec![false; ni],
            pre_re: vec![0.0; no * (km + 1)],
            pre_im: vec![0.0; no * (km + 1)],
            pre_nz: vec![false; no],
            pre2_re: Vec::new(),
            pre2_im: Vec::new(),
            pre2_nz: Vec::new(),
            pre2_key: (NO_TAG, NONE),
            acc_re: vec![0.0; km + 1],
            acc_im: vec![0.0; km + 1],
            zero: vec![0.0; km + 1],
            fft: Fft {
                time: vec![0.0; 2 * km],
                spec: vec![Complex::new(0.0, 0.0); km + 1],
                scratch: vec![Complex::new(0.0, 0.0); fir.scratch_len.max(1)],
                #[cfg(target_arch = "aarch64")]
                work: crate::fft::Work::new(km),
            },
            fifo: vec![0.0; if zl { 0 } else { 2 * no * bm }],
            emit: 0,
            emit_valid: false,
            job_t: 0,
            job_done: 0,
            job_valid: false,
            donor_map: vec![NO_DONOR; ni],
            has_donor: false,
            work: 0.0,
        }
        .prefaulted()
    }

    /// As `new`, able to render a second filter of the same layout from the
    /// same input transforms (`render_pair`): an edit's new filter on the
    /// running filter's state.
    pub fn new_pair(fir: &Fir) -> State {
        let mut st = State::new(fir);
        let (no, km) = (fir.outputs.len(), st.km);
        st.pre2_re = vec![0.0; no * (km + 1)];
        st.pre2_im = vec![0.0; no * (km + 1)];
        st.pre2_nz = vec![false; no];
        prefault(&mut st.pre2_re);
        prefault(&mut st.pre2_im);
        st
    }

    fn prefaulted(mut self) -> State {
        for v in [&mut self.win, &mut self.swin, &mut self.cur_re, &mut self.cur_im, &mut self.pre_re, &mut self.pre_im, &mut self.fifo] {
            prefault(v);
        }
        self
    }

    /// Prepared: `render` can take over (see `prepare`).
    #[cfg(test)]
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    fn playing(&self) -> &Lane {
        if self.on_big { &self.big } else { &self.small }
    }

    /// The block size playing.
    #[cfg(test)]
    pub(crate) fn playing_b(&self) -> usize {
        self.playing().b
    }

    /// The first and the second filter's sums trade places.
    fn swap_pre(&mut self) {
        std::mem::swap(&mut self.pre_re, &mut self.pre2_re);
        std::mem::swap(&mut self.pre_im, &mut self.pre2_im);
        std::mem::swap(&mut self.pre_nz, &mut self.pre2_nz);
    }

    /// Adds both filters' outputs for the `n` samples starting at `now`:
    /// `fir` into `outs`, `fir2` (`fir.same_layout(fir2)`) into `outs2`, from
    /// one set of window transforms (a state from `new_pair`; zero latency).
    /// The second filter may start (or change) within a block: its sums are
    /// computed for the block in progress first.
    ///
    /// # Safety
    /// As `render`, for both filters' outputs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn render_pair<W: Windows + ?Sized>(
        &mut self,
        fir: &Fir,
        outs: &[*mut f32],
        fir2: &Fir,
        outs2: &[*mut f32],
        ins: &[*const f32],
        n: usize,
        silence: &Silence,
        hist: &W,
        after: usize,
        now: u64,
        want_n: usize,
    ) {
        debug_assert!(fir.same_layout(fir2) && fir.timing == Timing::ZeroLatency && !self.pre2_re.is_empty());
        self.work = 0.0;
        unsafe { self.render_zl(fir, ins, outs, n, silence, hist, after, now, want_n, None, Some((fir2, outs2))) };
    }

    /// Another second filter comes (or none): its sums are computed afresh
    /// at the next `render_pair`, also within the block in progress.
    pub fn forget_second(&mut self) {
        self.pre2_key = (NO_TAG, NONE);
    }

    /// The second filter of `render_pair` plays on alone: its sums become
    /// the playing ones (`render` with it continues exactly).
    pub fn switch_to_second(&mut self) {
        self.swap_pre();
        self.pre2_key = (NO_TAG, NONE);
    }

    /// Adds the filter outputs for the `n` samples starting at time `now` to
    /// `outs`. `silence`: which samples of each input may carry signal (the
    /// input pass's granule bits; zero latency skips the segments they mark
    /// silent without reading them). `hist` already holds these samples plus
    /// `after` later ones (the caller's later chunks); `want_n`: the caller's
    /// block size (picks the block size used). `donor`: the design this one
    /// was prepared beside, rendered for the same samples just before (its
    /// spectra are reused).
    /// A state that was never prepared starts at once, as for an instance's
    /// first design: its history before `now` must be silent.
    ///
    /// # Safety
    /// Every `ins[c]` / `outs[c]` for the filter's channels must be valid for `n` samples.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn render<W: Windows + ?Sized>(
        &mut self,
        fir: &Fir,
        ins: &[*const f32],
        outs: &[*mut f32],
        n: usize,
        silence: &Silence,
        hist: &W,
        after: usize,
        now: u64,
        want_n: usize,
        donor: Option<&State>,
    ) {
        self.work = 0.0;
        match fir.timing {
            Timing::ZeroLatency => unsafe { self.render_zl(fir, ins, outs, n, silence, hist, after, now, want_n, donor, None) },
            Timing::Fixed(_) => unsafe { self.run_fixed(fir, Some(outs), n, hist, after, now) },
        }
    }

    /// Prepares this state to take over from the design rendering now
    /// (`donor`, if any), for the `n` samples starting at `now` (already in
    /// `hist`, plus `after` later ones): fills the small lane (zero latency) or
    /// runs the block pipeline without output (fixed latency), at most
    /// PREP_RATE window transforms per input per block of `n`. True once it
    /// can render from `now + n` on.
    pub fn prepare<W: Windows + ?Sized>(&mut self, fir: &Fir, hist: &W, n: usize, after: usize, now: u64, donor: Option<&State>) -> bool {
        self.work = 0.0;
        if let Timing::Fixed(_) = fir.timing {
            unsafe { self.run_fixed(fir, None, n, hist, after, now) };
            self.ready = self.emit_valid;
            return self.ready;
        }
        let bs = fir.levels[fir.small].b;
        if !self.started {
            let mut phase = now;
            self.donor_map.iter_mut().for_each(|d| *d = NO_DONOR);
            self.has_donor = false;
            if let Some(d) = donor.filter(|d| d.zero_latency && d.started && d.small.b == bs && d.small.bins == fir.levels[fir.small].bins()) {
                phase = d.small.phase;
                for (i, c) in fir.inputs.iter().enumerate() {
                    if let Ok(j) = d.inputs.binary_search(c) {
                        self.donor_map[i] = j as u16;
                        self.has_donor = true;
                    }
                }
            }
            self.small.reset(fir, fir.small, phase);
            self.started = true;
        }
        let t_end = now + n as u64;
        let hist_end = t_end + after as u64;
        let mut budget = (PREP_RATE * fir.inputs.len() as f32 * n as f32 / bs as f32).max(1.0);
        let top = boundary(self.small.phase, bs, t_end);
        let count = self.small.r;
        let map = std::mem::take(&mut self.donor_map);
        let dl = donor.filter(|_| self.has_donor).map(|d| (&d.small, &map[..]));
        self.ready = backfill(&mut self.small, &mut self.fft, fir, hist, top, count, hist_end, &mut budget, dl, &mut self.work);
        self.donor_map = map;
        self.ready
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn render_zl<W: Windows + ?Sized>(
        &mut self,
        fir: &Fir,
        ins: &[*const f32],
        outs: &[*mut f32],
        n: usize,
        silence: &Silence,
        hist: &W,
        after: usize,
        now: u64,
        want_n: usize,
        donor: Option<&State>,
        second: Option<(&Fir, &[*mut f32])>,
    ) {
        let hist_end = now + (n + after) as u64;
        let ni = fir.inputs.len();
        if !self.started {
            self.small.reset(fir, fir.small, now);
            self.started = true;
        }
        if !self.ready {
            // Never prepared (an instance's first design): fill from the
            // history, silent before `now`, so this costs no transforms.
            let top = boundary(self.small.phase, self.small.b, now);
            let count = self.small.r;
            let mut inf = f32::INFINITY;
            self.ready = backfill(&mut self.small, &mut self.fft, fir, hist, top, count, hist_end, &mut inf, None, &mut self.work);
        }
        if !self.live {
            self.activate(fir, false, now, hist, hist_end);
        }
        // A host with a fixed call: a call of whole blocks from a block's
        // start reads every block's window from the input history in one
        // copy, instead of the new half into the window, the window into
        // the transform and the window shifted at the block's end. The
        // samples are the same ones, so is the output. The windows are then
        // stale: a call that is not whole blocks sets them up again first.
        let direct = W::DIRECT && fir.whole_calls && fir.levels.len() == 1 && self.fill == 0 && n % fir.levels[0].b == 0;
        if self.win_stale && !direct {
            self.activate(fir, false, now, hist, hist_end);
        }
        self.win_stale = direct;

        // Block size: down to the small lane at once; up once a lane is filled.
        let want = fir.level_for(want_n);
        if self.on_big && want < self.big.level {
            self.big.level = NONE;
            self.activate_small_from_swin(fir, now);
        }
        let playing = if self.on_big { self.big.level } else { fir.small };
        if want > playing {
            if self.rise.level == want {
                if self.rise_ready {
                    if !self.on_big {
                        // The small lane stops playing: it follows on its own windows.
                        self.save_small_windows(fir);
                    }
                    std::mem::swap(&mut self.big, &mut self.rise);
                    self.rise.level = NONE;
                    self.rise_ready = false;
                    self.rise_want = (NONE, 0);
                    self.activate(fir, true, now, hist, hist_end);
                }
            } else {
                self.rise_want = if self.rise_want.0 == want { (want, self.rise_want.1.saturating_add(1)) } else { (want, 1) };
                if self.rise_want.1 >= 2 {
                    self.rise.reset(fir, want, now);
                    self.rise_ready = false;
                }
            }
        } else {
            self.rise.level = NONE;
            self.rise_ready = false;
            self.rise_want = (NONE, 0);
        }

        // The donor's spectra are reused when it plays the same block size and phase.
        let share = donor.filter(|d| {
            let (a, b) = (d.playing(), self.playing());
            self.has_donor && d.live && d.zero_latency && a.b == b.b && a.bins == b.bins && a.phase == b.phase
        });
        let mut lane = std::mem::take(if self.on_big { &mut self.big } else { &mut self.small });
        let lv = &fir.levels[lane.level];
        let (b, bins, parts) = (lv.b, lv.bins(), lv.parts);
        // The window: the level's transform length, the block in progress
        // its last b samples (`nz`'s highest bit).
        let (wn, old, new_bit) = (lv.n, lv.old(), 1u8 << (lv.blocks() - 1));
        let mut t = 0;
        while t < n {
            if self.fill == 0 {
                if parts > 1 {
                    self.compute_pre(fir, &lane, now + t as u64);
                } else {
                    self.pre_nz.iter_mut().for_each(|x| *x = false);
                }
            }
            if let Some((f2, _)) = second {
                // The second filter's sums for the block in progress (also
                // when it starts, or the lane changes, within a block).
                let key = (now + t as u64 - self.fill as u64, lane.level);
                if self.pre2_key != key {
                    self.swap_pre();
                    if parts > 1 {
                        self.compute_pre(f2, &lane, key.0);
                    } else {
                        self.pre_nz.iter_mut().for_each(|x| *x = false);
                    }
                    self.swap_pre();
                    self.pre2_key = key;
                }
            }
            let len = (n - t).min(b - self.fill);
            // The new samples go into the last b samples of each window.
            // Where the granule bits say silence the window already holds
            // zeros (zeroed at every block end and activation): nothing to
            // read.
            for (i, &c) in fir.inputs.iter().enumerate() {
                if direct || !silence.any(c, t, len) {
                    continue;
                }
                let src = unsafe { std::slice::from_raw_parts(ins[c].add(t), len) };
                let w0 = i * 2 * self.km + old + self.fill;
                self.win[w0..w0 + len].copy_from_slice(src);
                self.win_nz[i] |= new_bit;
                probe::count(probe::count::WINDOW_SAMPLES, len);
            }
            let seg_end = now + (t + len) as u64;
            let block_end = self.fill + len == b;
            let last = t + len == n;
            // The history's samples after this segment.
            let back = (hist_end - seg_end) as usize;
            for i in 0..ni {
                if if direct { hist.is_zero(fir.inputs[i], back, wn) } else { self.win_nz[i] == 0 } {
                    self.cur_nz[i] = false;
                    continue;
                }
                if let Some(d) = share {
                    if self.share_cur(d, i, bins, seg_end, block_end, last) {
                        continue;
                    }
                }
                // The window is transformed where it lies: in the input
                // history (a copy only when it wraps around the ring's end),
                // or in this state's own windows.
                let ci = i * (self.km + 1);
                let (re, im) = (&mut self.cur_re[ci..ci + bins], &mut self.cur_im[ci..ci + bins]);
                if direct {
                    match hist.window(fir.inputs[i], back, wn) {
                        Some(w) => self.fft.forward_of(lv, w, re, im),
                        None => {
                            hist.copy_window(fir.inputs[i], back, &mut self.fft.time[..wn]);
                            self.fft.forward(lv, re, im);
                        }
                    }
                } else {
                    let w0 = i * 2 * self.km;
                    self.fft.forward_of(lv, &self.win[w0..w0 + wn], re, im);
                }
                self.cur_nz[i] = true;
                self.work += work_fft(b);
                probe::count(probe::count::FORWARD, 1);
                probe::count(probe::count::FORWARD_POINTS, wn);
            }
            probe::mark(probe::stage::FIR_IN);
            let fill = self.fill;
            unsafe { self.block_output(fir, lv, outs, t, fill, len) };
            if let Some((f2, o2)) = second {
                self.swap_pre();
                unsafe { self.block_output(f2, &f2.levels[lane.level], o2, t, fill, len) };
                self.swap_pre();
            }
            self.fill += len;
            t += len;
            probe::mark(probe::stage::FIR_OUT);
            if self.fill == b {
                if parts > 1 {
                    self.push_cur(fir, &mut lane, seg_end);
                }
                for i in 0..if direct { 0 } else { ni } {
                    shift_window(&mut self.win[i * 2 * self.km..], b, wn, &mut self.win_nz[i]);
                    probe::count(probe::count::WINDOW_SAMPLES, wn - b);
                }
                self.fill = 0;
                probe::mark(probe::stage::FIR_IN);
            }
        }
        if self.on_big {
            self.big = lane;
        } else {
            self.small = lane;
        }

        let t_end = now + n as u64;
        if self.on_big {
            // Keep the small lane complete: a smaller block size can come any time.
            unsafe { self.follow_small(fir, ins, n, silence, now) };
            debug_assert!(self.small.has(boundary(self.small.phase, self.small.b, t_end), self.small.r));
        }
        if self.rise.level != NONE && !self.rise_ready {
            let mut budget = (PREP_RATE * ni as f32 * n as f32 / self.rise.b as f32).max(1.0);
            let top = boundary(self.rise.phase, self.rise.b, t_end);
            let count = self.rise.r;
            self.rise_ready = backfill(&mut self.rise, &mut self.fft, fir, hist, top, count, hist_end, &mut budget, None, &mut self.work);
        }
    }

    /// The small lane's windows, as it stops playing: it follows from them.
    fn save_small_windows(&mut self, fir: &Fir) {
        let ns = fir.levels[self.small.level].n;
        for i in 0..fir.inputs.len() {
            let (w0, s0) = (i * 2 * self.km, i * ns);
            self.swin[s0..s0 + ns].copy_from_slice(&self.win[w0..w0 + ns]);
        }
        self.swin_nz.copy_from_slice(&self.win_nz);
        self.sfill = self.fill;
    }

    /// Back to the small lane at time `now`: its windows from those it followed on.
    fn activate_small_from_swin(&mut self, fir: &Fir, now: u64) {
        self.on_big = false;
        let ns = fir.levels[self.small.level].n;
        for i in 0..fir.inputs.len() {
            let (w0, s0) = (i * 2 * self.km, i * ns);
            self.win[w0..w0 + ns].copy_from_slice(&self.swin[s0..s0 + ns]);
        }
        self.win_nz.copy_from_slice(&self.swin_nz);
        self.fill = self.sfill;
        if self.fill > 0 {
            let lane = std::mem::take(&mut self.small);
            if lane.r > 0 {
                self.compute_pre(fir, &lane, now - self.fill as u64);
            } else {
                self.pre_nz.iter_mut().for_each(|x| *x = false);
            }
            self.small = lane;
        }
        self.live = true;
    }

    /// While a larger lane plays: the small lane takes the `n` new samples
    /// into its own windows and, at each of its block ends, every input's
    /// window spectrum into its ring.
    unsafe fn follow_small(&mut self, fir: &Fir, ins: &[*const f32], n: usize, silence: &Silence, now: u64) {
        let lv = &fir.levels[self.small.level];
        let (b, bins) = (lv.b, lv.bins());
        let (wn, old, new_bit) = (lv.n, lv.old(), 1u8 << (lv.blocks() - 1));
        let mut t = 0;
        while t < n {
            let len = (n - t).min(b - self.sfill);
            for (i, &c) in fir.inputs.iter().enumerate() {
                if !silence.any(c, t, len) {
                    continue;
                }
                let src = unsafe { std::slice::from_raw_parts(ins[c].add(t), len) };
                let w0 = i * wn + old + self.sfill;
                self.swin[w0..w0 + len].copy_from_slice(src);
                self.swin_nz[i] |= new_bit;
            }
            self.sfill += len;
            t += len;
            if self.sfill == b {
                let tag = now + t as u64;
                let lane = &mut self.small;
                let p = if lane.r > 0 { slot(b, lane.r, tag) } else { 0 };
                for i in 0..fir.inputs.len() {
                    let w0 = i * wn;
                    if lane.r > 0 {
                        let k = i * lane.mp + p;
                        lane.tag[k] = tag;
                        lane.nz[k] = self.swin_nz[i] != 0;
                        if self.swin_nz[i] != 0 {
                            self.fft.time[..wn].copy_from_slice(&self.swin[w0..w0 + wn]);
                            let off = i * lane.stride + p * bins;
                            self.fft.forward(lv, &mut lane.re[off..off + bins], &mut lane.im[off..off + bins]);
                            self.work += work_fft(b);
                        }
                    }
                    shift_window(&mut self.swin[w0..], b, wn, &mut self.swin_nz[i]);
                }
                self.sfill = 0;
            }
        }
    }

    /// Input i's current spectrum from the donor, which rendered the same
    /// samples with the same block size and phase just before: its lane slot
    /// for a window ending at a block end, its own current spectrum for the
    /// call's last segment.
    fn share_cur(&mut self, d: &State, i: usize, bins: usize, seg_end: u64, block_end: bool, last: bool) -> bool {
        let dj = self.donor_map[i];
        if dj == NO_DONOR {
            return false;
        }
        let dj = dj as usize;
        let ci = i * (self.km + 1);
        let dl = d.playing();
        if block_end && dl.r > 0 {
            let dp = slot(dl.b, dl.r, seg_end);
            let dk = dj * dl.mp + dp;
            if dl.tag[dk] == seg_end {
                let src = dj * dl.stride + dp * bins;
                self.cur_re[ci..ci + bins].copy_from_slice(&dl.re[src..src + bins]);
                self.cur_im[ci..ci + bins].copy_from_slice(&dl.im[src..src + bins]);
                self.cur_nz[i] = dl.nz[dk];
                self.work += 2.0 * bins as f32;
                return true;
            }
        }
        if last {
            let src = dj * (d.km + 1);
            self.cur_re[ci..ci + bins].copy_from_slice(&d.cur_re[src..src + bins]);
            self.cur_im[ci..ci + bins].copy_from_slice(&d.cur_im[src..src + bins]);
            self.cur_nz[i] = d.cur_nz[dj];
            self.work += 2.0 * bins as f32;
            return true;
        }
        false
    }

    /// Makes the small or big lane the playing one at time `t` (possibly
    /// mid-block): its windows from the history, and the older partitions'
    /// sum for the block in progress.
    fn activate<W: Windows + ?Sized>(&mut self, fir: &Fir, big: bool, t: u64, hist: &W, hist_end: u64) {
        self.on_big = big;
        let lane = std::mem::take(if big { &mut self.big } else { &mut self.small });
        let lv = &fir.levels[lane.level];
        let b = lv.b;
        let tl = boundary(lane.phase, b, t);
        let fill = (t - tl) as usize;
        let back = (hist_end - t) as usize;
        // The window: n samples, the block in progress its last b. The
        // oldest block it reaches into has its last `lead` samples there.
        let (wn, old, blocks) = (lv.n, lv.old(), lv.blocks());
        let lead = wn - (blocks - 1) * b;
        for (i, &c) in fir.inputs.iter().enumerate() {
            let w0 = i * 2 * self.km;
            let w = &mut self.win[w0..w0 + wn];
            if hist.is_zero(c, back, old + fill) {
                w.iter_mut().for_each(|x| *x = 0.0);
                self.win_nz[i] = 0;
                continue;
            }
            hist.copy_window(c, back, &mut w[..old + fill]);
            w[old + fill..].iter_mut().for_each(|x| *x = 0.0);
            // A bit per block: the oldest (bit 0) up to the one in progress.
            let mut nz = 0u8;
            for k in 0..blocks {
                let (lo, hi) = (if k == 0 { 0 } else { lead + (k - 1) * b }, (lead + k * b).min(old + fill));
                nz |= u8::from(w[lo..hi].iter().any(|&x| x != 0.0)) << k;
            }
            self.win_nz[i] = nz;
        }
        self.fill = fill;
        if fill > 0 {
            if lv.parts > 1 {
                self.compute_pre(fir, &lane, tl);
            } else {
                self.pre_nz.iter_mut().for_each(|x| *x = false);
            }
        }
        if big {
            self.big = lane;
        } else {
            self.small = lane;
        }
        self.live = true;
    }

    /// Moves every input's current spectrum (the window ending at `tag`) into
    /// the lane.
    fn push_cur(&mut self, fir: &Fir, lane: &mut Lane, tag: u64) {
        let (b, bins, r) = (lane.b, lane.bins, lane.r);
        let p = slot(b, r, tag);
        for i in 0..fir.inputs.len() {
            let k = i * lane.mp + p;
            let nz = self.cur_nz[i];
            if nz {
                let off = i * lane.stride + p * bins;
                let ci = i * (self.km + 1);
                lane.re[off..off + bins].copy_from_slice(&self.cur_re[ci..ci + bins]);
                lane.im[off..off + bins].copy_from_slice(&self.cur_im[ci..ci + bins]);
            }
            lane.nz[k] = nz;
            lane.tag[k] = tag;
        }
    }

    /// Sum over pairs of the older partitions (j >= 1) per output, for the
    /// block starting at `tl`.
    fn compute_pre(&mut self, fir: &Fir, lane: &Lane, tl: u64) {
        let lv = &fir.levels[lane.level];
        let (b, bins, parts) = (lv.b, lv.bins(), lv.parts);
        // Only the slots the filters read: lanes can be longer (`new_lanes`).
        for j in 1..lv.used {
            let tag = tl - ((j - 1) * b) as u64;
            self.pre_slot[j] = slot(b, parts - 1, tag);
            debug_assert!((0..fir.inputs.len()).all(|i| lane.tag[i * lane.mp + self.pre_slot[j]] == tag), "lane slot missing at block start");
        }
        let mut macs = 0usize;
        for (o, &(s, e)) in fir.out_pairs.iter().enumerate() {
            let po = o * (self.km + 1);
            let (pr, pi) = (&mut self.pre_re[po..po + bins], &mut self.pre_im[po..po + bins]);
            pr.iter_mut().for_each(|x| *x = 0.0);
            pi.iter_mut().for_each(|x| *x = 0.0);
            let mut any = false;
            for p in s..e {
                let (i, i2, neg) = (fir.pair_in[p], fir.pair_in2[p], fir.pair_neg[p]);
                // Only the pair's stored (non-zero) partitions beyond the current one.
                let (f, c) = (lv.first[p] as usize, lv.count[p] as usize);
                for j in f.max(1)..f + c {
                    let sl = self.pre_slot[j];
                    // The spectrum of an input's window in that slot, if it carries signal.
                    let at = |i: usize| {
                        (i != NONE && lane.nz[i * lane.mp + sl]).then(|| {
                            let xo = i * lane.stride + sl * bins;
                            (&lane.re[xo..xo + bins], &lane.im[xo..xo + bins])
                        })
                    };
                    let ho = lv.off[p] + (j - f) * bins;
                    if pair_mac(pr, pi, at(i), at(i2).map(|(r, m)| (r, m, neg)), &self.zero[..bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]) {
                        macs += 1;
                        any = true;
                    }
                }
            }
            self.pre_nz[o] = any;
        }
        self.work += macs as f32 * work_mac(b);
    }

    /// Per output: IFFT of the older partitions' sum plus the current windows
    /// x partition 0; samples [fill, fill + len) of the block added to the
    /// output from sample `at`. Outputs without any contribution are skipped.
    unsafe fn block_output(&mut self, fir: &Fir, lv: &Level, outs: &[*mut f32], at: usize, fill: usize, len: usize) {
        let (b, bins, old) = (lv.b, lv.bins(), lv.old());
        for (o, &(s, e)) in fir.out_pairs.iter().enumerate() {
            let po = o * (self.km + 1);
            let mut any = self.pre_nz[o];
            if any {
                self.acc_re[..bins].copy_from_slice(&self.pre_re[po..po + bins]);
                self.acc_im[..bins].copy_from_slice(&self.pre_im[po..po + bins]);
            } else {
                self.acc_re[..bins].iter_mut().for_each(|x| *x = 0.0);
                self.acc_im[..bins].iter_mut().for_each(|x| *x = 0.0);
            }
            for p in s..e {
                let (i, i2, neg) = (fir.pair_in[p], fir.pair_in2[p], fir.pair_neg[p]);
                // The current window meets partition 0, if the pair has one stored.
                if lv.first[p] != 0 || lv.count[p] == 0 {
                    continue;
                }
                // An input's current spectrum, if its window carries signal.
                let km1 = self.km + 1;
                let (cur_re, cur_im, cur_nz) = (&self.cur_re, &self.cur_im, &self.cur_nz);
                let at = |i: usize| (i != NONE && cur_nz[i]).then(|| (&cur_re[i * km1..i * km1 + bins], &cur_im[i * km1..i * km1 + bins]));
                let ho = lv.off[p];
                let (ar, ai) = (&mut self.acc_re[..bins], &mut self.acc_im[..bins]);
                if pair_mac(ar, ai, at(i), at(i2).map(|(r, m)| (r, m, neg)), &self.zero[..bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]) {
                    self.work += work_mac(b);
                    any = true;
                    probe::count(probe::count::PAIRS, 1);
                }
            }
            if !any {
                continue;
            }
            self.fft.inverse(lv, &self.acc_re[..bins], &self.acc_im[..bins]);
            self.work += work_fft(b);
            probe::count(probe::count::INVERSE, 1);
            let dst = unsafe { std::slice::from_raw_parts_mut(outs[fir.outputs[o]].add(at), len) };
            for (d, &s) in dst.iter_mut().zip(&self.fft.time[old + fill..old + fill + len]) {
                *d += s;
            }
        }
    }

    /// Fixed latency: plays the output of the block ending at `job_t - b`
    /// (into `outs`; None while preparing) and spreads the job of the block
    /// ending at `job_t` over the block after it.
    unsafe fn run_fixed<W: Windows + ?Sized>(&mut self, fir: &Fir, outs: Option<&[*mut f32]>, n: usize, hist: &W, after: usize, now: u64) {
        let lv = &fir.levels[0];
        let (b, parts) = (lv.b, lv.parts);
        let (ni, np, no) = (fir.inputs.len(), fir.pair_in.len(), fir.outputs.len());
        let hist_end = now + (n + after) as u64;
        if !self.started {
            self.small.reset(fir, 0, now);
            self.started = true;
            self.emit = 0;
            self.fifo.iter_mut().for_each(|x| *x = 0.0);
            self.job_t = now;
            self.job_done = 0;
            self.set_job_slots(fir);
            if outs.is_some() {
                // Never prepared (an instance's first design): silent before
                // `now`, so the output playing now is silence.
                let mut inf = f32::INFINITY;
                self.job_valid =
                    backfill(&mut self.small, &mut self.fft, fir, hist, now - b as u64, parts - 1, hist_end, &mut inf, None, &mut self.work);
                self.emit_valid = true;
                self.ready = true;
            } else {
                self.job_valid = false;
                self.emit_valid = false;
            }
        }
        let units = ni + np + no;
        let mut t = 0;
        while t < n {
            let tn = now + t as u64;
            let tl = self.job_t;
            debug_assert!(tn >= tl && tn < tl + b as u64);
            let te = (tl + b as u64).min(now + n as u64);
            let len = (te - tn) as usize;
            if let Some(outs) = outs {
                if self.emit_valid {
                    let off = (tn - tl) as usize;
                    for o in 0..no {
                        let src = &self.fifo[(self.emit * no + o) * self.bm + off..][..len];
                        let dst = unsafe { std::slice::from_raw_parts_mut(outs[fir.outputs[o]].add(t), len) };
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
            }
            let target = (units * (te - tl) as usize).div_ceil(b);
            while self.job_done < target {
                self.job_unit(fir, lv, hist, hist_end);
                self.job_done += 1;
            }
            if te == tl + b as u64 {
                // The job is done: its window joins the ring, its output plays next.
                if parts > 1 {
                    let mut lane = std::mem::take(&mut self.small);
                    self.push_cur(fir, &mut lane, tl);
                    self.small = lane;
                }
                self.emit ^= 1;
                self.emit_valid = self.job_valid;
                self.job_t = tl + b as u64;
                self.job_done = 0;
                self.set_job_slots(fir);
                self.job_valid = self.small.has(self.job_t - b as u64, parts - 1);
            }
            t += len;
        }
        if outs.is_none() && parts > 2 {
            // Preparing: the windows the next job needs (the running one adds
            // its own when done).
            let mut budget = (PREP_RATE * ni as f32 * n as f32 / b as f32).max(1.0);
            let top = self.job_t - b as u64;
            backfill(&mut self.small, &mut self.fft, fir, hist, top, parts - 2, hist_end, &mut budget, None, &mut self.work);
        }
    }

    /// Ring positions of the running job's partitions 1..P.
    fn set_job_slots(&mut self, fir: &Fir) {
        let lv = &fir.levels[0];
        for j in 1..lv.parts {
            self.job_slot[j] = slot(lv.b, lv.parts - 1, self.job_t - (j * lv.b) as u64);
        }
    }

    /// One unit of the running job: an input's transform, a pair's
    /// multiply-adds over all partitions, or an output's inverse transform.
    fn job_unit<W: Windows + ?Sized>(&mut self, fir: &Fir, lv: &Level, hist: &W, hist_end: u64) {
        let (b, bins, wn) = (lv.b, lv.bins(), lv.n);
        let (ni, np, no) = (fir.inputs.len(), fir.pair_in.len(), fir.outputs.len());
        let u = self.job_done;
        let jt = self.job_t;
        if u < ni {
            let i = u;
            let back = (hist_end - jt) as usize;
            let ci = i * (self.km + 1);
            self.cur_nz[i] = false;
            if !hist.is_zero(fir.inputs[i], back, wn) {
                hist.copy_window(fir.inputs[i], back, &mut self.fft.time[..wn]);
                if self.fft.time[..wn].iter().any(|&x| x != 0.0) {
                    self.fft.forward(lv, &mut self.cur_re[ci..ci + bins], &mut self.cur_im[ci..ci + bins]);
                    self.cur_nz[i] = true;
                    self.work += work_fft(b);
                }
            }
        } else if u < ni + np {
            let p = u - ni;
            let (o, i) = (fir.pair_out[p], fir.pair_in[p]);
            let po = o * (self.km + 1);
            let (pr, pi) = (&mut self.pre_re[po..po + bins], &mut self.pre_im[po..po + bins]);
            if p == fir.out_pairs[o].0 {
                pr.iter_mut().for_each(|x| *x = 0.0);
                pi.iter_mut().for_each(|x| *x = 0.0);
                self.pre_nz[o] = false;
            }
            let mut macs = 0usize;
            let (i2, neg) = (fir.pair_in2[p], fir.pair_neg[p]);
            // The pair's stored (non-zero) partitions: 0 with the job's own window, the rest with older ones.
            let (f, c) = (lv.first[p] as usize, lv.count[p] as usize);
            if f == 0 && c > 0 {
                let km1 = self.km + 1;
                let (cur_re, cur_im, cur_nz) = (&self.cur_re, &self.cur_im, &self.cur_nz);
                let at = |i: usize| (i != NONE && cur_nz[i]).then(|| (&cur_re[i * km1..i * km1 + bins], &cur_im[i * km1..i * km1 + bins]));
                let ho = lv.off[p];
                if pair_mac(pr, pi, at(i), at(i2).map(|(r, m)| (r, m, neg)), &self.zero[..bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]) {
                    macs += 1;
                }
            }
            let lane = &self.small;
            for j in f.max(1)..f + c {
                let sl = self.job_slot[j];
                let tag = jt - (j * b) as u64;
                // The spectrum of an input's window in that slot, if it is there and carries signal.
                let at = |i: usize| {
                    (i != NONE && lane.tag[i * lane.mp + sl] == tag && lane.nz[i * lane.mp + sl]).then(|| {
                        let xo = i * lane.stride + sl * bins;
                        (&lane.re[xo..xo + bins], &lane.im[xo..xo + bins])
                    })
                };
                let ho = lv.off[p] + (j - f) * bins;
                if pair_mac(pr, pi, at(i), at(i2).map(|(r, m)| (r, m, neg)), &self.zero[..bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]) {
                    macs += 1;
                }
            }
            if macs > 0 {
                self.pre_nz[o] = true;
            }
            self.work += macs as f32 * work_mac(b);
        } else {
            let o = u - ni - np;
            debug_assert!(o < no);
            let off = ((self.emit ^ 1) * no + o) * self.bm;
            if self.pre_nz[o] {
                let po = o * (self.km + 1);
                self.fft.inverse(lv, &self.pre_re[po..po + bins], &self.pre_im[po..po + bins]);
                self.fifo[off..off + b].copy_from_slice(&self.fft.time[wn - b..wn]);
                self.work += work_fft(b);
            } else {
                self.fifo[off..off + b].iter_mut().for_each(|x| *x = 0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fused::{GRAN, GWORDS};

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

    type Pairs = Vec<(usize, usize, Vec<f32>)>;

    fn fir_of(pairs: &Pairs, timing: Timing, b_max: usize, small_b: usize) -> Fir {
        Fir::new(pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect(), timing, b_max, small_b).unwrap()
    }

    /// `fir_of` with lanes for `lane_taps` taps (`Fir::new_lanes`; 0: `Fir::new`).
    fn fir_lanes(pairs: &Pairs, timing: Timing, b_max: usize, small_b: usize, lane_taps: usize) -> Fir {
        Fir::new_lanes(pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect(), timing, b_max, small_b, lane_taps).unwrap()
    }

    /// One design run beside the input: prepared from call `start` (beside
    /// `donor` if given) until ready, then rendered. Records its outputs and
    /// the work of every call.
    struct Run {
        fir: Fir,
        st: State,
        start: usize,
        rendering: bool,
        from: Option<usize>,
        y: Vec<Vec<f32>>,
        work: Vec<(usize, f32)>,
    }

    impl Run {
        #[allow(clippy::too_many_arguments)]
        fn new(pairs: &Pairs, timing: Timing, b_max: usize, small_b: usize, lane_taps: usize, n_out: usize, total: usize, start: usize) -> Run {
            let fir = fir_lanes(pairs, timing, b_max, small_b, lane_taps);
            let st = State::new(&fir);
            Run { fir, st, start, rendering: false, from: None, y: vec![vec![0.0f32; total]; n_out], work: Vec::new() }
        }

        /// One call at `pos` (absolute `now`); `prep_first`: prepare from the start (no unprepared start).
        #[allow(clippy::too_many_arguments)]
        fn call(&mut self, ins: &[*const f32], bits: &[Bits], hist: &History, pos: usize, n: usize, now: u64, donor: Option<&State>, prepare: bool) {
            if pos < self.start {
                return;
            }
            if !self.rendering && (!prepare || self.st.is_ready()) {
                self.rendering = true;
                self.from = Some(pos);
            }
            if self.rendering {
                let outs: Vec<*mut f32> = self.y.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                unsafe { self.st.render(&self.fir, ins, &outs, n, &Silence { bits, g0: 0 }, hist, 0, now, n, donor) };
            } else {
                self.st.prepare(&self.fir, hist, n, 0, now, donor);
            }
            self.work.push((n, self.st.work));
        }
    }

    /// Feeds the calls to one design (from `start`, prepared if `prepare`).
    #[allow(clippy::too_many_arguments)]
    fn run(pairs: &Pairs, timing: Timing, b_max: usize, small_b: usize, calls: &[usize], x: &[Vec<f32>], n_out: usize, start: usize, prepare: bool) -> Run {
        run_bits(pairs, timing, b_max, small_b, 0, calls, x, n_out, start, prepare, false)
    }

    /// The input pass's history write (`push_scan`) for one call: each input's
    /// granule bits, or all ones with `conservative`.
    fn push(hist: &mut History, x: &[Vec<f32>], pos: usize, n: usize, conservative: bool) -> Vec<Bits> {
        let mut bits = vec![[0u64; GWORDS]; x.len()];
        for (c, v) in x.iter().enumerate() {
            hist.push_scan(c, &v[pos..pos + n], &mut bits[c]);
            if conservative {
                bits[c] = [u64::MAX; GWORDS];
            }
        }
        hist.advance(n);
        bits
    }

    /// `run` with the granule bits all ones (`conservative`): every segment
    /// counts as possibly busy.
    #[allow(clippy::too_many_arguments)]
    fn run_bits(
        pairs: &Pairs,
        timing: Timing,
        b_max: usize,
        small_b: usize,
        lane_taps: usize,
        calls: &[usize],
        x: &[Vec<f32>],
        n_out: usize,
        start: usize,
        prepare: bool,
        conservative: bool,
    ) -> Run {
        let total: usize = calls.iter().sum();
        let mut r = Run::new(pairs, timing, b_max, small_b, lane_taps, n_out, total, start);
        let mut hist = History::new(x.len());
        let mut pos = 0;
        for &n in calls {
            let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
            let bits = push(&mut hist, x, pos, n, conservative);
            r.call(&ins, &bits, &hist, pos, n, CLOCK_START + pos as u64, None, prepare);
            pos += n;
        }
        assert!(r.rendering, "never rendered");
        r
    }

    fn direct(pairs: &Pairs, x: &[Vec<f32>], n_out: usize, total: usize, delay: usize) -> Vec<Vec<f64>> {
        let mut y = vec![vec![0.0f64; total]; n_out];
        for (i, o, h) in pairs {
            for t in delay..total {
                let tt = t - delay;
                let mut s = 0.0f64;
                for (k, &hk) in h.iter().enumerate() {
                    if k > tt {
                        break;
                    }
                    s += hk as f64 * x[*i][tt - k] as f64;
                }
                y[*o][t] += s;
            }
        }
        y
    }

    fn check(got: &[Vec<f32>], want: &[Vec<f64>], from: usize, what: &str) {
        let mut worst = 0.0f64;
        for (g, w) in got.iter().zip(want) {
            for t in from..g.len() {
                worst = worst.max((g[t] as f64 - w[t]).abs());
            }
        }
        assert!(worst < 2e-4, "{what}: max error {worst}");
    }

    fn setup(seed: u64, n_in: usize, n_out: usize, max_taps: usize, total: usize) -> (Pairs, Vec<Vec<f32>>) {
        let mut r = Rng(seed);
        let mut pairs = Vec::new();
        for o in 0..n_out {
            for i in 0..n_in {
                if r.below(3) != 0 {
                    let len = 1 + r.below(max_taps);
                    pairs.push((i, o, (0..len).map(|_| r.next() * 0.1).collect()));
                }
            }
        }
        if pairs.is_empty() {
            pairs.push((0, 0, vec![1.0]));
        }
        let mut x: Vec<Vec<f32>> = (0..n_in).map(|_| (0..total + 8192).map(|_| r.next()).collect()).collect();
        // A silent stretch on input 0 and a fully silent input.
        for v in &mut x[0][3000..6000] {
            *v = 0.0;
        }
        if n_in > 2 {
            x[2].iter_mut().for_each(|v| *v = 0.0);
        }
        (pairs, x)
    }


    /// `pairs` with `zeros` leading zeros on every filter into output `out`.
    fn pad(pairs: &Pairs, out: usize, zeros: usize) -> Pairs {
        pairs
            .iter()
            .map(|(i, o, h)| {
                let mut t = if *o == out { vec![0.0f32; zeros] } else { Vec::new() };
                t.extend_from_slice(h);
                (*i, *o, t)
            })
            .collect()
    }

    /// Once `map_code` has run, every read-only page of the object holding
    /// the plugin's code (the test binary here, the plugin's .so in PipeWire)
    /// and of libm is mapped: no first run of a precompiled variant, or of a
    /// libm function, maps a page on the audio thread.
    #[test]
    fn map_code_maps_the_plugins_code_and_libm() {
        map_code();
        let me = map_code as fn() as usize;
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        // Each mapping: its header line, then its fields.
        let mut maps: Vec<(usize, usize, String, String, Vec<(String, usize)>)> = Vec::new();
        for line in smaps.lines() {
            let mut f = line.split_whitespace();
            let first = f.next().unwrap_or("");
            if let Some((a, b)) = first.split_once('-').filter(|(a, _)| a.chars().all(|c| c.is_ascii_hexdigit()) && !a.is_empty()) {
                let perms = f.next().unwrap_or("").to_string();
                let path = f.skip(3).collect::<Vec<_>>().join(" ");
                maps.push((usize::from_str_radix(a, 16).unwrap(), usize::from_str_radix(b, 16).unwrap(), perms, path, Vec::new()));
            } else if let (Some(m), Some(k)) = (maps.last_mut(), first.strip_suffix(':')) {
                if let Some(v) = f.next().and_then(|v| v.parse().ok()) {
                    m.4.push((k.to_string(), v));
                }
            }
        }
        let field = |m: &(usize, usize, String, String, Vec<(String, usize)>), k: &str| m.4.iter().find(|e| e.0 == k).map_or(0, |e| e.1);
        let own = maps.iter().find(|m| m.0 <= me && me < m.1).map(|m| m.3.clone()).expect("the mapping of the plugin's code");
        let mut checked = (0, 0);
        for m in &maps {
            let libm = m.3.rsplit('/').next().is_some_and(|f| f.starts_with("libm.so"));
            // Read-only pages from the file (not the copies made for relocations).
            if (m.3 != own && !libm) || m.2.contains('w') || field(m, "Anonymous") != 0 {
                continue;
            }
            let (size, rss) = (field(m, "Size"), field(m, "Rss"));
            assert_eq!(rss, size, "{} ({}): {rss} of {size} kB mapped", m.3, m.2);
            if libm { checked.1 += 1 } else { checked.0 += 1 }
        }
        assert!(checked.0 >= 2 && checked.1 >= 2, "mappings checked (the plugin's, libm's): {checked:?}");
    }

    /// Every page a buffer spans is resident after `prefault`, also when the
    /// buffer starts within a page and is a whole number of pages long (the
    /// allocator's header puts large buffers 16 bytes into their first page,
    /// so the last 16 bytes fall on one more page). Fresh pages (an anonymous
    /// mapping, 4 KB pages) are only resident once touched.
    #[test]
    fn prefault_touches_every_page_the_buffer_spans() {
        unsafe extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
            fn munmap(addr: *mut u8, len: usize) -> i32;
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            fn mincore(addr: *mut u8, len: usize, vec: *mut u8) -> i32;
        }
        const PAGE: usize = 4096;
        let len = 40 * PAGE;
        // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS; MADV_NOHUGEPAGE.
        let base = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x22, -1, 0) };
        assert!(!base.is_null() && base as isize != -1, "mmap");
        assert_eq!(unsafe { madvise(base.cast(), len, 15) }, 0, "madvise");
        for (offset, floats) in [(16usize, 35 * 1024usize), (16, 1), (4080, 2), (0, 8 * 1024)] {
            let start = unsafe { base.add(PAGE + offset) };
            let v = unsafe { std::slice::from_raw_parts_mut(start as *mut f32, floats) };
            prefault(v);
            let pages = (offset + floats * 4).div_ceil(PAGE);
            let mut resident = vec![0u8; pages];
            assert_eq!(unsafe { mincore(base.add(PAGE), pages * PAGE, resident.as_mut_ptr()) }, 0, "mincore");
            let missing: Vec<usize> = (0..pages).filter(|&k| resident[k] & 1 == 0).collect();
            assert!(missing.is_empty(), "{floats} floats from {offset} bytes into a page: pages {missing:?} of {pages} not touched");
            // Fresh pages for the next case.
            assert_eq!(unsafe { madvise(base.cast(), len, 4) }, 0, "MADV_DONTNEED");
        }
        unsafe { munmap(base, len) };
    }

    /// One curve on several channels (the GraphicEQ's `eq_all`): pairs with
    /// the same taps store their spectra once, each pair reading exactly the
    /// spectra a filter set of it alone holds (so it renders the same), and
    /// the output is exact through block size changes.
    #[test]
    fn identical_pairs_share_their_spectra() {
        let mut r = Rng(21);
        let h: Vec<f32> = (0..2900).map(|_| r.next() * 0.1).collect();
        let g: Vec<f32> = (0..700).map(|_| r.next() * 0.1).collect();
        let pairs: Pairs = vec![(0, 0, h.clone()), (1, 1, h.clone()), (2, 2, g), (3, 3, h)];
        let all = fir_lanes(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS);
        let alone: Vec<Fir> = pairs.iter().map(|(_, _, t)| fir_lanes(&vec![(0, 0, t.clone())], Timing::ZeroLatency, 1024, 64, MAX_TAPS)).collect();
        assert_eq!(all.spectra_floats(), alone[0].spectra_floats() + alone[2].spectra_floats(), "each distinct filter stored once");
        for (l, lv) in all.levels.iter().enumerate() {
            let bins = lv.bins();
            let span = |v: &[f32], o: usize, c: u32| v[o..o + c as usize * bins].iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
            for (p, a) in alone.iter().map(|f| &f.levels[l]).enumerate() {
                assert_eq!((lv.first[p], lv.count[p]), (a.first[0], a.count[0]), "level {l}, pair {p}: partitions");
                assert_eq!(span(&lv.hre, lv.off[p], lv.count[p]), span(&a.hre, a.off[0], a.count[0]), "level {l}, pair {p}: real parts");
                assert_eq!(span(&lv.him, lv.off[p], lv.count[p]), span(&a.him, a.off[0], a.count[0]), "level {l}, pair {p}: imaginary parts");
            }
        }
        let total = 30000;
        let x: Vec<Vec<f32>> = (0..4).map(|_| (0..total + 8192).map(|_| r.next()).collect()).collect();
        let calls: Vec<usize> = [64usize; 40].into_iter().chain([1024; 12]).chain([256; 20]).chain([1000, 37, 4097]).chain([64; 30]).chain(std::iter::repeat_n(1024, 7)).collect();
        let total: usize = calls.iter().sum();
        let run = run_bits(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS, &calls, &x, 4, 0, false, false);
        check(&run.y, &direct(&pairs, &x, 4, total, 0), 0, "shared spectra");
    }

    /// A ring of any length the lanes' reach fits (a GraphicEQ's: the longest
    /// filter, three blocks of 1024 and a push of 1024; not a power of two)
    /// renders bit for bit as the instance's ring, through block size
    /// changes, wrapping many times.
    #[test]
    fn a_reset_state_renders_as_a_new_one() {
        for timing in [Timing::ZeroLatency, Timing::Fixed(256)] {
            let (pairs, x) = setup(21, 3, 2, 700, 9000);
            let (_, other) = setup(22, 3, 2, 700, 9000);
            let calls = [64usize, 100, 512, 33, 1024, 700, 2048, 77];
            let a = run(&pairs, timing, 1024, 64, &calls, &x, 2, 0, false);
            // Renders other input first (every lane, window and spectrum
            // dirty), then resets and renders A's input from the start.
            let mut b = run(&pairs, timing, 1024, 64, &calls, &other, 2, 0, false);
            b.st.reset(&b.fir);
            let total: usize = calls.iter().sum();
            (b.y, b.rendering, b.from) = (vec![vec![0.0; total]; 2], false, None);
            let mut hist = History::new(x.len());
            let mut pos = 0;
            for &n in &calls {
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let bits = push(&mut hist, &x, pos, n, false);
                b.call(&ins, &bits, &hist, pos, n, CLOCK_START + pos as u64, None, false);
                pos += n;
            }
            for (ya, yb) in a.y.iter().zip(&b.y) {
                assert!(ya.iter().zip(yb).all(|(p, q)| p.to_bits() == q.to_bits()), "{timing:?}: a reset state renders differently");
            }
        }
    }

    #[test]
    fn a_shorter_history_ring_renders_the_same() {
        const SHORT: usize = MAX_TAPS + 4 * 1024;
        fn drive<const R: usize>(fir: &Fir, x: &[Vec<f32>], calls: &[usize], n_out: usize) -> (Vec<Vec<u32>>, Vec<usize>) {
            let total: usize = calls.iter().sum();
            let mut st = State::new(fir);
            let mut hist = History::<R>::new(x.len());
            let mut y = vec![vec![0.0f32; total]; n_out];
            let (mut pos, mut blocks) = (0, Vec::new());
            for &n in calls {
                let mut bits = vec![[0u64; GWORDS]; x.len()];
                for (c, v) in x.iter().enumerate() {
                    hist.push_scan(c, &v[pos..pos + n], &mut bits[c]);
                }
                hist.advance(n);
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let outs: Vec<*mut f32> = y.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                unsafe { st.render(fir, &ins, &outs, n, &Silence { bits: &bits, g0: 0 }, &hist, 0, CLOCK_START + pos as u64, n, None) };
                if blocks.last() != Some(&st.playing_b()) {
                    blocks.push(st.playing_b());
                }
                pos += n;
            }
            (y.iter().map(|c| c.iter().map(|v| v.to_bits()).collect()).collect(), blocks)
        }
        let (pairs, x) = setup(31, 3, 3, MAX_TAPS, 130000);
        let fir = fir_lanes(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS);
        let mut r = Rng(5);
        let sizes = [64usize, 1024, 256, 1000, 37, 513, 128, 700];
        let mut calls = Vec::new();
        while calls.iter().sum::<usize>() < 120000 {
            let n = sizes[r.below(sizes.len())];
            calls.extend(std::iter::repeat_n(n, 1 + r.below(40)));
        }
        let ((long, blocks), (short, _)) = (drive::<RING>(&fir, &x, &calls, 3), drive::<SHORT>(&fir, &x, &calls, 3));
        assert!(blocks.len() >= 6 && [64, 512, 1024].iter().all(|b| blocks.contains(b)), "block sizes played: {blocks:?}");
        assert!(long.iter().all(|c| c.iter().filter(|&&v| f32::from_bits(v) != 0.0).count() > 100000), "every output carries signal");
        assert!(long == short, "the same bits");
    }

    /// Lanes for the engine's longest filter (the GraphicEQ's layout): the
    /// filters' own spectra stay as they were, the output exact; once both
    /// play the call's block it is bit for bit the same (longer lanes take
    /// longer to fill when the block grows: in calls of 1024 from the start
    /// the plain state plays 1024 a call earlier).
    #[test]
    fn lanes_for_a_longer_filter_leave_the_output_as_it_was() {
        let (pairs, x) = setup(11, 3, 2, 700, 9000);
        let (a, b) = (fir_of(&pairs, Timing::ZeroLatency, 1024, 64), fir_lanes(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS));
        assert_eq!(a.spectra_floats(), b.spectra_floats(), "only the filters' own partitions are stored");
        assert_eq!(b.blocks(), vec![64, 128, 256, 512, 1024]);
        assert_eq!(b.lane_parts(), vec![288, 144, 72, 36, 18], "18432 taps in blocks of 64 .. 1024");
        assert!(a.lane_parts()[0] <= 11, "the plain lanes follow the filters (at most 700 taps: 11 blocks of 64)");
        let sets: [&[usize]; 3] = [&[1, 7, 64, 100, 1024, 1024, 37, 2048], &[513, 1024, 3000, 64, 1024, 1024], &[1024; 8]];
        for calls in sets {
            let plain = run_bits(&pairs, Timing::ZeroLatency, 1024, 64, 0, calls, &x, 2, 0, false, false);
            let long = run_bits(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS, calls, &x, 2, 0, false, false);
            let total: usize = calls.iter().sum();
            check(&long.y, &direct(&pairs, &x, 2, total, 0), 0, &format!("lanes for {MAX_TAPS} taps, calls {calls:?}"));
            for (o, (p, q)) in plain.y.iter().zip(&long.y).enumerate() {
                let k = (total - 2048..total).find(|&k| p[k].to_bits() != q[k].to_bits());
                assert!(k.is_none(), "calls {calls:?}, output {o}: both on the call's block, yet sample {k:?} differs");
            }
        }
    }

    /// A state can take another filter only with the same timing, channels,
    /// block sizes and lane lengths.
    #[test]
    fn same_layout_needs_the_channels_blocks_and_lanes() {
        let filt = |len: usize| (0..len).map(|k| ((k * 7 % 13) as f32 - 6.0) * 0.01).collect::<Vec<f32>>();
        let two = |len: usize| -> Pairs { vec![(0, 0, filt(len)), (1, 1, filt(len))] };
        let lanes = |p: &Pairs, small: usize| fir_lanes(p, Timing::ZeroLatency, 1024, small, MAX_TAPS);
        assert!(lanes(&two(300), 64).same_layout(&lanes(&two(5000), 64)), "other taps: the same layout");
        let other: Pairs = vec![(0, 0, filt(300)), (2, 2, filt(300))];
        assert!(!lanes(&two(300), 64).same_layout(&lanes(&other, 64)), "other channels");
        assert!(!lanes(&two(300), 64).same_layout(&lanes(&two(300), 32)), "another smallest block");
        assert!(!fir_of(&two(300), Timing::ZeroLatency, 1024, 64).same_layout(&fir_of(&two(5000), Timing::ZeroLatency, 1024, 64)), "plain lanes follow the length");
        assert!(!lanes(&two(300), 64).same_layout(&fir_lanes(&two(300), Timing::Fixed(256), 256, 256, MAX_TAPS)), "another timing");
    }

    /// One state renders two filters of one layout (the GraphicEQ's edit):
    /// each output is what a state of its own would give, bit for bit, the
    /// pair started within a block and running through changes of block size
    /// (drops to the small lane and rises back, odd call sizes), at smallest
    /// blocks of 64 and 128; after `switch_to_second` (within a block) the
    /// second filter plays on alone. (The final review's version: the first
    /// one never left the 64 block.)
    #[test]
    fn one_state_renders_two_filters_as_two_states_would() {
        let mut r = Rng(77);
        let shape = [(0usize, 0usize), (1, 1), (2, 0), (1, 0)];
        let mut taps = |max: usize| -> Pairs { shape.iter().map(|&(i, o)| (i, o, (0..1 + r.below(max)).map(|_| r.next() * 0.1).collect())).collect() };
        let (pa, pb) = (taps(1500), taps(9000));
        for small in [64usize, 128] {
            let (fa, fb) = (fir_lanes(&pa, Timing::ZeroLatency, 1024, small, MAX_TAPS), fir_lanes(&pb, Timing::ZeroLatency, 1024, small, MAX_TAPS));
            assert!(fa.same_layout(&fb));
            // Enough calls of 1024 to reach the 1024 block, then the pair from within a block.
            let mut before: Vec<usize> = vec![1024; 40];
            before.push(333);
            let mut during: Vec<usize> = vec![256; 30];
            during.extend([1024; 40]);
            during.extend([100, 7, 1000, 1024, 1024]);
            during.extend([700; 30]);
            during.extend([1024; 30]);
            during.push(613);
            let after: Vec<usize> = [1024usize; 20].iter().copied().chain([64, 1024, 1024, 513, 1024]).collect();
            let calls: Vec<usize> = before.iter().chain(&during).chain(&after).copied().collect();
            let total: usize = calls.iter().sum();
            let x: Vec<Vec<f32>> = (0..3).map(|_| (0..total + 8192).map(|_| r.next()).collect()).collect();
            let (mut pair, mut lone_a, mut lone_b) = (State::new_pair(&fa), State::new(&fa), State::new(&fb));
            let mut hist = History::new(3);
            let mut y = vec![vec![0.0f32; total]; 2];
            let mut y2 = vec![vec![0.0f32; total]; 2];
            let mut ya = vec![vec![0.0f32; total]; 2];
            let mut yb = vec![vec![0.0f32; total]; 2];
            let (mut pos, pair_from, pair_to) = (0, before.iter().sum::<usize>(), before.iter().chain(&during).sum::<usize>());
            assert!(!pair_from.is_multiple_of(64) && !pair_to.is_multiple_of(64), "the pair starts and the switch falls within a block");
            let mut changes = 0;
            for &n in &calls {
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let bits = push(&mut hist, &x, pos, n, false);
                let silence = Silence { bits: &bits, g0: 0 };
                let at = |v: &mut Vec<Vec<f32>>| -> Vec<*mut f32> { v.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect() };
                let now = CLOCK_START + pos as u64;
                let b0 = pair.playing_b();
                unsafe {
                    lone_a.render(&fa, &ins, &at(&mut ya), n, &silence, &hist, 0, now, n, None);
                    lone_b.render(&fb, &ins, &at(&mut yb), n, &silence, &hist, 0, now, n, None);
                    if pos < pair_from {
                        pair.render(&fa, &ins, &at(&mut y), n, &silence, &hist, 0, now, n, None);
                    } else if pos < pair_to {
                        pair.render_pair(&fa, &at(&mut y), &fb, &at(&mut y2), &ins, n, &silence, &hist, 0, now, n);
                    } else {
                        if pos == pair_to {
                            pair.switch_to_second();
                        }
                        pair.render(&fb, &ins, &at(&mut y2), n, &silence, &hist, 0, now, n, None);
                    }
                }
                if pos >= pair_from && pos < pair_to && pair.playing_b() != b0 {
                    changes += 1;
                }
                pos += n;
            }
            assert!(changes >= 2, "smallest block {small}: the block size changed {changes} times during the pair");
            for o in 0..2 {
                let k = (0..pair_to).find(|&k| y[o][k].to_bits() != ya[o][k].to_bits());
                assert!(k.is_none(), "smallest block {small}, output {o}: the first filter differs from its own state's at sample {k:?}");
                let k = (pair_from..total).find(|&k| y2[o][k].to_bits() != yb[o][k].to_bits());
                assert!(k.is_none(), "smallest block {small}, output {o}: the second filter differs from its own state's at sample {k:?}");
            }
            assert_eq!(pair.playing_b(), lone_b.playing_b(), "the shared state plays the blocks a state of its own would");
        }
    }

    /// Filters with leading zeros (a speaker's delay): exact from the start,
    /// prepared from the history, and through the fixed-latency pipeline,
    /// long after a prepared design took over (the zeros make it read windows
    /// that were younger than its first partition at the takeover).
    #[test]
    fn leading_zero_filters_match_direct_convolution() {
        let calls: Vec<usize> = [1024, 1024, 512, 512, 1000, 37, 1, 2048, 2048, 64, 64, 64, 256, 256, 1024, 777, 1024, 1024, 1024].into();
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(5, 4, 3, 700, total);
        let pairs = pad(&pairs, 0, 1500);
        for (timing, start, prepare) in
            [(Timing::ZeroLatency, 0, false), (Timing::ZeroLatency, 4000, true), (Timing::Fixed(256), 0, false), (Timing::Fixed(256), 4000, true)]
        {
            let got = run(&pairs, timing, 1024, 128, &calls, &x, 3, start, prepare);
            let delay = if let Timing::Fixed(b) = timing { 2 * b } else { 0 };
            let want = direct(&pairs, &x, 3, total, delay);
            check(&got.y, &want, got.from.unwrap(), &format!("{timing:?} from {start}"));
        }
    }

    #[test]
    fn padded_pairs_store_only_nonzero_partitions() {
        let (pairs, _) = setup(6, 3, 2, 700, 1);
        let padded = pad(&pairs, 0, 4096); // a multiple of every block size up to MAX_B
        assert_eq!(
            fir_of(&padded, Timing::ZeroLatency, 1024, 128).spectra_floats(),
            fir_of(&pairs, Timing::ZeroLatency, 1024, 128).spectra_floats()
        );
        // No spectra for block sizes below the small lane's (32 and 64 here).
        assert!(fir_of(&pairs, Timing::ZeroLatency, 1024, 128).spectra_floats() < fir_of(&pairs, Timing::ZeroLatency, 1024, 32).spectra_floats());
    }

    #[test]
    fn all_zero_filter_is_silent() {
        let calls = vec![128usize; 40];
        let total: usize = calls.iter().sum();
        let (_, x) = setup(3, 2, 1, 1, total);
        for pairs in [vec![(0usize, 0usize, vec![0.0f32; 300])], vec![(0, 0, vec![0.0; 300]), (1, 1, vec![0.5, 0.25])]] {
            for timing in [Timing::ZeroLatency, Timing::Fixed(64)] {
                let got = run(&pairs, timing, 1024, 128, &calls, &x, 2, 0, false);
                let delay = if let Timing::Fixed(b) = timing { 2 * b } else { 0 };
                check(&got.y, &direct(&pairs, &x, 2, total, delay), 0, "all-zero filter");
            }
        }
    }

    /// A filter with leading zeros reads older windows: preparation must fill
    /// every slot back to them (exact from the takeover on, long after it),
    /// which takes more calls but no more work in any one call.
    #[test]
    fn preparation_with_leading_zeros_is_bounded_per_call() {
        let calls = vec![128usize; 400];
        let total: usize = calls.iter().sum();
        let (_, x) = setup(7, 2, 1, 1, total); // input 1 carries signal throughout
        let pairs: Pairs = vec![(1, 0, vec![0.1; 600]), (1, 1, vec![0.1; 600])];
        let prep = |p: &Pairs| -> (usize, f32) {
            let r = run(p, Timing::ZeroLatency, 1024, 128, &calls, &x, 2, 6400, true);
            check(&r.y, &direct(p, &x, 2, total, 0), r.from.unwrap(), "prepared with leading zeros");
            // `work` has one (call length, that call's work) entry per call from 6400; the calls before `from` prepared.
            let n = (r.from.unwrap() - 6400) / 128;
            (n, r.work.iter().take(n).map(|(_, w)| *w).fold(0.0, f32::max))
        };
        let ((n_plain, max_plain), (n_padded, max_padded)) = (prep(&pairs), prep(&pad(&pairs, 1, 3000)));
        assert!(max_padded <= 1.05 * max_plain, "a preparation call's work: {max_padded} vs {max_plain}");
        assert!(n_padded > n_plain, "preparation calls: {n_padded} vs {n_plain}");
    }

    #[test]
    fn matches_direct_convolution_for_any_call_lengths() {
        let calls: Vec<usize> = [1024, 1024, 1024, 512, 512, 512, 1000, 37, 1, 2048, 2048, 64, 64, 64, 256, 256, 256, 1024, 1024, 777, 1024]
            .into_iter()
            .collect();
        let total: usize = calls.iter().sum();
        for small_b in [32, 128] {
            for seed in 1..4 {
                let (pairs, x) = setup(seed, 4, 3, 700, total);
                let got = run(&pairs, Timing::ZeroLatency, 1024, small_b, &calls, &x, 3, 0, false);
                let want = direct(&pairs, &x, 3, total, 0);
                check(&got.y, &want, 0, &format!("zero latency, small lane {small_b}, seed {seed}"));
            }
        }
    }

    /// Silent stretches aligned to granules and not (a lone sample, a gap
    /// shorter than a granule, one starting mid-granule): segments the
    /// granule bits mark silent are skipped without copying, and the output
    /// stays exact. All-ones bits (every segment possibly busy) give the same.
    #[test]
    fn silent_gaps_skip_segments_and_stay_exact() {
        let calls: Vec<usize> = [1024, 37, 1, 2048, 64, 64, 256, 1000, 1024, 32, 33, 512, 1024].into_iter().collect();
        let total: usize = calls.iter().sum();
        for small_b in [32, 128] {
            let (pairs, mut x) = setup(7, 4, 3, 700, total);
            // Input 1: an aligned gap, a gap inside one granule, a lone sample in a silent stretch.
            x[1][6400..9600].iter_mut().for_each(|v| *v = 0.0);
            x[1][1000..1020].iter_mut().for_each(|v| *v = 0.0);
            x[1][2000..2900].iter_mut().for_each(|v| *v = 0.0);
            x[1][2450] = 0.75;
            // Input 3: silent but for every third granule.
            for (k, v) in x[3].iter_mut().enumerate() {
                if !(k / GRAN).is_multiple_of(3) {
                    *v = 0.0;
                }
            }
            let want = direct(&pairs, &x, 3, total, 0);
            let exact = run_bits(&pairs, Timing::ZeroLatency, 1024, small_b, 0, &calls, &x, 3, 0, false, false);
            check(&exact.y, &want, 0, &format!("granule bits, small lane {small_b}"));
            let all = run_bits(&pairs, Timing::ZeroLatency, 1024, small_b, 0, &calls, &x, 3, 0, false, true);
            check(&all.y, &want, 0, &format!("all-ones bits, small lane {small_b}"));
            for (a, b) in exact.y.iter().zip(&all.y) {
                assert!(a.iter().zip(b).all(|(p, q)| p == q), "all-ones bits changed the output");
            }
            let (w_exact, w_all): (f32, f32) = (exact.work.iter().map(|w| w.1).sum(), all.work.iter().map(|w| w.1).sum());
            assert!(w_exact < w_all, "silent segments cost transforms: {w_exact} vs {w_all}");
        }
    }

    /// Every change of block size, up or down, is exact and costs no call
    /// more than a bounded multiple of what a steady call of its length costs:
    /// a drop switches to the small lane at once, a rise fills a lane a slice
    /// per call. (The old engine rebuilt a whole lane in one call.)
    #[test]
    fn block_size_changes_have_bounded_work() {
        let mut calls = Vec::new();
        for (n, k) in [(128usize, 40usize), (1024, 30), (128, 40), (256, 30), (1024, 20), (128, 30), (512, 20), (128, 20)] {
            calls.extend(std::iter::repeat_n(n, k));
        }
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(11, 6, 2, 2003, total);
        let got = run(&pairs, Timing::ZeroLatency, 1024, 128, &calls, &x, 2, 0, false);
        check(&got.y, &direct(&pairs, &x, 2, total, 0), 0, "192 kHz-like filters through block-size changes");
        // Steady cost per call length: the median of its calls.
        let mut worst = 0.0f32;
        for n in [128usize, 256, 512, 1024] {
            let mut w: Vec<f32> = got.work.iter().filter(|(m, _)| *m == n).map(|(_, w)| *w).collect();
            w.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = w[w.len() / 2];
            let ratio = w[w.len() - 1] / median;
            worst = worst.max(ratio);
            assert!(ratio < 3.0, "calls of {n}: max work {:.0} = {ratio:.2} x the median", w[w.len() - 1]);
        }
        // Per sample, no call costs more than a steady call of the smallest
        // quantum, the most expensive steady case (the one measured against the
        // real-time budget), plus the preparation allowance.
        let mut w128: Vec<f32> = got.work.iter().filter(|(m, _)| *m == 128).map(|(_, w)| *w / 128.0).collect();
        w128.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let steady = w128[w128.len() / 2];
        let per_sample = got.work.iter().map(|(n, w)| *w / *n as f32).fold(0.0f32, f32::max) / steady;
        assert!(per_sample < 1.5, "a call costs {per_sample:.2} x a steady 128-sample call per sample");
        eprintln!("block-size changes: worst call {worst:.2} x a steady call of its length, {per_sample:.2} x a steady 128-sample call per sample");
    }

    #[test]
    fn growing_block_size_after_a_multi_partition_one() {
        // 512 -> 1024 with 700-tap filters: 2 partitions, then 1.
        let calls = vec![512usize, 512, 512, 1024, 1024, 1024, 1024];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(1, 4, 3, 700, total);
        let got = run(&pairs, Timing::ZeroLatency, 1024, 32, &calls, &x, 3, 0, false);
        check(&got.y, &direct(&pairs, &x, 3, total, 0), 0, "512 -> 1024");
    }

    #[test]
    fn long_filters_with_small_blocks() {
        let calls = vec![32usize; 400];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(9, 2, 2, 1500, total);
        let got = run(&pairs, Timing::ZeroLatency, 2048, 32, &calls, &x, 2, 0, false);
        check(&got.y, &direct(&pairs, &x, 2, total, 0), 0, "B=32, 47 partitions");
    }

    #[test]
    fn the_block_of_a_fixed_call() {
        // The call in the fewest whole blocks of at most CALL_MAX_B, when
        // one is at least MIN_B; none for any other call (powers of two then).
        for (call, want) in [
            (768, Some(768)),
            (192, Some(192)),
            (384, Some(384)),
            (1024, Some(1024)),
            (1536, Some(768)),
            (2048, Some(1024)),
            (3072, Some(1024)),
            (6144, Some(1024)),
            (4096, Some(1024)),
            (64, Some(64)),
            (96, Some(96)),
            (1920, Some(960)),
            (3840, Some(960)),
            (960, Some(960)),
            (896, Some(896)),
            (882, Some(882)),
            (1764, Some(882)),
            (100, Some(100)),
            (441, Some(441)),
            (177, Some(177)),
            (4097, Some(241)),
            (1031, None),
            (2053, None),
            (31, None),
            (32, Some(32)),
            (48, Some(48)),
            (24, None),
            (0, None),
        ] {
            assert_eq!(call_block(call), want, "call of {call}");
        }
    }

    #[test]
    fn the_transform_of_a_block() {
        // Twice the block for every power of two and three times one (the
        // block sizes a PipeWire host has): nothing changes for those.
        for k in 5..=11 {
            assert_eq!(transform_len(1 << k), 2 << k);
        }
        for k in 4..=9 {
            assert_eq!(transform_len(3 << k), 6 << k);
        }
        // Any other block: the next power of two or three times one.
        for (b, want) in [(960, 2048), (896, 2048), (882, 2048), (1920, 4096), (441, 1024), (480, 1024), (240, 512), (100, 256), (177, 384), (600, 1536), (1100, 3072), (33, 96)] {
            assert_eq!(transform_len(b), want, "block of {b}");
            assert!(want >= 2 * b);
        }
    }

    /// A host with a fixed call (`Fir::new_for`): one block size, the call
    /// (not a power of two), exact; whole calls read their windows from the
    /// history and render what the windows kept up render, value for value;
    /// calls of other lengths in between stay exact.
    #[test]
    fn a_fixed_call_is_one_block_and_exact() {
        let mk = |pairs: &Pairs| pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect::<Vec<Pair>>();
        for (call, taps, calls) in [
            (768usize, 2003usize, vec![768usize; 14]),
            (192, 700, [vec![192; 12], vec![100, 92, 50, 334, 192], vec![192; 12]].concat()),
            (1536, 1500, vec![3072, 3072, 1536, 3072]),
            (2048, 2500, vec![2048, 4096, 2048, 1000, 1048, 2048]),
            // A transform longer than twice the block (zeros after the window).
            (960, 2003, [vec![960; 8], vec![500, 460, 77, 1843, 960], vec![960; 6]].concat()),
            (960, 600, vec![960; 12]),
            (896, 1500, vec![896; 12]),
            (882, 2003, [vec![882; 6], vec![1, 881, 441, 441], vec![882; 6]].concat()),
            (441, 900, [vec![441; 10], vec![882, 882, 300, 141], vec![441; 10]].concat()),
            (1920, 2500, vec![3840, 1920, 3840, 1920]),
            (3840, 2500, vec![3840, 3840, 1900, 1940, 3840]),
            (100, 450, vec![100; 40]),
            // A 10 ms cycle at 48 kHz: 1024 points for blocks of 480.
            (480, 501, [vec![480; 10], vec![200, 280, 77, 883, 480], vec![480; 10]].concat()),
            (480, 546, vec![480; 16]),
            (480, 2003, [vec![480; 12], vec![960, 1, 479], vec![480; 12]].concat()),
            // Filters short enough for a transform shorter than twice the block.
            (960, 400, [vec![960; 6], vec![500, 460, 77, 1843, 960], vec![960; 6]].concat()),
            (1024, 300, vec![1024; 10]),
            (480, 200, [vec![480; 10], vec![200, 280, 77, 883, 480], vec![480; 10]].concat()),
        ] {
            let total: usize = calls.iter().sum();
            let (pairs, mut x) = setup(5, 6, 2, taps, total);
            // Input 2: silent stretches (windows that are never transformed).
            let gap = total / 3..total / 3 + 5 * call / 2;
            x[2][gap].iter_mut().for_each(|v| *v = 0.0);
            let want = direct(&pairs, &x, 2, total, 0);
            let drive = |fir: Fir| {
                let mut r = Run::new(&pairs, Timing::ZeroLatency, 1024, 32, 0, 2, total, 0);
                r.st = State::new(&fir);
                r.fir = fir;
                let mut hist = History::new(x.len());
                let mut pos = 0;
                for &n in &calls {
                    let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                    let bits = push(&mut hist, &x, pos, n, false);
                    r.call(&ins, &bits, &hist, pos, n, CLOCK_START + pos as u64, None, false);
                    pos += n;
                }
                r
            };
            let fixed = drive(Fir::new_for(mk(&pairs), Timing::ZeroLatency, 1024, call, true).unwrap());
            assert_eq!(fixed.fir.blocks(), [call_block(call).unwrap()], "one block size: the call, or a whole part of it");
            assert!(fixed.fir.whole_calls);
            check(&fixed.y, &want, 0, &format!("a fixed call of {call}"));
            // The same blocks and transform with the windows kept up (no fixed call declared).
            let kept = drive(Fir::build(mk(&pairs), Timing::ZeroLatency, vec![call_block(call).unwrap()], 0, false, true, (usize::MAX, 0)).unwrap());
            for (a, b) in fixed.y.iter().zip(&kept.y) {
                assert!(a.iter().zip(b).all(|(p, q)| p == q), "call of {call}: windows from the history changed the output");
            }
            // Without a fixed call the blocks are powers of two, as before.
            assert_eq!(Fir::new_for(mk(&pairs), Timing::ZeroLatency, 1024, call, false).unwrap().blocks(), Fir::new(mk(&pairs), Timing::ZeroLatency, 1024, call).unwrap().blocks());
        }
    }

    /// A block whose transform is longer than twice the block (a fixed call
    /// that is no power of two or three times one): the window is the
    /// transform's n samples and a filter's last partition holds up to
    /// n - b + 1 taps (`last_taps`), so a filter of up to that many taps is
    /// one partition, with no past spectra kept or summed for it, and one tap
    /// more makes two. Exact against the direct convolution: whole calls
    /// (windows from the history), the same blocks with the windows kept up
    /// (value for value the same), calls of other lengths in between, a
    /// silent stretch longer than a window, filters that start blocks late.
    /// Blocks whose transform is twice the block keep partitions of b.
    #[test]
    fn a_padded_transform_holds_a_longer_last_partition() {
        let mk = |pairs: &Pairs| pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect::<Vec<Pair>>();
        assert_eq!((last_taps(480, 1024), last_taps(960, 2048), last_taps(441, 1024), last_taps(100, 256)), (545, 1089, 584, 157));
        assert_eq!((last_taps(512, 1024), last_taps(768, 1536), last_taps(32, 64)), (512, 768, 32));
        assert_eq!((fitted_len(960, 501), fitted_len(960, 577), fitted_len(960, 578), fitted_len(480, 289), fitted_len(480, 290), fitted_len(480, 501)), (Some(1536), Some(1536), None, Some(768), None, None));
        assert_eq!((fitted_len(1024, 501), fitted_len(1024, 513), fitted_len(1024, 514), fitted_len(512, 1), fitted_len(32, 17), fitted_len(32, 18)), (Some(1536), Some(1536), None, Some(768), Some(48), None));
        for (call, taps, parts, points) in [
            (480usize, 501usize, 1usize, 1024usize),
            (480, 545, 1, 1024),
            (480, 546, 2, 1024),
            (480, 1025, 2, 1024),
            (480, 1026, 3, 1024),
            (960, 1089, 1, 2048),
            (960, 1090, 2, 2048),
            (960, 2004, 2, 2048),
            (441, 584, 1, 1024),
            (441, 585, 2, 1024),
            (100, 157, 1, 256),
            (100, 158, 2, 256),
            (100, 450, 4, 256),
            // Twice the block: partitions of b each.
            (512, 512, 1, 1024),
            (512, 513, 2, 1024),
            (768, 769, 2, 1536),
            // Filters that fit a shorter transform than twice the block
            // (`fitted_len`): one partition on b + taps - 1 points or the
            // next fast length.
            (960, 501, 1, 1536),
            (960, 577, 1, 1536),
            (960, 578, 1, 2048),
            (882, 461, 1, 1536),
            (480, 289, 1, 768),
            (480, 290, 1, 1024),
            (1024, 501, 1, 1536),
            (512, 200, 1, 768),
            (100, 29, 1, 128),
            (100, 93, 1, 192),
            (64, 1, 1, 96),
        ] {
            let b = call_block(call).unwrap();
            let mut r = Rng(1000 + (call * 31 + taps) as u64);
            // Every filter `taps` long to its last tap: dense ones, then (the
            // second set) with leading zeros of less and of more than a block
            // and one shorter filter.
            let mut filters = |shaped: bool| -> Pairs {
                let mut v = Vec::new();
                for o in 0..2 {
                    for i in 0..4 {
                        let mut h: Vec<f32> = (0..taps).map(|k| r.next() * 0.1 * 0.995f32.powi(k as i32 / 4)).collect();
                        h[taps - 1] = 0.01;
                        if shaped {
                            match (i, o) {
                                (1, _) => h[..37.min(taps - 1)].iter_mut().for_each(|x| *x = 0.0),
                                (3, 0) => h[..(b + 10).min(taps - 1)].iter_mut().for_each(|x| *x = 0.0),
                                (0, 1) => h.truncate(taps / 2 + 1),
                                _ => {}
                            }
                        }
                        v.push((i, o, h));
                    }
                }
                v
            };
            let (dense, shaped) = (filters(false), filters(true));
            let calls = [vec![call; 7], vec![call / 3, call - call / 3, 77, 2 * call - 77, call], vec![call; 9]].concat();
            let total: usize = calls.iter().sum();
            let mut x: Vec<Vec<f32>> = (0..4).map(|_| (0..total).map(|_| r.next()).collect()).collect();
            // Input 0: silent for longer than a window, from within a block;
            // input 2: silent; input 3: a few single samples.
            x[0][3 * call + call / 5..7 * call + call / 2].iter_mut().for_each(|v| *v = 0.0);
            x[2].iter_mut().for_each(|v| *v = 0.0);
            for (k, v) in x[3].iter_mut().enumerate() {
                if k % (3 * call + 17) != 5 {
                    *v = 0.0;
                }
            }
            for (pairs, what) in [(&dense, "dense"), (&shaped, "shaped")] {
                let want = direct(pairs, &x, 2, total, 0);
                let drive = |fir: Fir| {
                    let mut st = State::new(&fir);
                    let mut y = vec![vec![0.0f32; total]; 2];
                    let mut hist = History::new(x.len());
                    let mut pos = 0;
                    for &n in &calls {
                        let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                        let bits = push(&mut hist, &x, pos, n, false);
                        let outs: Vec<*mut f32> = y.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                        unsafe { st.render(&fir, &ins, &outs, n, &Silence { bits: &bits, g0: 0 }, &hist, 0, CLOCK_START + pos as u64, n, None) };
                        pos += n;
                    }
                    y
                };
                let fir = Fir::new_for(mk(pairs), Timing::ZeroLatency, 1024, call, true).unwrap();
                assert_eq!((fir.blocks(), fir.transforms()), (vec![b], vec![points]), "blocks of {b}, {taps} taps");
                if what == "dense" {
                    assert_eq!(fir.lane_parts(), [parts], "blocks of {b}, {taps} taps");
                }
                let fixed = drive(fir);
                check(&fixed, &want, 0, &format!("blocks of {b}, {taps} taps, {what}"));
                let kept = drive(Fir::build(mk(pairs), Timing::ZeroLatency, vec![b], 0, false, true, (usize::MAX, 0)).unwrap());
                for (a, k) in fixed.iter().zip(&kept) {
                    assert!(a.iter().zip(k).all(|(p, q)| p == q), "blocks of {b}, {taps} taps, {what}: windows from the history changed the output");
                }
                // Replaceable: the same partitions for a filter of the length.
                let rep = Fir::new_for_replaceable(mk(pairs), Timing::ZeroLatency, 1024, call, true).unwrap();
                assert_eq!(rep.transforms(), [points], "replaceable, blocks of {b}, {taps} taps");
                if what == "dense" {
                    assert_eq!(rep.lane_parts(), [parts], "replaceable, blocks of {b}, {taps} taps");
                }
                let rep = drive(rep);
                check(&rep, &want, 0, &format!("replaceable, blocks of {b}, {taps} taps, {what}"));
            }
        }
    }

    /// A `coupled` input: its filter runs on the sum or the difference of two
    /// channels, from the two channels' own transforms. Exact against the
    /// direct convolution of the summed and the differenced signals, with
    /// either channel silent for a while (one spectrum alone, also the
    /// subtracted one), with one and with several partitions, at zero and at
    /// a fixed latency, and for a host's fixed call; a channel can be in
    /// couples and have filters of its own.
    #[test]
    fn coupled_inputs_run_on_the_sum_and_the_difference() {
        assert_eq!((uncouple(7), uncouple(coupled(3, 900, false)), uncouple(coupled(1023, 0, true))), ((7, None), (3, Some((900, false))), (1023, Some((0, true)))));
        // (timing, the largest block, the host's call, whether it is fixed, the filters' length, the calls)
        for (timing, b_max, small_b, fixed, taps, calls) in [
            (Timing::ZeroLatency, 1024usize, 64usize, false, 300usize, vec![256usize; 40]),
            (Timing::ZeroLatency, 256, 64, false, 900, [vec![64; 60], vec![100, 28, 1000, 24], vec![256; 20]].concat()),
            (Timing::ZeroLatency, 1024, 480, true, 501, [vec![480; 12], vec![200, 280, 77, 883, 480], vec![480; 8]].concat()),
            (Timing::ZeroLatency, 1024, 480, true, 900, vec![480; 24]),
            (Timing::ZeroLatency, 1024, 960, true, 501, vec![960; 12]),
            (Timing::Fixed(256), 256, 64, false, 700, vec![256; 40]),
        ] {
            let total: usize = calls.iter().sum();
            let mut r = Rng(4242 + taps as u64 + small_b as u64);
            let mut filter = |amp: f32| -> Vec<f32> { (0..taps).map(|k| r.next() * amp * 0.995f32.powi(k as i32 / 4)).collect() };
            // Channels 0 and 1, 2 and 3: couples; channel 4 alone; channel 0 also has a filter of its own.
            let filters: Vec<(usize, usize, Vec<f32>)> = vec![
                (coupled(0, 1, false), 0, filter(0.1)),
                (coupled(0, 1, true), 1, filter(0.1)),
                (coupled(3, 2, false), 0, filter(0.07)),
                (coupled(3, 2, true), 1, filter(0.07)),
                (coupled(2, 3, true), 0, filter(0.05)),
                (4, 0, filter(0.1)),
                (0, 1, filter(0.03)),
            ];
            let mut x: Vec<Vec<f32>> = (0..5).map(|_| (0..total).map(|_| r.next()).collect()).collect();
            // Channel 1 silent, then channel 0, then both, each for longer than the filters and windows reach.
            let third = total / 8;
            x[1][third..2 * third].iter_mut().for_each(|v| *v = 0.0);
            x[0][3 * third..4 * third].iter_mut().for_each(|v| *v = 0.0);
            x[0][5 * third..6 * third].iter_mut().for_each(|v| *v = 0.0);
            x[1][5 * third..6 * third].iter_mut().for_each(|v| *v = 0.0);
            x[2][2 * third..5 * third].iter_mut().for_each(|v| *v = 0.0);
            // The reference: every coupled input as a channel of its own, summed in advance.
            let mut xr = x.clone();
            let mut plain: Pairs = Vec::new();
            for (input, o, h) in &filters {
                match uncouple(*input) {
                    (a, None) => plain.push((a, *o, h.clone())),
                    (a, Some((b, minus))) => {
                        let s = if minus { -1.0f32 } else { 1.0 };
                        xr.push(x[a].iter().zip(&x[b]).map(|(p, q)| p + s * q).collect());
                        plain.push((xr.len() - 1, *o, h.clone()));
                    }
                }
            }
            let delay = if let Timing::Fixed(b) = timing { 2 * b } else { 0 };
            let want = direct(&plain, &xr, 2, total, delay);
            let fir = Fir::new_for(filters.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect(), timing, b_max, small_b, fixed).unwrap();
            assert_eq!(fir.inputs, [0, 1, 2, 3, 4], "the channels, each once");
            let mut st = State::new(&fir);
            let mut y = vec![vec![0.0f32; total]; 2];
            let mut hist = History::new(x.len());
            let mut pos = 0;
            for &n in &calls {
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let bits = push(&mut hist, &x, pos, n, false);
                let outs: Vec<*mut f32> = y.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                unsafe { st.render(&fir, &ins, &outs, n, &Silence { bits: &bits, g0: 0 }, &hist, 0, CLOCK_START + pos as u64, n, None) };
                pos += n;
            }
            check(&y, &want, 0, &format!("coupled inputs, {timing:?}, call {small_b}, {taps} taps"));
        }
    }

    /// Filters replaced while they play (`Fir::new_for_replaceable`): the set
    /// renders what an ordinary one of the same filters renders; a copy with
    /// other filters written in (`set_pair`) renders those beside it from
    /// the same input transforms (`render_pair`), exactly, and plays on
    /// alone after `switch_to_second`; `copy_pair` puts the first ones back.
    #[test]
    fn filters_replaced_while_they_play() {
        let mk = |pairs: &Pairs| pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect::<Vec<Pair>>();
        // (the call, whether the host's call is fixed, the filters' length)
        // (480 with 501 and 960 with 700: one partition on a padded transform;
        // 960 with 2040 and 480 with 1000: two, the last one 1080 and 520
        // taps. In each the ordinary set's partitions end where the
        // replaceable one's do: on a padded transform a filter whose trailing
        // zeros alone reach into another partition has one partition fewer
        // as an ordinary set, and then the two differ in the last bits.)
        for (call, fixed, taps) in [(960usize, true, 700usize), (256, true, 700), (512, false, 1300), (882, true, 300), (480, true, 501), (960, true, 2040), (480, true, 1000), (960, true, 501), (1024, true, 400)] {
            let mut r = Rng(77 + call as u64);
            let mut filters = |amp: f32| -> Pairs {
                let mut v = Vec::new();
                for o in 0..2 {
                    for i in 0..3 {
                        let mut h: Vec<f32> = (0..taps).map(|k| r.next() * amp * 0.99f32.powi(k as i32 / 4)).collect();
                        // Leading and trailing zeros (a delayed, shorter filter): still one layout.
                        if i == 1 {
                            h[..37].iter_mut().for_each(|x| *x = 0.0);
                            h[taps - 200..].iter_mut().for_each(|x| *x = 0.0);
                        }
                        v.push((i, o, h));
                    }
                }
                v
            };
            let (pa, pb) = (filters(0.1), filters(0.07));
            let calls = vec![call; 12];
            let total: usize = calls.iter().sum();
            let x: Vec<Vec<f32>> = (0..3).map(|_| (0..total).map(|_| r.next()).collect()).collect();
            let (want_a, want_b) = (direct(&pa, &x, 2, total, 0), direct(&pb, &x, 2, total, 0));

            let fa = Fir::new_for_replaceable(mk(&pa), Timing::ZeroLatency, 1024, call.min(64).max(if fixed { call } else { 64 }), fixed).unwrap();
            let ordinary = Fir::new_for(mk(&pa), Timing::ZeroLatency, 1024, call.min(64).max(if fixed { call } else { 64 }), fixed).unwrap();
            assert_eq!(fa.blocks(), ordinary.blocks(), "call {call}: the same block sizes");
            let mut fb = fa.copy();
            assert!(fa.same_layout(&fb) && fb.pairs() == 6);
            let mut scratch = fa.replace_scratch();
            for p in 0..fb.pairs() {
                let (i, o, len) = fb.pair(p);
                assert_eq!(len, taps);
                let h = &pb.iter().find(|(pi, po, _)| (*pi, *po) == (i, o)).unwrap().2;
                fb.set_pair(p, h, &mut scratch);
            }

            let mut st = State::new_pair(&fa);
            let mut hist = History::new(3);
            let (mut ya, mut yb) = (vec![vec![0.0f32; total]; 2], vec![vec![0.0f32; total]; 2]);
            let mut pos = 0;
            for (k, &n) in calls.iter().enumerate() {
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let bits = push(&mut hist, &x, pos, n, false);
                let silence = Silence { bits: &bits, g0: 0 };
                let oa: Vec<*mut f32> = ya.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                let ob: Vec<*mut f32> = yb.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                let now = CLOCK_START + pos as u64;
                match k {
                    // The first filters alone, then both for two calls, then the second alone.
                    0..=3 => unsafe { st.render(&fa, &ins, &oa, n, &silence, &hist, 0, now, n, None) },
                    4 | 5 => unsafe { st.render_pair(&fa, &oa, &fb, &ob, &ins, n, &silence, &hist, 0, now, n) },
                    _ => {
                        if k == 6 {
                            st.switch_to_second();
                        }
                        unsafe { st.render(&fb, &ins, &ob, n, &silence, &hist, 0, now, n, None) }
                    }
                }
                pos += n;
            }
            let upto = |y: &[Vec<f32>], a: usize, b: usize| y.iter().map(|c| c[a..b].to_vec()).collect::<Vec<Vec<f32>>>();
            let want = |w: &[Vec<f64>], a: usize, b: usize| w.iter().map(|c| c[a..b].to_vec()).collect::<Vec<Vec<f64>>>();
            check(&upto(&ya, 0, 6 * call), &want(&want_a, 0, 6 * call), 0, &format!("call {call}: the first filters"));
            check(&upto(&yb, 4 * call, total), &want(&want_b, 4 * call, total), 0, &format!("call {call}: the filters written in"));

            // The ordinary set of the first filters renders the same values.
            let mut st2 = State::new(&ordinary);
            let mut hist = History::new(3);
            let mut yo = vec![vec![0.0f32; total]; 2];
            let mut pos = 0;
            for &n in &calls[..4] {
                let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
                let bits = push(&mut hist, &x, pos, n, false);
                let oo: Vec<*mut f32> = yo.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                unsafe { st2.render(&ordinary, &ins, &oo, n, &Silence { bits: &bits, g0: 0 }, &hist, 0, CLOCK_START + pos as u64, n, None) };
                pos += n;
            }
            for (a, b) in ya.iter().zip(&yo) {
                assert!(a[..4 * call].iter().zip(&b[..4 * call]).all(|(p, q)| p == q), "call {call}: a replaceable set renders the ordinary one's values");
            }

            // The first filters copied back: the spectra are the first set's.
            for p in 0..fb.pairs() {
                fb.copy_pair(&fa, p);
            }
            for (la, lb) in fa.levels.iter().zip(&fb.levels) {
                assert!(la.hre.iter().zip(&lb.hre).all(|(a, b)| a.to_bits() == b.to_bits()) && la.him.iter().zip(&lb.him).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn prepared_from_history_then_exact() {
        for calls in [vec![1024usize; 14], vec![128usize; 120], [vec![1024usize; 6], vec![128; 60]].concat()] {
            let total: usize = calls.iter().sum();
            let (pairs, x) = setup(5, 3, 2, 900, total);
            let start = calls.iter().take(4).sum();
            let got = run(&pairs, Timing::ZeroLatency, 1024, 128, &calls, &x, 2, start, true);
            let from = got.from.unwrap();
            assert!(from > start, "rendered without preparing");
            check(&got.y, &direct(&pairs, &x, 2, total, 0), from, "prepared from history");
        }
    }

    /// A design prepared beside another that filters the same inputs copies
    /// its spectra: exact, and its preparation costs far less than alone.
    #[test]
    fn prepared_beside_a_donor_copies_its_spectra() {
        let calls = vec![128usize; 200];
        let total: usize = calls.iter().sum();
        let (pa, x) = setup(21, 6, 2, 2003, total);
        let (pb, _) = setup(22, 6, 2, 2003, total);
        let start = 40 * 128;
        let mut a = Run::new(&pa, Timing::ZeroLatency, 1024, 128, 0, 2, total, 0);
        let mut b = Run::new(&pb, Timing::ZeroLatency, 1024, 128, 0, 2, total, start);
        let mut alone = Run::new(&pb, Timing::ZeroLatency, 1024, 128, 0, 2, total, start);
        let mut hist = History::new(x.len());
        let mut pos = 0;
        for &n in &calls {
            let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
            let bits = push(&mut hist, &x, pos, n, false);
            let now = CLOCK_START + pos as u64;
            a.call(&ins, &bits, &hist, pos, n, now, None, false);
            b.call(&ins, &bits, &hist, pos, n, now, Some(&a.st), true);
            alone.call(&ins, &bits, &hist, pos, n, now, None, true);
            pos += n;
        }
        check(&a.y, &direct(&pa, &x, 2, total, 0), 0, "donor");
        let want = direct(&pb, &x, 2, total, 0);
        check(&b.y, &want, b.from.unwrap(), "prepared beside the donor");
        check(&alone.y, &want, alone.from.unwrap(), "prepared alone");
        assert!(b.st.has_donor);
        let prep_work = |r: &Run| -> f32 { r.work.iter().take(r.from.unwrap() / 128 - 40).map(|(_, w)| *w).sum() };
        let (with, without) = (prep_work(&b), prep_work(&alone));
        assert!(with < 0.3 * without, "preparation beside the donor {with:.0} vs alone {without:.0}");
        // Rendering beside the donor reuses its spectra too.
        let render_work = |r: &Run| -> f32 { r.work.iter().skip(r.from.unwrap() / 128 - 40).map(|(_, w)| *w).sum::<f32>() };
        assert!(render_work(&b) < render_work(&alone), "no spectra reused while rendering");
        eprintln!("preparation: {with:.0} beside the donor, {without:.0} alone (from call {} vs {})", b.from.unwrap() / 128, alone.from.unwrap() / 128);
    }

    #[test]
    fn fixed_latency_delays_by_two_blocks() {
        let calls = vec![1024usize, 1000, 48, 512, 1536, 1024, 2048, 1024, 37, 1, 300];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(7, 2, 2, 600, total);
        let got = run(&pairs, Timing::Fixed(256), 1024, 32, &calls, &x, 2, 0, false);
        check(&got.y, &direct(&pairs, &x, 2, total, 512), 0, "fixed B=256");
    }

    /// A block's work is spread over the next block's calls: no call does
    /// much more than its share.
    #[test]
    fn fixed_latency_spreads_each_block_over_the_next() {
        let calls = vec![64usize; 400];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(8, 8, 2, 2003, total);
        let got = run(&pairs, Timing::Fixed(512), 1024, 32, &calls, &x, 2, 0, false);
        check(&got.y, &direct(&pairs, &x, 2, total, 1024), 0, "fixed B=512, calls of 64");
        let w: Vec<f32> = got.work.iter().skip(20).map(|(_, w)| *w).collect();
        let mean = w.iter().sum::<f32>() / w.len() as f32;
        let max = w.iter().cloned().fold(0.0, f32::max);
        assert!(max < 2.0 * mean, "fixed latency: max call {max:.0} vs mean {mean:.0}");
    }

    #[test]
    fn fixed_latency_prepared_from_history() {
        let calls = vec![128usize; 160];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(12, 3, 2, 1500, total);
        let got = run(&pairs, Timing::Fixed(256), 1024, 32, &calls, &x, 2, 30 * 128, true);
        check(&got.y, &direct(&pairs, &x, 2, total, 512), got.from.unwrap(), "fixed, prepared");
    }

    /// Real-time cost at 192 kHz of HRTF-sized filter sets (run with
    /// `cargo test --release bench_192k -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn bench_192k() {
        let rate = 192_000.0;
        for (label, n_in) in [("scene 64 ch x 2 ears", 64usize), ("beds 35 ch x 2 ears", 35)] {
            for ms in [10.3, 44.2, 73.4] {
                let taps = (ms * rate / 1000.0f64).ceil() as usize;
                let mut r = Rng(7);
                let mut pairs = Vec::new();
                for i in 0..n_in {
                    for o in 0..2 {
                        pairs.push(Pair { input: i, output: o, taps: (0..taps).map(|_| r.next() * 0.01).collect() });
                    }
                }
                let b_max = crate::design::best_block(n_in, 2, pairs.len(), taps);
                let fir = Fir::new(pairs, Timing::ZeroLatency, b_max, 128).unwrap();
                let mut line = format!("{label}, {ms} ms = {taps} taps (blocks up to {b_max}):");
                for n in [4096usize, 1024, 256, 128] {
                    let mut st = State::new(&fir);
                    let mut hist = History::new(n_in);
                    let x: Vec<Vec<f32>> = (0..n_in).map(|_| (0..n).map(|_| r.next() * 0.1).collect()).collect();
                    let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
                    let mut y = vec![vec![0f32; n]; 2];
                    let calls = (2_000_000 / n).clamp(20, 4000);
                    let mut t_total = 0.0;
                    let mut now = CLOCK_START;
                    for k in 0..calls + 20 {
                        for v in &mut y {
                            v.iter_mut().for_each(|s| *s = 0.0);
                        }
                        let outs: Vec<*mut f32> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
                        let t0 = std::time::Instant::now();
                        unsafe {
                            let bits = push(&mut hist, &x, 0, n, false);
                            st.render(&fir, &ins, &outs, n, &Silence { bits: &bits, g0: 0 }, &hist, 0, now, n.min(1024), None);
                        }
                        now += n as u64;
                        if k >= 20 {
                            t_total += t0.elapsed().as_secs_f64();
                        }
                    }
                    let per = t_total / calls as f64;
                    line += &format!("  n={n}: {:.0} us = {:.1}% of {:.2} ms", per * 1e6, 100.0 * per / (n as f64 / rate), n as f64 / rate * 1e3);
                }
                println!("{line}");
            }
        }
    }

    #[test]
    fn push_scan_refuses_non_finite() {
        use crate::fused::Scan;
        let mut r = Rng(13);
        let (mut h, mut want): (History, History) = (History::new(2), History::new(2));
        // Known content: channel 0 busy, channel 1 silent.
        let a: Vec<f32> = (0..3000).map(|_| r.next()).collect();
        let z = vec![0f32; 3000];
        for hist in [&mut h, &mut want] {
            unsafe { hist.push(&[a.as_ptr(), z.as_ptr()], 0b01, 3000) };
        }
        let mut b: Vec<f32> = (0..700).map(|_| r.next()).collect();
        b[123] = f32::NAN;
        let mut bits = [0u64; GWORDS];
        let s = h.push_scan(1, &b, &mut bits);
        assert!(s.non_finite && s.busy, "{s:?}");
        h.same_as(&want).expect("a refused push writes nothing");
        assert!(h.is_silent(1, 0, 3000));
        // Then the clean slice, pushed as `push` would.
        b[123] = 0.0;
        assert_eq!(h.push_scan(1, &b, &mut bits), Scan { busy: true, non_finite: false });
        h.push_scan(0, &a[..700], &mut bits);
        h.advance(700);
        unsafe { want.push(&[a.as_ptr(), b.as_ptr()], 0b11, 700) };
        h.same_as(&want).expect("the clean push");
    }

    #[test]
    fn restart_hides_samples_from_before_the_pause() {
        let mut h: History = History::new(1);
        let mut r = Rng(9);
        let old: Vec<f32> = (0..5000).map(|_| r.next()).collect();
        unsafe { h.push(&[old.as_ptr()], 1, old.len()) };
        h.restart();
        let new: Vec<f32> = (0..100).map(|_| r.next()).collect();
        unsafe { h.push(&[new.as_ptr()], 1, new.len()) };
        let mut w = vec![1.0f32; 300];
        h.copy_window(0, 0, &mut w);
        assert!(w[..200].iter().all(|&x| x == 0.0), "stale samples read back");
        assert_eq!(&w[200..], &new[..]);
        let mut w = vec![1.0f32; 50];
        h.copy_window(0, 20, &mut w);
        assert_eq!(&w[..], &new[30..80]);
        assert!(h.is_zero(0, 100, 50) && !h.is_zero(0, 50, 100));
    }

    #[test]
    fn span_is_the_window_start_unless_it_reaches_stale_samples() {
        let mut h: History = History::new(1);
        h.restart();
        let x: Vec<f32> = (0..8192).map(|k| k as f32).collect();
        unsafe { h.push(&[x.as_ptr()], 1, 5000) };
        assert_eq!(h.span(0, 5001), None);
        let s = h.span(10, 64).unwrap();
        assert_eq!(unsafe { *h.base(0).add(s) }, x[5000 - 10 - 64]);
        // A full lap later the window ending 4956 samples back starts 20 before the ring's end.
        for _ in 0..4 {
            unsafe { h.push(&[x.as_ptr()], 1, 8192) };
        }
        assert_eq!(h.span(4956, 64), Some(RING - 20));
    }

    #[test]
    fn window_reads_in_place_unless_it_wraps_or_reaches_stale_samples() {
        let mut h: History = History::new(2);
        let mut r = Rng(11);
        // A new history's zeros are valid silence; after restart only what was pushed since.
        let mut filled = RING;
        let mut in_place = 0;
        let mut copied = 0;
        let mut wrapped = 0;
        // Odd lengths, so windows land everywhere, across the ring's end too.
        for (call, n) in [8192usize, 777, 8192, 5000, 8192, 8191, 3, 8192, 6000].into_iter().enumerate() {
            if call == 5 {
                h.restart();
                filled = 0;
            }
            let x: Vec<Vec<f32>> = (0..2).map(|_| (0..n).map(|_| r.next()).collect()).collect();
            let ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
            unsafe { h.push(&ins, 0b11, n) };
            filled = (filled + n).min(RING);
            // The last two straddle the ring's end whenever its position is past 10 / 1000.
            let at_end = [(h.pos.saturating_sub(10), 64), (h.pos.saturating_sub(1000), 1024)];
            for (back, len) in [(0, 1024), (5, 1024), (n / 2, 777), (n, 64), (20000, 1024), (RING - 1024, 1024), (filled.saturating_sub(10), 64)].into_iter().chain(at_end) {
                if back + len > RING {
                    continue;
                }
                for c in 0..2 {
                    let mut want = vec![0.0f32; len];
                    h.copy_window(c, back, &mut want);
                    let stale = back + len > filled;
                    let start = (h.pos + 2 * RING - back - len) & (RING - 1);
                    let wraps = start + len > RING;
                    match h.window(c, back, len) {
                        Some(w) => {
                            assert!(!stale && !wraps, "call {call}: window back {back} len {len} must not be in place");
                            assert_eq!(w, &want[..], "call {call}: back {back} len {len}");
                            in_place += 1;
                        }
                        None => {
                            assert!(stale || wraps, "call {call}: window back {back} len {len} should be in place");
                            copied += 1;
                            wrapped += usize::from(wraps && !stale);
                        }
                    }
                }
            }
        }
        assert!(in_place > 0 && copied > 0 && wrapped > 0, "every case: {in_place} in place, {copied} copied, {wrapped} wrapping");
    }
}
