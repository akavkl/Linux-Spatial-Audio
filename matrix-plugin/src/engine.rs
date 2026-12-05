//! Convolution engine: uniformly partitioned overlap-save (UPOLS) from many
//! inputs to many outputs, for the HRTF and crosstalk-cancellation filters.
//!
//! Block n's output is the last B samples of IFFT(sum over partitions j of
//! X(n-j) * H(j)), where X(n-j) is the spectrum of the 2B-sample input window
//! ending j-1 blocks before block n's end, and H(j) the spectrum of taps
//! [jB, (j+1)B) zero-padded to 2B. The state is only spectra of past input, so
//! it can always be rebuilt from the input history (`History`): when the block
//! size changes, and when a new design is swapped in.
//!
//! - Zero added latency (default): the current window is transformed on every
//!   call, zero-padded where not yet filled, so an output sample depends only
//!   on input up to that sample. B follows PipeWire's block size (largest
//!   power of two <= n, MIN_B..=b_max); spectra exist for every B, and a new B
//!   is taken after two calls of the same new size (at a block boundary).
//! - Fixed latency: one B, whole blocks only, each block's output emitted
//!   during the next block (delay B; the design adds leading zeros for more).
//!
//! Data layout (SoA): filter spectra [pair][partition][bin] in separate re/im
//! planes; the delay line [input][slot][bin]; nonzero flags per input window
//! and per slot, so silent inputs skip transforms and multiplies. Filter
//! spectra are pre-scaled by 1/(2B), the factor the inverse FFT leaves out.
//! `Fir::new` and `State::new` allocate (worker thread); `process` never does.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const MIN_B: usize = 32;
pub const MAX_B: usize = 2048;
/// Longest call `process` / `History::push` take (PipeWire's quantum-limit);
/// callers split longer blocks.
pub const MAX_N: usize = 8192;
/// Input history per channel (power of two): enough to re-prime the longest
/// filter at a block boundary up to MAX_N samples back.
pub const RING: usize = 32768;
/// Longest filter that can be re-primed: taps + 3B + MAX_N <= RING.
pub const MAX_TAPS: usize = RING - MAX_N - 3 * MAX_B;

pub struct Pair {
    pub input: usize,
    pub output: usize,
    pub taps: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Timing {
    ZeroLatency,
    /// Whole blocks of this size; output delayed by it.
    Fixed(usize),
}

struct Level {
    b: usize,
    parts: usize,
    hre: Vec<f32>,
    him: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
}

/// A filter set, built off the audio thread.
pub struct Fir {
    /// Distinct input / output channels; dense slot = index here.
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    pair_in: Vec<usize>,
    /// Per dense output: its pairs' range (pairs are sorted by output).
    out_pairs: Vec<(usize, usize)>,
    pub timing: Timing,
    levels: Vec<Level>,
    scratch_len: usize,
    max_parts: usize,
    fdl_stride: usize,
}

impl Fir {
    /// `b_max`: the largest block size (zero-latency) worth using.
    pub fn new(mut pairs: Vec<Pair>, timing: Timing, b_max: usize) -> Result<Fir, String> {
        pairs.sort_by_key(|p| (p.output, p.input));
        let mut inputs: Vec<usize> = pairs.iter().map(|p| p.input).collect();
        inputs.sort_unstable();
        inputs.dedup();
        let mut outputs: Vec<usize> = pairs.iter().map(|p| p.output).collect();
        outputs.sort_unstable();
        outputs.dedup();
        let pair_in: Vec<usize> = pairs.iter().map(|p| inputs.binary_search(&p.input).unwrap()).collect();
        let out_pairs: Vec<(usize, usize)> = outputs
            .iter()
            .map(|o| {
                let s = pairs.iter().position(|p| p.output == *o).unwrap();
                let e = pairs.iter().rposition(|p| p.output == *o).unwrap() + 1;
                (s, e)
            })
            .collect();
        let taps = pairs.iter().map(|p| p.taps.len()).max().unwrap_or(1).max(1);
        if taps > MAX_TAPS {
            return Err(format!("filter of {taps} taps is longer than the {MAX_TAPS} supported"));
        }
        let sizes: Vec<usize> = match timing {
            Timing::ZeroLatency => {
                let top = b_max.clamp(MIN_B, MAX_B).next_power_of_two().min(MAX_B);
                (0..).map(|k| MIN_B << k).take_while(|&b| b <= top).collect()
            }
            Timing::Fixed(b) => {
                if !b.is_power_of_two() || !(MIN_B..=MAX_B).contains(&b) {
                    return Err(format!("fixed block {b} must be a power of two in {MIN_B}..={MAX_B}"));
                }
                vec![b]
            }
        };
        let mut planner = RealFftPlanner::<f32>::new();
        let mut levels = Vec::with_capacity(sizes.len());
        let (mut scratch_len, mut max_parts, mut fdl_stride) = (0, 0, 0);
        for b in sizes {
            let parts = taps.div_ceil(b);
            let fwd = planner.plan_fft_forward(2 * b);
            let inv = planner.plan_fft_inverse(2 * b);
            let bins = b + 1;
            let mut hre = vec![0.0f32; pairs.len() * parts * bins];
            let mut him = vec![0.0f32; pairs.len() * parts * bins];
            let mut time = vec![0.0f32; 2 * b];
            let mut spec = vec![Complex::new(0.0f32, 0.0); bins];
            let scale = 1.0 / (2 * b) as f32;
            for (pi, p) in pairs.iter().enumerate() {
                for j in 0..parts {
                    time.iter_mut().for_each(|x| *x = 0.0);
                    let lo = (j * b).min(p.taps.len());
                    let hi = ((j + 1) * b).min(p.taps.len());
                    time[..hi - lo].copy_from_slice(&p.taps[lo..hi]);
                    fwd.process(&mut time, &mut spec).map_err(|e| e.to_string())?;
                    let off = (pi * parts + j) * bins;
                    for (k, c) in spec.iter().enumerate() {
                        hre[off + k] = c.re * scale;
                        him[off + k] = c.im * scale;
                    }
                }
            }
            scratch_len = scratch_len.max(fwd.get_scratch_len()).max(inv.get_scratch_len());
            max_parts = max_parts.max(parts);
            fdl_stride = fdl_stride.max(parts * bins);
            levels.push(Level { b, parts, hre, him, fwd, inv });
        }
        Ok(Fir {
            inputs,
            outputs,
            pair_in,
            out_pairs,
            timing,
            levels,
            scratch_len,
            max_parts,
            fdl_stride,
        })
    }

    fn b_top(&self) -> usize {
        self.levels.last().map_or(MIN_B, |l| l.b)
    }

    /// The level for blocks of n samples: the largest B <= n.
    fn level_for(&self, n: usize) -> usize {
        match self.timing {
            Timing::Fixed(_) => 0,
            Timing::ZeroLatency => self.levels.iter().rposition(|l| l.b <= n).unwrap_or(0),
        }
    }
}

/// Input history of an instance: the last RING samples of every input. Silent
/// channels stop being written once their history is all zeros.
/// Where the engine reads past input from when it primes: the instance's
/// input history, or signals mixed from it (virtual speaker feeds).
pub trait Windows {
    /// Copies the `dst.len()` samples of channel `c` that end `back` samples
    /// before now into `dst`.
    fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]);
}

impl Windows for History {
    fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]) {
        History::copy_window(self, c, back, dst)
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
            if g == 0.0 || self.hist.is_silent(i, back, dst.len()) {
                continue;
            }
            self.hist.copy_window(i, back, tmp);
            for (d, &x) in dst.iter_mut().zip(tmp.iter()) {
                *d += g * x;
            }
        }
    }
}

pub struct History {
    data: Vec<f32>,
    zero_run: Vec<usize>,
    pos: usize,
    /// How many of the newest samples are valid: older ones read as silence
    /// (after `restart`, the ring still holds samples from before the pause).
    filled: usize,
}

impl History {
    pub fn new(n_ch: usize) -> History {
        History { data: vec![0.0; n_ch * RING], zero_run: vec![RING; n_ch], pos: 0, filled: RING }
    }

    /// True when channel `c` is silent over the `len` samples ending `back`
    /// samples before now (its trailing run of pushed zeros covers them).
    pub fn is_silent(&self, c: usize, back: usize, len: usize) -> bool {
        self.zero_run[c] >= back + len
    }

    /// Starts over after pushes were paused: everything before the next push
    /// reads as silence. O(channels), no allocation.
    pub fn restart(&mut self) {
        self.filled = 0;
        self.zero_run.iter_mut().for_each(|z| *z = 0);
    }

    /// Appends n samples of every input (`active`: bit c set when input c has
    /// signal this block).
    ///
    /// # Safety
    /// Every `ins[c]` must be valid for `n` samples.
    pub unsafe fn push(&mut self, ins: &[*const f32], active: u64, n: usize) {
        for (c, &src) in ins.iter().enumerate() {
            let silent = active >> c & 1 == 0;
            if silent && self.zero_run[c] >= RING {
                continue;
            }
            let base = c * RING;
            let mut p = self.pos;
            let mut k = 0;
            while k < n {
                let run = (RING - p).min(n - k);
                let dst = &mut self.data[base + p..base + p + run];
                if silent {
                    dst.iter_mut().for_each(|x| *x = 0.0);
                } else {
                    dst.copy_from_slice(unsafe { std::slice::from_raw_parts(src.add(k), run) });
                }
                p = (p + run) & (RING - 1);
                k += run;
            }
            self.zero_run[c] = if silent { (self.zero_run[c] + n).min(RING) } else { 0 };
        }
        self.pos = (self.pos + n) & (RING - 1);
        self.filled = (self.filled + n).min(RING);
    }

    /// Copies the `dst.len()` samples of channel `c` that end `back` samples
    /// before now into `dst`.
    pub fn copy_window(&self, c: usize, back: usize, dst: &mut [f32]) {
        let len = dst.len();
        debug_assert!(back + len <= RING);
        // dst[j] is back + len - j samples old: older than `filled` is silence.
        let stale = (back + len).saturating_sub(self.filled).min(len);
        dst[..stale].iter_mut().for_each(|x| *x = 0.0);
        let (len, dst) = (len - stale, &mut dst[stale..]);
        let start = (self.pos + 2 * RING - back - len) & (RING - 1);
        let base = c * RING;
        let first = (RING - start).min(len);
        dst[..first].copy_from_slice(&self.data[base + start..base + start + first]);
        dst[first..].copy_from_slice(&self.data[base..base + len - first]);
    }
}

/// The per-instance state of one filter set (sized for its largest level).
pub struct State {
    level: usize,
    primed: bool,
    pending: (usize, u8),
    fill: usize,
    /// Ring position of delay-line slot 1 (the latest complete window).
    head: usize,
    bm: usize,
    win: Vec<f32>,
    win_nz: Vec<u8>,
    fdl_re: Vec<f32>,
    fdl_im: Vec<f32>,
    fdl_nz: Vec<bool>,
    cur_re: Vec<f32>,
    cur_im: Vec<f32>,
    cur_nz: Vec<bool>,
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    pre_nz: Vec<bool>,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,
    time: Vec<f32>,
    spec: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    fifo: Vec<f32>,
}

/// Where `block_output` puts each output's block.
#[derive(Clone, Copy)]
enum Emit<'a> {
    /// Add samples [fill, fill+len) of the block to `outs[c]` from sample `at`.
    Add { outs: &'a [*mut f32], at: usize, fill: usize, len: usize },
    /// Store the whole block in the output FIFO (fixed latency).
    Fifo,
}

#[inline(always)]
fn cmac(ar: &mut [f32], ai: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    for (((((ar, ai), &a), &b), &c), &d) in ar.iter_mut().zip(ai.iter_mut()).zip(xr).zip(xi).zip(hr).zip(hi) {
        *ar += a * c - b * d;
        *ai += a * d + b * c;
    }
}

impl State {
    pub fn new(fir: &Fir) -> State {
        let bm = fir.b_top();
        let (ni, no) = (fir.inputs.len(), fir.outputs.len());
        State {
            level: 0,
            primed: false,
            pending: (0, 0),
            fill: 0,
            head: 0,
            bm,
            win: vec![0.0; ni * 2 * bm],
            win_nz: vec![0; ni],
            fdl_re: vec![0.0; ni * fir.fdl_stride],
            fdl_im: vec![0.0; ni * fir.fdl_stride],
            fdl_nz: vec![false; ni * fir.max_parts],
            cur_re: vec![0.0; ni * (bm + 1)],
            cur_im: vec![0.0; ni * (bm + 1)],
            cur_nz: vec![false; ni],
            pre_re: vec![0.0; no * (bm + 1)],
            pre_im: vec![0.0; no * (bm + 1)],
            pre_nz: vec![false; no],
            acc_re: vec![0.0; bm + 1],
            acc_im: vec![0.0; bm + 1],
            time: vec![0.0; 2 * bm],
            spec: vec![Complex::new(0.0, 0.0); bm + 1],
            scratch: vec![Complex::new(0.0, 0.0); fir.scratch_len.max(1)],
            fifo: vec![0.0; no * bm],
        }
    }

    /// Forward FFT of `time[..2b]` into `cur[i]`; false if the window is silent.
    fn transform(&mut self, lv: &Level, i: usize) {
        let b = lv.b;
        let bins = b + 1;
        let _ = lv.fwd.process_with_scratch(&mut self.time[..2 * b], &mut self.spec[..bins], &mut self.scratch);
        let off = i * (self.bm + 1);
        for (k, c) in self.spec[..bins].iter().enumerate() {
            self.cur_re[off + k] = c.re;
            self.cur_im[off + k] = c.im;
        }
    }

    /// Spectrum of input i's 2B window ending `back` samples before now, from
    /// the history, stored as delay-line slot `slot` (or `cur` if None).
    fn prime_window<W: Windows + ?Sized>(&mut self, fir: &Fir, hist: &W, i: usize, back: usize, slot: Option<usize>) {
        let lv = &fir.levels[self.level];
        let b = lv.b;
        hist.copy_window(fir.inputs[i], back, &mut self.time[..2 * b]);
        let nz = self.time[..2 * b].iter().any(|&x| x != 0.0);
        if nz {
            self.transform(lv, i);
        }
        let bins = b + 1;
        match slot {
            None => self.cur_nz[i] = nz,
            Some(s) => {
                let off = i * fir.fdl_stride + s * bins;
                let ci = i * (self.bm + 1);
                if nz {
                    self.fdl_re[off..off + bins].copy_from_slice(&self.cur_re[ci..ci + bins]);
                    self.fdl_im[off..off + bins].copy_from_slice(&self.cur_im[ci..ci + bins]);
                }
                self.fdl_nz[i * fir.max_parts + s] = nz;
            }
        }
    }

    /// Rebuilds the state for `level` at a block boundary that lies `back`
    /// samples before the end of the history.
    fn prime<W: Windows + ?Sized>(&mut self, fir: &Fir, hist: &W, level: usize, back: usize) {
        self.level = level;
        let lv = &fir.levels[level];
        let (b, parts) = (lv.b, lv.parts);
        self.fill = 0;
        self.head = 0;
        // Fixed latency also needs the block that just ended, emitted during the
        // coming one: its delay line is one block older (slot j = window ending
        // jB before the boundary) and its current window ends at the boundary.
        let fixed = matches!(fir.timing, Timing::Fixed(_));
        let shift = if fixed { b } else { 0 };
        for i in 0..fir.inputs.len() {
            for j in 1..parts {
                self.prime_window(fir, hist, i, back + shift + (j - 1) * b, Some(j - 1));
            }
            let w0 = i * 2 * self.bm;
            hist.copy_window(fir.inputs[i], back, &mut self.win[w0..w0 + b]);
            self.win[w0 + b..w0 + 2 * b].iter_mut().for_each(|x| *x = 0.0);
            self.win_nz[i] = u8::from(self.win[w0..w0 + b].iter().any(|&x| x != 0.0));
        }
        if fixed {
            for i in 0..fir.inputs.len() {
                self.prime_window(fir, hist, i, back, None);
            }
            self.block_output(fir, true, Emit::Fifo);
            // Push that window: the delay line is now the coming block's.
            self.push_cur(fir);
        }
        self.primed = true;
    }

    /// Moves every input's current spectrum into the delay line as slot 1.
    fn push_cur(&mut self, fir: &Fir) {
        let lv = &fir.levels[self.level];
        let (bins, parts) = (lv.b + 1, lv.parts);
        if parts < 2 {
            return;
        }
        let r = parts - 1;
        self.head = (self.head + r - 1) % r;
        for i in 0..fir.inputs.len() {
            let off = i * fir.fdl_stride + self.head * bins;
            let ci = i * (self.bm + 1);
            let nz = self.cur_nz[i];
            if nz {
                self.fdl_re[off..off + bins].copy_from_slice(&self.cur_re[ci..ci + bins]);
                self.fdl_im[off..off + bins].copy_from_slice(&self.cur_im[ci..ci + bins]);
            }
            self.fdl_nz[i * fir.max_parts + self.head] = nz;
        }
    }

    /// Sum over pairs of the older partitions (j >= 1) per output, at a block start.
    fn compute_pre(&mut self, fir: &Fir) {
        let lv = &fir.levels[self.level];
        let (bins, parts) = (lv.b + 1, lv.parts);
        for (o, &(s, e)) in fir.out_pairs.iter().enumerate() {
            let po = o * (self.bm + 1);
            let (pr, pi) = (&mut self.pre_re[po..po + bins], &mut self.pre_im[po..po + bins]);
            pr.iter_mut().for_each(|x| *x = 0.0);
            pi.iter_mut().for_each(|x| *x = 0.0);
            let mut any = false;
            for p in s..e {
                let i = fir.pair_in[p];
                for j in 1..parts {
                    let sl = (self.head + j - 1) % (parts - 1);
                    if !self.fdl_nz[i * fir.max_parts + sl] {
                        continue;
                    }
                    let xo = i * fir.fdl_stride + sl * bins;
                    let ho = (p * parts + j) * bins;
                    cmac(pr, pi, &self.fdl_re[xo..xo + bins], &self.fdl_im[xo..xo + bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]);
                    any = true;
                }
            }
            self.pre_nz[o] = any;
        }
    }

    /// Per output: IFFT of (`full`: the older partitions summed here, else
    /// `pre`) + current windows x partition 0, delivered as `emit` says.
    /// Outputs without any contribution are skipped (nothing added; the FIFO
    /// gets zeros).
    fn block_output(&mut self, fir: &Fir, full: bool, emit: Emit) {
        let lv = &fir.levels[self.level];
        let (b, bins, parts) = (lv.b, lv.b + 1, lv.parts);
        for (o, &(s, e)) in fir.out_pairs.iter().enumerate() {
            let po = o * (self.bm + 1);
            let mut any = false;
            if full {
                self.acc_re[..bins].iter_mut().for_each(|x| *x = 0.0);
                self.acc_im[..bins].iter_mut().for_each(|x| *x = 0.0);
                for p in s..e {
                    let i = fir.pair_in[p];
                    for j in 1..parts {
                        let sl = (self.head + j - 1) % (parts - 1);
                        if !self.fdl_nz[i * fir.max_parts + sl] {
                            continue;
                        }
                        let xo = i * fir.fdl_stride + sl * bins;
                        let ho = (p * parts + j) * bins;
                        let (ar, ai) = (&mut self.acc_re[..bins], &mut self.acc_im[..bins]);
                        cmac(ar, ai, &self.fdl_re[xo..xo + bins], &self.fdl_im[xo..xo + bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]);
                        any = true;
                    }
                }
            } else if self.pre_nz[o] {
                self.acc_re[..bins].copy_from_slice(&self.pre_re[po..po + bins]);
                self.acc_im[..bins].copy_from_slice(&self.pre_im[po..po + bins]);
                any = true;
            } else {
                // `pre` may hold stale values from another block size.
                self.acc_re[..bins].iter_mut().for_each(|x| *x = 0.0);
                self.acc_im[..bins].iter_mut().for_each(|x| *x = 0.0);
            }
            for p in s..e {
                let i = fir.pair_in[p];
                if !self.cur_nz[i] {
                    continue;
                }
                let xo = i * (self.bm + 1);
                let ho = p * parts * bins;
                let (ar, ai) = (&mut self.acc_re[..bins], &mut self.acc_im[..bins]);
                cmac(ar, ai, &self.cur_re[xo..xo + bins], &self.cur_im[xo..xo + bins], &lv.hre[ho..ho + bins], &lv.him[ho..ho + bins]);
                any = true;
            }
            if !any {
                if let Emit::Fifo = emit {
                    self.fifo[o * self.bm..o * self.bm + b].iter_mut().for_each(|x| *x = 0.0);
                }
                continue;
            }
            for (k, c) in self.spec[..bins].iter_mut().enumerate() {
                *c = Complex::new(self.acc_re[k], self.acc_im[k]);
            }
            self.spec[0].im = 0.0;
            self.spec[b].im = 0.0;
            let _ = lv.inv.process_with_scratch(&mut self.spec[..bins], &mut self.time[..2 * b], &mut self.scratch);
            match emit {
                Emit::Add { outs, at, fill, len } => {
                    let dst = unsafe { std::slice::from_raw_parts_mut(outs[fir.outputs[o]].add(at), len) };
                    for (d, &s) in dst.iter_mut().zip(&self.time[b + fill..b + fill + len]) {
                        *d += s;
                    }
                }
                Emit::Fifo => {
                    let off = o * self.bm;
                    self.fifo[off..off + b].copy_from_slice(&self.time[b..2 * b]);
                }
            }
        }
    }

    /// Adds the filter outputs for `n` samples to `outs`. `hist` already holds
    /// these samples plus `after` later ones (the caller's later chunks).
    ///
    /// # Safety
    /// Every `ins[c]` / `outs[c]` for the filter's channels must be valid for `n` samples.
    pub unsafe fn process<W: Windows + ?Sized>(&mut self, fir: &Fir, ins: &[*const f32], outs: &[*mut f32], n: usize, hist: &W, after: usize) {
        // Block size follows the caller's block size (zero-latency only).
        if fir.timing == Timing::ZeroLatency {
            let want = fir.level_for(n);
            if !self.primed {
                self.prime(fir, hist, want, n + after);
            } else if want != self.level {
                if self.pending.0 == want {
                    self.pending.1 = self.pending.1.saturating_add(1);
                } else {
                    self.pending = (want, 1);
                }
            } else {
                self.pending = (want, 0);
            }
        } else if !self.primed {
            self.prime(fir, hist, 0, n + after);
        }
        let mut t = 0;
        while t < n {
            if self.fill == 0 {
                if self.pending.1 >= 2 && self.pending.0 != self.level {
                    self.prime(fir, hist, self.pending.0, n - t + after);
                    self.pending.1 = 0;
                }
                if fir.timing == Timing::ZeroLatency && fir.levels[self.level].parts > 1 {
                    self.compute_pre(fir);
                } else {
                    self.pre_nz.iter_mut().for_each(|x| *x = false);
                }
            }
            let b = fir.levels[self.level].b;
            let len = (n - t).min(b - self.fill);
            // The new samples go into the second half of each window.
            for (i, &c) in fir.inputs.iter().enumerate() {
                let src = unsafe { std::slice::from_raw_parts(ins[c].add(t), len) };
                let w0 = i * 2 * self.bm + b + self.fill;
                self.win[w0..w0 + len].copy_from_slice(src);
                if src.iter().any(|&x| x != 0.0) {
                    self.win_nz[i] |= 2;
                }
            }
            match fir.timing {
                Timing::ZeroLatency => {
                    for i in 0..fir.inputs.len() {
                        if self.win_nz[i] == 0 {
                            self.cur_nz[i] = false;
                            continue;
                        }
                        let w0 = i * 2 * self.bm;
                        self.time[..2 * b].copy_from_slice(&self.win[w0..w0 + 2 * b]);
                        let lv = &fir.levels[self.level];
                        self.transform(lv, i);
                        self.cur_nz[i] = true;
                    }
                    let fill = self.fill;
                    self.block_output(fir, false, Emit::Add { outs, at: t, fill, len });
                }
                Timing::Fixed(_) => {
                    for (o, &c) in fir.outputs.iter().enumerate() {
                        let dst = unsafe { std::slice::from_raw_parts_mut(outs[c].add(t), len) };
                        let src = &self.fifo[o * self.bm + self.fill..o * self.bm + self.fill + len];
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d += s;
                        }
                    }
                }
            }
            self.fill += len;
            t += len;
            if self.fill == b {
                self.finish_block(fir);
            }
        }
    }

    /// The current block is complete: move its window into the delay line.
    fn finish_block(&mut self, fir: &Fir) {
        let lv = &fir.levels[self.level];
        let b = lv.b;
        if let Timing::Fixed(_) = fir.timing {
            for i in 0..fir.inputs.len() {
                if self.win_nz[i] == 0 {
                    self.cur_nz[i] = false;
                    continue;
                }
                let w0 = i * 2 * self.bm;
                self.time[..2 * b].copy_from_slice(&self.win[w0..w0 + 2 * b]);
                self.transform(lv, i);
                self.cur_nz[i] = true;
            }
            self.block_output(fir, true, Emit::Fifo);
        }
        self.push_cur(fir);
        for i in 0..fir.inputs.len() {
            let w0 = i * 2 * self.bm;
            self.win.copy_within(w0 + b..w0 + 2 * b, w0);
            self.win[w0 + b..w0 + 2 * b].iter_mut().for_each(|x| *x = 0.0);
            self.win_nz[i] >>= 1;
        }
        self.fill = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Feeds `total` samples in calls of the given lengths; returns outputs.
    fn run(pairs: &[(usize, usize, Vec<f32>)], timing: Timing, b_max: usize, calls: &[usize], x: &[Vec<f32>], n_out: usize, start: usize) -> Vec<Vec<f32>> {
        let fir = Fir::new(pairs.iter().map(|(i, o, t)| Pair { input: *i, output: *o, taps: t.clone() }).collect(), timing, b_max).unwrap();
        let mut st = State::new(&fir);
        let mut hist = History::new(x.len());
        let total: usize = calls.iter().sum();
        let mut y = vec![vec![0.0f32; total]; n_out];
        // History before `start` (as if the set was swapped in later).
        let mut pos = 0;
        let mut started = false;
        for &n in calls {
            let ins: Vec<*const f32> = x.iter().map(|c| c[pos..].as_ptr()).collect();
            let active = x.iter().enumerate().fold(0u64, |m, (c, v)| if v[pos..pos + n].iter().any(|&s| s != 0.0) { m | 1 << c } else { m });
            unsafe { hist.push(&ins, active, n) };
            if pos >= start {
                started = true;
                let outs: Vec<*mut f32> = y.iter_mut().map(|c| c[pos..].as_mut_ptr()).collect();
                unsafe { st.process(&fir, &ins, &outs, n, &hist, 0) };
            }
            pos += n;
        }
        assert!(started);
        y
    }

    fn direct(pairs: &[(usize, usize, Vec<f32>)], x: &[Vec<f32>], n_out: usize, total: usize, delay: usize) -> Vec<Vec<f64>> {
        let mut y = vec![vec![0.0f64; total]; n_out];
        for (i, o, h) in pairs {
            for t in 0..total {
                if t < delay {
                    continue;
                }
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

    fn setup(seed: u64, n_in: usize, n_out: usize, max_taps: usize, total: usize) -> (Vec<(usize, usize, Vec<f32>)>, Vec<Vec<f32>>) {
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

    #[test]
    fn matches_direct_convolution_for_any_call_lengths() {
        let calls: Vec<usize> = [1024, 1024, 1024, 512, 512, 512, 1000, 37, 1, 2048, 2048, 64, 64, 64, 256, 256, 256, 1024, 1024, 777, 1024]
            .into_iter()
            .collect();
        let total: usize = calls.iter().sum();
        for seed in 1..4 {
            let (pairs, x) = setup(seed, 4, 3, 700, total);
            let got = run(&pairs, Timing::ZeroLatency, 1024, &calls, &x, 3, 0);
            let want = direct(&pairs, &x, 3, total, 0);
            check(&got, &want, 0, &format!("zero latency, seed {seed}"));
        }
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
                let fir = Fir::new(pairs, Timing::ZeroLatency, b_max).unwrap();
                let mut line = format!("{label}, {ms} ms = {taps} taps (blocks up to {b_max}):");
                for n in [4096usize, 1024, 256, 64, 32] {
                    let mut st = State::new(&fir);
                    let mut hist = History::new(n_in);
                    let x: Vec<Vec<f32>> = (0..n_in).map(|_| (0..n).map(|_| r.next() * 0.1).collect()).collect();
                    let ins: Vec<*const f32> = x.iter().map(|v| v.as_ptr()).collect();
                    let mut y = vec![vec![0f32; n]; 2];
                    let calls = (2_000_000 / n).clamp(20, 4000);
                    let mut t_total = 0.0;
                    for k in 0..calls + 20 {
                        for v in &mut y {
                            v.iter_mut().for_each(|s| *s = 0.0);
                        }
                        let outs: Vec<*mut f32> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
                        let t0 = std::time::Instant::now();
                        unsafe {
                            hist.push(&ins, u64::MAX, n);
                            st.process(&fir, &ins, &outs, n, &hist, 0);
                        }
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
    fn restart_hides_samples_from_before_the_pause() {
        let mut h = History::new(1);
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
    }

    #[test]
    fn growing_block_size_after_a_multi_partition_one() {
        // 512 -> 1024 with 700-tap filters: 2 partitions, then 1 (stale `pre` bug).
        let calls = vec![512usize, 512, 512, 1024, 1024, 1024, 1024];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(1, 4, 3, 700, total);
        let got = run(&pairs, Timing::ZeroLatency, 1024, &calls, &x, 3, 0);
        check(&got, &direct(&pairs, &x, 3, total, 0), 0, "512 -> 1024");
    }

    #[test]
    fn long_filters_with_small_blocks() {
        let calls = vec![32usize; 400];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(9, 2, 2, 1500, total);
        let got = run(&pairs, Timing::ZeroLatency, 2048, &calls, &x, 2, 0);
        check(&got, &direct(&pairs, &x, 2, total, 0), 0, "B=32, 47 partitions");
    }

    #[test]
    fn swapped_in_late_primes_from_history() {
        let calls = vec![1024usize; 12];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(5, 3, 2, 900, total);
        let start = 5 * 1024;
        let got = run(&pairs, Timing::ZeroLatency, 1024, &calls, &x, 2, start);
        check(&got, &direct(&pairs, &x, 2, total, 0), start, "primed from history");
    }

    #[test]
    fn fixed_latency_delays_by_one_block() {
        let calls = vec![1024usize, 1000, 48, 512, 1536, 1024, 2048, 1024];
        let total: usize = calls.iter().sum();
        let (pairs, x) = setup(7, 2, 2, 600, total);
        let got = run(&pairs, Timing::Fixed(256), 1024, &calls, &x, 2, 0);
        check(&got, &direct(&pairs, &x, 2, total, 256), 0, "fixed B=256");
    }
}

