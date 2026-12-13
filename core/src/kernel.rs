//! Sparse matrix mixing of planar f32 channels, one tile at a time.
//!
//! Data layout: a `Plan` is a structure of arrays. Every output that has at
//! least one term owns a contiguous run of (input index, gain) pairs; outputs
//! without terms are cleared once per block instead of being computed. A plan
//! only contains gains that are nonzero, inputs that carry signal and outputs
//! that are wanted, so silent or unused channels cost no arithmetic.
//!
//! A tile is `TILE` samples. Within a tile, one output's accumulator stays in
//! registers while every input tile is added to it, the input tiles stay in
//! L1 across all outputs, and each output sample is written exactly once.
//! Callers run several stages tile by tile, so intermediate channels (the
//! Master's Ambisonics bus) only ever exist as one L1-resident tile.

use std::ptr;

/// Samples per tile: 64 floats = 8 AVX registers of accumulators.
pub const TILE: usize = 64;

pub struct Plan {
    pub live_out: Vec<u8>,
    pub live_end: Vec<u32>,
    pub dead_out: Vec<u8>,
    pub term_in: Vec<u8>,
    pub term_gain: Vec<f32>,
    /// Bit `o` is set when output `o` has at least one term.
    pub live_mask: u64,
}

impl Plan {
    /// Allocates for the largest possible plan, so `rebuild` never allocates.
    pub fn with_capacity(n_in: usize, n_out: usize) -> Self {
        Plan {
            live_out: Vec::with_capacity(n_out),
            live_end: Vec::with_capacity(n_out),
            dead_out: Vec::with_capacity(n_out),
            term_in: Vec::with_capacity(n_in * n_out),
            term_gain: Vec::with_capacity(n_in * n_out),
            live_mask: 0,
        }
    }

    /// `gains` is row-major `[n_out][n_in]`. Only inputs in `active_in` and
    /// outputs in `wanted_out` get terms; every other output is dead.
    pub fn rebuild(&mut self, gains: &[f32], n_in: usize, active_in: u64, wanted_out: u64) {
        self.fill(gains, n_in, active_in, wanted_out, true);
    }

    /// As `rebuild`, for a plan that owns only the outputs in `wanted_out`
    /// (one delay group's): those without terms are its dead outputs, every
    /// other output is left alone (another plan's, or cleared by the caller).
    pub fn rebuild_within(&mut self, gains: &[f32], n_in: usize, active_in: u64, wanted_out: u64) {
        self.fill(gains, n_in, active_in, wanted_out, false);
    }

    fn fill(&mut self, gains: &[f32], n_in: usize, active_in: u64, wanted_out: u64, others_dead: bool) {
        self.live_out.clear();
        self.live_end.clear();
        self.dead_out.clear();
        self.term_in.clear();
        self.term_gain.clear();
        self.live_mask = 0;
        for (o, row) in gains.chunks_exact(n_in).enumerate() {
            let start = self.term_in.len();
            let wanted = (wanted_out >> o) & 1 != 0;
            if wanted {
                for (i, &g) in row.iter().enumerate() {
                    if g != 0.0 && (active_in >> i) & 1 != 0 {
                        self.term_in.push(i as u8);
                        self.term_gain.push(g);
                    }
                }
            }
            if self.term_in.len() > start {
                self.live_out.push(o as u8);
                self.live_end.push(self.term_in.len() as u32);
                self.live_mask |= 1 << o;
            } else if wanted || others_dead {
                self.dead_out.push(o as u8);
            }
        }
    }
}

/// Writes zeros to the plan's dead outputs for `n` samples: those in `clear`
/// (bit o: output o is read by someone, so it has to hold its silence).
///
/// # Safety
/// Every output pointer in `clear` must be valid for `n` samples.
pub unsafe fn clear_dead(outs: &[*mut f32], plan: &Plan, n: usize, clear: u64) {
    for &o in &plan.dead_out {
        if clear >> o & 1 != 0 {
            unsafe { ptr::write_bytes(outs[o as usize], 0, n) };
        }
    }
}

/// One full tile of the plan's live outputs:
/// `outs[o][oo..oo + TILE] = sum of gain * ins[i][io..io + TILE]`.
///
/// # Safety
/// Every pointer must be valid at its offset for `TILE` samples and no output
/// may alias an input.
pub type TileFn = unsafe fn(&[*const f32], usize, &[*mut f32], usize, &Plan);

/// The full-tile kernel for this build and CPU.
pub fn select() -> TileFn {
    #[cfg(all(feature = "intrinsics", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return tile_avx2;
    }
    tile_portable
}

#[inline(always)]
fn madd(g: f32, x: f32, acc: f32) -> f32 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        x.mul_add(g, acc)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        acc + g * x
    }
}

/// Plain Rust full-tile kernel; vectorized by the compiler for the target CPU.
///
/// # Safety
/// See [`TileFn`].
pub unsafe fn tile_portable(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan) {
    let mut start = 0;
    for (&o, &end) in plan.live_out.iter().zip(&plan.live_end) {
        let end = end as usize;
        let mut acc = [0.0f32; TILE];
        for (&i, &g) in plan.term_in[start..end].iter().zip(&plan.term_gain[start..end]) {
            let x = unsafe { &*(ins[i as usize].add(io) as *const [f32; TILE]) };
            for j in 0..TILE {
                acc[j] = madd(g, x[j], acc[j]);
            }
        }
        unsafe { ptr::copy_nonoverlapping(acc.as_ptr(), outs[o as usize].add(oo), TILE) };
        start = end;
    }
}

/// A partial tile (`len < TILE`) of the plan's live outputs.
///
/// # Safety
/// As [`TileFn`], for `len` samples.
pub unsafe fn part(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan, len: usize) {
    let mut start = 0;
    for (&o, &end) in plan.live_out.iter().zip(&plan.live_end) {
        let end = end as usize;
        let mut buf = [0.0f32; TILE];
        let acc = &mut buf[..len];
        for (&i, &g) in plan.term_in[start..end].iter().zip(&plan.term_gain[start..end]) {
            let x = unsafe { std::slice::from_raw_parts(ins[i as usize].add(io), len) };
            for (a, &v) in acc.iter_mut().zip(x) {
                *a = madd(g, v, *a);
            }
        }
        unsafe { ptr::copy_nonoverlapping(acc.as_ptr(), outs[o as usize].add(oo), len) };
        start = end;
    }
}

/// Hand-written AVX2/FMA full-tile kernel: 8 accumulator registers per output.
///
/// # Safety
/// See [`TileFn`]; the CPU must support AVX2 and FMA.
#[cfg(all(feature = "intrinsics", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn tile_avx2(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan) {
    use std::arch::x86_64::*;

    let mut start = 0;
    for (&o, &end) in plan.live_out.iter().zip(&plan.live_end) {
        let end = end as usize;
        let mut acc = [_mm256_setzero_ps(); 8];
        for (&i, &g) in plan.term_in[start..end].iter().zip(&plan.term_gain[start..end]) {
            let g = _mm256_set1_ps(g);
            let p = unsafe { ins[i as usize].add(io) };
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_fmadd_ps(g, unsafe { _mm256_loadu_ps(p.add(8 * j)) }, *a);
            }
        }
        let q = unsafe { outs[o as usize].add(oo) };
        for (j, a) in acc.iter().enumerate() {
            unsafe { _mm256_storeu_ps(q.add(8 * j), *a) };
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rebuild_within_lists_dead_only_inside_wanted() {
        // gains 3 outputs x 2 inputs: output 0 has terms, outputs 1 and 2 none.
        let mut p = Plan::with_capacity(2, 3);
        p.rebuild_within(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 0b11, 0b011);
        assert_eq!(p.live_out, [0]);
        assert_eq!(p.dead_out, [1]);
    }
}
