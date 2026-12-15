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
    /// The same terms laid out for the blocked kernel (`tile_blocked`): the live outputs in
    /// groups that take the same inputs, at most `BLOCK` to a group.
    pub blk: Vec<Group>,
    /// Per group: its outputs, its inputs (ascending), and its gains `[input][output]`, an
    /// input's row `Group::stride` floats long.
    pub blk_out: Vec<u8>,
    pub blk_in: Vec<u8>,
    pub blk_gain: Vec<f32>,
    /// `fill`'s own: each live output's inputs as a mask, and whether it is in a group yet.
    masks: Vec<u64>,
    grouped: Vec<bool>,
}

/// Outputs the blocked kernel sums at once: each one's accumulator stays in a register.
pub const BLOCK: usize = 8;

/// Live outputs with the same inputs (`Plan::blk`).
#[derive(Clone, Copy, Default)]
pub struct Group {
    /// Where its outputs, inputs and gains start in `blk_out`, `blk_in` and `blk_gain`.
    pub outs: u32,
    pub ins: u32,
    pub gains: u32,
    pub n_out: u8,
    pub n_in: u8,
    /// Floats from one input's gains to the next one's: 4 or 8.
    pub stride: u8,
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
            // (every output a group of its own at worst: a row of 4 floats an input)
            blk: Vec::with_capacity(n_out),
            blk_out: Vec::with_capacity(n_out),
            blk_in: Vec::with_capacity(n_in * n_out),
            blk_gain: Vec::with_capacity(4 * n_in * n_out),
            masks: Vec::with_capacity(n_out),
            grouped: Vec::with_capacity(n_out),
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
        self.block();
    }

    /// The terms as the blocked kernel reads them. Outputs with the same inputs go into one
    /// group, in the plan's order, so a group's outputs are summed over the very terms the
    /// plan lists for each, in its order (an output's terms are its inputs ascending): no term
    /// is added and none left out. Does not allocate (`with_capacity`).
    fn block(&mut self) {
        self.blk.clear();
        self.blk_out.clear();
        self.blk_in.clear();
        self.blk_gain.clear();
        self.masks.clear();
        self.grouped.clear();
        if n_in_fits(&self.term_in) {
            let mut start = 0;
            for &end in &self.live_end {
                self.masks.push(self.term_in[start..end as usize].iter().fold(0u64, |m, &i| m | 1 << i));
                self.grouped.push(false);
                start = end as usize;
            }
        }
        for first in 0..self.masks.len() {
            if self.grouped[first] {
                continue;
            }
            let mask = self.masks[first];
            let mut next = first;
            // This mask's outputs, BLOCK at a time.
            while next < self.masks.len() {
                let mut members = [0usize; BLOCK];
                let mut n = 0;
                while next < self.masks.len() && n < BLOCK {
                    if !self.grouped[next] && self.masks[next] == mask {
                        members[n] = next;
                        n += 1;
                        self.grouped[next] = true;
                    }
                    next += 1;
                }
                if n == 0 {
                    break;
                }
                let stride = if n > 4 { 8 } else { 4 };
                let g = Group { outs: self.blk_out.len() as u32, ins: self.blk_in.len() as u32, gains: self.blk_gain.len() as u32, n_out: n as u8, n_in: mask.count_ones() as u8, stride: stride as u8 };
                for &m in &members[..n] {
                    self.blk_out.push(self.live_out[m]);
                }
                let mut left = mask;
                let mut a = 0;
                while left != 0 {
                    self.blk_in.push(left.trailing_zeros() as u8);
                    left &= left - 1;
                    for j in 0..stride {
                        // (an output's a-th term is its a-th input)
                        let gain = if j < n {
                            let m = members[j];
                            let start = if m == 0 { 0 } else { self.live_end[m - 1] as usize };
                            self.term_gain[start + a]
                        } else {
                            0.0
                        };
                        self.blk_gain.push(gain);
                    }
                    a += 1;
                }
                self.blk.push(g);
            }
        }
    }
}

/// Inputs as a 64-bit mask: every index below 64 (the plans of this crate: at most 64 inputs).
fn n_in_fits(term_in: &[u8]) -> bool {
    term_in.iter().all(|&i| i < 64)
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

/// The full-tile kernel for inputs that lie together: every input's tile in one stretch of
/// memory, an input after the other (`render`'s tile-major scene). On aarch64 the blocked
/// kernel, which reads four samples of every input in turn: over inputs that are pages apart
/// (a row an input) each of those reads is another page, and the plain kernel, which reads one
/// input's whole tile at a time, is the faster one there (measured on the phone: 77 thousand
/// first-level TLB refills a 20 ms cycle in this stage with either kernel over rows).
pub fn select_compact() -> TileFn {
    #[cfg(target_arch = "aarch64")]
    {
        tile_blocked
    }
    #[cfg(not(target_arch = "aarch64"))]
    select()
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

/// The full-tile kernel for aarch64 (the Android port), written for the phone's Cortex-A55,
/// which runs in order and loads 8 bytes a cycle: what costs there is every byte loaded.
/// `tile_portable` (16 accumulator registers for one output's tile) loads an input's tile
/// again for every output: 256 bytes for 64 products. Here four samples of an input are loaded
/// once for a group of up to `BLOCK` outputs, whose accumulators for those four samples are the
/// registers; the input's gains for the group come as one or two vectors and multiply by
/// element: 48 bytes for 32 products. Every output's sum is the plan's own, term by term in
/// its order, each a fused multiply-add onto the sum so far: the same bits as `tile_portable`
/// on this target (`blocked_is_the_plan_term_by_term`).
///
/// # Safety
/// See [`TileFn`].
#[cfg(target_arch = "aarch64")]
pub unsafe fn tile_blocked(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan) {
    unsafe {
        if plan.blk.is_empty() {
            // (a plan `block` did not lay out: an input index beyond its masks)
            return tile_portable(ins, io, outs, oo, plan);
        }
        blocked(ins, io, outs, oo, plan, TILE);
    }
}

/// A partial tile (`len < TILE`) for inputs that lie together (`select_compact`): `part`'s
/// sums. On aarch64 the blocked kernel's walk for the samples in fours (the same bits as
/// `part`, as `tile_blocked` has `tile_portable`'s) and one sample at a time past them: a
/// 480-frame call (a 10 ms mix cycle) ends in half a tile.
///
/// # Safety
/// As [`part`].
pub unsafe fn part_compact(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if !plan.blk.is_empty() {
            let fours = len & !3;
            blocked(ins, io, outs, oo, plan, fours);
            if fours < len {
                // (the samples left over: the plan's sums again, a fused multiply-add a term)
                let mut start = 0;
                for (&o, &end) in plan.live_out.iter().zip(&plan.live_end) {
                    let end = end as usize;
                    for t in fours..len {
                        let mut acc = 0.0f32;
                        for (&i, &g) in plan.term_in[start..end].iter().zip(&plan.term_gain[start..end]) {
                            acc = madd(g, *ins[i as usize].add(io + t), acc);
                        }
                        *outs[o as usize].add(oo + t) = acc;
                    }
                    start = end;
                }
            }
            return;
        }
    }
    unsafe { part(ins, io, outs, oo, plan, len) }
}

/// `tile_blocked`'s walk over the plan's groups for the first `len` samples of a tile (a
/// multiple of four).
///
/// # Safety
/// As [`TileFn`] for `len` samples; the plan has its groups (`Plan::block`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn blocked(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan, len: usize) {
    use std::arch::aarch64::*;
    unsafe {
        let z = vdupq_n_f32(0.0);
        for g in &plan.blk {
            let (n_in, n_out) = (g.n_in as usize, g.n_out as usize);
            let gi = plan.blk_in.as_ptr().add(g.ins as usize);
            let go = plan.blk_out.as_ptr().add(g.outs as usize);
            let gp = plan.blk_gain.as_ptr().add(g.gains as usize);
            // The group's inputs and outputs at the tile.
            let mut xp = [ptr::null::<f32>(); 64];
            for (a, p) in xp.iter_mut().enumerate().take(n_in) {
                *p = ins[*gi.add(a) as usize].add(io);
            }
            let mut yp = [ptr::null_mut::<f32>(); BLOCK];
            for (j, p) in yp.iter_mut().enumerate().take(n_out) {
                *p = outs[*go.add(j) as usize].add(oo);
            }
            if n_out > 4 {
                for q in (0..len).step_by(4) {
                    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7) = (z, z, z, z, z, z, z, z);
                    for (a, &p) in xp.iter().enumerate().take(n_in) {
                        let x = vld1q_f32(p.add(q));
                        let lo = vld1q_f32(gp.add(8 * a));
                        let hi = vld1q_f32(gp.add(8 * a + 4));
                        s0 = vfmaq_laneq_f32::<0>(s0, x, lo);
                        s1 = vfmaq_laneq_f32::<1>(s1, x, lo);
                        s2 = vfmaq_laneq_f32::<2>(s2, x, lo);
                        s3 = vfmaq_laneq_f32::<3>(s3, x, lo);
                        s4 = vfmaq_laneq_f32::<0>(s4, x, hi);
                        s5 = vfmaq_laneq_f32::<1>(s5, x, hi);
                        s6 = vfmaq_laneq_f32::<2>(s6, x, hi);
                        s7 = vfmaq_laneq_f32::<3>(s7, x, hi);
                    }
                    for (j, s) in [s0, s1, s2, s3, s4, s5, s6, s7].into_iter().enumerate().take(n_out) {
                        vst1q_f32(yp[j].add(q), s);
                    }
                }
            } else {
                for q in (0..len).step_by(4) {
                    let (mut s0, mut s1, mut s2, mut s3) = (z, z, z, z);
                    for (a, &p) in xp.iter().enumerate().take(n_in) {
                        let x = vld1q_f32(p.add(q));
                        let lo = vld1q_f32(gp.add(4 * a));
                        s0 = vfmaq_laneq_f32::<0>(s0, x, lo);
                        s1 = vfmaq_laneq_f32::<1>(s1, x, lo);
                        s2 = vfmaq_laneq_f32::<2>(s2, x, lo);
                        s3 = vfmaq_laneq_f32::<3>(s3, x, lo);
                    }
                    for (j, s) in [s0, s1, s2, s3].into_iter().enumerate().take(n_out) {
                        vst1q_f32(yp[j].add(q), s);
                    }
                }
            }
        }
    }
}

/// `tile_blocked`'s walk over the plan's groups in plain arithmetic (its tests on a host that
/// is not aarch64): every product a fused multiply-add onto the output's sum so far.
///
/// # Safety
/// See [`TileFn`].
#[cfg(test)]
pub unsafe fn tile_blocked_plain(ins: &[*const f32], io: usize, outs: &[*mut f32], oo: usize, plan: &Plan) {
    for g in &plan.blk {
        let gin = &plan.blk_in[g.ins as usize..][..g.n_in as usize];
        let gout = &plan.blk_out[g.outs as usize..][..g.n_out as usize];
        let stride = g.stride as usize;
        for t in 0..TILE {
            let mut sum = [0.0f32; BLOCK];
            for (a, &i) in gin.iter().enumerate() {
                let x = unsafe { *ins[i as usize].add(io + t) };
                for (j, s) in sum.iter_mut().enumerate().take(stride) {
                    *s = x.mul_add(plan.blk_gain[g.gains as usize + a * stride + j], *s);
                }
            }
            for (j, &o) in gout.iter().enumerate() {
                unsafe { *outs[o as usize].add(oo + t) = sum[j] };
            }
        }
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

    /// A plan's outputs, term by term in the plan's order, each product a fused multiply-add
    /// onto the sum so far: what `tile_portable` computes on aarch64.
    fn term_by_term(ins: &[Vec<f32>], plan: &Plan, n_out: usize) -> Vec<Vec<f32>> {
        let mut outs = vec![vec![f32::NAN; TILE]; n_out];
        let mut start = 0;
        for (&o, &end) in plan.live_out.iter().zip(&plan.live_end) {
            for t in 0..TILE {
                let mut acc = 0.0f32;
                for (&i, &g) in plan.term_in[start..end as usize].iter().zip(&plan.term_gain[start..end as usize]) {
                    acc = ins[i as usize][t].mul_add(g, acc);
                }
                outs[o as usize][t] = acc;
            }
            start = end as usize;
        }
        outs
    }

    /// Gains with whole rows and columns of zeros, single zeros, outputs that share their
    /// inputs and outputs that do not, inputs without signal and outputs that are not wanted.
    fn cases() -> Vec<(usize, usize, Vec<f32>, u64, u64)> {
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0 - 0.5
        };
        let mut out = Vec::new();
        for (n_in, n_out) in [(64usize, 28usize), (35, 35), (64, 2), (3, 1), (64, 64), (9, 13)] {
            for kind in 0..4 {
                let mut g = vec![0.0f32; n_in * n_out];
                for o in 0..n_out {
                    for i in 0..n_in {
                        let zero = match kind {
                            0 => false,
                            // the sine harmonics of an output on the median plane
                            1 => o % 5 == 0 && i % 3 == 1,
                            // every output its own inputs
                            2 => (i + o) % 7 == 0 || i == o,
                            _ => o % 2 == 0 || i % 2 == 0,
                        };
                        g[o * n_in + i] = if zero { 0.0 } else { rnd() };
                    }
                }
                let all_in = if n_in == 64 { u64::MAX } else { (1 << n_in) - 1 };
                let all_out = if n_out == 64 { u64::MAX } else { (1 << n_out) - 1 };
                out.push((n_in, n_out, g.clone(), all_in, all_out));
                out.push((n_in, n_out, g, all_in & 0xf0f3_3c5a_96e1_7b2d, all_out & 0x3fff_ffff_ffff_fff5));
            }
        }
        out
    }

    #[test]
    fn blocked_is_the_plan_term_by_term() {
        for (case, (n_in, n_out, gains, active, wanted)) in cases().into_iter().enumerate() {
            let mut plan = Plan::with_capacity(n_in, n_out);
            plan.rebuild(&gains, n_in, active, wanted);
            // Every live output once, with the plan's inputs and gains.
            let mut seen = 0u64;
            for g in &plan.blk {
                for &o in &plan.blk_out[g.outs as usize..][..g.n_out as usize] {
                    assert_eq!(seen >> o & 1, 0, "case {case}: output {o} twice");
                    seen |= 1 << o;
                }
                assert!(g.n_out as usize <= BLOCK && g.n_in > 0);
            }
            assert_eq!(seen, plan.live_mask, "case {case}");
            let ins: Vec<Vec<f32>> = (0..n_in).map(|i| (0..TILE).map(|t| ((i * 131 + t * 17) % 97) as f32 * 1e-3 - 0.04 + if t == i { 1e-30 } else { 0.0 }).collect()).collect();
            let want = term_by_term(&ins, &plan, n_out);
            let ip: Vec<*const f32> = ins.iter().map(|v| v.as_ptr()).collect();
            let mut got = vec![vec![f32::NAN; TILE]; n_out];
            let op: Vec<*mut f32> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
            unsafe { tile_blocked_plain(&ip, 0, &op, 0, &plan) };
            #[cfg(target_arch = "aarch64")]
            {
                let mut neon = vec![vec![f32::NAN; TILE]; n_out];
                let np: Vec<*mut f32> = neon.iter_mut().map(|v| v.as_mut_ptr()).collect();
                unsafe { tile_blocked(&ip, 0, &np, 0, &plan) };
                let mut port = vec![vec![f32::NAN; TILE]; n_out];
                let pp: Vec<*mut f32> = port.iter_mut().map(|v| v.as_mut_ptr()).collect();
                unsafe { tile_portable(&ip, 0, &pp, 0, &plan) };
                for o in 0..n_out {
                    assert!(neon[o].iter().zip(&want[o]).all(|(a, b)| a.to_bits() == b.to_bits()), "case {case}: the blocked kernel's output {o}");
                    assert!(port[o].iter().zip(&want[o]).all(|(a, b)| a.to_bits() == b.to_bits()), "case {case}: the portable kernel's output {o}");
                }
            }
            for o in 0..n_out {
                assert!(got[o].iter().zip(&want[o]).all(|(a, b)| a.to_bits() == b.to_bits()), "case {case}: output {o}");
            }
        }
    }

    /// A partial tile of inputs that lie together is `part`'s to the bit at every length: on
    /// aarch64 the blocked walk for the samples in fours and one at a time past them.
    #[test]
    fn a_partial_tile_of_inputs_together_is_parts() {
        for (case, (n_in, n_out, gains, active, wanted)) in cases().into_iter().enumerate() {
            let mut plan = Plan::with_capacity(n_in, n_out);
            plan.rebuild(&gains, n_in, active, wanted);
            let ins: Vec<Vec<f32>> = (0..n_in).map(|i| (0..TILE).map(|t| ((i * 131 + t * 17) % 97) as f32 * 1e-3 - 0.04 + if t == i { 1e-30 } else { 0.0 }).collect()).collect();
            let ip: Vec<*const f32> = ins.iter().map(|v| v.as_ptr()).collect();
            for len in [1usize, 3, 4, 31, 32, 33, 62, 63] {
                let mut want = vec![vec![f32::NAN; TILE]; n_out];
                let wp: Vec<*mut f32> = want.iter_mut().map(|v| v.as_mut_ptr()).collect();
                unsafe { part(&ip, 0, &wp, 0, &plan, len) };
                let mut got = vec![vec![f32::NAN; TILE]; n_out];
                let gp: Vec<*mut f32> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
                unsafe { part_compact(&ip, 0, &gp, 0, &plan, len) };
                for o in 0..n_out {
                    assert!(got[o].iter().zip(&want[o]).all(|(a, b)| a.to_bits() == b.to_bits()), "case {case}, {len} samples: output {o}");
                }
            }
        }
    }

    #[test]
    fn rebuild_within_lists_dead_only_inside_wanted() {
        // gains 3 outputs x 2 inputs: output 0 has terms, outputs 1 and 2 none.
        let mut p = Plan::with_capacity(2, 3);
        p.rebuild_within(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 0b11, 0b011);
        assert_eq!(p.live_out, [0]);
        assert_eq!(p.dead_out, [1]);
    }
}
