//! The engine's forward transform on aarch64 (the Android port): 2M real
//! samples to M + 1 bins in re/im planes, written for the phone's Cortex-A55
//! (the user, 2026-12-12: hand-written there in place of rustfft and realfft,
//! which stay everywhere else and for the inverse). That core runs in order
//! and loads 8 bytes a cycle, so a transform costs by its passes over the
//! data: realfft packs the samples, rustfft copies them bit-reversed, runs a
//! butterfly pass and radix-4 passes on interleaved pairs, realfft unpacks
//! with scalar code, and the engine splits the result into planes (16.9 us
//! for 1536 points there; this one 12.3 us, 2.65 against 3.54 at 384).
//!
//! Here the 2M samples are M complex points as they lie (x[2m] + i x[2m+1]).
//! Stockham's autosort radix 4 takes them to planes in the first pass (four
//! points across p, turned to their places in registers) and on between two
//! plane buffers (four points across q, twiddles broadcast): natural order
//! out, no reordering pass. A last pass of radix 2 or 3 (or both) finishes M
//! = 2 or 3 times a power of four; then one pass makes the real spectrum
//! from bins k and M - k: X[k] = E[k] + w^k O[k], with E and O the transforms
//! of the even and odd samples, E = (Z[k] + conj Z[M-k]) / 2 and O = (Z[k] -
//! conj Z[M-k]) / 2i.
//!
//! Where the complex transform ends in a pass of radix 2 or 3, that pass and
//! the real spectrum's are one (`real2`, `real3`): the last pass's twiddles
//! are all 1, each of its points is read once, its sums and differences are
//! made in registers and go straight into the two (or three) pairs of bins
//! they belong to. One pass over the data less, of six for 1024 points.
//!
//! The same code runs over `V4` on every target (plain arrays elsewhere: the
//! tests), so it is checked against realfft on the host and on the phone.

use std::f64::consts::PI;

/// Four floats.
pub trait V4: Copy {
    /// # Safety
    /// `p` valid for four floats.
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// `p` valid for four floats.
    unsafe fn store(self, p: *mut f32);
    /// Eight floats, the even ones and the odd ones.
    ///
    /// # Safety
    /// `p` valid for eight floats.
    unsafe fn load2(p: *const f32) -> (Self, Self);
    fn splat(x: f32) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    /// self + a b.
    fn fma(self, a: Self, b: Self) -> Self;
    /// self - a b.
    fn fms(self, a: Self, b: Self) -> Self;
    /// The four in reverse.
    fn rev(self) -> Self;
    /// Rows to columns.
    fn transpose(r: [Self; 4]) -> [Self; 4];
}

#[cfg(target_arch = "aarch64")]
pub type Fast = std::arch::aarch64::float32x4_t;
#[cfg(not(target_arch = "aarch64"))]
pub type Fast = Plain;

#[cfg(target_arch = "aarch64")]
impl V4 for std::arch::aarch64::float32x4_t {
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        unsafe { std::arch::aarch64::vld1q_f32(p) }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        unsafe { std::arch::aarch64::vst1q_f32(p, self) }
    }
    #[inline(always)]
    unsafe fn load2(p: *const f32) -> (Self, Self) {
        let v = unsafe { std::arch::aarch64::vld2q_f32(p) };
        (v.0, v.1)
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        unsafe { std::arch::aarch64::vdupq_n_f32(x) }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vaddq_f32(self, o) }
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vsubq_f32(self, o) }
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vmulq_f32(self, o) }
    }
    #[inline(always)]
    fn fma(self, a: Self, b: Self) -> Self {
        unsafe { std::arch::aarch64::vfmaq_f32(self, a, b) }
    }
    #[inline(always)]
    fn fms(self, a: Self, b: Self) -> Self {
        unsafe { std::arch::aarch64::vfmsq_f32(self, a, b) }
    }
    #[inline(always)]
    fn rev(self) -> Self {
        unsafe {
            let r = std::arch::aarch64::vrev64q_f32(self);
            std::arch::aarch64::vextq_f32::<2>(r, r)
        }
    }
    #[inline(always)]
    fn transpose(r: [Self; 4]) -> [Self; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let (a, b) = (vtrn1q_f32(r[0], r[1]), vtrn2q_f32(r[0], r[1]));
            let (c, d) = (vtrn1q_f32(r[2], r[3]), vtrn2q_f32(r[2], r[3]));
            [
                vcombine_f32(vget_low_f32(a), vget_low_f32(c)),
                vcombine_f32(vget_low_f32(b), vget_low_f32(d)),
                vcombine_f32(vget_high_f32(a), vget_high_f32(c)),
                vcombine_f32(vget_high_f32(b), vget_high_f32(d)),
            ]
        }
    }
}

/// `V4` in plain arrays (every target: the reference in tests).
#[derive(Clone, Copy)]
pub struct Plain(pub [f32; 4]);

impl V4 for Plain {
    unsafe fn load(p: *const f32) -> Self {
        Plain(std::array::from_fn(|i| unsafe { *p.add(i) }))
    }
    unsafe fn store(self, p: *mut f32) {
        for i in 0..4 {
            unsafe { *p.add(i) = self.0[i] };
        }
    }
    unsafe fn load2(p: *const f32) -> (Self, Self) {
        (Plain(std::array::from_fn(|i| unsafe { *p.add(2 * i) })), Plain(std::array::from_fn(|i| unsafe { *p.add(2 * i + 1) })))
    }
    fn splat(x: f32) -> Self {
        Plain([x; 4])
    }
    fn add(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] + o.0[i]))
    }
    fn sub(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] - o.0[i]))
    }
    fn mul(self, o: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] * o.0[i]))
    }
    fn fma(self, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] + a.0[i] * b.0[i]))
    }
    fn fms(self, a: Self, b: Self) -> Self {
        Plain(std::array::from_fn(|i| self.0[i] - a.0[i] * b.0[i]))
    }
    fn rev(self) -> Self {
        Plain([self.0[3], self.0[2], self.0[1], self.0[0]])
    }
    fn transpose(r: [Self; 4]) -> [Self; 4] {
        std::array::from_fn(|i| Plain(std::array::from_fn(|j| r[j].0[i])))
    }
}

/// One pass after the first: sequences of `n` points, `s` of them
/// interleaved, split by `radix`; its twiddles start at `tw`.
struct Pass {
    radix: usize,
    n: usize,
    s: usize,
    tw: usize,
}

/// A forward transform of 2M real samples.
pub struct Plan {
    m: usize,
    /// The first pass's twiddles: w^p, w^2p, w^3p for p in 0..M/4 (w = e^(-2 pi i / M)): six planes.
    first: Vec<f32>,
    passes: Vec<Pass>,
    /// The later passes' twiddles, per p: (radix - 1) x (re, im).
    tw: Vec<f32>,
    /// cos(pi k / M) / 2 and sin(pi k / M) / 2 for k up to M / 2 (and a vector over).
    pc: Vec<f32>,
    ps: Vec<f32>,
    /// The complex transform's last pass when it is made together with the
    /// real spectrum: its radix, 2 or 3 (it is then not among `passes`); 0
    /// when the passes end in radix 4.
    last: usize,
}

/// Two plane buffers for `Plan::forward` (re then im, M floats each).
pub struct Work {
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Work {
    /// For transforms of up to 2 `m` samples (allocates; the pages touched).
    pub fn new(m: usize) -> Work {
        let mut w = Work { a: vec![0.0; 2 * m], b: vec![0.0; 2 * m] };
        crate::engine::prefault(&mut w.a);
        crate::engine::prefault(&mut w.b);
        w
    }

    /// As new, without allocating.
    pub fn clear(&mut self) {
        self.a.fill(0.0);
        self.b.fill(0.0);
    }
}

impl Plan {
    /// The transform of 2 `m` real samples: `m` a power of four from 16,
    /// times 1, 2, 3 or 6 (what `engine::call_block` and the powers of two
    /// from 32 give); None for any other.
    pub fn new(m: usize) -> Option<Plan> {
        let mut k = 0;
        let mut t = m;
        while t % 4 == 0 {
            t /= 4;
            k += 1;
        }
        if k < 2 || ![1, 2, 3, 6].contains(&t) {
            return None;
        }
        let w = |n: usize, p: usize| {
            let a = -2.0 * PI * p as f64 / n as f64;
            (a.cos() as f32, a.sin() as f32)
        };
        let m4 = m / 4;
        let mut first = vec![0.0f32; 6 * m4];
        for p in 0..m4 {
            for j in 0..3 {
                let (re, im) = w(m, (j + 1) * p);
                first[2 * j * m4 + p] = re;
                first[(2 * j + 1) * m4 + p] = im;
            }
        }
        let (mut passes, mut tw) = (Vec::new(), Vec::new());
        let (mut n, mut s) = (m4, 4);
        let mut push = |radix: usize, n: &mut usize, s: &mut usize| {
            passes.push(Pass { radix, n: *n, s: *s, tw: tw.len() });
            for p in 0..*n / radix {
                for j in 1..radix {
                    let (re, im) = w(*n, j * p);
                    tw.extend([re, im]);
                }
            }
            *n /= radix;
            *s *= radix;
        };
        for _ in 1..k {
            push(4, &mut n, &mut s);
        }
        if t % 2 == 0 {
            push(2, &mut n, &mut s);
        }
        if t % 3 == 0 {
            push(3, &mut n, &mut s);
        }
        debug_assert!(n == 1 && s == m);
        // A last pass of radix 2 or 3 is made with the real spectrum.
        let last = match passes.last() {
            Some(p) if p.radix != 4 => passes.pop().map_or(0, |p| p.radix),
            _ => 0,
        };
        let half = m / 2 + 5;
        let pc = (0..half).map(|k| (0.5 * (PI * k as f64 / m as f64).cos()) as f32).collect();
        let ps = (0..half).map(|k| (0.5 * (PI * k as f64 / m as f64).sin()) as f32).collect();
        Some(Plan { m, first, passes, tw, pc, ps, last })
    }

    /// `x` (2M samples) to its M + 1 bins in `re` and `im`.
    pub fn forward(&self, x: &[f32], work: &mut Work, re: &mut [f32], im: &mut [f32]) {
        self.forward_with::<Fast>(x, work, re, im)
    }

    /// `forward` over a `V4`.
    pub fn forward_with<V: V4>(&self, x: &[f32], work: &mut Work, re: &mut [f32], im: &mut [f32]) {
        let m = self.m;
        assert!(x.len() >= 2 * m && work.a.len() >= 2 * m && work.b.len() >= 2 * m && re.len() > m && im.len() > m);
        // Safety: every index below is within 2M of `x` or of a work buffer
        // (M a multiple of 16, so whole vectors of four throughout), or
        // within M + 1 of `re` / `im`.
        unsafe {
            self.first_pass::<V>(x.as_ptr(), work.a.as_mut_ptr());
            let (mut src, mut dst) = (work.a.as_mut_ptr(), work.b.as_mut_ptr());
            for p in &self.passes {
                let tw = self.tw.as_ptr().add(p.tw);
                match p.radix {
                    4 => pass4::<V>(src, dst, m, p.n, p.s, tw),
                    2 => pass2::<V>(src, dst, m, p.n, p.s, tw),
                    _ => pass3::<V>(src, dst, m, p.n, p.s, tw),
                }
                (src, dst) = (dst, src);
            }
            match self.last {
                2 => self.real2::<V>(src, re.as_mut_ptr(), im.as_mut_ptr()),
                3 => self.real3::<V>(src, re.as_mut_ptr(), im.as_mut_ptr()),
                _ => self.real::<V>(src, re.as_mut_ptr(), im.as_mut_ptr()),
            }
        }
    }

    /// The first radix-4 pass: from the samples as M complex points to
    /// planes (`y`: re then im), four p at a time.
    #[inline(always)]
    unsafe fn first_pass<V: V4>(&self, x: *const f32, y: *mut f32) {
        let (m, m4) = (self.m, self.m / 4);
        let t = self.first.as_ptr();
        unsafe {
            for p in (0..m4).step_by(4) {
                let (ar, ai) = V::load2(x.add(2 * p));
                let (br, bi) = V::load2(x.add(2 * (p + m4)));
                let (cr, ci) = V::load2(x.add(2 * (p + 2 * m4)));
                let (dr, di) = V::load2(x.add(2 * (p + 3 * m4)));
                let w: [V; 6] = std::array::from_fn(|j| V::load(t.add(j * m4 + p)));
                let (o_re, o_im) = bfly4(ar, ai, br, bi, cr, ci, dr, di, w);
                // Lane p's four outputs are neighbours: 4p, 4p + 1, 4p + 2, 4p + 3.
                for (rows, plane) in [(o_re, y), (o_im, y.add(m))] {
                    for (j, v) in V::transpose(rows).into_iter().enumerate() {
                        v.store(plane.add(4 * (p + j)));
                    }
                }
            }
        }
    }

    /// From the complex transform in planes to the real one's M + 1 bins.
    #[inline(always)]
    unsafe fn real<V: V4>(&self, z: *const f32, re: *mut f32, im: *mut f32) {
        let m = self.m;
        unsafe {
            let (zr, zi) = (z, z.add(m));
            (*re, *im, *re.add(m), *im.add(m)) = (*zr + *zi, 0.0, *zr - *zi, 0.0);
            let half = V::splat(0.5);
            let mut k = 1;
            // Bins k..k + 4 with their mirrors M - k - 3..=M - k, while the two runs don't meet.
            while k + 3 < m - k - 3 {
                let (ar, ai) = (V::load(zr.add(k)), V::load(zi.add(k)));
                let (br, bi) = (V::load(zr.add(m - k - 3)).rev(), V::load(zi.add(m - k - 3)).rev());
                let (c, s) = (V::load(self.pc.as_ptr().add(k)), V::load(self.ps.as_ptr().add(k)));
                let (er, ei) = (ar.add(br).mul(half), ai.sub(bi).mul(half));
                let (or, oi) = (ai.add(bi), br.sub(ar));
                let p = c.mul(or).fma(s, oi);
                let q = c.mul(oi).fms(s, or);
                er.add(p).store(re.add(k));
                ei.add(q).store(im.add(k));
                er.sub(p).rev().store(re.add(m - k - 3));
                q.sub(ei).rev().store(im.add(m - k - 3));
                k += 4;
            }
            while k <= m - k {
                self.bins1(k, (*zr.add(k), *zi.add(k)), (*zr.add(m - k), *zi.add(m - k)), re, im);
                k += 1;
            }
        }
    }

    /// Bins k and M - k of the real spectrum from points k (`a`) and M - k
    /// (`b`) of the complex one, one pair.
    #[inline(always)]
    unsafe fn bins1(&self, k: usize, a: (f32, f32), b: (f32, f32), re: *mut f32, im: *mut f32) {
        let m = self.m;
        let ((ar, ai), (br, bi)) = (a, b);
        let (er, ei) = (0.5 * (ar + br), 0.5 * (ai - bi));
        let (or, oi) = (ai + bi, br - ar);
        let (c, s) = (self.pc[k], self.ps[k]);
        let (p, q) = (c * or + s * oi, c * oi - s * or);
        unsafe {
            (*re.add(k), *im.add(k)) = (er + p, ei + q);
            (*re.add(m - k), *im.add(m - k)) = (er - p, q - ei);
        }
    }

    /// A radix-2 last pass and the real spectrum in one. With H = M / 2 and
    /// x the passes' output, the complex transform is Z[q] = x[q] + x[q + H]
    /// and Z[q + H] = x[q] - x[q + H] (the pass's twiddles are 1). Four q
    /// rising from 1 and their four mirrors H - q falling: those sixteen
    /// points, each read once, make bins q and M - q (from Z[q] and Z[M - q]
    /// = x[H - q] - x[M - q]) and bins H - q and H + q (from Z[H - q] and
    /// Z[H + q]).
    #[inline(always)]
    unsafe fn real2<V: V4>(&self, x: *const f32, re: *mut f32, im: *mut f32) {
        let m = self.m;
        let h = m / 2;
        unsafe {
            let (xr, xi) = (x, x.add(m));
            let (pc, ps) = (self.pc.as_ptr(), self.ps.as_ptr());
            // Z[0] and Z[H]: bins 0 and M, then H.
            let (z0r, z0i) = (*xr + *xr.add(h), *xi + *xi.add(h));
            (*re, *im, *re.add(m), *im.add(m)) = (z0r + z0i, 0.0, z0r - z0i, 0.0);
            let mut q = 1;
            while q + 3 < h - q - 3 {
                let (lo, hi) = (q, h - q - 3);
                let (ar, ai) = (V::load(xr.add(lo)), V::load(xi.add(lo)));
                let (br, bi) = (V::load(xr.add(lo + h)), V::load(xi.add(lo + h)));
                let (cr, ci) = (V::load(xr.add(hi)).rev(), V::load(xi.add(hi)).rev());
                let (dr, di) = (V::load(xr.add(hi + h)).rev(), V::load(xi.add(hi + h)).rev());
                // bins q and M - q
                let (c, s) = (V::load(pc.add(lo)), V::load(ps.add(lo)));
                let o = bins4((ar.add(br), ai.add(bi)), (cr.sub(dr), ci.sub(di)), c, s);
                o[0].store(re.add(lo));
                o[1].store(im.add(lo));
                o[2].rev().store(re.add(m - lo - 3));
                o[3].rev().store(im.add(m - lo - 3));
                // bins H - q and H + q
                let (c, s) = (V::load(pc.add(hi)).rev(), V::load(ps.add(hi)).rev());
                let o = bins4((cr.add(dr), ci.add(di)), (ar.sub(br), ai.sub(bi)), c, s);
                o[0].rev().store(re.add(hi));
                o[1].rev().store(im.add(hi));
                o[2].store(re.add(h + lo));
                o[3].store(im.add(h + lo));
                q += 4;
            }
            for k in q..=h - q {
                let a = (*xr.add(k) + *xr.add(k + h), *xi.add(k) + *xi.add(k + h));
                let b = (*xr.add(h - k) - *xr.add(m - k), *xi.add(h - k) - *xi.add(m - k));
                self.bins1(k, a, b, re, im);
            }
            let zh = (*xr - *xr.add(h), *xi - *xi.add(h));
            self.bins1(h, zh, zh, re, im);
        }
    }

    /// A radix-3 last pass and the real spectrum in one. With H = M / 3 and
    /// x the passes' output, the complex transform is Z[q] = S(q), Z[q + H]
    /// = T1(q), Z[q + 2H] = T2(q) (`thirds`, the pass's twiddles being 1).
    /// Four q rising from 1 and their four mirrors H - q falling: those
    /// twenty-four points, each read once, make bins q and M - q (from S(q)
    /// and T2(H - q)), H - q and 2H + q (from S(H - q) and T2(q)), H + q and
    /// 2H - q (from T1(q) and T1(H - q)).
    #[inline(always)]
    unsafe fn real3<V: V4>(&self, x: *const f32, re: *mut f32, im: *mut f32) {
        let m = self.m;
        let h = m / 3;
        let sin60 = (3.0f64.sqrt() / 2.0) as f32;
        unsafe {
            let (xr, xi) = (x, x.add(m));
            let (pc, ps) = (self.pc.as_ptr(), self.ps.as_ptr());
            // One q: its three points' sum and the two turned differences.
            let one = |q: usize| {
                let (a, b, c) = ((*xr.add(q), *xi.add(q)), (*xr.add(q + h), *xi.add(q + h)), (*xr.add(q + 2 * h), *xi.add(q + 2 * h)));
                let (sr, si) = (b.0 + c.0, b.1 + c.1);
                let (hr, hi) = (a.0 - sr * 0.5, a.1 - si * 0.5);
                let (dr, di) = ((b.0 - c.0) * sin60, (b.1 - c.1) * sin60);
                ((a.0 + sr, a.1 + si), (hr + di, hi - dr), (hr - di, hi + dr))
            };
            // q = 0: bins 0 and M from S(0), bins H and 2H from T1(0) and T2(0).
            let (s0, t1, t2) = one(0);
            (*re, *im, *re.add(m), *im.add(m)) = (s0.0 + s0.1, 0.0, s0.0 - s0.1, 0.0);
            self.bins1(h, t1, t2, re, im);
            let (half, sin) = (V::splat(0.5), V::splat(sin60));
            let thirds = |ar: V, ai: V, br: V, bi: V, cr: V, ci: V| {
                let (sr, si) = (br.add(cr), bi.add(ci));
                let (hr, hi) = (ar.fms(sr, half), ai.fms(si, half));
                let (dr, di) = (br.sub(cr).mul(sin), bi.sub(ci).mul(sin));
                ((ar.add(sr), ai.add(si)), (hr.add(di), hi.sub(dr)), (hr.sub(di), hi.add(dr)))
            };
            let mut q = 1;
            while q + 3 < h - q - 3 {
                let (lo, hi) = (q, h - q - 3);
                let (s_lo, t1_lo, t2_lo) = thirds(
                    V::load(xr.add(lo)),
                    V::load(xi.add(lo)),
                    V::load(xr.add(lo + h)),
                    V::load(xi.add(lo + h)),
                    V::load(xr.add(lo + 2 * h)),
                    V::load(xi.add(lo + 2 * h)),
                );
                let (s_hi, t1_hi, t2_hi) = thirds(
                    V::load(xr.add(hi)).rev(),
                    V::load(xi.add(hi)).rev(),
                    V::load(xr.add(hi + h)).rev(),
                    V::load(xi.add(hi + h)).rev(),
                    V::load(xr.add(hi + 2 * h)).rev(),
                    V::load(xi.add(hi + 2 * h)).rev(),
                );
                // bins q and M - q
                let o = bins4(s_lo, t2_hi, V::load(pc.add(lo)), V::load(ps.add(lo)));
                o[0].store(re.add(lo));
                o[1].store(im.add(lo));
                o[2].rev().store(re.add(m - lo - 3));
                o[3].rev().store(im.add(m - lo - 3));
                // bins H - q and 2H + q
                let o = bins4(s_hi, t2_lo, V::load(pc.add(hi)).rev(), V::load(ps.add(hi)).rev());
                o[0].rev().store(re.add(hi));
                o[1].rev().store(im.add(hi));
                o[2].store(re.add(2 * h + lo));
                o[3].store(im.add(2 * h + lo));
                // bins H + q and 2H - q
                let o = bins4(t1_lo, t1_hi, V::load(pc.add(h + lo)), V::load(ps.add(h + lo)));
                o[0].store(re.add(h + lo));
                o[1].store(im.add(h + lo));
                o[2].rev().store(re.add(2 * h - lo - 3));
                o[3].rev().store(im.add(2 * h - lo - 3));
                q += 4;
            }
            // The q the vectors left, each with its mirror (itself at H / 2).
            for k in q..=h / 2 {
                let (s_lo, t1_lo, t2_lo) = one(k);
                let (s_hi, t1_hi, t2_hi) = one(h - k);
                self.bins1(k, s_lo, t2_hi, re, im);
                if h - k != k {
                    self.bins1(h - k, s_hi, t2_lo, re, im);
                }
                self.bins1(h + k, t1_lo, t1_hi, re, im);
            }
        }
    }
}

/// Bins k and M - k of the real spectrum, four pairs: from points k (`a`)
/// and M - k (`b`) of the complex one, with cos(pi k / M) / 2 and sin(pi k /
/// M) / 2. Gives bin k's re and im, then bin M - k's.
#[inline(always)]
fn bins4<V: V4>(a: (V, V), b: (V, V), c: V, s: V) -> [V; 4] {
    let half = V::splat(0.5);
    let ((ar, ai), (br, bi)) = (a, b);
    let (er, ei) = (ar.add(br).mul(half), ai.sub(bi).mul(half));
    let (or, oi) = (ai.add(bi), br.sub(ar));
    let p = c.mul(or).fma(s, oi);
    let q = c.mul(oi).fms(s, or);
    [er.add(p), ei.add(q), er.sub(p), q.sub(ei)]
}

/// A radix-4 butterfly on four points (planes): the sums over k of
/// x_k (-i)^(jk), times w^j for j = 1, 2, 3 (`w`: w1 re, im, w2 re, im, w3 re, im).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bfly4<V: V4>(ar: V, ai: V, br: V, bi: V, cr: V, ci: V, dr: V, di: V, w: [V; 6]) -> ([V; 4], [V; 4]) {
    let (apcr, apci, amcr, amci) = (ar.add(cr), ai.add(ci), ar.sub(cr), ai.sub(ci));
    let (bpdr, bpdi, bmdr, bmdi) = (br.add(dr), bi.add(di), br.sub(dr), bi.sub(di));
    // (a - c) - i (b - d), (a + c) - (b + d), (a - c) + i (b - d).
    let (t1r, t1i) = (amcr.add(bmdi), amci.sub(bmdr));
    let (t2r, t2i) = (apcr.sub(bpdr), apci.sub(bpdi));
    let (t3r, t3i) = (amcr.sub(bmdi), amci.add(bmdr));
    let mul = |tr: V, ti: V, wr: V, wi: V| (tr.mul(wr).fms(ti, wi), tr.mul(wi).fma(ti, wr));
    let (y1r, y1i) = mul(t1r, t1i, w[0], w[1]);
    let (y2r, y2i) = mul(t2r, t2i, w[2], w[3]);
    let (y3r, y3i) = mul(t3r, t3i, w[4], w[5]);
    ([apcr.add(bpdr), y1r, y2r, y3r], [apci.add(bpdi), y1i, y2i, y3i])
}

/// A radix-4 pass between planes: `s` interleaved sequences of `n` points
/// (`s` a multiple of four), four q at a time, the twiddles of each p broadcast.
/// (Loads issued a step ahead measured slower here: 13.1 us against 12.1 at
/// 1536 points, the registers run out.)
#[inline(always)]
unsafe fn pass4<V: V4>(x: *const f32, y: *mut f32, m: usize, n: usize, s: usize, tw: *const f32) {
    let n4 = n / 4;
    unsafe {
        for p in 0..n4 {
            let w: [V; 6] = std::array::from_fn(|j| V::splat(*tw.add(6 * p + j)));
            let (i0, o0) = (s * p, s * 4 * p);
            for q in (0..s).step_by(4) {
                let at = |k: usize| x.add(q + i0 + s * k * n4);
                let (o_re, o_im) = bfly4(
                    V::load(at(0)),
                    V::load(at(0).add(m)),
                    V::load(at(1)),
                    V::load(at(1).add(m)),
                    V::load(at(2)),
                    V::load(at(2).add(m)),
                    V::load(at(3)),
                    V::load(at(3).add(m)),
                    w,
                );
                for j in 0..4 {
                    o_re[j].store(y.add(q + o0 + s * j));
                    o_im[j].store(y.add(q + o0 + s * j + m));
                }
            }
        }
    }
}

/// A radix-2 pass between planes (see `pass4`).
#[inline(always)]
unsafe fn pass2<V: V4>(x: *const f32, y: *mut f32, m: usize, n: usize, s: usize, tw: *const f32) {
    let n2 = n / 2;
    unsafe {
        for p in 0..n2 {
            let (wr, wi) = (V::splat(*tw.add(2 * p)), V::splat(*tw.add(2 * p + 1)));
            let (i0, o0) = (s * p, s * 2 * p);
            for q in (0..s).step_by(4) {
                let (a, b) = (x.add(q + i0), x.add(q + i0 + s * n2));
                let (ar, ai, br, bi) = (V::load(a), V::load(a.add(m)), V::load(b), V::load(b.add(m)));
                let (dr, di) = (ar.sub(br), ai.sub(bi));
                ar.add(br).store(y.add(q + o0));
                ai.add(bi).store(y.add(q + o0 + m));
                dr.mul(wr).fms(di, wi).store(y.add(q + o0 + s));
                dr.mul(wi).fma(di, wr).store(y.add(q + o0 + s + m));
            }
        }
    }
}

/// A radix-3 pass between planes (see `pass4`): with u = e^(-2 pi i / 3),
/// a + b + c, (a + u b + u^2 c) w, (a + u^2 b + u c) w^2.
#[inline(always)]
unsafe fn pass3<V: V4>(x: *const f32, y: *mut f32, m: usize, n: usize, s: usize, tw: *const f32) {
    let n3 = n / 3;
    let (half, sin) = (V::splat(0.5), V::splat((3.0f64.sqrt() / 2.0) as f32));
    unsafe {
        for p in 0..n3 {
            let w: [V; 4] = std::array::from_fn(|j| V::splat(*tw.add(4 * p + j)));
            let (i0, o0) = (s * p, s * 3 * p);
            for q in (0..s).step_by(4) {
                let at = |k: usize| x.add(q + i0 + s * k * n3);
                let (ar, ai) = (V::load(at(0)), V::load(at(0).add(m)));
                let (br, bi) = (V::load(at(1)), V::load(at(1).add(m)));
                let (cr, ci) = (V::load(at(2)), V::load(at(2).add(m)));
                let (sr, si) = (br.add(cr), bi.add(ci));
                // a - (b + c) / 2 and (b - c) sin 60: the two outputs are their sum with -i and +i.
                let (hr, hi) = (ar.fms(sr, half), ai.fms(si, half));
                let (dr, di) = (br.sub(cr).mul(sin), bi.sub(ci).mul(sin));
                let (t1r, t1i) = (hr.add(di), hi.sub(dr));
                let (t2r, t2i) = (hr.sub(di), hi.add(dr));
                ar.add(sr).store(y.add(q + o0));
                ai.add(si).store(y.add(q + o0 + m));
                t1r.mul(w[0]).fms(t1i, w[1]).store(y.add(q + o0 + s));
                t1r.mul(w[1]).fma(t1i, w[0]).store(y.add(q + o0 + s + m));
                t2r.mul(w[2]).fms(t2i, w[3]).store(y.add(q + o0 + 2 * s));
                t2r.mul(w[3]).fma(t2i, w[2]).store(y.add(q + o0 + 2 * s + m));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use realfft::RealFftPlanner;

    /// Every size the engine can ask for, against realfft: the transform as
    /// it runs (NEON on aarch64) and over plain arrays.
    #[test]
    fn forward_matches_realfft_at_every_size() {
        for m in [8usize, 24, 40, 80, 160, 100, 441] {
            assert!(Plan::new(m).is_none(), "{m}");
        }
        for m in [16usize, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048] {
            let n = 2 * m;
            let mut seed = 9u32 + m as u32;
            let src: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
                })
                .collect();
            let fwd = RealFftPlanner::<f32>::new().plan_fft_forward(n);
            let mut spec = fwd.make_output_vec();
            fwd.process(&mut src.clone(), &mut spec).unwrap();
            let peak = spec.iter().fold(0.0f32, |p, c| p.max(c.re.abs()).max(c.im.abs()));
            let plan = Plan::new(m).expect("a plan");
            let mut work = Work::new(m);
            for plain in [false, true] {
                let (mut re, mut im) = (vec![7.0f32; m + 1], vec![7.0f32; m + 1]);
                if plain {
                    plan.forward_with::<Plain>(&src, &mut work, &mut re, &mut im);
                } else {
                    plan.forward(&src, &mut work, &mut re, &mut im);
                }
                let worst = spec.iter().zip(re.iter().zip(&im)).map(|(c, (r, i))| (c.re - r).abs().max((c.im - i).abs())).fold(0.0f32, f32::max);
                assert!(worst < 1e-5 * peak, "{n} points (plain arrays: {plain}): differs from realfft by {worst}, largest bin {peak}");
                assert!(im[0] == 0.0 && im[m] == 0.0, "{n} points: the first and last bins are real");
            }
        }
    }

    /// A silent window transforms to zeros (the engine relies on it for inputs it does not skip).
    #[test]
    fn silence_transforms_to_zeros() {
        let plan = Plan::new(768).unwrap();
        let mut work = Work::new(768);
        let (mut re, mut im) = (vec![1.0f32; 769], vec![1.0f32; 769]);
        plan.forward(&vec![0.0; 1536], &mut work, &mut re, &mut im);
        assert!(re.iter().chain(&im).all(|&v| v == 0.0));
    }
}

