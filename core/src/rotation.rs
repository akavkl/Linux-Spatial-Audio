//! Rotation of the 7th-order scene (ACN, SN3D, no Condon-Shortley phase): the
//! matrix M(R) with sh(R·d) = M(R)·sh(d) for every direction d, for a 3x3
//! rotation R of direction vectors (x front, y left, z up; `geometry::unit`).
//! M is block-diagonal: band l is a (2l+1)x(2l+1) block, the same for N3D and
//! SN3D (they differ by one factor per band). Built by the recursion of Ivanic
//! and Ruedenberg (J. Phys. Chem. 100 (1996) 6342, with the 1998 errata):
//! band 1 from R, each band from the one before, in f64. No allocation: the
//! caller owns the buffer (`COEFFS` values, band after band, row-major).
//!
//! The Android port turns a head pose into the scene's counter-rotation
//! with it; Linux does not use it yet.

use crate::sh::{NCH, ORDER};

/// Coefficients of M: the sum of (2l+1)^2 over bands 0..=ORDER (680 at order 7).
pub const COEFFS: usize = band_offset(ORDER + 1);

/// Where band `l`'s block starts in M.
pub const fn band_offset(l: usize) -> usize {
    // sum_{k<l} (2k+1)^2 = l(2l-1)(2l+1)/3 = (4l^3 - l)/3
    (4 * l * l * l - l) / 3
}

/// R for a rotation vector (axis x angle, radians), by Rodrigues' formula;
/// near zero, its series (so a zero vector is exactly the identity).
pub fn from_vector(r: [f64; 3]) -> [[f64; 3]; 3] {
    let t2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let (a, b) = if t2 < 1e-16 {
        // sin t / t and (1 - cos t) / t^2 to second order.
        (1.0 - t2 / 6.0, 0.5 - t2 / 24.0)
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    let [x, y, z] = r;
    [
        [1.0 - b * (y * y + z * z), b * x * y - a * z, b * x * z + a * y],
        [b * x * y + a * z, 1.0 - b * (x * x + z * z), b * y * z - a * x],
        [b * x * z - a * y, b * y * z + a * x, 1.0 - b * (x * x + y * y)],
    ]
}

/// The recurrence's factors u, v and w for every entry of bands 2 and up:
/// they depend on the entry alone, not on R (three square roots and three
/// divisions an entry, 121 us a matrix on the phone's Cortex-A55 when they
/// were computed per call). Built at the first `matrix` (held in the
/// static: no allocation), which a host makes on a setup thread.
static UVW: std::sync::OnceLock<[[f64; 3]; COEFFS]> = std::sync::OnceLock::new();

fn uvw() -> &'static [[f64; 3]; COEFFS] {
    UVW.get_or_init(|| {
        let mut t = [[0.0; 3]; COEFFS];
        for l in 2..=ORDER {
            let (n, li) = (2 * l + 1, l as i64);
            for mm in -li..=li {
                for mp in -li..=li {
                    let am = mm.abs();
                    let d = (mm == 0) as i64 as f64;
                    let denom = if mp.abs() < li { ((li + mp) * (li - mp)) as f64 } else { ((2 * li) * (2 * li - 1)) as f64 };
                    let u = (((li + mm) * (li - mm)) as f64 / denom).sqrt();
                    let v = 0.5 * ((1.0 + d) * ((li + am - 1) * (li + am)) as f64 / denom).sqrt() * (1.0 - 2.0 * d);
                    let w = -0.5 * (((li - am - 1) * (li - am)) as f64 / denom).sqrt() * (1.0 - d);
                    t[band_offset(l) + ((mm + li) as usize) * n + (mp + li) as usize] = [u, v, w];
                }
            }
        }
        t
    })
}

/// M(R) into `m`: band 0 is 1, band 1 is R in ACN order (y, z, x), and band l
/// from band l - 1. Real-time safe once it has run once in the process.
pub fn matrix(r: &[[f64; 3]; 3], m: &mut [f64; COEFFS]) {
    let uvw = uvw();
    m[0] = 1.0;
    // Band 1, indices -1..=1 for (y, z, x): R's rows and columns permuted.
    const P: [usize; 3] = [1, 2, 0];
    let b1 = band_offset(1);
    for i in 0..3 {
        for j in 0..3 {
            m[b1 + 3 * i + j] = r[P[i]][P[j]];
        }
    }
    for l in 2..=ORDER {
        let (prev, cur) = m.split_at_mut(band_offset(l));
        let prev = &prev[band_offset(l - 1)..];
        let r1 = |i: i64, j: i64| prev_band1(r, i, j);
        let n = 2 * l + 1;
        let li = l as i64;
        for mm in -li..=li {
            for mp in -li..=li {
                let [u, v, w] = uvw[band_offset(l) + ((mm + li) as usize) * n + (mp + li) as usize];
                let p = |i: i64, a: i64, b: i64| -> f64 {
                    let at = |a: i64, b: i64| prev[((a + li - 1) * (2 * li - 1) + (b + li - 1)) as usize];
                    if b == li {
                        r1(i, 1) * at(a, li - 1) - r1(i, -1) * at(a, -li + 1)
                    } else if b == -li {
                        r1(i, 1) * at(a, -li + 1) + r1(i, -1) * at(a, li - 1)
                    } else {
                        r1(i, 0) * at(a, b)
                    }
                };
                let mut val = 0.0;
                if u != 0.0 {
                    val += u * p(0, mm, mp);
                }
                if v != 0.0 {
                    let vv = if mm == 0 {
                        p(1, 1, mp) + p(-1, -1, mp)
                    } else if mm > 0 {
                        // (1 + d1).sqrt(): sqrt 2 for m = 1, else 1.
                        let d1 = (mm == 1) as i64 as f64;
                        p(1, mm - 1, mp) * (if mm == 1 { std::f64::consts::SQRT_2 } else { 1.0 }) - p(-1, -mm + 1, mp) * (1.0 - d1)
                    } else {
                        let d1 = (mm == -1) as i64 as f64;
                        p(1, mm + 1, mp) * (1.0 - d1) + p(-1, -mm - 1, mp) * (if mm == -1 { std::f64::consts::SQRT_2 } else { 1.0 })
                    };
                    val += v * vv;
                }
                if w != 0.0 {
                    let ww = if mm > 0 { p(1, mm + 1, mp) + p(-1, -mm - 1, mp) } else { p(1, mm - 1, mp) - p(-1, -mm + 1, mp) };
                    val += w * ww;
                }
                cur[((mm + li) as usize) * n + (mp + li) as usize] = val;
            }
        }
    }
}

/// Band 1's entry (i, j), indices -1..=1, read from R (the same as `m`'s band-1 block).
#[inline(always)]
fn prev_band1(r: &[[f64; 3]; 3], i: i64, j: i64) -> f64 {
    const P: [usize; 3] = [1, 2, 0];
    r[P[(i + 1) as usize]][P[(j + 1) as usize]]
}

/// y = M·x for one set of 64 coefficients.
pub fn apply(m: &[f64; COEFFS], x: &[f64; NCH], y: &mut [f64; NCH]) {
    for l in 0..=ORDER {
        let (n, o, c) = (2 * l + 1, band_offset(l), l * l);
        for i in 0..n {
            y[c + i] = (0..n).map(|j| m[o + i * n + j] * x[c + j]).sum();
        }
    }
}

/// Floats of a `Turn`'s tables: per band l, 2l + 1 rows of the band's width
/// rounded up to four.
const TURN_LEN: usize = {
    let (mut n, mut l) = (0, 0);
    while l <= ORDER {
        n += (2 * l + 1) * (2 * l + 1usize).next_multiple_of(4);
        l += 1;
    }
    n
};

const fn turn_offset(l: usize) -> usize {
    let (mut n, mut k) = (0, 0);
    while k < l {
        n += (2 * k + 1) * (2 * k + 1usize).next_multiple_of(4);
        k += 1;
    }
    n
}

/// One call's rotation of a scene, as its kernel reads it: per band, per
/// output row, the matrix at the call's start (`a`) and its change over the
/// call (`d`), single precision, each row padded to whole vectors of four
/// with zeros. Sample t of n plays `a + d (t + 1) / n`: the last one the
/// target matrix. A host sets it per call (`render::Instance::scene_turn_mut`:
/// the Android port's head pose); the identity costs nothing.
pub struct Turn {
    a: [f32; TURN_LEN],
    d: [f32; TURN_LEN],
    /// The matrix changes over the call.
    moving: bool,
    /// It is the identity throughout: nothing to do.
    identity: bool,
    /// Counts `set`s (never 0): what was computed for a turn is for this one.
    serial: u32,
}

impl Turn {
    pub fn new() -> Turn {
        let mut t = Turn { a: [0.0; TURN_LEN], d: [0.0; TURN_LEN], moving: false, identity: true, serial: 0 };
        let mut m = [0.0; COEFFS];
        matrix(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &mut m);
        t.set(&m, &m);
        t
    }

    /// From the matrix `from` at the call's start to `to` at its end.
    pub fn set(&mut self, from: &[f64; COEFFS], to: &[f64; COEFFS]) {
        (self.moving, self.identity) = (false, true);
        for l in 0..=ORDER {
            let (w, o, at) = (2 * l + 1, band_offset(l), turn_offset(l));
            let row = w.next_multiple_of(4);
            for i in 0..w {
                for j in 0..w {
                    let (a, b) = (from[o + i * w + j] as f32, to[o + i * w + j] as f32);
                    self.a[at + i * row + j] = a;
                    self.d[at + i * row + j] = b - a;
                    self.moving |= b != a;
                    self.identity &= a == if i == j { 1.0 } else { 0.0 };
                }
            }
        }
        self.identity &= !self.moving;
        self.serial = self.serial.wrapping_add(1).max(1);
    }

    /// It leaves a scene as it is (`rotate_scene` then does nothing).
    pub fn is_identity(&self) -> bool {
        self.identity
    }

    pub fn moving(&self) -> bool {
        self.moving
    }

    /// At rest on a rotation that is not the identity: the same matrix
    /// throughout the call. Such a turn can be applied to what makes the
    /// scene instead of to the scene (`apply`; `objects::Objects`' gains).
    pub fn still(&self) -> bool {
        !self.moving && !self.identity
    }

    /// Which `set` this is (never 0).
    pub fn serial(&self) -> u32 {
        self.serial
    }

    /// `y` = the matrix at the call's start times `x`, one set of
    /// coefficients (a source's gains): the scene of a source with gains `y`
    /// is the turned scene of the source with gains `x`.
    pub fn apply(&self, x: &[f32; NCH], y: &mut [f32; NCH]) {
        for l in 0..=ORDER {
            let (w, at, c) = (2 * l + 1, turn_offset(l), l * l);
            let row = w.next_multiple_of(4);
            for i in 0..w {
                let coeffs = &self.a[at + i * row..at + i * row + w];
                y[c + i] = coeffs.iter().zip(&x[c..c + w]).map(|(a, v)| a * v).sum();
            }
        }
    }
}

impl Default for Turn {
    fn default() -> Turn {
        Turn::new()
    }
}

/// A scene rotated in place by `turn`: `x` holds `(order + 1)^2` planar
/// channels of `n` samples, `stride` apart. No allocation, no scratch: a
/// band's inputs are read before its outputs are written.
///
/// On aarch64 (the Android port's phone) four samples at a time: a band's
/// channels are loaded once and stay in registers for all its output rows,
/// each row loads its coefficients four at a time and multiplies by
/// element, in independent chains (the Cortex-A55 runs in order and loads 8
/// bytes a cycle: `objects`' tile kernel, the same shape). A matrix that
/// moves takes a second sum: `y = sum a x + w sum d x`.
pub fn rotate_scene(turn: &Turn, order: usize, x: &mut [f32], stride: usize, n: usize) {
    rotate_scene_at(turn, order, x, stride, 0, n, n)
}

/// `rotate_scene` for the `n` samples from sample `t0` of a call of `total`
/// (a call rendered in pieces): sample t of the piece plays `a + d (t0 + t +
/// 1) / total`.
pub fn rotate_scene_at(turn: &Turn, order: usize, x: &mut [f32], stride: usize, t0: usize, n: usize, total: usize) {
    if turn.identity || n == 0 {
        return;
    }
    let order = order.min(ORDER);
    assert!(n <= stride && x.len() >= ((order + 1) * (order + 1) - 1) * stride + n);
    let inv_n = 1.0 / total.max(1) as f32;
    let first = t0;
    #[cfg(target_arch = "aarch64")]
    let done = {
        let whole = n / 4 * 4;
        for l in 0..=order {
            let w = 2 * l + 1;
            let mut rows = [std::ptr::null_mut::<f32>(); 2 * ORDER + 1];
            for (j, r) in rows.iter_mut().enumerate().take(w) {
                *r = x[(l * l + j) * stride..].as_mut_ptr();
            }
            let f = neon::BAND[turn.moving as usize][w.div_ceil(4) - 1];
            // Safety: every row holds `n` >= `whole` samples; the tables hold the band's rows.
            unsafe { f(&rows[..w], turn.a.as_ptr().add(turn_offset(l)), turn.d.as_ptr().add(turn_offset(l)), whole, first, inv_n) };
        }
        whole
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    // The rest (every sample elsewhere): a tile of the band's inputs aside, then its rows.
    const T: usize = 64;
    let mut t0 = done;
    while t0 < n {
        let len = T.min(n - t0);
        for l in 0..=order {
            let (w, at) = (2 * l + 1, turn_offset(l));
            let row = w.next_multiple_of(4);
            let mut v = [[0.0f32; T]; 2 * ORDER + 1];
            for (j, vj) in v.iter_mut().enumerate().take(w) {
                vj[..len].copy_from_slice(&x[(l * l + j) * stride + t0..][..len]);
            }
            for i in 0..w {
                let (mut p, mut q) = ([0.0f32; T], [0.0f32; T]);
                for (j, vj) in v.iter().enumerate().take(w) {
                    let (a, d) = (turn.a[at + i * row + j], turn.d[at + i * row + j]);
                    for t in 0..len {
                        p[t] += a * vj[t];
                        q[t] += d * vj[t];
                    }
                }
                let y = &mut x[(l * l + i) * stride + t0..][..len];
                for t in 0..len {
                    y[t] = p[t] + q[t] * ((first + t0 + t + 1) as f32 * inv_n);
                }
            }
        }
        t0 += len;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    pub type Band = unsafe fn(&[*mut f32], *const f32, *const f32, usize, usize, f32);

    /// One band (`x.len()` = 2l + 1 channels) rotated in place for `n`
    /// samples (a multiple of four) from sample `t0` of the call:
    /// coefficient rows `[w][4 NV]`.
    #[inline(always)]
    unsafe fn band<const NV: usize, const MOVING: bool>(x: &[*mut f32], a: *const f32, d: *const f32, n: usize, t0: usize, inv_n: f32) {
        unsafe {
            let w = x.len();
            let z = vdupq_n_f32(0.0);
            let step = vdupq_n_f32(4.0 * inv_n);
            let t = t0 as f32;
            let mut r = vmulq_n_f32(vld1q_f32([t + 1.0, t + 2.0, t + 3.0, t + 4.0].as_ptr()), inv_n);
            for q in 0..n / 4 {
                let mut v = [z; 16];
                for (j, &p) in x.iter().enumerate().take(4 * NV) {
                    v[j] = vld1q_f32(p.add(4 * q));
                }
                for i in 0..w {
                    let ap = a.add(i * 4 * NV);
                    // The row's coefficients first, then its multiply-adds
                    // (one issued right behind the load it reads waits).
                    let g: [float32x4_t; NV] = std::array::from_fn(|k| vld1q_f32(ap.add(4 * k)));
                    let y = if MOVING {
                        let dp = d.add(i * 4 * NV);
                        let h: [float32x4_t; NV] = std::array::from_fn(|k| vld1q_f32(dp.add(4 * k)));
                        let (mut a0, mut a1, mut b0, mut b1) = (z, z, z, z);
                        for k in 0..NV {
                            a0 = vfmaq_laneq_f32::<0>(a0, v[4 * k], g[k]);
                            b0 = vfmaq_laneq_f32::<0>(b0, v[4 * k], h[k]);
                            a1 = vfmaq_laneq_f32::<1>(a1, v[4 * k + 1], g[k]);
                            b1 = vfmaq_laneq_f32::<1>(b1, v[4 * k + 1], h[k]);
                            a0 = vfmaq_laneq_f32::<2>(a0, v[4 * k + 2], g[k]);
                            b0 = vfmaq_laneq_f32::<2>(b0, v[4 * k + 2], h[k]);
                            a1 = vfmaq_laneq_f32::<3>(a1, v[4 * k + 3], g[k]);
                            b1 = vfmaq_laneq_f32::<3>(b1, v[4 * k + 3], h[k]);
                        }
                        vfmaq_f32(vaddq_f32(a0, a1), vaddq_f32(b0, b1), r)
                    } else {
                        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
                        for k in 0..NV {
                            a0 = vfmaq_laneq_f32::<0>(a0, v[4 * k], g[k]);
                            a1 = vfmaq_laneq_f32::<1>(a1, v[4 * k + 1], g[k]);
                            a2 = vfmaq_laneq_f32::<2>(a2, v[4 * k + 2], g[k]);
                            a3 = vfmaq_laneq_f32::<3>(a3, v[4 * k + 3], g[k]);
                        }
                        vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))
                    };
                    vst1q_f32(x[i].add(4 * q), y);
                }
                r = vaddq_f32(r, step);
            }
        }
    }

    unsafe fn b<const NV: usize, const MOVING: bool>(x: &[*mut f32], a: *const f32, d: *const f32, n: usize, t0: usize, inv_n: f32) {
        unsafe { band::<NV, MOVING>(x, a, d, n, t0, inv_n) }
    }

    /// `[the matrix moves][coefficient vectors per row - 1]`.
    pub static BAND: [[Band; 4]; 2] = [[b::<1, false>, b::<2, false>, b::<3, false>, b::<4, false>], [b::<1, true>, b::<2, true>, b::<3, true>, b::<4, true>]];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sh;

    /// A scene turned by a `Turn` is its sources turned.
    #[test]
    fn the_scene_turns_as_its_sources_do() {
        let rot = from_vector([0.3, -0.7, 1.1]);
        let mut m = [0.0; COEFFS];
        matrix(&rot, &mut m);
        let n = 5;
        let (az, el) = (40.0, 15.0);
        let s = sh::sh(az, el);
        let mut x = vec![0.0f32; NCH * n];
        for c in 0..NCH {
            for t in 0..n {
                x[c * n + t] = s[c] as f32;
            }
        }
        let mut turn = Turn::new();
        turn.set(&m, &m);
        rotate_scene(&turn, 7, &mut x, n, n);
        let u = crate::geometry::unit(az, el);
        let d: [f64; 3] = std::array::from_fn(|i| rot[i][0] * u[0] + rot[i][1] * u[1] + rot[i][2] * u[2]);
        let want = sh::sh(d[1].atan2(d[0]).to_degrees(), d[2].atan2(d[0].hypot(d[1])).to_degrees());
        for c in 0..NCH {
            assert!((x[c * n] as f64 - want[c]).abs() < 1e-5, "ACN {c}");
        }
    }

    /// A turn at rest applied to a source's gains gives the gains of the
    /// turned scene: turning the scene of one constant source equals it.
    #[test]
    fn a_turn_at_rest_applies_to_gains_as_to_the_scene() {
        let mut m = [0.0; COEFFS];
        matrix(&from_vector([0.4, 0.1, -0.9]), &mut m);
        let mut turn = Turn::new();
        assert!(!turn.still() && !turn.moving());
        let before = turn.serial();
        turn.set(&m, &m);
        assert!(turn.still() && turn.serial() != before && turn.serial() != 0);
        let g: [f32; NCH] = std::array::from_fn(|c| ((c * 37 % 101) as f32 / 101.0 - 0.5) * 0.8);
        let mut rotated = [0.0f32; NCH];
        turn.apply(&g, &mut rotated);
        let n = 8;
        let mut scene: Vec<f32> = (0..NCH).flat_map(|c| vec![g[c]; n]).collect();
        rotate_scene(&turn, 7, &mut scene, n, n);
        for c in 0..NCH {
            assert!((scene[c * n + 3] - rotated[c]).abs() < 1e-6, "ACN {c}: {} vs {}", scene[c * n + 3], rotated[c]);
        }
        let mut m2 = [0.0; COEFFS];
        matrix(&from_vector([0.4, 0.1, -0.8]), &mut m2);
        turn.set(&m, &m2);
        assert!(!turn.still());
    }

    /// A turn that moves plays `from` at the start and exactly `to` at the
    /// end, any call length (whole vectors of four and the rest), in one
    /// piece or several, and the identity leaves the scene alone.
    #[test]
    fn a_moving_turn_ramps_from_one_matrix_to_the_other() {
        let (mut m0, mut m1) = ([0.0; COEFFS], [0.0; COEFFS]);
        matrix(&from_vector([0.3, -0.7, 1.1]), &mut m0);
        matrix(&from_vector([0.25, -0.6, 1.3]), &mut m1);
        for n in [1usize, 3, 4, 64, 67, 192, 771] {
            let mut seed = 7u32;
            let mut x = vec![0.0f32; NCH * n];
            for v in x.iter_mut() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            }
            let x0 = x.clone();
            let mut turn = Turn::new();
            rotate_scene(&turn, 7, &mut x, n, n);
            assert_eq!(x, x0, "the identity, {n} samples");
            turn.set(&m0, &m1);
            assert!(turn.moving());
            // In two pieces: the first 2/5 of the call, then the rest.
            let cut = 2 * n / 5;
            let mut head: Vec<f32> = (0..NCH).flat_map(|c| x0[c * n..c * n + cut].to_vec()).collect();
            let mut tail: Vec<f32> = (0..NCH).flat_map(|c| x0[c * n + cut..(c + 1) * n].to_vec()).collect();
            rotate_scene_at(&turn, 7, &mut head, cut.max(1), 0, cut, n);
            rotate_scene_at(&turn, 7, &mut tail, n - cut, cut, n - cut, n);
            rotate_scene(&turn, 7, &mut x, n, n);
            for l in 0..=7 {
                let (w, o) = (2 * l + 1, band_offset(l));
                for i in 0..w {
                    for t in 0..n {
                        let wt = (t + 1) as f64 / n as f64;
                        let want: f64 = (0..w).map(|j| (m0[o + i * w + j] * (1.0 - wt) + m1[o + i * w + j] * wt) * x0[(l * l + j) * n + t] as f64).sum();
                        let got = x[(l * l + i) * n + t] as f64;
                        assert!((got - want).abs() < 2e-6, "{n} samples, band {l}, row {i}, sample {t}: {got} vs {want}");
                        let piece = if t < cut { head[(l * l + i) * cut.max(1) + t] } else { tail[(l * l + i) * (n - cut) + t - cut] } as f64;
                        assert!((piece - want).abs() < 2e-6, "{n} samples in two pieces, band {l}, row {i}, sample {t}: {piece} vs {want}");
                    }
                }
            }
        }
    }

    /// A deterministic pseudo-random rotation (axis, angle) and direction.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn unit(&mut self) -> [f64; 3] {
            loop {
                let v = [2.0 * self.next() - 1.0, 2.0 * self.next() - 1.0, 2.0 * self.next() - 1.0];
                let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                if n > 0.1 && n <= 1.0 {
                    return v.map(|x| x / n);
                }
            }
        }
        fn rotation(&mut self) -> [[f64; 3]; 3] {
            let axis = self.unit();
            let angle = std::f64::consts::PI * (2.0 * self.next() - 1.0);
            from_vector(axis.map(|a| a * angle))
        }
    }

    fn mul(r: &[[f64; 3]; 3], d: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|i| r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2])
    }

    fn sh_of(d: [f64; 3]) -> [f64; NCH] {
        let az = d[1].atan2(d[0]).to_degrees();
        let el = d[2].atan2(d[0].hypot(d[1])).to_degrees();
        sh::sh(az, el)
    }

    #[test]
    fn rotates_every_direction_as_its_harmonics() {
        let mut g = Rng(7);
        let mut m = [0.0; COEFFS];
        let mut worst = 0.0f64;
        for _ in 0..100 {
            let r = g.rotation();
            matrix(&r, &mut m);
            for _ in 0..100 {
                let d = g.unit();
                let mut y = [0.0; NCH];
                apply(&m, &sh_of(d), &mut y);
                let want = sh_of(mul(&r, d));
                for c in 0..NCH {
                    worst = worst.max((y[c] - want[c]).abs());
                }
            }
        }
        assert!(worst < 1e-12, "worst error {worst:e}");
    }

    #[test]
    fn is_orthogonal_composes_and_is_one_at_rest() {
        let mut g = Rng(11);
        let (r1, r2) = (g.rotation(), g.rotation());
        let r12: [[f64; 3]; 3] = [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).map(|k| r1[i][k] * r2[k][j]).sum()));
        let (mut m1, mut m2, mut m12) = ([0.0; COEFFS], [0.0; COEFFS], [0.0; COEFFS]);
        matrix(&r1, &mut m1);
        matrix(&r2, &mut m2);
        matrix(&r12, &mut m12);
        for l in 0..=ORDER {
            let (n, o) = (2 * l + 1, band_offset(l));
            for i in 0..n {
                for j in 0..n {
                    let mmt: f64 = (0..n).map(|k| m1[o + i * n + k] * m1[o + j * n + k]).sum();
                    assert!((mmt - (i == j) as i32 as f64).abs() < 1e-12, "band {l} not orthogonal");
                    let prod: f64 = (0..n).map(|k| m1[o + i * n + k] * m2[o + k * n + j]).sum();
                    assert!((prod - m12[o + i * n + j]).abs() < 1e-12, "band {l}: M(R1 R2) != M(R1) M(R2)");
                }
            }
        }
        let mut id = [0.0; COEFFS];
        matrix(&from_vector([0.0; 3]), &mut id);
        for l in 0..=ORDER {
            let (n, o) = (2 * l + 1, band_offset(l));
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(id[o + i * n + j], (i == j) as i32 as f64, "the identity, exactly");
                }
            }
        }
    }

    #[test]
    fn matches_a_quadrature_reference() {
        // M_l(i, j) = (2l+1)/(4 pi) sum_k w_k Y_l,i(R d_k) Y_l,j(d_k) in N3D;
        // with SN3D both sides carry the same per-band factor, so the band
        // block is the same: integrate the SN3D product times (2l+1)^2... use
        // N3D = SN3D * sqrt(2l+1) on both factors.
        let mut g = Rng(13);
        let r = g.rotation();
        let mut m = [0.0; COEFFS];
        matrix(&r, &mut m);
        let grid = sh::sphere_grid(14);
        let mut worst = 0.0f64;
        for l in 0..=ORDER {
            let (n, o, c) = (2 * l + 1, band_offset(l), l * l);
            let norm = (2 * l + 1) as f64;
            for i in 0..n {
                for j in 0..n {
                    let mut acc = 0.0;
                    for &(az, el, w) in &grid {
                        let d = crate::geometry::unit(az, el);
                        let a = sh_of(mul(&r, d))[c + i];
                        let b = sh::sh(az, el)[c + j];
                        acc += w * a * b * norm;
                    }
                    worst = worst.max((acc / (4.0 * std::f64::consts::PI) - m[o + i * n + j]).abs());
                }
            }
        }
        assert!(worst < 1e-9, "worst {worst:e}");
    }

    #[test]
    fn a_yaw_to_the_left_moves_the_front_to_the_right() {
        // The head turns 90 degrees left (a counter-clockwise turn about z,
        // seen from above): the scene turns 90 degrees right relative to it.
        let r = from_vector([0.0, 0.0, -std::f64::consts::FRAC_PI_2]);
        let mut m = [0.0; COEFFS];
        matrix(&r, &mut m);
        let mut y = [0.0; NCH];
        apply(&m, &sh::sh(0.0, 0.0), &mut y);
        let want = sh::sh(-90.0, 0.0);
        for c in 0..NCH {
            assert!((y[c] - want[c]).abs() < 1e-12, "ACN {c}: {} vs {}", y[c], want[c]);
        }
    }
}
