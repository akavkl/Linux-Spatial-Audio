//! The kernelizer (per-speaker EQ, v3 item 9; the user's idea, 2026-12-10):
//! on the worker, a device's EQ curves become what the audio thread runs.
//! A ParametricEQ becomes biquad chains packed into blocks of 8 lanes (SoA:
//! one vector per coefficient and state), each block run by the precompiled
//! fused kernel specialized to its section count (`PEQ_TILE`, 1 to 32
//! sections, the section loop unrolled), chosen by table lookup; the
//! coefficients are data (the user chose precompiled variants over machine
//! code generated at run time).

use crate::fused::section;
use crate::kernel::TILE;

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
    debug_assert!(b.c.len() >= S && b.z.len() >= S && tl <= TILE);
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
/// curve on a fine grid, designed at the engine's longest filter and trimmed
/// where its tail falls below -120 dB of its energy; and the largest
/// deviation (dB) of the FIR's magnitude from the curve between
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
    fn an_autoeq_curve_is_met_within_0_1_db_at_48k() {
        let p = autoeq_like();
        let (h, dev) = graphic_fir(&p, 48000.0);
        assert!(dev < 0.1, "deviation {dev} dB");
        // Measured here, by a direct DFT of the taps, not taken from `dev`.
        for f in [30.0, 100.0, 1000.0, 3000.0, 10000.0] {
            let w = 2.0 * std::f64::consts::PI * f / 48000.0;
            let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(re, im), (k, &x)| (re + x as f64 * (w * k as f64).cos(), im - x as f64 * (w * k as f64).sin()));
            let got = 10.0 * (re * re + im * im).log10();
            assert!((got - crate::eq::graphic_db(&p, f)).abs() < 0.1, "{f} Hz: {got} against {}", crate::eq::graphic_db(&p, f));
        }
        assert!(h.len() <= crate::engine::MAX_TAPS && h.len() < crate::engine::MAX_TAPS / 2, "trimmed: {} taps", h.len());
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
