//! Speaker hull, imaginary speakers and VBAP: a port of `generate.py`'s
//! `imaginary_speakers`, `hull_triangles`, `vbap` and `Hull`, with the same loop
//! orders so both pick the same triangles. Design-time only.

use crate::positions::{FLAT_EL, MAX_GAP, POLE_REACH, RING_EL};

pub type Vec3 = [f64; 3];

pub fn unit(az: f64, el: f64) -> Vec3 {
    let (a, e) = (az.to_radians(), el.to_radians());
    [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
}

fn dot(u: Vec3, v: Vec3) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

fn cross(u: Vec3, v: Vec3) -> Vec3 {
    [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
}

fn sub(u: Vec3, v: Vec3) -> Vec3 {
    [u[0] - v[0], u[1] - v[1], u[2] - v[2]]
}

/// Solve the 3x3 system [c0 c1 c2] x = b.
fn solve3(c0: Vec3, c1: Vec3, c2: Vec3, b: Vec3) -> [f64; 3] {
    let det = dot(c0, cross(c1, c2));
    [dot(b, cross(c1, c2)) / det, dot(c0, cross(b, c2)) / det, dot(c0, cross(c1, b)) / det]
}

/// Azimuth into [-180, 180).
pub fn wrap180(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// Directions (az, el) that close the hull where the layout has no speakers.
pub fn imaginary_speakers(real: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut imag = Vec::new();
    let mut ring: Vec<f64> = real.iter().filter(|d| d.1.abs() < RING_EL).map(|d| d.0.rem_euclid(360.0)).collect();
    ring.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut uniq: Vec<f64> = Vec::new();
    for a in ring {
        if uniq.last().is_none_or(|&l| a - l > 1e-9) {
            uniq.push(a);
        }
    }
    if uniq.is_empty() {
        uniq.push(0.0);
        imag.push((0.0, 0.0));
    }
    for i in 0..uniq.len() {
        let a = uniq[i];
        let b = if i + 1 < uniq.len() { uniq[i + 1] } else { uniq[0] + 360.0 };
        let gap = b - a;
        if gap > MAX_GAP + 1e-9 {
            let k = (gap / MAX_GAP - 1e-9).ceil() as usize - 1;
            for j in 1..=k {
                imag.push((wrap180(a + gap * j as f64 / (k + 1) as f64), 0.0));
            }
        }
    }
    if !real.iter().any(|d| d.1 > 90.0 - POLE_REACH) {
        imag.push((0.0, 90.0));
    }
    if !real.iter().any(|d| d.1 < -90.0 + POLE_REACH) {
        imag.push((0.0, -90.0));
    }
    imag
}

/// Faces of the convex hull of points on the unit sphere (brute force).
fn hull_triangles(v: &[Vec3]) -> Vec<[usize; 3]> {
    let n = v.len();
    let mut tris = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let nrm = cross(sub(v[j], v[i]), sub(v[k], v[i]));
                if dot(nrm, nrm) < 1e-12 {
                    continue;
                }
                let (mut all_le, mut all_ge) = (true, true);
                for (m, &vm) in v.iter().enumerate() {
                    if m == i || m == j || m == k {
                        continue;
                    }
                    let s = dot(nrm, sub(vm, v[i]));
                    all_le &= s <= 1e-9;
                    all_ge &= s >= -1e-9;
                }
                if all_le || all_ge {
                    tris.push([i, j, k]);
                }
            }
        }
    }
    tris
}

/// Real + imaginary speakers with VBAP over their hull. Each imaginary
/// speaker's share is handed on, equal-power, to its real hull neighbours (a
/// pole to all, a horizontal one only to those within FLAT_EL of the horizon
/// if it has any); every pan is renormalised to unit power.
pub struct Hull {
    pub n_real: usize,
    pub imag: Vec<(f64, f64)>,
    vecs: Vec<Vec3>,
    tris: Vec<[usize; 3]>,
    redist: Vec<Vec<(usize, f64)>>, // per imaginary speaker
}

impl Hull {
    pub fn new(real: &[(f64, f64)]) -> Hull {
        let imag = imaginary_speakers(real);
        let dirs: Vec<(f64, f64)> = real.iter().chain(imag.iter()).copied().collect();
        let vecs: Vec<Vec3> = dirs.iter().map(|d| unit(d.0, d.1)).collect();
        let tris = hull_triangles(&vecs);
        let n_real = real.len();
        let mut redist = Vec::with_capacity(imag.len());
        for ii in n_real..dirs.len() {
            let mut nb: Vec<usize> = Vec::new();
            for t in &tris {
                if t.contains(&ii) {
                    for &v in t {
                        if v < n_real && !nb.contains(&v) {
                            nb.push(v);
                        }
                    }
                }
            }
            nb.sort_unstable();
            if dirs[ii].1.abs() < RING_EL {
                let flat: Vec<usize> = nb.iter().copied().filter(|&r| real[r].1.abs() <= FLAT_EL).collect();
                if !flat.is_empty() {
                    nb = flat;
                }
            }
            let g = 1.0 / (nb.len() as f64).sqrt();
            redist.push(nb.into_iter().map(|r| (r, g)).collect());
        }
        Hull { n_real, imag, vecs, tris, redist }
    }

    /// VBAP gains for the real speakers, unit power.
    pub fn pan(&self, az: f64, el: f64) -> Vec<f64> {
        let p = unit(az, el);
        let mut out = vec![0.0; self.n_real];
        let Some((t, g)) = self.tris.iter().find_map(|t| {
            let g = solve3(self.vecs[t[0]], self.vecs[t[1]], self.vecs[t[2]], p);
            (g.iter().cloned().fold(f64::INFINITY, f64::min) >= -1e-7).then_some((*t, g))
        }) else {
            return out; // cannot happen for a closed hull
        };
        let g = g.map(|x| x.max(0.0));
        let nrm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        for (&si, &gs) in t.iter().zip(&g) {
            let gs = gs / nrm;
            if gs == 0.0 {
                continue;
            }
            if si < self.n_real {
                out[si] += gs;
            } else {
                for &(r, tg) in &self.redist[si - self.n_real] {
                    out[r] += gs * tg;
                }
            }
        }
        let pw = out.iter().map(|x| x * x).sum::<f64>().sqrt();
        if pw > 0.0 {
            for x in &mut out {
                *x /= pw;
            }
        }
        out
    }
}
