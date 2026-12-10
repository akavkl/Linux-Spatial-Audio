//! Speaker hull, imaginary speakers and VBAP: a port of `generate.py`'s
//! `imaginary_speakers`, `sphere_hull`, `Mesh` and `Hull`, with the same loop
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

/// Deterministic xorshift64 shuffle (the same sequence as generate.py's
/// `shuffle`), so both build the same hull from the same points.
fn shuffle(v: &mut [usize]) {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in (1..v.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.swap(i, (x % (i as u64 + 1)) as usize);
    }
}

const NONE: usize = usize::MAX;

/// Convex hull of distinct points on the unit sphere: faces wound
/// counter-clockwise seen from outside, and `adj[f][k]`, the face across edge
/// (f[k], f[k+1]). Incremental with conflict lists (each pending point keeps
/// one face it sees; only the faces around the new cone are re-tested), in a
/// fixed shuffled order: expected O(n log n). Cocircular points (rings of a
/// measurement grid, a square of height speakers) are fine: a face whose plane
/// holds the new point does not count as seen, which picks one valid
/// triangulation. generate.py's `sphere_hull` is the same algorithm, step for
/// step, so both pick the same triangles.
pub fn sphere_hull(v: &[Vec3]) -> (Vec<[usize; 3]>, Vec<[usize; 3]>) {
    const EPS: f64 = 1e-10;
    let n = v.len();
    assert!(n >= 4, "a hull needs 4 points");
    let first_max = |f: &dyn Fn(usize) -> f64| {
        let (mut best, mut bv) = (0, f(0));
        for i in 1..n {
            let x = f(i);
            if x > bv {
                (best, bv) = (i, x);
            }
        }
        best
    };
    let i0 = 0;
    let i1 = first_max(&|i| dot(sub(v[i], v[i0]), sub(v[i], v[i0])));
    let i2 = first_max(&|i| {
        let c = cross(sub(v[i1], v[i0]), sub(v[i], v[i0]));
        dot(c, c)
    });
    let n0 = cross(sub(v[i1], v[i0]), sub(v[i2], v[i0]));
    let i3 = first_max(&|i| dot(n0, sub(v[i], v[i0])).abs());
    assert!(dot(n0, sub(v[i3], v[i0])).abs() > EPS, "points are coplanar");

    let above = |f: &[usize; 3], q: usize| {
        let (a, b, c) = (v[f[0]], v[f[1]], v[f[2]]);
        dot(cross(sub(b, a), sub(c, a)), sub(v[q], a)) > EPS
    };
    let centre = [0, 1, 2].map(|k| (v[i0][k] + v[i1][k] + v[i2][k] + v[i3][k]) / 4.0);
    let mut faces: Vec<[usize; 3]> = Vec::with_capacity(4 * n);
    for f in [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]] {
        let (a, b, c) = (v[f[0]], v[f[1]], v[f[2]]);
        let out = dot(cross(sub(b, a), sub(c, a)), sub(a, centre)) > 0.0;
        faces.push(if out { f } else { [f[0], f[2], f[1]] });
    }
    let mut adj = vec![[NONE; 3]; 4];
    for f in 0..4 {
        for k in 0..3 {
            let (a, b) = (faces[f][k], faces[f][(k + 1) % 3]);
            adj[f][k] = (0..4).find(|&g| (0..3).any(|j| faces[g][j] == b && faces[g][(j + 1) % 3] == a)).unwrap();
        }
    }
    let mut alive = vec![true; 4];
    let mut outside: Vec<Vec<usize>> = vec![Vec::new(); 4];
    let mut conflict = vec![NONE; n];
    let mut order: Vec<usize> = (0..n).filter(|i| ![i0, i1, i2, i3].contains(i)).collect();
    shuffle(&mut order);
    for &q in &order {
        if let Some(f) = (0..4).find(|&f| above(&faces[f], q)) {
            conflict[q] = f;
            outside[f].push(q);
        }
    }

    let mut mark = vec![false; 4];
    let (mut stack, mut visible, mut fresh, mut moved) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut start_of, mut end_of) = (vec![NONE; n], vec![NONE; n]);
    for &q in &order {
        let f0 = conflict[q];
        if f0 == NONE {
            continue; // inside the hull: only for points off the sphere
        }
        // The faces q sees form one connected patch around f0.
        visible.clear();
        stack.push(f0);
        mark[f0] = true;
        while let Some(f) = stack.pop() {
            visible.push(f);
            for k in 0..3 {
                let g = adj[f][k];
                if !mark[g] && above(&faces[g], q) {
                    mark[g] = true;
                    stack.push(g);
                }
            }
        }
        // A cone of new faces over the patch's border.
        fresh.clear();
        for &f in &visible {
            for k in 0..3 {
                let g = adj[f][k];
                if mark[g] {
                    continue;
                }
                let (a, b) = (faces[f][k], faces[f][(k + 1) % 3]);
                let nf = faces.len();
                faces.push([a, b, q]);
                adj.push([g, NONE, NONE]);
                alive.push(true);
                outside.push(Vec::new());
                mark.push(false);
                let j = (0..3).find(|&j| faces[g][j] == b && faces[g][(j + 1) % 3] == a).unwrap();
                adj[g][j] = nf;
                start_of[a] = nf;
                end_of[b] = nf;
                fresh.push(nf);
            }
        }
        for &nf in &fresh {
            let [a, b, _] = faces[nf];
            adj[nf][1] = start_of[b];
            adj[nf][2] = end_of[a];
        }
        // Pending points of the removed faces move to a new face they see.
        for &f in &visible {
            alive[f] = false;
            mark[f] = false;
            moved.clear();
            moved.append(&mut outside[f]);
            for &p in &moved {
                if p == q {
                    continue;
                }
                conflict[p] = NONE;
                if let Some(&nf) = fresh.iter().find(|&&nf| above(&faces[nf], p)) {
                    conflict[p] = nf;
                    outside[nf].push(p);
                }
            }
        }
    }
    // Compact, keeping face order.
    let mut index = vec![NONE; faces.len()];
    let mut tris = Vec::new();
    for (f, face) in faces.iter().enumerate().filter(|(f, _)| alive[*f]) {
        index[f] = tris.len();
        tris.push(*face);
    }
    let adj = (0..faces.len()).filter(|&f| alive[f]).map(|f| adj[f].map(|g| index[g])).collect();
    (tris, adj)
}

/// Where 4 points of two neighbouring faces lie on one circle, either
/// diagonal of their quad is a valid hull edge; flip to the preferred one: a
/// diagonal joining two real points beats one touching an imaginary point;
/// then the shorter; then the one whose midpoint is nearer the horizon. Each
/// flip replaces an edge with a strictly preferred one, so it terminates.
/// Same loop order as generate.py's `flip_degenerate`.
fn flip_degenerate(v: &[Vec3], real: &[bool], tris: &mut [[usize; 3]], adj: &mut [[usize; 3]]) {
    const EPS: f64 = 1e-9;
    let key = |i: usize, j: usize| {
        let m = [v[i][0] + v[j][0], v[i][1] + v[j][1], v[i][2] + v[j][2]];
        let l = dot(m, m).sqrt();
        ((real[i] && real[j]) as u8, dot(v[i], v[j]), -(m[2] / l).abs())
    };
    // true when diagonal (c, d) is strictly preferred to (a, b)
    let better = |a: usize, b: usize, c: usize, d: usize| {
        let (ka, kc) = (key(a, b), key(c, d));
        if ka.0 != kc.0 {
            return kc.0 > ka.0;
        }
        if (ka.1 - kc.1).abs() > EPS {
            return kc.1 > ka.1;
        }
        kc.2 > ka.2 + EPS
    };
    let mut changed = true;
    let mut rounds = 0;
    while changed && rounds < 4 * tris.len() {
        changed = false;
        rounds += 1;
        for f in 0..tris.len() {
            for k in 0..3 {
                let [a, b, c] = [tris[f][k], tris[f][(k + 1) % 3], tris[f][(k + 2) % 3]];
                let g = adj[f][k];
                let j = (0..3).find(|&j| tris[g][j] == b && tris[g][(j + 1) % 3] == a).unwrap();
                let d = tris[g][(j + 2) % 3];
                let nrm = cross(sub(v[b], v[a]), sub(v[c], v[a]));
                if dot(nrm, sub(v[d], v[a])).abs() > EPS * dot(nrm, nrm).sqrt() || !better(a, b, c, d) {
                    continue;
                }
                // f = (a, b, c), g = (b, a, d)  ->  f = (a, d, c), g = (d, b, c)
                let (fb, fc) = (adj[f][(k + 1) % 3], adj[f][(k + 2) % 3]);
                let (ga, gd) = (adj[g][(j + 1) % 3], adj[g][(j + 2) % 3]);
                tris[f] = [a, d, c];
                adj[f] = [ga, g, fc];
                tris[g] = [d, b, c];
                adj[g] = [gd, fb, f];
                for (h, from, to) in [(ga, g, f), (fb, f, g)] {
                    for x in adj[h].iter_mut().filter(|x| **x == from) {
                        *x = to;
                    }
                }
                changed = true;
                break;
            }
        }
    }
}

/// A hull of directions with what lookups need, precomputed once: adjacency,
/// the unit inward normals of every face's three edge planes (a direction is
/// in face f's cone when all three dots are >= 0), and the faces around each
/// vertex.
pub struct Mesh {
    pub vecs: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
    pub adj: Vec<[usize; 3]>,
    edge_n: Vec<[Vec3; 3]>,
    /// Faces around vertex i: `vert_faces[vert_start[i]..vert_start[i + 1]]`.
    vert_start: Vec<usize>,
    vert_faces: Vec<usize>,
}

impl Mesh {
    /// `real[i]`: point i is a real speaker / measured direction (diagonal
    /// preference in `flip_degenerate`). Points must be distinct.
    pub fn new(vecs: Vec<Vec3>, real: &[bool]) -> Mesh {
        let (mut tris, mut adj) = sphere_hull(&vecs);
        flip_degenerate(&vecs, real, &mut tris, &mut adj);
        let edge_n = tris
            .iter()
            .map(|t| {
                [0, 1, 2].map(|k| {
                    let c = cross(vecs[t[k]], vecs[t[(k + 1) % 3]]);
                    let l = dot(c, c).sqrt();
                    [c[0] / l, c[1] / l, c[2] / l]
                })
            })
            .collect();
        let mut vert_start = vec![0usize; vecs.len() + 1];
        for t in &tris {
            for &i in t {
                vert_start[i + 1] += 1;
            }
        }
        for i in 0..vecs.len() {
            vert_start[i + 1] += vert_start[i];
        }
        let mut fill = vert_start.clone();
        let mut vert_faces = vec![0usize; 3 * tris.len()];
        for (f, t) in tris.iter().enumerate() {
            for &i in t {
                vert_faces[fill[i]] = f;
                fill[i] += 1;
            }
        }
        Mesh { vecs, tris, adj, edge_n, vert_start, vert_faces }
    }

    pub fn faces_around(&self, i: usize) -> &[usize] {
        &self.vert_faces[self.vert_start[i]..self.vert_start[i + 1]]
    }

    /// The face whose cone holds direction `u`, by walking from face `hint`
    /// across the edge `u` is furthest outside of (terminates on a hull of
    /// sphere points: it is a Delaunay triangulation). Returns the face and
    /// `u`'s barycentric coordinates in it.
    pub fn locate(&self, u: Vec3, hint: usize) -> (usize, [f64; 3]) {
        let mut f = hint.min(self.tris.len() - 1);
        for _ in 0..self.tris.len() {
            let s = self.edge_n[f].map(|e| dot(e, u));
            let k = if s[0] <= s[1] && s[0] <= s[2] { 0 } else if s[1] <= s[2] { 1 } else { 2 };
            if s[k] >= -1e-12 {
                break;
            }
            f = self.adj[f][k];
        }
        let t = self.tris[f];
        (f, solve3(self.vecs[t[0]], self.vecs[t[1]], self.vecs[t[2]], u))
    }
}

/// Solid angle of the spherical triangle (a, b, c) of unit vectors
/// (Van Oosterom & Strackee).
pub fn solid_angle(a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let num = dot(a, cross(b, c)).abs();
    let den = 1.0 + dot(a, b) + dot(b, c) + dot(c, a);
    2.0 * num.atan2(den)
}

/// Real + imaginary speakers with VBAP over their hull. Each imaginary
/// speaker's share is handed on, equal-power, to its real hull neighbours (a
/// pole to all, a horizontal one only to those within FLAT_EL of the horizon
/// if it has any); every pan is renormalised to unit power.
pub struct Hull {
    pub n_real: usize,
    pub imag: Vec<(f64, f64)>,
    mesh: Mesh,
    /// Hull points 0..n_unique are the distinct real directions; the real
    /// speakers at each share its gain equal-power.
    members: Vec<Vec<usize>>,
    redist: Vec<Vec<(usize, f64)>>, // per imaginary speaker
}

/// Groups equal directions (unit vectors equal to 1e-9): returns, in order of
/// first appearance, the indices sharing each direction. Sort-based.
pub fn group_directions(vecs: &[Vec3]) -> Vec<Vec<usize>> {
    let q = |x: f64| (x * 1e9 + 0.5).floor() as i64;
    let mut idx: Vec<usize> = (0..vecs.len()).collect();
    idx.sort_by_key(|&i| (q(vecs[i][0]), q(vecs[i][1]), q(vecs[i][2]), i));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (n, &i) in idx.iter().enumerate() {
        let same = n > 0 && vecs[idx[n - 1]].map(q) == vecs[i].map(q);
        if same {
            groups.last_mut().unwrap().push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    groups.sort_by_key(|g| g[0]);
    groups
}

impl Hull {
    #[cfg(test)]
    pub fn new(real: &[(f64, f64)]) -> Hull {
        Hull::with_imaginary(real, &[])
    }

    /// `extra`: more imaginary speakers (virtual speakers without a pair),
    /// skipped where they coincide with a speaker already there.
    pub fn with_imaginary(real: &[(f64, f64)], extra: &[(f64, f64)]) -> Hull {
        let mut imag = imaginary_speakers(real);
        for &e in extra {
            let u = unit(e.0, e.1);
            let close = |d: &(f64, f64)| {
                let v = unit(d.0, d.1);
                dot(u, v) > 1.0 - 1e-12
            };
            if !real.iter().any(close) && !imag.iter().any(close) {
                imag.push(e);
            }
        }
        let n_real = real.len();
        let members = group_directions(&real.iter().map(|d| unit(d.0, d.1)).collect::<Vec<_>>());
        let n_unique = members.len();
        let mut vecs: Vec<Vec3> = members.iter().map(|m| unit(real[m[0]].0, real[m[0]].1)).collect();
        vecs.extend(imag.iter().map(|d| unit(d.0, d.1)));
        let is_real: Vec<bool> = (0..vecs.len()).map(|i| i < n_unique).collect();
        let mesh = Mesh::new(vecs, &is_real);
        let mut redist = Vec::with_capacity(imag.len());
        for (k, im) in imag.iter().enumerate() {
            let ii = n_unique + k;
            let mut nb: Vec<usize> = mesh
                .faces_around(ii)
                .iter()
                .flat_map(|&f| mesh.tris[f])
                .filter(|&v| v < n_unique)
                .flat_map(|v| members[v].iter().copied())
                .collect();
            nb.sort_unstable();
            nb.dedup();
            if im.1.abs() < RING_EL {
                let flat: Vec<usize> = nb.iter().copied().filter(|&r| real[r].1.abs() <= FLAT_EL).collect();
                if !flat.is_empty() {
                    nb = flat;
                }
            }
            let g = 1.0 / (nb.len() as f64).sqrt();
            redist.push(nb.into_iter().map(|r| (r, g)).collect());
        }
        // An extra imaginary point among other imaginary ones has no real
        // neighbour, so its share would vanish (whole directions silent, e.g.
        // every dropped virtual target behind a stereo pair that does not
        // mirror). It takes the gains the hull without the extra points gives
        // its direction instead; the others keep their neighbours.
        if !extra.is_empty() && redist.iter().any(Vec::is_empty) {
            let base = Hull::with_imaginary(real, &[]);
            for (r, im) in redist.iter_mut().zip(&imag) {
                if r.is_empty() {
                    *r = base.pan(im.0, im.1).into_iter().enumerate().filter(|&(_, g)| g != 0.0).collect();
                }
            }
        }
        Hull { n_real, imag, mesh, members, redist }
    }

    /// VBAP gains for the real speakers, unit power.
    pub fn pan(&self, az: f64, el: f64) -> Vec<f64> {
        let p = unit(az, el);
        let mut out = vec![0.0; self.n_real];
        let (f, g) = self.mesh.locate(p, 0);
        let t = self.mesh.tris[f];
        let g = g.map(|x| x.max(0.0));
        let nrm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        for (&si, &gs) in t.iter().zip(&g) {
            let gs = gs / nrm;
            if gs == 0.0 {
                continue;
            }
            if si < self.members.len() {
                let m = &self.members[si];
                let share = gs / (m.len() as f64).sqrt();
                for &r in m {
                    out[r] += share;
                }
            } else {
                for &(r, tg) in &self.redist[si - self.members.len()] {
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

#[cfg(test)]
mod hull_tests {
    use super::*;

    #[test]
    fn cocircular_quad_keeps_the_real_diagonal() {
        // TFR, FLW, FRW and the imaginary bottom pole lie on one circle: the
        // front must pan between FLW and FRW, not up to TFR.
        let h = Hull::new(&[(-30.0, 30.0), (60.0, 0.0), (-60.0, 0.0)]);
        let g = h.pan(0.0, 0.0);
        assert!(g[0].abs() < 1e-12, "front leaks to TFR: {g:?}");
        assert!((g[1] - g[2]).abs() < 1e-12 && g[1] > 0.7, "{g:?}");
    }

    #[test]
    fn coincident_speakers_share_equally() {
        let h = Hull::new(&[(30.0, 0.0), (-30.0, 0.0), (0.0, 30.0), (0.0, 30.0), (110.0, 0.0), (-110.0, 0.0)]);
        let g = h.pan(0.0, 30.0);
        assert!((g[2] - g[3]).abs() < 1e-15 && (g[2] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12, "{g:?}");
        let g = h.pan(0.0, 89.0); // near the imaginary top: both height speakers get a share
        assert!(g[2] > 0.1 && (g[2] - g[3]).abs() < 1e-15, "{g:?}");
    }

    #[test]
    fn sphere_hull_covers_a_ring_grid() {
        // A measurement-style grid: rings of cocircular points plus the poles.
        let mut pts = vec![unit(0.0, 90.0), unit(0.0, -90.0)];
        for (el, n) in [(-60.0, 12), (-30.0, 24), (0.0, 36), (30.0, 24), (60.0, 12)] {
            for k in 0..n {
                pts.push(unit(360.0 * k as f64 / n as f64, el));
            }
        }
        let mesh = Mesh::new(pts.clone(), &vec![true; pts.len()]);
        let tris = &mesh.tris;
        assert_eq!(tris.len(), 2 * pts.len() - 4, "a triangulated sphere has 2V - 4 faces");
        let total: f64 = tris.iter().map(|t| solid_angle(pts[t[0]], pts[t[1]], pts[t[2]])).sum();
        assert!((total - 4.0 * std::f64::consts::PI).abs() < 1e-9, "faces cover {total} sr");
        for (f, t) in tris.iter().enumerate() {
            for k in 0..3 {
                let g = mesh.adj[f][k];
                let (a, b) = (t[k], t[(k + 1) % 3]);
                assert!((0..3).any(|j| tris[g][j] == b && tris[g][(j + 1) % 3] == a), "adjacency of face {f}");
            }
        }
        // Every direction is found from any start, with coordinates >= 0.
        let mut x: u64 = 12345;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let az = (x % 36000) as f64 / 100.0;
            let el = ((x >> 20) % 18000) as f64 / 100.0 - 90.0;
            let (f, g) = mesh.locate(unit(az, el), (x >> 40) as usize % tris.len());
            assert!(g.iter().all(|&c| c >= -1e-9), "({az}, {el}) located in face {f} with {g:?}");
        }
    }
}
