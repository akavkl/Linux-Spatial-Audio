//! Real spherical harmonics (ACN order, SN3D normalisation = AmbiX), the Gauss
//! product grid and max-rE weights. A line-by-line port of `generate.py`, which
//! stays the test reference. Design-time only (allocates, never in `run()`).

pub const ORDER: usize = 7;
pub const NCH: usize = (ORDER + 1) * (ORDER + 1);

fn fact(k: usize) -> f64 {
    (1..=k).fold(1.0, |p, i| p * i as f64)
}

/// P[n][m] for 0 <= m <= n <= ORDER, without Condon-Shortley phase.
fn legendre_assoc(x: f64) -> [[f64; ORDER + 1]; ORDER + 1] {
    let mut p = [[0.0; ORDER + 1]; ORDER + 1];
    let s = (1.0 - x * x).max(0.0).sqrt();
    let mut pmm = 1.0;
    for m in 0..=ORDER {
        if m > 0 {
            pmm *= (2 * m - 1) as f64 * s;
        }
        p[m][m] = pmm;
        if m < ORDER {
            p[m + 1][m] = x * (2 * m + 1) as f64 * pmm;
        }
        for n in m + 2..=ORDER {
            p[n][m] = ((2 * n - 1) as f64 * x * p[n - 1][m] - (n + m - 1) as f64 * p[n - 2][m]) / (n - m) as f64;
        }
    }
    p
}

/// The 64 spherical harmonics at a direction (degrees, azimuth positive to the left).
pub fn sh(az: f64, el: f64) -> [f64; NCH] {
    let (a, e) = (az.to_radians(), el.to_radians());
    let p = legendre_assoc(e.sin());
    let mut y = [0.0; NCH];
    for n in 0..=ORDER {
        for m in -(n as i64)..=(n as i64) {
            let am = m.unsigned_abs() as usize;
            let norm = ((if am > 0 { 2.0 } else { 1.0 }) * fact(n - am) / fact(n + am)).sqrt();
            let trig = if m >= 0 { (am as f64 * a).cos() } else { (am as f64 * a).sin() };
            let idx = (n * n + n) as i64 + m;
            y[idx as usize] = norm * p[n][am] * trig;
        }
    }
    y
}

pub fn legendre_p(n: usize, x: f64) -> f64 {
    let (mut p0, mut p1) = (1.0, x);
    if n == 0 {
        return p0;
    }
    for k in 2..=n {
        let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = p2;
    }
    p1
}

/// Nodes and weights on [-1, 1] (Newton iteration).
fn gauss_legendre(k: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut xs, mut ws) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for i in 1..=k {
        let mut x = (std::f64::consts::PI * (i as f64 - 0.25) / (k as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for j in 2..=k {
                let p2 = ((2 * j - 1) as f64 * x * p1 - (j - 1) as f64 * p0) / j as f64;
                p0 = p1;
                p1 = p2;
            }
            dp = k as f64 * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        xs.push(x);
        ws.push(2.0 / ((1.0 - x * x) * dp * dp));
    }
    (xs, ws)
}

/// Product Gauss grid, exact for spherical polynomials up to `degree`:
/// (azimuth, elevation, weight) in degrees.
pub fn sphere_grid(degree: usize) -> Vec<(f64, f64, f64)> {
    let k = degree / 2 + 1;
    let nl = degree + 1;
    let (xs, ws) = gauss_legendre(k);
    let mut pts = Vec::with_capacity(k * nl);
    for (x, w) in xs.iter().zip(&ws) {
        let el = x.asin().to_degrees();
        for j in 0..nl {
            let az = -180.0 + 360.0 * j as f64 / nl as f64;
            pts.push((az, el, w * 2.0 * std::f64::consts::PI / nl as f64));
        }
    }
    pts
}

/// Max-rE weights per order (Zotter & Frank approximation).
pub fn max_re_weights() -> [f64; ORDER + 1] {
    let re = (2.4068 / (ORDER as f64 + 1.5098)).cos();
    let mut a = [0.0; ORDER + 1];
    for (n, w) in a.iter_mut().enumerate() {
        *w = legendre_p(n, re);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addition_theorem() {
        // SN3D: sum over m of Y_nm(a) Y_nm(b) = P_n(cos angle between a and b)
        let (a, b) = ((37.0f64, 12.0f64), (-81.0f64, -44.0f64));
        let (ya, yb) = (sh(a.0, a.1), sh(b.0, b.1));
        let u = |az: f64, el: f64| {
            let (az, el) = (az.to_radians(), el.to_radians());
            [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()]
        };
        let (ua, ub) = (u(a.0, a.1), u(b.0, b.1));
        let cg = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2];
        for n in 0..=ORDER {
            let s: f64 = (0..2 * n + 1).map(|k| ya[n * n + k] * yb[n * n + k]).sum();
            assert!((s - legendre_p(n, cg)).abs() < 1e-9, "order {n}");
        }
    }

    #[test]
    fn grid_integrates_constant() {
        let w: f64 = sphere_grid(21).iter().map(|p| p.2).sum();
        assert!((w - 4.0 * std::f64::consts::PI).abs() < 1e-9);
    }
}
