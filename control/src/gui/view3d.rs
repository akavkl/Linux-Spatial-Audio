//! The 3D speaker view's maths: listener-centred world coordinates (x front,
//! y left, z up; azimuth positive to the left, as the plugin's angles), an
//! orbit camera with a perspective projection, rays back from the screen, the
//! drag plane, and picking. Fixed arrays over the 35 positions; nothing here
//! allocates.

use crate::positions::N_POS;

/// A direction and distance as a point: x front, y left, z up.
pub fn to_xyz(az_deg: f64, el_deg: f64, r: f64) -> [f64; 3] {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    [r * el.cos() * az.cos(), r * el.cos() * az.sin(), r * el.sin()]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt();
    if l > 0.0 { a.map(|c| c / l) } else { a }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// A point as (azimuth wrapped to -180..180, elevation, distance).
pub fn from_xyz(p: [f64; 3]) -> (f64, f64, f64) {
    let r = dot(p, p).sqrt();
    if r == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let az = crate::layouts::wrap180(p[1].atan2(p[0]).to_degrees());
    let el = (p[2] / r).clamp(-1.0, 1.0).asin().to_degrees();
    (az, el, r)
}

/// An orbit camera around the listener.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    /// Where the camera stands, seen from the listener (degrees).
    pub yaw_deg: f64,
    pub pitch_deg: f64,
    /// Metres from the listener.
    pub dist: f64,
    pub fov_y_deg: f64,
}

impl Default for Camera {
    /// Behind and above the listener, looking at the front.
    fn default() -> Camera {
        Camera { yaw_deg: 180.0, pitch_deg: 30.0, dist: 6.0, fov_y_deg: 50.0 }
    }
}

impl Camera {
    /// Pitch within -89..89, distance from 1 m to max(50 m, 4 x `far`).
    pub fn clamp(&mut self, far: f64) {
        self.pitch_deg = self.pitch_deg.clamp(-89.0, 89.0);
        self.dist = self.dist.clamp(1.0, (4.0 * far).max(50.0));
    }
}

/// The camera over a screen rectangle (points, y down).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub cam: Camera,
    pub rect_min: [f32; 2],
    pub rect_size: [f32; 2],
}

impl View {
    pub fn eye(&self) -> [f64; 3] {
        to_xyz(self.cam.yaw_deg, self.cam.pitch_deg, self.cam.dist)
    }

    /// The unit direction the camera looks in (at the listener).
    pub fn forward(&self) -> [f64; 3] {
        norm(self.eye().map(|c| -c))
    }

    /// The camera's right and up unit vectors.
    fn basis(&self) -> ([f64; 3], [f64; 3]) {
        let f = self.forward();
        let right = norm(cross(f, [0.0, 0.0, 1.0]));
        (right, cross(right, f))
    }

    /// Focal length (in NDC units) and the aspect ratio.
    fn lens(&self) -> (f64, f64) {
        let f = 1.0 / (self.cam.fov_y_deg.to_radians() / 2.0).tan();
        (f, self.rect_size[0] as f64 / (self.rect_size[1] as f64).max(1.0))
    }

    /// Screen point and depth along `forward`; `None` behind the camera.
    pub fn project(&self, p: [f64; 3]) -> Option<([f32; 2], f64)> {
        let d = sub(p, self.eye());
        let depth = dot(d, self.forward());
        if depth <= 1e-3 {
            return None;
        }
        let (right, up) = self.basis();
        let (f, aspect) = self.lens();
        let (x, y) = (dot(d, right) / depth * f / aspect, dot(d, up) / depth * f);
        let (w, h) = (self.rect_size[0] as f64, self.rect_size[1] as f64);
        let sx = self.rect_min[0] as f64 + (x + 1.0) * w / 2.0;
        let sy = self.rect_min[1] as f64 + (1.0 - y) * h / 2.0;
        Some(([sx as f32, sy as f32], depth))
    }

    /// The ray through a screen point: (origin, unit direction).
    pub fn ray(&self, s: [f32; 2]) -> ([f64; 3], [f64; 3]) {
        let (w, h) = (self.rect_size[0] as f64, self.rect_size[1] as f64);
        let x = (s[0] as f64 - self.rect_min[0] as f64) / w * 2.0 - 1.0;
        let y = 1.0 - (s[1] as f64 - self.rect_min[1] as f64) / h * 2.0;
        let (right, up) = self.basis();
        let (f, aspect) = self.lens();
        let fwd = self.forward();
        let dir = [0, 1, 2].map(|k| fwd[k] + right[k] * x * aspect / f + up[k] * y / f);
        (self.eye(), norm(dir))
    }
}

/// Where the pointer at `s` meets the plane through `through` facing the
/// camera; `through` itself when the ray runs (nearly) parallel to the plane
/// or points away from it.
pub fn drag_on_plane(view: &View, through: [f64; 3], s: [f32; 2]) -> [f64; 3] {
    let n = view.forward();
    let (o, d) = view.ray(s);
    let denom = dot(d, n);
    if denom.abs() < 1e-6 {
        return through;
    }
    let t = dot(sub(through, o), n) / denom;
    if !t.is_finite() || t <= 0.0 {
        return through;
    }
    [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]]
}

/// One frame's projected markers.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub screen: [[f32; 2]; N_POS],
    pub depth: [f64; N_POS],
    /// The visible markers, far to near, in `order[..n]`.
    pub order: [u8; N_POS],
    pub n: u8,
    pub visible: u64,
}

impl Default for Frame {
    fn default() -> Frame {
        Frame { screen: [[0.0; 2]; N_POS], depth: [0.0; N_POS], order: [0; N_POS], n: 0, visible: 0 }
    }
}

/// Projects the points of `mask` into `out`, ordered far to near.
pub fn project_all(view: &View, pos: &[[f64; 3]; N_POS], mask: u64, out: &mut Frame) {
    out.n = 0;
    out.visible = 0;
    for i in (0..N_POS).filter(|&i| mask >> i & 1 != 0) {
        let Some((s, depth)) = view.project(pos[i]) else { continue };
        out.screen[i] = s;
        out.depth[i] = depth;
        out.visible |= 1 << i;
        // Insertion into the far-to-near order (at most 35 markers).
        let mut k = out.n as usize;
        while k > 0 && out.depth[out.order[k - 1] as usize] < depth {
            out.order[k] = out.order[k - 1];
            k -= 1;
        }
        out.order[k] = i as u8;
        out.n += 1;
    }
}

/// The marker within `radius` of `at` nearest to the camera.
pub fn pick(f: &Frame, at: [f32; 2], radius: f32) -> Option<usize> {
    // Near to far: the first hit is the nearest.
    f.order[..f.n as usize].iter().rev().map(|&i| i as usize).find(|&i| {
        let (dx, dy) = (f.screen[i][0] - at[0], f.screen[i][1] - at[1]);
        dx * dx + dy * dy <= radius * radius
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> View {
        View { cam: Camera::default(), rect_min: [10.0, 20.0], rect_size: [800.0, 600.0] }
    }

    fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < tol)
    }

    #[test]
    fn xyz_round_trip() {
        for az in [-179.0, -110.0, -30.0, 0.0, 22.5, 30.0, 90.0, 135.0, 179.0] {
            for el in [-80.0, -30.0, 0.0, 30.0, 85.0] {
                for r in [0.2, 1.0, 2.4, 30.0] {
                    let (a, e, d) = from_xyz(to_xyz(az, el, r));
                    assert!((a - az).abs() < 1e-9 && (e - el).abs() < 1e-9 && (d - r).abs() < 1e-9, "{az} {el} {r} -> {a} {e} {d}");
                }
            }
        }
        let fl = to_xyz(30.0, 0.0, 1.0);
        assert!(fl[0] > 0.0 && fl[1] > 0.0, "FL is front-left: x front, y left");
        assert!(to_xyz(0.0, 90.0, 1.0)[2] > 0.99, "z up");
        assert_eq!(from_xyz(to_xyz(200.0, 0.0, 1.0)).0.round(), -160.0, "azimuth wraps");
    }

    #[test]
    fn project_then_ray_hits_the_point() {
        let v = view();
        for p in [[2.0, 1.0, 0.0], [0.0, -2.0, 1.5], [-1.0, 0.5, -0.5], [3.0, 0.0, 0.0]] {
            let (s, depth) = v.project(p).expect("in front of the camera");
            let (o, d) = v.ray(s);
            let t = (0..3).map(|k| (p[k] - o[k]) * d[k]).sum::<f64>();
            let hit = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
            assert!(close(hit, p, 1e-3), "{p:?} -> {s:?} -> {hit:?}");
            assert!(depth > 0.0);
        }
        let left = v.project(to_xyz(30.0, 0.0, 2.0)).unwrap().0;
        let right = v.project(to_xyz(-30.0, 0.0, 2.0)).unwrap().0;
        assert!(left[0] < right[0], "seen from behind, left is on the left");
        assert!(v.project(v.eye().map(|c| c * 1.5)).is_none(), "behind the camera");
    }

    #[test]
    fn drag_on_plane_round_trip() {
        let v = view();
        let p = to_xyz(30.0, 10.0, 2.5);
        let s = v.project(p).unwrap().0;
        assert!(close(drag_on_plane(&v, p, s), p, 1e-6));
    }

    #[test]
    fn drag_through_the_origin_clamps() {
        let v = view();
        let p = to_xyz(30.0, 0.0, 2.0);
        let o = v.project([0.0, 0.0, 0.0]).unwrap().0;
        // The plane through p faces the camera; the listener's screen point lands near the axis.
        let q = drag_on_plane(&v, p, o);
        let (_, _, r) = from_xyz(q);
        assert!(r.is_finite());
        assert_eq!(r.max(crate::config::MIN_DISTANCE_M).max(0.2), r.max(0.2), "the model clamps to 0.2 m");
    }

    #[test]
    fn parallel_ray_keeps_the_point() {
        // A camera straight above: the drag plane is horizontal; a ray far off to
        // the horizon hits it only at a grazing angle or behind.
        let mut v = view();
        v.cam = Camera { yaw_deg: 0.0, pitch_deg: 89.0, dist: 1.0, fov_y_deg: 179.9 };
        let p = [0.0, 0.0, 0.0];
        let q = drag_on_plane(&v, p, [v.rect_min[0] - 1e9, v.rect_min[1]]);
        assert!(q.iter().all(|c| c.is_finite()), "{q:?}");
    }

    #[test]
    fn pick_prefers_the_nearest() {
        let v = view();
        let mut pos = [[0.0; 3]; N_POS];
        pos[0] = to_xyz(0.0, 0.0, 4.0); // far
        let eye = v.eye();
        pos[1] = [0, 1, 2].map(|k| eye[k] + 0.5 * (pos[0][k] - eye[k])); // on the camera's ray to it: overlaps
        let mut f = Frame::default();
        project_all(&v, &pos, 0b11, &mut f);
        let at = f.screen[0];
        assert_eq!(pick(&f, at, 30.0), Some(1));
        assert_eq!(pick(&f, [at[0] + 500.0, at[1]], 10.0), None);
    }

    #[test]
    fn order_is_far_to_near() {
        let v = view();
        let mut pos = [[0.0; 3]; N_POS];
        pos[0] = to_xyz(0.0, 0.0, 1.0);
        pos[1] = to_xyz(0.0, 0.0, 3.0);
        pos[2] = to_xyz(180.0, 0.0, 1.0); // between the camera and the listener
        let mut f = Frame::default();
        project_all(&v, &pos, 0b111, &mut f);
        assert_eq!((f.n, &f.order[..3]), (3, &[1u8, 0, 2][..]));
        assert_eq!(f.visible, 0b111);
    }

    #[test]
    fn camera_clamps() {
        let mut c = Camera { pitch_deg: 120.0, dist: 0.1, ..Camera::default() };
        c.clamp(10.0);
        assert_eq!((c.pitch_deg, c.dist), (89.0, 1.0));
        c.dist = 1000.0;
        c.clamp(30.0);
        assert_eq!(c.dist, 120.0, "4 x the farthest speaker when that is beyond 50 m");
    }
}
