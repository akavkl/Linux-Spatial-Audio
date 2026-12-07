//! A copy of the plugin's `virt.rs` pair rule and its tolerance, for the
//! GUI's pair warning (`virt.rs` itself depends on the plugin's design code).
//! A test keeps the tolerance equal to the plugin's.

/// Two real speakers form a pair for virtual speakers when they mirror each
/// other within this many degrees.
pub const PAIR_TOL: f64 = 0.5;

/// An angle in degrees wrapped to -180..180 (the plugin's `geometry::wrap180`).
pub fn wrap180(a: f64) -> f64 {
    (a + 180.0).rem_euclid(360.0) - 180.0
}

/// `virt.rs`'s pair rule: `left` is a left speaker (azimuth above `PAIR_TOL`)
/// and `right` mirrors it within `PAIR_TOL` in azimuth and elevation.
pub fn mirrored(left: (f64, f64), right: (f64, f64)) -> bool {
    left.0 > PAIR_TOL && wrap180(left.0 + right.0).abs() <= PAIR_TOL && (left.1 - right.1).abs() <= PAIR_TOL
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIRT_RS: &str = include_str!("../../matrix-plugin/src/virt.rs");

    #[test]
    fn copies_match_virt_rs() {
        assert!(VIRT_RS.contains(&format!("pub const PAIR_TOL: f64 = {PAIR_TOL:?};")), "PAIR_TOL differs from virt.rs");
    }

    #[test]
    fn mirrored_follows_the_pair_rule() {
        assert!(mirrored((30.0, 0.0), (-30.0, 0.0)));
        assert!(!mirrored((30.0, 0.0), (-29.4, 0.0)));
        assert!(!mirrored((30.0, 0.0), (-30.0, 0.6)));
        assert!(!mirrored((-30.0, 0.0), (30.0, 0.0)), "left speaker first");
        assert!(mirrored((179.8, 0.0), (-179.8, 0.0)), "wraps at the back");
        assert!(mirrored((30.0, 0.0), (-29.6, 0.4)));
    }

    #[test]
    fn wrap180_wraps() {
        assert_eq!(wrap180(190.0), -170.0);
        assert_eq!(wrap180(-190.0), 170.0);
        assert_eq!(wrap180(30.0), 30.0);
        assert_eq!(wrap180(360.0), 0.0);
    }
}
