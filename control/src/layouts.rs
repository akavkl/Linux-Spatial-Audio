//! Copies of the two constants of the plugin's `virt.rs` that the command and
//! the GUI need (`virt.rs` itself depends on the plugin's design code). A test
//! keeps them equal to the plugin's.

/// The layouts speakers mode completes with virtual speakers.
pub const LAYOUTS: [(&str, &str); 7] = [
    ("5.1", "FL,FR,FC,LFE,SL,SR"),
    ("7.1", "FL,FR,FC,LFE,SL,SR,RL,RR"),
    ("5.1.2", "FL,FR,FC,LFE,SL,SR,TFL,TFR"),
    ("5.1.4", "FL,FR,FC,LFE,SL,SR,TFL,TFR,TRL,TRR"),
    ("7.1.2", "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR"),
    ("7.1.4", "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR"),
    ("9.1.6", "FL,FR,FC,LFE,SL,SR,RL,RR,FLW,FRW,TFL,TFR,TSL,TSR,TRL,TRR"),
];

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
        let start = VIRT_RS.find("pub const LAYOUTS").expect("LAYOUTS in virt.rs");
        let block = &VIRT_RS[start..start + VIRT_RS[start..].find("];").expect("end of LAYOUTS")];
        let pairs: Vec<(String, String)> = block
            .lines()
            .filter_map(|l| {
                let l = l.trim();
                let q: Vec<&str> = l.split('"').collect();
                (l.starts_with("(\"") && q.len() >= 4).then(|| (q[1].to_string(), q[3].to_string()))
            })
            .collect();
        let ours: Vec<(String, String)> = LAYOUTS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        assert_eq!(pairs, ours);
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
