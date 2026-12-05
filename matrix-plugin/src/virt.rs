//! Speakers mode (M5): which directions of the target layout become virtual
//! speakers, and which pair of real speakers renders each one. Design-time only.
//! `generate.py`'s `virtual_speakers` is the same procedure (test reference).
//!
//! - Targets: the positions of the `target` layout (a name below or a comma
//!   list of position names), without LFE and without positions the device has.
//! - Rules (`virtual = auto`): a horizontal target (|el| <= FLAT_EL) becomes
//!   virtual when it lies in a gap wider than MAX_GAP between the device's ring
//!   speakers (|el| < RING_EL), or there are none; an elevated target when no
//!   real speaker elevated to the same side lies within ELEVATED_REACH degrees.
//!   `virtual = none`: no virtual speakers; `virtual = <list>`: exactly those.
//! - Pairs: symmetric pairs of real speakers (azimuths opposite, same
//!   elevation, within PAIR_TOL), ear-level pairs (|el| <= FLAT_EL) preferred
//!   when there are any. One pair: it renders every virtual speaker. Several:
//!   the frontmost for |az| <= 90, the rearmost otherwise. None: the virtual
//!   speaker is dropped (it becomes an imaginary speaker) and reported.

use crate::config::Config;
use crate::design::speakers;
use crate::geometry::{unit, wrap180};
use crate::positions::{FLAT_EL, IS_LFE, MAX_GAP, NAMES, N_POS, RING_EL};

/// An elevated target counts as covered by a real elevated speaker this close.
pub const ELEVATED_REACH: f64 = 60.0;
/// Tolerance (degrees) for two speakers to form a symmetric pair.
pub const PAIR_TOL: f64 = 0.5;

/// Named target layouts (PipeWire position names).
pub const LAYOUTS: [(&str, &str); 7] = [
    ("5.1", "FL,FR,FC,LFE,SL,SR"),
    ("7.1", "FL,FR,FC,LFE,SL,SR,RL,RR"),
    ("5.1.2", "FL,FR,FC,LFE,SL,SR,TFL,TFR"),
    ("5.1.4", "FL,FR,FC,LFE,SL,SR,TFL,TFR,TRL,TRR"),
    ("7.1.2", "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR"),
    ("7.1.4", "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR"),
    ("9.1.6", "FL,FR,FC,LFE,SL,SR,RL,RR,FLW,FRW,TFL,TFR,TSL,TSR,TRL,TRR"),
];

fn position_list(s: &str) -> Result<Vec<usize>, String> {
    s.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|n| crate::config::position_index(n).ok_or_else(|| format!("unknown position {n:?}")))
        .collect()
}

/// The target layout's positions.
pub fn target_positions(target: &str) -> Result<Vec<usize>, String> {
    match LAYOUTS.iter().find(|(name, _)| *name == target.trim()) {
        Some((_, list)) => position_list(list),
        None => position_list(target).map_err(|e| format!("target {target:?}: {e}")),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Virtualization {
    /// Virtual speakers: position indices (direction `cfg.angles[i]`), in enum order.
    pub virt: Vec<usize>,
    /// Per virtual speaker: its real pair (left speaker, right speaker), as output indices.
    pub pairs: Vec<(usize, usize)>,
    /// Targets that should be virtual but have no symmetric pair: imaginary instead.
    pub dropped: Vec<usize>,
}

fn angle_between(a: (f64, f64), b: (f64, f64)) -> f64 {
    let (u, v) = (unit(a.0, a.1), unit(b.0, b.1));
    (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Is azimuth `az` inside a gap wider than MAX_GAP between `ring` azimuths?
fn in_wide_gap(ring: &[f64], az: f64) -> bool {
    if ring.is_empty() {
        return true;
    }
    let mut r: Vec<f64> = ring.iter().map(|a| a.rem_euclid(360.0)).collect();
    r.sort_by(f64::total_cmp);
    let a = az.rem_euclid(360.0);
    for k in 0..r.len() {
        let (lo, hi) = (r[k], if k + 1 < r.len() { r[k + 1] } else { r[0] + 360.0 });
        let x = if a < lo { a + 360.0 } else { a };
        if x >= lo && x <= hi {
            return hi - lo > MAX_GAP;
        }
    }
    false
}

pub fn choose(cfg: &Config) -> Result<Virtualization, String> {
    let real = speakers(cfg);
    let has = |i: usize| cfg.positions >> i & 1 != 0;
    let dir = |i: usize| cfg.angles[i];
    let mut virt: Vec<usize> = match cfg.virtual_.trim() {
        "auto" => {
            let ring: Vec<f64> = real.iter().map(|&i| dir(i)).filter(|d| d.1.abs() < RING_EL).map(|d| d.0).collect();
            target_positions(&cfg.target)?
                .into_iter()
                .filter(|&t| !IS_LFE[t] && !has(t) && !real.contains(&t))
                .filter(|&t| {
                    let (az, el) = dir(t);
                    if el.abs() <= FLAT_EL {
                        in_wide_gap(&ring, az)
                    } else {
                        !real.iter().any(|&r| {
                            let d = dir(r);
                            d.1.abs() > FLAT_EL && d.1.signum() == el.signum() && angle_between(d, (az, el)) <= ELEVATED_REACH
                        })
                    }
                })
                .collect()
        }
        "none" | "" => Vec::new(),
        list => position_list(list)
            .map_err(|e| format!("virtual: {e}"))?
            .into_iter()
            .filter(|&t| !IS_LFE[t] && !has(t) && !real.contains(&t))
            .collect(),
    };
    virt.sort_unstable();
    virt.dedup();

    // Symmetric pairs (left speaker first), ear level preferred.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for &a in &real {
        for &b in &real {
            let (da, db) = (dir(a), dir(b));
            if da.0 > PAIR_TOL && wrap180(da.0 + db.0).abs() <= PAIR_TOL && (da.1 - db.1).abs() <= PAIR_TOL {
                pairs.push((a, b));
            }
        }
    }
    if pairs.iter().any(|&(a, _)| dir(a).1.abs() <= FLAT_EL) {
        pairs.retain(|&(a, _)| dir(a).1.abs() <= FLAT_EL);
    }
    let front = pairs.iter().copied().min_by(|x, y| dir(x.0).0.abs().total_cmp(&dir(y.0).0.abs()));
    let rear = pairs.iter().copied().max_by(|x, y| dir(x.0).0.abs().total_cmp(&dir(y.0).0.abs()));
    let (mut kept, mut out_pairs, mut dropped) = (Vec::new(), Vec::new(), Vec::new());
    for v in virt {
        let p = if wrap180(dir(v).0).abs() <= 90.0 { front } else { rear };
        match p {
            Some(p) => {
                kept.push(v);
                out_pairs.push(p);
            }
            None => dropped.push(v),
        }
    }
    Ok(Virtualization { virt: kept, pairs: out_pairs, dropped })
}

/// Names, for the status file.
pub fn names(v: &[usize]) -> String {
    v.iter().map(|&i| NAMES[i]).collect::<Vec<_>>().join(",")
}

const _: () = assert!(N_POS <= 64);

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(positions: &str, extra: &str) -> Config {
        Config::from_text(&format!("[a]\nserial=1\ndevice=d\npositions={positions}\ntype=speakers\n"), &format!("[global]\nmode=speakers\n{extra}"))
    }

    fn virt_names(c: &Config) -> String {
        names(&choose(c).unwrap().virt)
    }

    #[test]
    fn rules_follow_the_layout() {
        assert_eq!(virt_names(&cfg("FL,FR", "")), "SL,SR,RL,RR,TFL,TFR,TRL,TRR");
        assert_eq!(virt_names(&cfg("FL,FR,FC,LFE,SL,SR", "")), "RL,RR,TFL,TFR,TRL,TRR");
        assert_eq!(virt_names(&cfg("FL,FR,FC,LFE,RL,RR,SL,SR", "")), "TFL,TFR,TRL,TRR");
        assert_eq!(virt_names(&cfg("FL,FR,FC,LFE,RL,RR,SL,SR,TFL,TFR,TRL,TRR", "")), "");
        assert_eq!(virt_names(&cfg("FL,FR", "virtual = none")), "");
        assert_eq!(virt_names(&cfg("FL,FR", "virtual = SL,SR")), "SL,SR");
        assert_eq!(virt_names(&cfg("FL,FR", "target = 5.1")), "SL,SR");
    }

    #[test]
    fn pairs_front_and_rear() {
        let v = choose(&cfg("FL,FR,FC,LFE,SL,SR", "")).unwrap();
        // 5.1 (SL/SR at +-90): RL/RR and TRL/TRR (+-110) go to SL/SR, the front heights to FL/FR
        let sl = crate::config::position_index("SL").unwrap();
        let fl = crate::config::position_index("FL").unwrap();
        for (&t, &(a, _)) in v.virt.iter().zip(&v.pairs) {
            let want = if wrap180(crate::positions::AZ[t]).abs() <= 90.0 { fl } else { sl };
            assert_eq!(a, want, "{}", NAMES[t]);
        }
        // a mono or asymmetric layout has no pair: virtual speakers are dropped
        let d = choose(&cfg("FL,FC", "")).unwrap();
        assert!(d.virt.is_empty() && !d.dropped.is_empty());
    }
}
