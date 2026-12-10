//! Position lists and `NAME:VALUE` item lists, as the Python command read and
//! wrote them (`position_list`, `item_value`, `parse_items`, `merge_items`).

use crate::config::position_index;
use crate::fmt::{g, repr};
use crate::positions::NAMES;

/// A number as Python's `float()` read it from the command line, but parsed
/// with Rust's parser (the plugin's): surrounding whitespace is ignored.
pub fn number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok()
}

/// Position indices of a comma list (empty items skipped, any case), or the
/// command's error for the first unknown name.
pub fn position_list(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for x in s.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        match NAMES.iter().position(|n| n.eq_ignore_ascii_case(x)) {
            Some(i) => out.push(i),
            None => return Err(format!("unknown position {}; positions: {}", repr(x), NAMES.join(" "))),
        }
    }
    Ok(out)
}

/// `NAME:VALUE` with a known position and a finite value from `lo` to `hi`.
pub fn item_value(item: &str, lo: f64, hi: f64) -> Option<(usize, f64)> {
    let parts: Vec<&str> = item.split(':').map(str::trim).collect();
    if parts.len() != 2 {
        return None;
    }
    let i = position_index(parts[0])?;
    let v = number(parts[1])?;
    (v.is_finite() && lo <= v && v <= hi).then_some((i, v))
}

/// "0.2 or more" / "from -20 to 0", as the command's messages say it.
pub fn allowed(lo: f64, hi: f64) -> String {
    if hi == f64::INFINITY { format!("{} or more", g(lo)) } else { format!("from {} to {}", g(lo), g(hi)) }
}

/// The `NAME:VALUE` items of a command line (its arguments joined by spaces),
/// or the command's error for the first bad one.
pub fn parse_items(arg: &str, what: &str, lo: f64, hi: f64) -> Result<Vec<(usize, f64)>, String> {
    let mut out = Vec::new();
    for item in arg.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        let parts: Vec<&str> = item.split(':').map(str::trim).collect();
        if parts.len() != 2 || parts[0].is_empty() {
            return Err(format!("{what}: expected NAME:VALUE, got {}", repr(item)));
        }
        position_list(parts[0])?;
        match item_value(item, lo, hi) {
            Some(kv) => out.push(kv),
            None => return Err(format!("{what}: {} must be a number {}", repr(item), allowed(lo, hi))),
        }
    }
    Ok(out)
}

/// A device's list `old` with the positions of `new` set (`None`: removed):
/// the list in position order (`NAME:%g` joined by ", "), and the items of
/// `old` that are not valid, as written (they are dropped; the plugin ignores
/// them anyway).
pub fn merge_items(old: &str, new: &[(usize, Option<f64>)], lo: f64, hi: f64) -> (String, Vec<String>) {
    let mut values: [Option<f64>; NAMES.len()] = [None; NAMES.len()];
    let mut dropped = Vec::new();
    for item in old.split(',').filter(|x| !x.trim().is_empty()) {
        match item_value(item, lo, hi) {
            Some((i, v)) => values[i] = Some(v),
            None => dropped.push(item.trim().to_string()),
        }
    }
    for &(i, v) in new {
        values[i] = v;
    }
    let list: Vec<String> = (0..NAMES.len()).filter_map(|i| values[i].map(|v| format!("{}:{}", NAMES[i], g(v)))).collect();
    (list.join(", "), dropped)
}

/// The position of an `angles` item that `config.rs` takes: a known name and
/// a finite azimuth (an elevation that cannot be read keeps the one there);
/// `None` for an item it refuses.
pub fn angle_item(item: &str) -> Option<usize> {
    let parts: Vec<&str> = item.split(':').map(str::trim).collect();
    let i = position_index(parts[0])?;
    parts.get(1)?.parse::<f64>().ok().filter(|a| a.is_finite())?;
    Some(i)
}

/// An azimuth as `config.rs` takes it: the same direction in (-180, 180].
pub fn wrap_azimuth(az: f64) -> f64 {
    let w = az.rem_euclid(360.0);
    if w > 180.0 { w - 360.0 } else { w }
}

/// A device's `angles` list `old` with the positions in `changed` (bits)
/// replaced by `new`'s item (`None`: no item, the position falls back to
/// `[global]` or the standard direction). The items of other positions stay as
/// written, in their order (an item with an unreadable elevation means what
/// it meant), the list in position order; the items `config.rs` refuses are
/// dropped and returned. `None` when the list is empty.
pub fn merge_angles(old: &str, changed: u64, new: impl Fn(usize) -> Option<String>) -> (Option<String>, Vec<String>) {
    let mut kept: [Vec<&str>; NAMES.len()] = std::array::from_fn(|_| Vec::new());
    let mut dropped = Vec::new();
    for item in old.split(',').map(str::trim).filter(|x| !x.is_empty()) {
        match angle_item(item) {
            Some(i) => kept[i].push(item),
            None => dropped.push(item.to_string()),
        }
    }
    let mut list: Vec<String> = Vec::new();
    for (i, items) in kept.iter().enumerate() {
        if changed >> i & 1 != 0 {
            list.extend(new(i));
        } else {
            list.extend(items.iter().map(|s| s.to_string()));
        }
    }
    ((!list.is_empty()).then(|| list.join(", ")), dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: f64 = f64::INFINITY;
    const DIST: (f64, f64) = (0.2, INF);
    const LEVEL: (f64, f64) = (-20.0, 0.0);

    fn idx(n: &str) -> usize {
        position_index(n).unwrap()
    }

    #[test]
    fn merge_items_like_check_cli() {
        let (lo, hi) = DIST;
        assert_eq!(merge_items("FL:2, FR:3", &[(idx("SL"), Some(1.8))], lo, hi), ("FL:2, FR:3, SL:1.8".into(), vec![]));
        assert_eq!(merge_items("FL:2, FR:3", &[(idx("FR"), Some(2.5))], lo, hi), ("FL:2, FR:2.5".into(), vec![]));
        assert_eq!(
            merge_items("FL:x, bogus, FR:0.1, SL:2", &[(idx("FL"), Some(2.0))], lo, hi),
            ("FL:2, SL:2".into(), vec!["FL:x".to_string(), "bogus".into(), "FR:0.1".into()])
        );
        assert_eq!(merge_items("", &[], lo, hi), (String::new(), vec![]));
        assert_eq!(merge_items("FL:2, FR:3", &[(idx("FL"), None)], lo, hi), ("FR:3".into(), vec![]), "None removes");
    }

    #[test]
    fn wrap_azimuth_is_config_rs_rule() {
        let active = "[spatial-audio-active]\ndevice=d\npositions=FL,FR\n";
        for az in [0.0, 30.0, -30.0, 180.0, -180.0, 179.9, -179.9, 330.0, -330.0, 360.0, 540.0, -540.0, 720.25, -1e6] {
            let c = crate::config::Config::from_text(active, &format!("[global]\nangles = FL:{az}\n"));
            assert_eq!(c.angles[0].0, wrap_azimuth(az), "{az}");
        }
    }

    #[test]
    fn merge_angles_keeps_the_items_of_other_positions_as_written() {
        let fl = 1u64 << idx("FL");
        let new = |_| Some("FL:20:0".to_string());
        assert_eq!(merge_angles("SL:100, FR:-25:x, FL:30, XX:1, FL:inf", fl, new), (Some("FL:20:0, FR:-25:x, SL:100".into()), vec!["XX:1".to_string(), "FL:inf".into()]));
        assert_eq!(merge_angles("FR:-20, FR:-25:5", fl, new), (Some("FL:20:0, FR:-20, FR:-25:5".into()), vec![]), "in their order");
        assert_eq!(merge_angles("FL:30", fl, |_| None), (None, vec![]), "an empty list");
    }

    #[test]
    fn parse_items_like_check_cli() {
        let (lo, hi) = DIST;
        assert_eq!(parse_items("fl:2,FR:3.5", "distance", lo, hi), Ok(vec![(idx("FL"), 2.0), (idx("FR"), 3.5)]));
        assert_eq!(parse_items("fl: 2 , FR :3.5,,", "distance", lo, hi), Ok(vec![(idx("FL"), 2.0), (idx("FR"), 3.5)]));
        for bad in ["FL:0.1", "FL:x", "FL", "FL:inf", "FL:nan", "XX:2"] {
            assert!(parse_items(bad, "distance", lo, hi).is_err(), "{bad}");
        }
        let (lo, hi) = LEVEL;
        for bad in ["FL:1", "FL:-21", "FL:nan"] {
            assert!(parse_items(bad, "level", lo, hi).is_err(), "{bad}");
        }
    }

    #[test]
    fn messages_are_the_commands() {
        let all = NAMES.join(" ");
        let (dlo, dhi) = DIST;
        let (llo, lhi) = LEVEL;
        assert_eq!(parse_items("FL:0.1", "distance", dlo, dhi), Err("distance: 'FL:0.1' must be a number 0.2 or more".into()));
        assert_eq!(parse_items("FL:inf", "distance", dlo, dhi), Err("distance: 'FL:inf' must be a number 0.2 or more".into()));
        assert_eq!(parse_items("FL:1", "level", llo, lhi), Err("level: 'FL:1' must be a number from -20 to 0".into()));
        assert_eq!(parse_items("FL", "distance", dlo, dhi), Err("distance: expected NAME:VALUE, got 'FL'".into()));
        assert_eq!(parse_items(":2", "level", llo, lhi), Err("level: expected NAME:VALUE, got ':2'".into()));
        assert_eq!(parse_items("FL:1:2", "level", llo, lhi), Err("level: expected NAME:VALUE, got 'FL:1:2'".into()));
        assert_eq!(parse_items("XX:2", "distance", dlo, dhi), Err(format!("unknown position 'XX'; positions: {all}")));
        assert_eq!(position_list("FL, xx"), Err(format!("unknown position 'xx'; positions: {all}")));
        assert_eq!(position_list("fl, ,Fr"), Ok(vec![0, 1]));
    }

    #[test]
    fn item_value_rules() {
        assert_eq!(item_value(" fl : 2 ", 0.2, INF), Some((0, 2.0)));
        assert_eq!(item_value("FL:1e999", 0.2, INF), None, "overflow is infinite");
        assert_eq!(item_value("FL:2:3", 0.2, INF), None);
        assert_eq!(item_value("FL:-20", -20.0, 0.0), Some((0, -20.0)));
        assert_eq!(item_value("FL:1_000", 0.2, INF), None, "Python-only spelling");
    }
}
