//! The plugin's configuration, read from two files (never in `run()`):
//!
//! - the active device's facts, written by the WirePlumber script via
//!   `State("spatial-audio-active")`: `~/.local/state/wireplumber/spatial-audio-active`
//!   (a GLib keyfile: `[spatial-audio-active]` then `key=value`), keys `serial`,
//!   `device`, `positions` (comma list of PipeWire channel names), `type`
//!   (`headphones` or `speakers`), `allowed_rates` (PipeWire's
//!   `clock.allowed-rates`, comma list: the rates headphone filters are
//!   prebuilt for), `min_quantum` and `clock_rate` (PipeWire's
//!   `clock.min-quantum` and `clock.rate`: its smallest quantum, which it
//!   scales with the graph's rate);
//! - the user's settings, `~/.config/spatial-audio/settings.ini`: a `[global]`
//!   section and `[device "<node.name>"]` sections with keys `mode`
//!   (`auto|headphones|speakers|passthrough`), `angles` (`FL:25:0, FR:-25`, i.e.
//!   name:azimuth[:elevation] in degrees), `lfe_gain_db`, `latency_ms`, `hrtf`,
//!   `virtual`. There is no target layout (user, 2026-12-07): speakers mode's
//!   virtual speakers come from the Master's own positions. A device section overrides `[global]`. Only in a
//!   device section (ignored in `[global]`, with a warning): `distances`
//!   (`FL:2.4, FR:2.6`: each speaker's distance from the listener in metres,
//!   at least 0.2) and `levels` (`FL:-1.5`: a trim in dB, 0 to -20), speakers
//!   mode's distance compensation and level trim.
//!
//! A number that cannot be read or is not finite is ignored with a warning (in
//! the status file), so what was there stays; one out of range is clamped into
//! it, with a warning (user, 2026-12-10): `lfe_gain_db` -40 to 20 dB, `angles`
//! elevations -90 to 90, `latency_ms` at least 0, `object_max_distance` 0 to
//! 1000 m, `object_min_distance` 0.01 to 100 m. `distances` and `levels` keep
//! their own rule: an item out of range is ignored, with a warning.
//!
//! Where the two files are is the host's: the plugin's `wp_state.rs` (where
//! `SPATIAL_AUDIO_CONFIG` and `SPATIAL_AUDIO_SETTINGS` override the two paths, for
//! tests); `load_from` reads them from given paths.

use std::path::PathBuf;
use std::time::SystemTime;

use crate::positions::{AZ, EL, IS_LFE, NAMES, N_POS};

/// The nearest a speaker's distance may be set (m), and the lowest level trim (dB).
pub const MIN_DISTANCE_M: f64 = 0.2;
pub const MIN_LEVEL_DB: f64 = -20.0;
/// The range of `lfe_gain_db` (dB; user, 2026-12-10).
pub const LFE_GAIN_DB_RANGE: (f64, f64) = (-40.0, 20.0);
/// The range of an elevation in `angles` (degrees; user, 2026-12-10).
pub const ELEVATION_RANGE: (f64, f64) = (-90.0, 90.0);
/// `crossover` (Hz): out of range, clamped with a warning.
pub const CROSSOVER_RANGE: (f64, f64) = (40.0, 250.0);
/// The ranges of `object_max_distance` and `object_min_distance` (m).
pub const OBJECT_MAX_DISTANCE_RANGE: (f64, f64) = (0.0, 1000.0);
pub const OBJECT_MIN_DISTANCE_RANGE: (f64, f64) = (0.01, 100.0);

/// A setting's number (user, 2026-12-10): a value that cannot be read or is
/// not finite (`inf` and `nan` parse as numbers) is ignored with a warning,
/// so what was there stays (the default, or the `[global]` value under a
/// device's own); one outside `lo..=hi` is clamped into it, with a warning.
/// An azimuth in degrees as the same direction in (-180, 180].
fn wrap_azimuth(az: f64) -> f64 {
    let w = az.rem_euclid(360.0);
    if w > 180.0 { w - 360.0 } else { w }
}

fn number(warnings: &mut Vec<String>, key: &str, v: &str, (lo, hi): (f64, f64)) -> Option<f64> {
    let range = if hi.is_finite() { format!("from {lo} to {hi}") } else { format!("at least {lo}") };
    match v.trim().parse::<f64>() {
        Ok(x) if x.is_finite() => {
            let y = x.clamp(lo, hi);
            if y != x {
                warnings.push(format!("{key}: {x} is out of range, using {y} ({range})"));
            }
            Some(y)
        }
        _ => {
            warnings.push(format!("{key}: ignored {:?} (a number {range})", v.trim()));
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Headphones,
    Speakers,
    Passthrough,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Headphones => "headphones",
            Mode::Speakers => "speakers",
            Mode::Passthrough => "passthrough",
        }
    }
}

/// Everything a design depends on, plus where it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub serial: u32,
    pub device: String,
    /// Bit i: the device has channel position NAMES[i].
    pub positions: u64,
    pub mode: Mode,
    /// Speaker direction per position (degrees): the standard one or an override.
    pub angles: [(f64, f64); N_POS],
    pub lfe_gain_db: f64,
    pub latency_ms: f64,
    pub hrtf: String,
    pub virtual_: String,
    /// Speakers mode, per position: the speaker's distance from the listener
    /// (m; `None`: not set, as far as the farthest one set) and its level
    /// trim (dB, 0 to `MIN_LEVEL_DB`). Only from the device's own section.
    pub distances: [Option<f64>; N_POS],
    /// Speakers mode and pass-through: the crossover frequency (Hz) of each
    /// small speaker (a device section's `crossover`); `None` = full range.
    pub crossover: [Option<f64>; N_POS],
    pub levels: [f64; N_POS],
    /// Per-speaker EQ (v3 item 9, a device section's `eq` and `eq_all`): the
    /// active type, the all-channels toggle, and the active type's curve
    /// files as read by `load` (a position, or ALL, and the file's text).
    pub eq: Option<crate::eq::Kind>,
    pub eq_all: bool,
    pub eq_text: Vec<(u8, String)>,
    /// Hidden, for tests: a file of filters (`input output tap0 tap1 ...` per
    /// line, channel indices) run through the convolution engine.
    pub test_fir: String,
    /// Hidden, for tests: speakers mode plays each virtual speaker's feed as
    /// plain gains on a spare output instead of through crosstalk cancellation.
    pub test_virtual_out: bool,
    /// Hidden, for tests: no beds headroom (gain matrices measured one input
    /// at a time would otherwise see all recently fed inputs as playing).
    pub test_no_headroom: bool,
    /// Master Objects: the farthest distance the delay lines hold (m; applies
    /// to the next plugin instance) and where the distance level starts to fall.
    pub object_max_distance: f64,
    pub object_min_distance: f64,
    /// PipeWire's allowed rates (from the script): the headphone SH filters are
    /// prebuilt into the disk cache for these. Not part of any design.
    pub allowed_rates: Vec<u32>,
    /// PipeWire's smallest quantum at its default rate (`clock.min-quantum`,
    /// `clock.rate`, from the script; 32 at 48000 when absent). The
    /// convolution engine keeps blocks of the smallest quantum at the graph's
    /// rate ready at all times (`smallest_quantum`).
    pub min_quantum: u32,
    pub clock_rate: u32,
    /// The host calls with the same number of samples every time,
    /// `smallest_quantum` of them (an Android mixer thread; never PipeWire):
    /// the filters' block is that call (`engine::Fir::new_for`), so a call is
    /// one block and every input is transformed once per call.
    pub fixed_quantum: bool,
    /// The listener turns while the stage stays (set by a host with a head
    /// tracker, the Android port; never read from the settings, never by a
    /// PipeWire host): `master`'s headphones design is built so that its
    /// per-position filters can follow `render::Instance::set_listener`.
    pub listener_turns: bool,
    /// `master`'s headphones design may fold positions that mirror each other
    /// (set by the Android port for a listener who is not tracked; never read
    /// from the settings, never by a PipeWire host): with a mirror-symmetric
    /// HRTF set, a pair of positions at opposite azimuths is rendered as half
    /// the ears' sum from the two positions' sum and half the ears'
    /// difference from their difference (`engine::coupled`), two filters
    /// where the four of the two positions were, and L = A + B, R = A - B
    /// after them (`Design::sum_diff`). The same sound to about -110 dB (how
    /// far the set's two sides agree). Not with `listener_turns`: a turned
    /// listener's positions mirror nothing.
    pub mirror_pairs: bool,
    /// Problems found while reading (unknown keys or values), for the status file.
    pub warnings: Vec<String>,
}

impl Config {
    /// PipeWire's smallest quantum at `rate`: it scales its quantum limits
    /// with the graph's rate (32 at 48 kHz is 128 at 192 kHz).
    pub fn smallest_quantum(&self, rate: u32) -> usize {
        (self.min_quantum as u64 * rate as u64).div_ceil(self.clock_rate.max(1) as u64) as usize
    }
}

/// `eq_text`'s position for the all-channels curve.
pub const ALL: u8 = 255;

/// Where a device's curves are: `eq/<device>` beside `settings` (the
/// device's node.name, `%` and `/` escaped as `%25` and `%2F`, and `.` / `..`
/// / an empty name spelled out, so it is always one directory below `eq/`).
pub fn eq_dir_in(settings: &std::path::Path, device: &str) -> PathBuf {
    let name = if device.is_empty() || device.chars().all(|c| c == '.') {
        device.chars().map(|_| "%2E").collect::<String>() + if device.is_empty() { "%00" } else { "" }
    } else {
        device.replace('%', "%25").replace('/', "%2F")
    };
    settings.parent().unwrap_or(std::path::Path::new(".")).join("eq").join(name)
}

/// A curve file: `<eq dir>/<graphic|parametric>/<POS|all>.txt`.
pub fn eq_file_in(settings: &std::path::Path, device: &str, kind: crate::eq::Kind, pos: Option<usize>) -> PathBuf {
    let file = pos.map_or("all.txt".to_string(), |i| format!("{}.txt", NAMES[i]));
    eq_dir_in(settings, device).join(kind.name()).join(file)
}

/// The three modification times the worker's poll compares: the active
/// file, `settings`, and the latest under the device's curve directory
/// (its two type directories and their files: an added, edited or removed
/// curve).
pub fn stamps_in(active: &std::path::Path, settings: &std::path::Path, device: &str) -> [Option<SystemTime>; 3] {
    let m = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let mut eq = None;
    if !device.is_empty() {
        let dir = eq_dir_in(settings, device);
        eq = m(&dir);
        for kind in [crate::eq::Kind::Graphic, crate::eq::Kind::Parametric] {
            let sub = dir.join(kind.name());
            eq = eq.max(m(&sub));
            for e in std::fs::read_dir(&sub).into_iter().flatten().flatten() {
                eq = eq.max(e.metadata().and_then(|m| m.modified()).ok());
            }
        }
    }
    [m(active), m(settings), eq]
}

pub fn position_index(name: &str) -> Option<usize> {
    NAMES.iter().position(|n| n.eq_ignore_ascii_case(name.trim()))
}

/// `[section]` / `key = value` pairs, in order; `#` and `;` start comments.
fn parse_ini(text: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut section = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(s) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            section = s.trim().to_string();
        } else if let Some((k, v)) = line.split_once('=') {
            out.push((section.clone(), k.trim().to_string(), v.trim().to_string()));
        }
    }
    out
}

/// `device "name"` → `name`.
fn device_section(section: &str) -> Option<&str> {
    let rest = section.strip_prefix("device")?.trim();
    rest.strip_prefix('"')?.strip_suffix('"')
}

/// What the host knows about the device the sinks play into: on Linux the
/// WirePlumber script's state file (`from_text`'s `active`), on Android
/// AudioFlinger's output.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceFacts {
    /// The configuration's serial (a design carries the serial it was built from).
    pub serial: u32,
    /// The name `[device "..."]` sections and the curve directory use.
    pub device: String,
    /// The device's channels, as a mask of positions.
    pub positions: u64,
    /// What `mode = auto` resolves to: headphones, else speakers.
    pub headphones: bool,
    /// The host's rates (the worker prebuilds tables for them), its smallest
    /// call at `clock_rate` (`Config::smallest_quantum`).
    pub allowed_rates: Vec<u32>,
    pub min_quantum: u32,
    pub clock_rate: u32,
    /// Every call is `min_quantum` samples at `clock_rate` (`Config::fixed_quantum`).
    pub fixed_quantum: bool,
}

impl DeviceFacts {
    /// The state file's text: `serial`, `device`, `type` (`headphones` or
    /// `speakers`), `positions`, `allowed_rates`, `min_quantum`, `clock_rate`.
    pub fn from_text(active: &str) -> DeviceFacts {
        let mut f = DeviceFacts { serial: 0, device: String::new(), positions: 0, headphones: false, allowed_rates: Vec::new(), min_quantum: 32, clock_rate: 48000, fixed_quantum: false };
        let mut device_type = "speakers".to_string();
        for (_, k, v) in parse_ini(active) {
            match k.as_str() {
                "serial" => f.serial = v.parse().unwrap_or(0),
                "device" => f.device = v,
                "type" => device_type = v,
                "min_quantum" => f.min_quantum = v.trim().parse().ok().filter(|&q: &u32| q > 0).unwrap_or(32),
                "clock_rate" => f.clock_rate = v.trim().parse().ok().filter(|&r: &u32| r > 0).unwrap_or(48000),
                "allowed_rates" => {
                    f.allowed_rates = v.split(',').filter_map(|r| r.trim().parse().ok()).filter(|&r: &u32| r > 0).collect();
                    f.allowed_rates.sort_unstable();
                    f.allowed_rates.dedup();
                }
                "positions" => {
                    for name in v.split(',').filter(|s| !s.trim().is_empty()) {
                        if let Some(i) = position_index(name) {
                            f.positions |= 1 << i;
                        }
                    }
                }
                _ => {}
            }
        }
        f.headphones = device_type == "headphones";
        f
    }
}

impl Config {
    /// `load` from these paths: the active file, `settings.ini`, and the
    /// active type's curve files beside it for the device.
    pub fn load_from(active: &std::path::Path, settings: &std::path::Path) -> Config {
        let read = |p: &std::path::Path| std::fs::read(p).unwrap_or_default();
        let mut c = Config::from_bytes(&read(active), &read(settings));
        c.read_eq(settings);
        c
    }

    /// The active type's curve files for the device: `all.txt` with the
    /// toggle, else one per position the device has (read lossily, as
    /// settings.ini is).
    pub fn read_eq(&mut self, settings: &std::path::Path) {
        let Some(kind) = self.eq else { return };
        if self.device.is_empty() {
            return;
        }
        let wanted: Vec<(u8, Option<usize>)> = if self.eq_all {
            vec![(ALL, None)]
        } else {
            (0..N_POS).filter(|&i| self.positions >> i & 1 != 0).map(|i| (i as u8, Some(i))).collect()
        };
        for (pos, which) in wanted {
            let path = eq_file_in(settings, &self.device, kind, which);
            if let Ok(bytes) = std::fs::read(&path) {
                if std::str::from_utf8(&bytes).is_err() {
                    self.warnings.push(format!("{} is not UTF-8: the bytes that are not were read as \u{FFFD}", path.display()));
                }
                self.eq_text.push((pos, String::from_utf8_lossy(&bytes).into_owned()));
            }
        }
    }

    /// The files' bytes as `load` reads them. Bytes that are not UTF-8 (a
    /// comment saved in a Latin-1 locale) read as U+FFFD, with a warning; the
    /// rest of the file still applies.
    pub fn from_bytes(active: &[u8], settings: &[u8]) -> Config {
        let mut c = Config::from_text(&String::from_utf8_lossy(active), &String::from_utf8_lossy(settings));
        if std::str::from_utf8(settings).is_err() {
            c.warnings.push("settings.ini is not UTF-8: the bytes that are not were read as \u{FFFD}".into());
        }
        c
    }

    pub fn from_text(active: &str, settings: &str) -> Config {
        Config::from_facts(&DeviceFacts::from_text(active), settings)
    }

    /// The configuration of the device these facts describe, with the
    /// settings.ini text's `[global]` section and the device's own on top.
    pub fn from_facts(facts: &DeviceFacts, settings: &str) -> Config {
        let mut c = Config {
            serial: facts.serial,
            device: facts.device.clone(),
            positions: facts.positions,
            mode: Mode::Speakers,
            angles: std::array::from_fn(|i| (AZ[i], EL[i])),
            lfe_gain_db: 0.0,
            latency_ms: 0.0,
            hrtf: "/usr/share/libmysofa/default.sofa".to_string(),
            virtual_: "auto".to_string(),
            distances: [None; N_POS],
            crossover: [None; N_POS],
            levels: [0.0; N_POS],
            eq: None,
            eq_all: false,
            eq_text: Vec::new(),
            test_fir: String::new(),
            test_virtual_out: false,
            test_no_headroom: false,
            object_max_distance: 100.0,
            object_min_distance: 1.0,
            allowed_rates: facts.allowed_rates.clone(),
            min_quantum: facts.min_quantum,
            clock_rate: facts.clock_rate,
            fixed_quantum: facts.fixed_quantum,
            listener_turns: false,
            mirror_pairs: false,
            warnings: Vec::new(),
        };

        // [global] first, then the device's own section on top.
        let entries = parse_ini(settings);
        let mut mode = "auto".to_string();
        let device = c.device.clone();
        let applies = |section: &str| section == "global" || device_section(section) == Some(device.as_str());
        for pass in 0..2 {
            for (section, k, v) in &entries {
                let is_device = device_section(section).is_some();
                if !applies(section) || (pass == 0) == is_device {
                    continue;
                }
                match k.as_str() {
                    "mode" => mode = v.clone(),
                    "angles" => {
                        for item in v.split(',').filter(|s| !s.trim().is_empty()) {
                            let parts: Vec<&str> = item.split(':').map(str::trim).collect();
                            // An azimuth that cannot be read or is not finite refuses the item;
                            // one outside (-180, 180] is the same direction taken modulo 360.
                            let az = parts.get(1).and_then(|a| a.parse::<f64>().ok()).filter(|a| a.is_finite()).map(wrap_azimuth);
                            match (parts.first().and_then(|n| position_index(n)), az) {
                                (Some(i), Some(az)) => {
                                    // No elevation: the standard one. One that cannot be read
                                    // is ignored: the elevation already there stays.
                                    let key = format!("angles: elevation of {}", NAMES[i]);
                                    let el = match parts.get(2) {
                                        Some(e) => number(&mut c.warnings, &key, e, ELEVATION_RANGE).unwrap_or(c.angles[i].1),
                                        None => EL[i],
                                    };
                                    c.angles[i] = (az, el);
                                }
                                _ => c.warnings.push(format!("angles: cannot read {item:?}")),
                            }
                        }
                    }
                    "lfe_gain_db" => {
                        if let Some(x) = number(&mut c.warnings, k, v, LFE_GAIN_DB_RANGE) {
                            c.lfe_gain_db = x;
                        }
                    }
                    "latency_ms" => {
                        if let Some(x) = number(&mut c.warnings, k, v, (0.0, f64::INFINITY)) {
                            c.latency_ms = x;
                        }
                    }
                    "hrtf" => c.hrtf = v.clone(),
                    "virtual" => c.virtual_ = v.clone(),
                    "distances" | "levels" | "crossover" | "eq" | "eq_all" if pass == 0 => c.warnings.push(format!("{k}: only in a device section")),
                    "eq" => match v.trim().to_ascii_lowercase().as_str() {
                        "graphic" => c.eq = Some(crate::eq::Kind::Graphic),
                        "parametric" => c.eq = Some(crate::eq::Kind::Parametric),
                        "off" => c.eq = None,
                        _ => c.warnings.push(format!("eq: ignored {v:?} (graphic, parametric or off)")),
                    },
                    "eq_all" => match v.trim().to_ascii_lowercase().as_str() {
                        "on" | "true" | "yes" | "1" => c.eq_all = true,
                        "off" | "false" | "no" | "0" => c.eq_all = false,
                        _ => c.warnings.push(format!("eq_all: ignored {v:?} (on or off)")),
                    },
                    "crossover" => {
                        for item in v.split(',').filter(|s| !s.trim().is_empty()) {
                            let parts: Vec<&str> = item.split(':').map(str::trim).collect();
                            match (position_index(parts[0]), parts.get(1)) {
                                (Some(i), _) if IS_LFE[i] => c.warnings.push(format!("crossover: ignored {:?} (subs are not high-passed)", item.trim())),
                                (Some(i), Some(hz)) if parts.len() == 2 => {
                                    let key = format!("crossover of {}", NAMES[i]);
                                    if let Some(x) = number(&mut c.warnings, &key, hz, CROSSOVER_RANGE) {
                                        c.crossover[i] = Some(x);
                                    }
                                }
                                _ => c.warnings.push(format!("crossover: ignored {:?} (NAME:HZ)", item.trim())),
                            }
                        }
                    }
                    "distances" | "levels" => {
                        for item in v.split(',').filter(|s| !s.trim().is_empty()) {
                            let parts: Vec<&str> = item.split(':').map(str::trim).collect();
                            // `inf` and `nan` parse as numbers: only finite values count.
                            let value = if parts.len() == 2 { parts[1].parse::<f64>().ok().filter(|x| x.is_finite()) } else { None };
                            match (position_index(parts[0]), value) {
                                (Some(i), Some(x)) if k == "distances" && x >= MIN_DISTANCE_M => c.distances[i] = Some(x),
                                (Some(i), Some(x)) if k == "levels" && (MIN_LEVEL_DB..=0.0).contains(&x) => c.levels[i] = x,
                                _ if k == "distances" => {
                                    c.warnings.push(format!("distances: ignored {:?} (NAME:METRES, at least {MIN_DISTANCE_M})", item.trim()))
                                }
                                _ => c.warnings.push(format!("levels: ignored {:?} (NAME:DB, from 0 to {MIN_LEVEL_DB})", item.trim())),
                            }
                        }
                    }
                    "test_fir" => c.test_fir = v.clone(),
                    "test_virtual_out" => c.test_virtual_out = v == "1" || v == "true",
                    "test_no_headroom" => c.test_no_headroom = v == "1" || v == "true",
                    "object_max_distance" => {
                        if let Some(x) = number(&mut c.warnings, k, v, OBJECT_MAX_DISTANCE_RANGE) {
                            c.object_max_distance = x;
                        }
                    }
                    "object_min_distance" => {
                        if let Some(x) = number(&mut c.warnings, k, v, OBJECT_MIN_DISTANCE_RANGE) {
                            c.object_min_distance = x;
                        }
                    }
                    _ => c.warnings.push(format!("unknown setting {k:?}")),
                }
            }
        }
        c.mode = match mode.as_str() {
            "headphones" => Mode::Headphones,
            "speakers" => Mode::Speakers,
            "passthrough" => Mode::Passthrough,
            other => {
                if other != "auto" {
                    c.warnings.push(format!("unknown mode {other:?}, using auto"));
                }
                if facts.headphones { Mode::Headphones } else { Mode::Speakers }
            }
        };
        c
    }

    /// This configuration without its speaker distances and levels, if it has
    /// any: what a new instance renders when a design with them is rejected.
    pub fn without_correction(&self) -> Option<Config> {
        if self.distances.iter().all(Option::is_none) && self.levels.iter().all(|&l| l == 0.0) {
            return None;
        }
        Some(Config { distances: [None; N_POS], levels: [0.0; N_POS], ..self.clone() })
    }

    /// The device's positions as names, for the status file.
    pub fn position_names(&self) -> String {
        (0..N_POS).filter(|i| self.positions >> i & 1 != 0).map(|i| NAMES[i]).collect::<Vec<_>>().join(",")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACTIVE: &str = "[spatial-audio-active]\nserial=7\ndevice=alsa_output.x\npositions=FL,FR,RL,RR,FC,LFE,SL,SR,AUX0\ntype=speakers\n";

    #[test]
    fn reads_device_facts() {
        let c = Config::from_text(ACTIVE, "");
        assert_eq!(c.serial, 7);
        assert_eq!(c.device, "alsa_output.x");
        assert_eq!(c.position_names(), "FL,FR,FC,LFE,SL,SR,RL,RR");
        assert_eq!(c.mode, Mode::Speakers);
        assert!(c.allowed_rates.is_empty());
        let c = Config::from_text(&format!("{ACTIVE}allowed_rates=96000, 44100,48000,x,0,48000\n"), "");
        assert_eq!(c.allowed_rates, [44100, 48000, 96000]);
        assert_eq!((c.min_quantum, c.clock_rate, c.smallest_quantum(192000), c.smallest_quantum(44100)), (32, 48000, 128, 30));
        let c = Config::from_text(&format!("{ACTIVE}min_quantum=64\nclock_rate=44100\n"), "");
        assert_eq!(c.smallest_quantum(88200), 128);
    }

    #[test]
    fn device_section_overrides_global() {
        let s = "[global]\nmode = headphones\nlfe_gain_db = -3\n\n[device \"alsa_output.x\"]\nmode = passthrough\nangles = FL:25, FR:-25:5\n\n[device \"other\"]\nmode = speakers\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!(c.mode, Mode::Passthrough);
        assert_eq!(c.lfe_gain_db, -3.0);
        assert_eq!(c.angles[0], (25.0, 0.0));
        assert_eq!(c.angles[1], (-25.0, 5.0));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    #[test]
    fn distances_and_levels_from_the_device_section() {
        let s = "[device \"alsa_output.x\"]\ndistances = FL:2.4, FR:2.6, LFE:3.1\nlevels = SL:-3, FL:-1.5\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!(c.distances[0], Some(2.4));
        assert_eq!(c.distances[1], Some(2.6));
        assert_eq!(c.distances[position_index("LFE").unwrap()], Some(3.1));
        assert_eq!(c.distances[position_index("FC").unwrap()], None);
        assert_eq!(c.levels[0], -1.5);
        assert_eq!(c.levels[position_index("SL").unwrap()], -3.0);
        assert_eq!(c.levels[1], 0.0);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    #[test]
    fn distances_and_levels_ignored_in_global() {
        let c = Config::from_text(ACTIVE, "[global]\ndistances = FL:2\nlevels = FL:-2\n");
        assert_eq!(c.distances[0], None);
        assert_eq!(c.levels[0], 0.0);
        assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
    }

    #[test]
    fn out_of_range_items_are_ignored_with_a_warning() {
        let s = "[device \"alsa_output.x\"]\ndistances = FL:0.1, FR:x, FC:3\nlevels = FL:1, FR:-21, FC:-20\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.distances[0], c.distances[1], c.distances[2]), (None, None, Some(3.0)));
        assert_eq!((c.levels[0], c.levels[1], c.levels[2]), (0.0, 0.0, -20.0));
        assert_eq!(c.warnings.len(), 4, "{:?}", c.warnings);
    }

    #[test]
    fn non_finite_values_are_ignored_with_a_warning() {
        // `inf`, `nan` and an overflowing number all parse as f64.
        let s = "[device \"alsa_output.x\"]\ndistances = FL:inf, FR:nan, FC:1e999, SL:2\nlevels = FL:nan, FR:-inf, FC:-3\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.distances[0], c.distances[1], c.distances[2]), (None, None, None));
        assert_eq!(c.distances[position_index("SL").unwrap()], Some(2.0));
        assert_eq!((c.levels[0], c.levels[1], c.levels[2]), (0.0, 0.0, -3.0));
        assert_eq!(c.warnings.len(), 5, "{:?}", c.warnings);
    }

    #[test]
    fn unreadable_or_non_finite_numbers_are_ignored_with_a_warning() {
        let s = "[global]\nlfe_gain_db = x\nlatency_ms = nan\nobject_max_distance = inf\nobject_min_distance = abc\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.lfe_gain_db, c.latency_ms, c.object_max_distance, c.object_min_distance), (0.0, 0.0, 100.0, 1.0));
        assert_eq!(c.warnings.len(), 4, "{:?}", c.warnings);
        // A device's unreadable value leaves the global one in place.
        let s = "[global]\nlfe_gain_db = -6\n[device \"alsa_output.x\"]\nlfe_gain_db = -inf\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!(c.lfe_gain_db, -6.0);
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
    }

    #[test]
    fn out_of_range_numbers_are_clamped_with_a_warning() {
        let s = "[global]\nlfe_gain_db = 500\nlatency_ms = -5\nobject_max_distance = 5000\nobject_min_distance = 0\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.lfe_gain_db, c.latency_ms, c.object_max_distance, c.object_min_distance), (20.0, 0.0, 1000.0, 0.01));
        assert_eq!(c.warnings.len(), 4, "{:?}", c.warnings);
        let c = Config::from_text(ACTIVE, "[global]\nlfe_gain_db = -100\n");
        assert_eq!((c.lfe_gain_db, c.warnings.len()), (-40.0, 1));
        // The ends of each range are in range.
        let s = "[global]\nlfe_gain_db = -40\nobject_max_distance = 1000\nobject_min_distance = 0.01\nlatency_ms = 0\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.lfe_gain_db, c.object_max_distance, c.object_min_distance), (-40.0, 1000.0, 0.01));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let c = Config::from_text(ACTIVE, "[global]\nlfe_gain_db = 20\n");
        assert_eq!((c.lfe_gain_db, c.warnings.len()), (20.0, 0));
    }

    #[test]
    fn angles_refuse_non_finite_values_and_clamp_elevations() {
        let (fl, fr, fc, sl, sr) = ["FL", "FR", "FC", "SL", "SR"].map(|n| position_index(n).unwrap()).into();
        let s = "[device \"alsa_output.x\"]\nangles = FL:inf, FR:-30:120, FC:5:x, SL:nan:0, SR:-100:-95\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!(c.angles[fl], (AZ[fl], EL[fl]), "a non-finite azimuth: the item is refused");
        assert_eq!(c.angles[fr], (-30.0, 90.0), "an elevation above 90 is clamped");
        assert_eq!(c.angles[fc], (5.0, EL[fc]), "an unreadable elevation: the one already there (the standard one)");
        assert_eq!(c.angles[sl], (AZ[sl], EL[sl]), "a NaN azimuth: the item is refused");
        assert_eq!(c.angles[sr], (-100.0, -90.0), "an elevation below -90 is clamped");
        assert_eq!(c.warnings.len(), 5, "{:?}", c.warnings);
        // Without an elevation, the standard one, and no warning.
        let c = Config::from_text(ACTIVE, "[global]\nangles = FL:25, FR:-25:90\n");
        assert_eq!((c.angles[fl], c.angles[fr]), ((25.0, EL[fl]), (-25.0, 90.0)));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    #[test]
    fn eq_keys_follow_the_rules_of_distances() {
        use crate::eq::Kind;
        let active = "[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n";
        let c = Config::from_text(active, "[global]\neq = graphic\neq_all = on\n");
        assert_eq!((c.eq, c.eq_all), (None, false));
        assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
        let c = Config::from_text(active, "[device \"d\"]\neq = parametric\neq_all = on\n");
        assert_eq!((c.eq, c.eq_all, c.warnings.len()), (Some(Kind::Parametric), true, 0));
        let c = Config::from_text(active, "[device \"d\"]\neq = Graphic\neq_all = off\n");
        assert_eq!((c.eq, c.eq_all), (Some(Kind::Graphic), false));
        let c = Config::from_text(active, "[device \"d\"]\neq = graphic\neq = loud\neq_all = maybe\n");
        assert_eq!((c.eq, c.eq_all), (Some(Kind::Graphic), false), "an unreadable value keeps what was there");
        assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
        let c = Config::from_text(active, "[device \"d\"]\neq = graphic\neq = off\n");
        assert_eq!(c.eq, None);
    }

    fn eq_test_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("sa-eq-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn load_reads_the_active_types_files() {
        use crate::eq::Kind;
        let d = eq_test_dir("load");
        let (active, settings) = (d.join("active"), d.join("settings.ini"));
        std::fs::write(&active, "[a]\nserial=1\ndevice=dev\npositions=FL,FR,LFE\ntype=speakers\n").unwrap();
        let write = |kind: Kind, pos: Option<usize>, text: &[u8]| {
            let f = eq_file_in(&settings, "dev", kind, pos);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, text).unwrap();
        };
        let (fl, lfe, sl) = (position_index("FL").unwrap(), position_index("LFE").unwrap(), position_index("SL").unwrap());
        write(Kind::Parametric, Some(fl), b"Filter: ON PK Fc 100 Hz Gain 3 dB Q 1\n");
        write(Kind::Parametric, Some(lfe), b"Filter: ON PK Fc 40 Hz Gain -3 dB Q 2 \xff\n");
        write(Kind::Parametric, Some(sl), b"Filter: ON PK Fc 400 Hz Gain 1 dB Q 1\n");
        write(Kind::Parametric, None, b"Filter: ON PK Fc 1000 Hz Gain 2 dB Q 1\n");
        write(Kind::Graphic, Some(fl), b"GraphicEQ: 20 1; 20000 1\n");
        std::fs::write(&settings, "[device \"dev\"]\neq = parametric\n").unwrap();
        let c = Config::load_from(&active, &settings);
        let got: Vec<u8> = c.eq_text.iter().map(|e| e.0).collect();
        assert_eq!(got, vec![fl as u8, lfe as u8], "the device's positions, the active type only");
        assert!(c.eq_text[1].1.contains('\u{FFFD}'), "read lossily");
        assert_eq!(c.warnings.iter().filter(|w| w.contains("UTF-8")).count(), 1, "{:?}", c.warnings);
        std::fs::write(&settings, "[device \"dev\"]\neq = parametric\neq_all = on\n").unwrap();
        let c = Config::load_from(&active, &settings);
        assert_eq!(c.eq_text, vec![(ALL, "Filter: ON PK Fc 1000 Hz Gain 2 dB Q 1\n".to_string())]);
        std::fs::write(&settings, "[device \"dev\"]\neq = graphic\n").unwrap();
        assert_eq!(Config::load_from(&active, &settings).eq_text.len(), 1);
        std::fs::write(&settings, "[device \"dev\"]\n").unwrap();
        assert!(Config::load_from(&active, &settings).eq_text.is_empty(), "no EQ without `eq`");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn stamps_see_an_eq_file_change() {
        use crate::eq::Kind;
        let d = eq_test_dir("stamps");
        let (active, settings) = (d.join("active"), d.join("settings.ini"));
        std::fs::write(&active, "x").unwrap();
        std::fs::write(&settings, "x").unwrap();
        let f = eq_file_in(&settings, "dev", Kind::Graphic, Some(0));
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(&f, "GraphicEQ: 20 1\n").unwrap();
        // In the future: newer than the directories' own times.
        let t0 = std::time::SystemTime::now() + std::time::Duration::from_secs(3600);
        std::fs::File::options().write(true).open(&f).unwrap().set_modified(t0).unwrap();
        let a = stamps_in(&active, &settings, "dev");
        assert!(a[2].is_some(), "the curve directory is seen");
        std::fs::File::options().write(true).open(&f).unwrap().set_modified(t0 + std::time::Duration::from_secs(30)).unwrap();
        assert_ne!(stamps_in(&active, &settings, "dev"), a, "a hand edit of a curve");
        assert_eq!(stamps_in(&active, &settings, "other")[2], None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn device_names_with_a_slash_are_escaped() {
        let s = std::path::Path::new("/x/settings.ini");
        assert_eq!(eq_dir_in(s, "alsa_output.usb-X4.iec958-stereo"), std::path::Path::new("/x/eq/alsa_output.usb-X4.iec958-stereo"));
        assert_eq!(eq_dir_in(s, "a/b%c"), std::path::Path::new("/x/eq/a%2Fb%25c"));
        assert_eq!(eq_dir_in(s, ".."), std::path::Path::new("/x/eq/%2E%2E"));
        assert_eq!(eq_file_in(s, "d", crate::eq::Kind::Parametric, None), std::path::Path::new("/x/eq/d/parametric/all.txt"));
        assert_eq!(eq_file_in(s, "d", crate::eq::Kind::Graphic, Some(3)), std::path::Path::new("/x/eq/d/graphic/LFE.txt"));
    }

    #[test]
    fn crossovers_follow_the_rules_of_distances() {
        let [fl, fr, sl, lfe] = ["FL", "FR", "SL", "LFE"].map(|n| position_index(n).unwrap());
        let s = "[device \"alsa_output.x\"]\ncrossover = FL:80, FR:300, SL:x, LFE:80, AUX9:100\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!((c.crossover[fl], c.crossover[fr], c.crossover[sl], c.crossover[lfe]), (Some(80.0), Some(250.0), None, None));
        assert_eq!(c.warnings.len(), 4, "FR clamped, SL unreadable, LFE a sub, AUX9 unknown: {:?}", c.warnings);
        let c = Config::from_text(ACTIVE, "[global]\ncrossover = FL:80\n");
        assert!(c.crossover.iter().all(Option::is_none) && c.warnings.len() == 1, "{:?}", c.warnings);
        let c = Config::from_text(ACTIVE, "");
        assert!(c.crossover.iter().all(Option::is_none) && c.warnings.is_empty());
    }

    #[test]
    fn settings_that_are_not_utf8_still_apply() {
        // A comment saved in Latin-1 (the locale here is en_IN.ISO8859-1).
        let s = b"[device \"alsa_output.x\"]\n# FL at 30\xb0\nmode = headphones\n";
        let c = Config::from_bytes(ACTIVE.as_bytes(), s);
        assert_eq!(c.mode, Mode::Headphones);
        assert!(c.warnings.iter().any(|w| w.contains("UTF-8")), "{:?}", c.warnings);
        assert!(Config::from_bytes(ACTIVE.as_bytes(), b"[global]\nmode = headphones\n").warnings.is_empty());
    }

    #[test]
    fn azimuths_are_taken_modulo_360() {
        let (fl, fr, rc) = ["FL", "FR", "RC"].map(|n| position_index(n).unwrap()).into();
        let c = Config::from_text(ACTIVE, "[global]\nangles = FL:-330, FR:330, RC:-180\n");
        assert_eq!((c.angles[fl].0, c.angles[fr].0, c.angles[rc].0), (30.0, -30.0, 180.0));
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(Config::from_text(ACTIVE, "[global]\nangles = FR:330\n").angles, Config::from_text(ACTIVE, "[global]\nangles = FR:-30\n").angles);
    }

    #[test]
    fn an_unreadable_elevation_keeps_the_one_already_there() {
        let fl = position_index("FL").unwrap();
        let s = "[global]\nangles = FL:30:10\n[device \"alsa_output.x\"]\nangles = FL:25:x\n";
        let c = Config::from_text(ACTIVE, s);
        assert_eq!(c.angles[fl], (25.0, 10.0), "the [global] elevation stays");
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
    }

    #[test]
    fn without_correction_drops_distances_and_levels_only() {
        let s = "[global]\nmode = speakers\n[device \"alsa_output.x\"]\ndistances = FL:2\nlevels = FR:-3\nangles = FL:25\n";
        let c = Config::from_text(ACTIVE, s);
        let u = c.without_correction().unwrap();
        assert!(u.distances.iter().all(Option::is_none) && u.levels.iter().all(|&l| l == 0.0));
        assert_eq!((u.angles[0], u.mode, u.positions, u.serial), (c.angles[0], c.mode, c.positions, c.serial));
        // Nothing to drop: no second configuration to try.
        assert!(u.without_correction().is_none());
        assert!(Config::from_text(ACTIVE, "").without_correction().is_none());
    }

    #[test]
    fn there_is_no_target_layout() {
        let c = Config::from_text(ACTIVE, "[global]\ntarget = 7.1.4\n");
        assert_eq!(c.warnings, vec!["unknown setting \"target\"".to_string()]);
    }

    /// The state file's facts and the same facts given directly configure alike.
    #[test]
    fn facts_from_the_state_file_or_given_configure_alike() {
        let active = "[a]\nserial=12\ndevice=alsa_output.x\npositions=FL,FR,FC,LFE,SL,SR\ntype=headphones\nallowed_rates=96000,44100,48000,44100\nmin_quantum=64\nclock_rate=96000\n";
        let settings = "[global]\nlfe_gain_db = 3\n[device \"alsa_output.x\"]\nangles = FL:40\ncrossover = FL:90\n";
        let f = DeviceFacts::from_text(active);
        assert_eq!(
            f,
            DeviceFacts {
                serial: 12,
                device: "alsa_output.x".into(),
                positions: 0b11_1111,
                headphones: true,
                allowed_rates: vec![44100, 48000, 96000],
                min_quantum: 64,
                clock_rate: 96000,
                fixed_quantum: false,
            }
        );
        let (a, b) = (Config::from_text(active, settings), Config::from_facts(&f, settings));
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
        assert_eq!(a.mode, Mode::Headphones);
        assert_eq!(a.angles[0].0, 40.0);
        // No state file: the defaults the plugin always had.
        let none = DeviceFacts::from_text("");
        assert_eq!((none.serial, none.min_quantum, none.clock_rate, none.headphones), (0, 32, 48000, false));
    }

    #[test]
    fn auto_follows_device_type() {
        let a = ACTIVE.replace("type=speakers", "type=headphones");
        assert_eq!(Config::from_text(&a, "[global]\nmode=auto\n").mode, Mode::Headphones);
    }
}
