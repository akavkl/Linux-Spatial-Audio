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
//!   `virtual`, `target`. A device section overrides `[global]`.
//!
//! `SPATIAL_AUDIO_CONFIG` and `SPATIAL_AUDIO_SETTINGS` override the two paths (tests).

use std::path::PathBuf;
use std::time::SystemTime;

use crate::positions::{AZ, EL, NAMES, N_POS};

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
    pub target: String,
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

pub fn active_path() -> PathBuf {
    std::env::var_os("SPATIAL_AUDIO_CONFIG").map(PathBuf::from).unwrap_or_else(|| {
        home().join(".local/state/wireplumber/spatial-audio-active")
    })
}

pub fn settings_path() -> PathBuf {
    std::env::var_os("SPATIAL_AUDIO_SETTINGS")
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".config/spatial-audio/settings.ini"))
}

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

/// Modification times of both files, to notice hand edits.
pub fn stamps() -> (Option<SystemTime>, Option<SystemTime>) {
    let m = |p: PathBuf| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    (m(active_path()), m(settings_path()))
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

impl Config {
    pub fn load() -> Config {
        let active = std::fs::read_to_string(active_path()).unwrap_or_default();
        let settings = std::fs::read_to_string(settings_path()).unwrap_or_default();
        Config::from_text(&active, &settings)
    }

    pub fn from_text(active: &str, settings: &str) -> Config {
        let mut c = Config {
            serial: 0,
            device: String::new(),
            positions: 0,
            mode: Mode::Speakers,
            angles: std::array::from_fn(|i| (AZ[i], EL[i])),
            lfe_gain_db: 0.0,
            latency_ms: 0.0,
            hrtf: "/usr/share/libmysofa/default.sofa".to_string(),
            virtual_: "auto".to_string(),
            target: "7.1.4".to_string(),
            test_fir: String::new(),
            test_virtual_out: false,
            test_no_headroom: false,
            object_max_distance: 100.0,
            object_min_distance: 1.0,
            allowed_rates: Vec::new(),
            min_quantum: 32,
            clock_rate: 48000,
            warnings: Vec::new(),
        };
        let mut device_type = "speakers".to_string();
        for (_, k, v) in parse_ini(active) {
            match k.as_str() {
                "serial" => c.serial = v.parse().unwrap_or(0),
                "device" => c.device = v,
                "type" => device_type = v,
                "min_quantum" => c.min_quantum = v.trim().parse().ok().filter(|&q: &u32| q > 0).unwrap_or(32),
                "clock_rate" => c.clock_rate = v.trim().parse().ok().filter(|&r: &u32| r > 0).unwrap_or(48000),
                "allowed_rates" => {
                    c.allowed_rates = v.split(',').filter_map(|r| r.trim().parse().ok()).filter(|&r: &u32| r > 0).collect();
                    c.allowed_rates.sort_unstable();
                    c.allowed_rates.dedup();
                }
                "positions" => {
                    for name in v.split(',').filter(|s| !s.trim().is_empty()) {
                        if let Some(i) = position_index(name) {
                            c.positions |= 1 << i;
                        }
                    }
                }
                _ => {}
            }
        }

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
                            match (parts.first().and_then(|n| position_index(n)), parts.get(1).map(|a| a.parse::<f64>())) {
                                (Some(i), Some(Ok(az))) => {
                                    let el = parts.get(2).and_then(|e| e.parse::<f64>().ok()).unwrap_or(EL[i]);
                                    c.angles[i] = (az, el);
                                }
                                _ => c.warnings.push(format!("angles: cannot read {item:?}")),
                            }
                        }
                    }
                    "lfe_gain_db" => c.lfe_gain_db = v.parse().unwrap_or(0.0),
                    "latency_ms" => c.latency_ms = v.parse::<f64>().unwrap_or(0.0).max(0.0),
                    "hrtf" => c.hrtf = v.clone(),
                    "virtual" => c.virtual_ = v.clone(),
                    "target" => c.target = v.clone(),
                    "test_fir" => c.test_fir = v.clone(),
                    "test_virtual_out" => c.test_virtual_out = v == "1" || v == "true",
                    "test_no_headroom" => c.test_no_headroom = v == "1" || v == "true",
                    "object_max_distance" => c.object_max_distance = v.parse::<f64>().unwrap_or(100.0).clamp(0.0, 1000.0),
                    "object_min_distance" => c.object_min_distance = v.parse::<f64>().unwrap_or(1.0).clamp(0.01, 100.0),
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
                if device_type == "headphones" { Mode::Headphones } else { Mode::Speakers }
            }
        };
        c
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
    fn auto_follows_device_type() {
        let a = ACTIVE.replace("type=speakers", "type=headphones");
        assert_eq!(Config::from_text(&a, "[global]\nmode=auto\n").mode, Mode::Headphones);
    }
}
