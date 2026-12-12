//! The plugin's side of the configuration and the status (the PipeWire and
//! WirePlumber glue `config.rs` and `worker.rs` held before lsa-core):
//!
//! - where the two files are: the WirePlumber script's state file,
//!   `~/.local/state/wireplumber/spatial-audio-active`, and
//!   `~/.config/spatial-audio/settings.ini` (with the curve files beside it);
//!   `SPATIAL_AUDIO_CONFIG` and `SPATIAL_AUDIO_SETTINGS` override the two paths
//!   (tests);
//! - their modification times, which the worker's 1 s poll compares;
//! - the status file, `$XDG_RUNTIME_DIR/spatial-audio/<label>.status`.

use std::path::PathBuf;
use std::time::SystemTime;

use crate::config::{self, Config};
use crate::worker::ConfigSource;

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

/// `config::stamps_in` for the files `load` reads.
pub fn stamps_for(device: &str) -> [Option<SystemTime>; 3] {
    config::stamps_in(&active_path(), &settings_path(), device)
}

/// The configuration from the two files, and the active type's curve files
/// beside settings.ini for the device.
pub fn load() -> Config {
    Config::load_from(&active_path(), &settings_path())
}

/// The plugin's configuration source: the files above, and the status file,
/// replaced atomically.
pub struct WpSource {
    label: &'static str,
}

impl WpSource {
    pub fn new(label: &'static str) -> WpSource {
        WpSource { label }
    }
}

impl ConfigSource for WpSource {
    fn stamps(&mut self, device: &str) -> [Option<SystemTime>; 3] {
        stamps_for(device)
    }

    fn load(&mut self) -> Config {
        load()
    }

    fn status(&mut self, text: &str) {
        let label = self.label;
        let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") else { return };
        let dir = std::path::Path::new(&dir).join("spatial-audio");
        let _ = std::fs::create_dir_all(&dir);
        let tmp = dir.join(format!("{label}.status.tmp"));
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, dir.join(format!("{label}.status")));
        }
    }
}
