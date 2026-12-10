//! Where the files are, and the plugins' status files and the active-device
//! file as `key=value` lists (Python's `read_kv`). The values stay text: the
//! `status` command prints them verbatim and the settle rules compare them as
//! text, as the Python command did; only the serial is parsed.

use std::path::{Path, PathBuf};

/// The plugins, and the sinks they run in (same index).
pub const PLUGINS: [&str; 3] = ["master", "master_decoder", "master_objects"];
pub const SINKS: [&str; 3] = ["master_position", "master_ambisonics", "master_objects"];

#[derive(Clone, Debug, PartialEq)]
pub struct Paths {
    pub settings: PathBuf,
    pub active: PathBuf,
    pub status_dir: PathBuf,
}

impl Paths {
    /// As the Python command and the plugin read them: `SPATIAL_AUDIO_SETTINGS`,
    /// `SPATIAL_AUDIO_CONFIG`, and `$XDG_RUNTIME_DIR/spatial-audio` (`/tmp` when unset).
    pub fn from_env() -> Paths {
        let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"));
        let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
        Paths {
            settings: var("SPATIAL_AUDIO_SETTINGS").unwrap_or_else(|| home().join(".config/spatial-audio/settings.ini")),
            active: var("SPATIAL_AUDIO_CONFIG").unwrap_or_else(|| home().join(".local/state/wireplumber/spatial-audio-active")),
            status_dir: var("XDG_RUNTIME_DIR").unwrap_or_else(|| PathBuf::from("/tmp")).join("spatial-audio"),
        }
    }

    /// The status file of `PLUGINS[i]`.
    pub fn status(&self, i: usize) -> PathBuf {
        self.status_dir.join(format!("{}.status", PLUGINS[i]))
    }
}

/// `key=value` lines; sections, comments and other lines are skipped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kv(pub Vec<(String, String)>);

impl Kv {
    pub fn parse(text: &str) -> Kv {
        Kv(text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with(['#', ';', '[']))
            .filter_map(|l| l.split_once('='))
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            .collect())
    }

    /// A missing or unreadable file is empty.
    pub fn read(path: &Path) -> Kv {
        Kv::parse(&std::fs::read_to_string(path).unwrap_or_default())
    }

    /// The last value of `key`.
    /// Every value of `key`, in file order.
    pub fn all<'a>(&'a self, key: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.0.iter().filter(move |(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The serial, 0 when it is missing, empty or not a number.
    pub fn serial(&self) -> u64 {
        self.get("serial").and_then(|s| s.parse().ok()).unwrap_or(0)
    }
}

/// The three plugins' status files.
pub fn read_statuses(paths: &Paths) -> [Kv; 3] {
    std::array::from_fn(|i| Kv::read(&paths.status(i)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_reads_like_python() {
        let kv = Kv::parse("[spatial-audio-active]\nserial=7\n# x=1\n; y=2\nrendering=a = b\n  device = dev  \nnoequals\nserial=8\n");
        assert_eq!(kv.get("serial"), Some("8"), "the last one wins");
        assert_eq!(kv.get("rendering"), Some("a = b"), "split at the first =");
        assert_eq!(kv.get("device"), Some("dev"));
        assert_eq!((kv.get("x"), kv.get("y"), kv.get("[spatial-audio-active]")), (None, None, None));
        assert_eq!(kv.serial(), 8);
        assert!(Kv::parse("").is_empty());
    }

    #[test]
    fn serial_of_garbage_is_zero() {
        assert_eq!(Kv::parse("serial=x\n").serial(), 0);
        assert_eq!(Kv::parse("serial=\n").serial(), 0);
        assert_eq!(Kv::parse("device=d\n").serial(), 0);
    }

    #[test]
    fn status_paths_follow_plugin_names() {
        let p = Paths { settings: "/s".into(), active: "/a".into(), status_dir: "/run/x".into() };
        assert_eq!(p.status(1), PathBuf::from("/run/x/master_decoder.status"));
    }
}
