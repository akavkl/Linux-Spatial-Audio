//! settings.ini as the Python command read and wrote it: a `[global]` section
//! and `[device "<node.name>"]` sections of `key = value` lines. A write
//! changes one key's line and keeps every other line as it was.

use std::io;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Section {
    pub name: String,
    pub keys: Vec<(String, String)>,
}

/// The sections in file order (Python's dict of dicts).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    pub sections: Vec<Section>,
}

/// `global`, or `device "NAME"`.
pub fn section_name(device: Option<&str>) -> String {
    match device {
        None => "global".to_string(),
        Some(d) => format!("device \"{d}\""),
    }
}

impl Settings {
    /// Python's `read_settings`: lines before the first header are ignored, a
    /// repeated header adds to the first section of that name, and a repeated
    /// key keeps its first place with the last value.
    pub fn parse(text: &str) -> Settings {
        let mut out = Settings::default();
        let mut cur: Option<usize> = None;
        for line in text.lines() {
            let s = line.trim();
            if s.starts_with('[') && s.ends_with(']') && s.len() >= 2 {
                let name = s[1..s.len() - 1].trim();
                cur = Some(match out.sections.iter().position(|x| x.name == name) {
                    Some(i) => i,
                    None => {
                        out.sections.push(Section { name: name.to_string(), keys: Vec::new() });
                        out.sections.len() - 1
                    }
                });
            } else if let Some(c) = cur
                && !s.is_empty()
                && !s.starts_with(['#', ';'])
                && let Some((k, v)) = s.split_once('=')
            {
                let (k, v) = (k.trim(), v.trim());
                let keys = &mut out.sections[c].keys;
                match keys.iter_mut().find(|(key, _)| key == k) {
                    Some(kv) => kv.1 = v.to_string(),
                    None => keys.push((k.to_string(), v.to_string())),
                }
            }
        }
        out
    }

    /// A missing or unreadable file is empty.
    pub fn read(path: &Path) -> Settings {
        Settings::parse(&std::fs::read_to_string(path).unwrap_or_default())
    }

    pub fn get(&self, section: &str, key: &str) -> Option<&str> {
        let s = self.sections.iter().find(|s| s.name == section)?;
        s.keys.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// The device's own value, else the `[global]` one (Python's `setting`).
    pub fn setting(&self, device: Option<&str>, key: &str) -> Option<&str> {
        if let Some(d) = device
            && let Some(v) = self.get(&section_name(Some(d)), key)
        {
            return Some(v);
        }
        self.get("global", key)
    }

    /// The value in the device's own section, "" if it has none: never the
    /// `[global]` one (distances and levels count only in a device section).
    pub fn device_items(&self, device: &str, key: &str) -> &str {
        self.get(&section_name(Some(device)), key).unwrap_or("")
    }

    /// The device names of the `[device "…"]` sections, in file order.
    pub fn device_names(&self) -> Vec<&str> {
        self.sections.iter().filter_map(|s| device_of(&s.name)).collect()
    }
}

/// `device "name"` -> `name` (as the plugin's `config.rs` reads a section name).
pub fn device_of(section: &str) -> Option<&str> {
    section.strip_prefix("device")?.trim().strip_prefix('"')?.strip_suffix('"')
}

/// The comment and key tests of the Python `write_setting`: the line's key, if
/// it is a `key = value` line.
fn line_key(line: &str) -> Option<&str> {
    let s = line.trim();
    if s.starts_with(['#', ';']) {
        return None;
    }
    s.split_once('=').map(|(k, _)| k.trim())
}

impl Settings {
    /// The line range of a section's body in `lines`: (header index, end).
    fn body(lines: &[String], header: &str) -> Option<(usize, usize)> {
        let start = lines.iter().position(|l| l.trim() == header)?;
        let end = (start + 1..lines.len()).find(|&i| lines[i].trim().starts_with('[')).unwrap_or(lines.len());
        Some((start, end))
    }
}

/// One change to settings.ini.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    Set { device: Option<String>, key: String, value: String },
    Remove { device: Option<String>, key: String },
}

/// `text` with the edits applied in order, each as Python's `write_setting`
/// (Set) does it; Remove drops the key's first line in its section.
pub fn apply_edits(text: &str, edits: &[Edit]) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for e in edits {
        match e {
            Edit::Set { device, key, value } => {
                let header = format!("[{}]", section_name(device.as_deref()));
                let new = format!("{key} = {value}");
                match Settings::body(&lines, &header) {
                    None => {
                        if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                            lines.push(String::new());
                        }
                        lines.push(header);
                        lines.push(new);
                    }
                    Some((start, end)) => match (start + 1..end).find(|&i| line_key(&lines[i]) == Some(key)) {
                        Some(i) => lines[i] = new,
                        None => {
                            let last = (start..end).rev().find(|&i| !lines[i].trim().is_empty()).unwrap_or(start);
                            lines.insert(last + 1, new);
                        }
                    },
                }
            }
            Edit::Remove { device, key } => {
                let header = format!("[{}]", section_name(device.as_deref()));
                if let Some((start, end)) = Settings::body(&lines, &header)
                    && let Some(i) = (start + 1..end).find(|&i| line_key(&lines[i]) == Some(key))
                {
                    lines.remove(i);
                }
            }
        }
    }
    if lines.is_empty() { String::new() } else { lines.join("\n") + "\n" }
}

/// Applies the edits to the file as it is now (missing: empty), through a
/// temporary file and a rename; the directory is created if needed.
pub fn write_edits(path: &Path, edits: &[Edit]) -> io::Result<()> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, apply_edits(&text, edits))?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, position_index};

    fn set(device: Option<&str>, key: &str, value: &str) -> Edit {
        Edit::Set { device: device.map(str::to_string), key: key.into(), value: value.into() }
    }

    #[test]
    fn apply_edits_matches_python_write_setting() {
        // (input, device, key, value, output of the Python write_setting on that input)
        let cases: &[(&str, Option<&str>, &str, &str, &str)] = &[
            ("", Some("dev"), "mode", "headphones", "[device \"dev\"]\nmode = headphones\n"),
            ("[global]\nmode = auto\n", Some("dev"), "mode", "headphones", "[global]\nmode = auto\n\n[device \"dev\"]\nmode = headphones\n"),
            ("[device \"dev\"]\nmode = auto\nlatency_ms = 0\n", Some("dev"), "mode", "headphones", "[device \"dev\"]\nmode = headphones\nlatency_ms = 0\n"),
            ("[device \"dev\"]\nmode = auto\n\n[global]\nlatency_ms = 3\n", Some("dev"), "latency_ms", "5", "[device \"dev\"]\nmode = auto\nlatency_ms = 5\n\n[global]\nlatency_ms = 3\n"),
            ("[device \"dev\"]\n# mode = x\nmode = auto\n", Some("dev"), "mode", "speakers", "[device \"dev\"]\n# mode = x\nmode = speakers\n"),
            ("[device \"dev\"]\nmode = a\nmode = b\n", Some("dev"), "mode", "c", "[device \"dev\"]\nmode = c\nmode = b\n"),
            ("mode = top\n[device \"dev\"]\nmode = a\n", Some("dev"), "mode", "x", "mode = top\n[device \"dev\"]\nmode = x\n"),
            ("[device \"dev\"]\nmode = a", Some("dev"), "latency_ms", "1", "[device \"dev\"]\nmode = a\nlatency_ms = 1\n"),
            ("[device \"dev\"]\nmode = a\n", None, "mode", "b", "[device \"dev\"]\nmode = a\n\n[global]\nmode = b\n"),
            ("[device \"dev\"]\r\nmode = a\r\n", Some("dev"), "mode", "b", "[device \"dev\"]\nmode = b\n"),
            (" [global] \nmode = a\n", None, "mode", "b", " [global] \nmode = b\n"),
            ("[device \"dev\"]\n", Some("dev"), "mode", "a", "[device \"dev\"]\nmode = a\n"),
            ("[device \"dev\"]\n\n\n[global]\n", Some("dev"), "angles", "", "[device \"dev\"]\nangles = \n\n\n[global]\n"),
            ("[device \"dev\"]\nmodex = 1\n mode=2\n", Some("dev"), "mode", "3", "[device \"dev\"]\nmodex = 1\nmode = 3\n"),
        ];
        for &(input, device, key, value, want) in cases {
            assert_eq!(apply_edits(input, &[set(device, key, value)]), want, "{input:?} {device:?} {key}={value}");
        }
    }

    #[test]
    fn remove_deletes_only_that_key() {
        let text = "[global]\nmode = auto\n\n[device \"dev\"]\nmode = headphones\nlatency_ms = 3\n";
        let rm = |key: &str, device: Option<&str>| Edit::Remove { device: device.map(str::to_string), key: key.into() };
        assert_eq!(apply_edits(text, &[rm("mode", Some("dev"))]), "[global]\nmode = auto\n\n[device \"dev\"]\nlatency_ms = 3\n");
        assert_eq!(apply_edits(text, &[rm("mode", None)]), "[global]\n\n[device \"dev\"]\nmode = headphones\nlatency_ms = 3\n");
        assert_eq!(apply_edits(text, &[rm("mode", Some("other"))]), text, "missing section: no change");
        assert_eq!(apply_edits(text, &[rm("hrtf", Some("dev"))]), text, "missing key: no change");
    }

    #[test]
    fn several_edits_apply_in_order() {
        let out = apply_edits("", &[set(Some("dev"), "mode", "speakers"), set(None, "latency_ms", "2"), set(Some("dev"), "mode", "headphones")]);
        assert_eq!(out, "[device \"dev\"]\nmode = headphones\n\n[global]\nlatency_ms = 2\n");
    }

    #[test]
    fn reading_like_python() {
        let s = Settings::parse("top = 1\n[global]\ndistances = FC:9\nmode = a\n\n[device \"dev\"]\ndistances = FL:2\n[global]\nmode = b\n# x = y\n");
        assert_eq!(s.get("global", "mode"), Some("b"), "a repeated header adds to the first section; the last value wins");
        assert_eq!(s.sections.len(), 2);
        assert_eq!(s.get("", "top"), None, "lines before the first header are ignored");
        assert_eq!(s.device_items("dev", "distances"), "FL:2");
        assert_eq!(s.device_items("other", "distances"), "", "never the [global] value");
        assert_eq!(s.setting(Some("dev"), "mode"), Some("b"), "falls back to [global]");
        assert_eq!(s.setting(Some("dev"), "distances"), Some("FL:2"));
        assert_eq!(s.setting(None, "x"), None);
        assert_eq!(s.device_names(), vec!["dev"]);
    }

    #[test]
    fn edits_round_trip_through_config_rs() {
        const ACTIVE: &str = "[spatial-audio-active]\nserial=1\ndevice=dev\npositions=FL,FR,LFE\ntype=speakers\n";
        let text = apply_edits(
            "[global]\nmode = headphones\n",
            &[
                set(Some("dev"), "mode", "speakers"),
                set(Some("dev"), "angles", "FL:25:5, FR:-25"),
                set(Some("dev"), "distances", "FL:2.4, LFE:3.1"),
                set(Some("dev"), "levels", "FR:-3"),
            ],
        );
        let c = Config::from_text(ACTIVE, &text);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(c.mode, crate::config::Mode::Speakers);
        assert_eq!((c.angles[0], c.angles[1]), ((25.0, 5.0), (-25.0, 0.0)));
        assert_eq!((c.distances[0], c.distances[position_index("LFE").unwrap()]), (Some(2.4), Some(3.1)));
        assert_eq!(c.levels[1], -3.0);
    }

    #[test]
    fn write_edits_is_atomic_and_creates_the_directory() {
        let dir = std::env::temp_dir().join(format!("sa-ini-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("settings.ini");
        write_edits(&path, &[set(None, "mode", "auto")]).unwrap();
        write_edits(&path, &[set(Some("dev"), "mode", "speakers")]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "[global]\nmode = auto\n\n[device \"dev\"]\nmode = speakers\n");
        let names: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, vec![std::ffi::OsString::from("settings.ini")], "no temporary file left behind");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
