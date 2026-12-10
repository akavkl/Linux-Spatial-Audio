//! settings.ini: a `[global]` section and `[device "<node.name>"]` sections of
//! `key = value` lines, read as the plugin's `config.rs` reads them: a header
//! names its section however it is spaced (`[ global ]`, `[device  "x"]`), a
//! section may come back later in the file, a key's last line in its scope
//! wins, and the items of a list (`angles`, `distances`, `levels`) add up over
//! its lines. A byte that is not UTF-8 reads as U+FFFD, as in the plugin.
//!
//! A write changes the lines of the keys it edits, so that the file then
//! means what the edit says, and keeps every other line byte for byte.

use std::borrow::Cow;
use std::io;
use std::path::Path;

/// The file's `key = value` lines, in file order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings {
    /// (section, key, value), the section as `scope_of` names it; lines
    /// before the first header belong to none (Python and `config.rs` ignore them).
    entries: Vec<(String, String, String)>,
    /// The sections in the order they first appear.
    sections: Vec<String>,
}

/// `global`, or `device "NAME"`.
pub fn section_name(device: Option<&str>) -> String {
    match device {
        None => "global".to_string(),
        Some(d) => format!("device \"{d}\""),
    }
}

/// The name inside a header line (`[name]` once trimmed), trimmed, as
/// `config.rs` reads it.
fn header_name(line: &str) -> Option<&str> {
    line.trim().strip_prefix('[')?.strip_suffix(']').map(str::trim)
}

/// A section name as the scope it is: `device "x"` however it is spaced.
fn scope_of(name: &str) -> String {
    match device_of(name) {
        Some(d) => section_name(Some(d)),
        None => name.to_string(),
    }
}

/// A `key = value` line's key and value, trimmed (not a comment or a header).
fn key_value(line: &str) -> Option<(&str, &str)> {
    let s = line.trim();
    if s.is_empty() || s.starts_with(['#', ';']) || header_name(s).is_some() {
        return None;
    }
    s.split_once('=').map(|(k, v)| (k.trim(), v.trim()))
}

/// The file as text, a byte that is not UTF-8 as U+FFFD; missing or
/// unreadable: empty.
pub fn read_text(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(b) => String::from_utf8(b).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
        Err(_) => String::new(),
    }
}

impl Settings {
    pub fn parse(text: &str) -> Settings {
        let mut out = Settings::default();
        let mut section: Option<String> = None;
        for line in text.lines() {
            if let Some(name) = header_name(line) {
                let s = scope_of(name);
                if !out.sections.contains(&s) {
                    out.sections.push(s.clone());
                }
                section = Some(s);
            } else if let (Some(s), Some((k, v))) = (&section, key_value(line)) {
                out.entries.push((s.clone(), k.to_string(), v.to_string()));
            }
        }
        out
    }

    /// A missing or unreadable file is empty.
    pub fn read(path: &Path) -> Settings {
        Settings::parse(&read_text(path))
    }

    /// The value of the key's last line in the section.
    pub fn get(&self, section: &str, key: &str) -> Option<&str> {
        self.entries.iter().rev().find(|(s, k, _)| s == section && k == key).map(|(_, _, v)| v.as_str())
    }

    /// Every non-empty value of the key in the section, in file order, as one
    /// list: the items `config.rs` reads, in the order it reads them.
    pub fn list(&self, section: &str, key: &str) -> String {
        let values: Vec<&str> = self.entries.iter().filter(|(s, k, v)| s == section && k == key && !v.is_empty()).map(|(_, _, v)| v.as_str()).collect();
        values.join(", ")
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

    /// The device's own list (`list`), "" if it has none: never the
    /// `[global]` one (distances and levels count only in a device section).
    pub fn device_items(&self, device: &str, key: &str) -> String {
        self.list(&section_name(Some(device)), key)
    }

    /// The device names of the `[device "…"]` sections, in file order.
    pub fn device_names(&self) -> Vec<&str> {
        self.sections.iter().filter_map(|s| device_of(s)).collect()
    }
}

/// `device "name"` -> `name` (as the plugin's `config.rs` reads a section name).
pub fn device_of(section: &str) -> Option<&str> {
    section.strip_prefix("device")?.trim().strip_prefix('"')?.strip_suffix('"')
}

/// One change to settings.ini.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    Set { device: Option<String>, key: String, value: String },
    Remove { device: Option<String>, key: String },
}

/// The lines of `text` without their line ends, split as `str::lines` splits.
fn split_lines(text: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        match rest.iter().position(|&b| b == b'\n') {
            Some(i) => {
                out.push(rest[..i].strip_suffix(b"\r").unwrap_or(&rest[..i]));
                rest = &rest[i + 1..];
            }
            None => {
                out.push(rest);
                break;
            }
        }
    }
    out
}

fn blank(line: &[u8]) -> bool {
    String::from_utf8_lossy(line).trim().is_empty()
}

/// The lines of `key` in every section of `scope`, and the body of the
/// scope's first section: (its header's index, the index after its last line).
fn locate(lines: &[Cow<[u8]>], scope: &str, key: &str) -> (Vec<usize>, Option<(usize, usize)>) {
    let (mut hits, mut first, mut open, mut in_scope) = (Vec::new(), None, false, false);
    for (i, l) in lines.iter().enumerate() {
        let l = String::from_utf8_lossy(l);
        if let Some(name) = header_name(&l) {
            if open {
                first = first.map(|(s, _)| (s, i));
                open = false;
            }
            in_scope = scope_of(name) == scope;
            if in_scope && first.is_none() {
                (first, open) = (Some((i, lines.len())), true);
            }
        } else if in_scope && key_value(&l).is_some_and(|(k, _)| k == key) {
            hits.push(i);
        }
    }
    (hits, first)
}

/// `text` with the edits applied in order. A Set writes the key's first line
/// in its scope (as Python's `write_setting` did; without one, a line at the
/// end of the scope's first section, or a new section at the end of the file)
/// and removes its other lines in the scope, which the readers would take
/// instead; a Remove removes them all. Every other line keeps its bytes;
/// lines end in `\n`.
pub fn apply_edits_bytes(text: &[u8], edits: &[Edit]) -> Vec<u8> {
    let mut lines: Vec<Cow<[u8]>> = split_lines(text).into_iter().map(Cow::Borrowed).collect();
    for e in edits {
        let (Edit::Set { device, key, .. } | Edit::Remove { device, key }) = e;
        let scope = section_name(device.as_deref());
        let (hits, first) = locate(&lines, &scope, key);
        let Edit::Set { value, .. } = e else {
            for &i in hits.iter().rev() {
                lines.remove(i);
            }
            continue;
        };
        let new = Cow::Owned(format!("{key} = {value}").into_bytes());
        match (hits.split_first(), first) {
            (Some((&i, rest)), _) => {
                for &j in rest.iter().rev() {
                    lines.remove(j);
                }
                lines[i] = new;
            }
            (None, Some((start, end))) => {
                let last = (start..end).rev().find(|&i| !blank(&lines[i])).unwrap_or(start);
                lines.insert(last + 1, new);
            }
            (None, None) => {
                if lines.last().is_some_and(|l| !blank(l)) {
                    lines.push(Cow::Borrowed(b""));
                }
                lines.push(Cow::Owned(format!("[{scope}]").into_bytes()));
                lines.push(new);
            }
        }
    }
    let mut out = Vec::with_capacity(text.len() + 64);
    for l in &lines {
        out.extend_from_slice(l);
        out.push(b'\n');
    }
    out
}

/// `apply_edits_bytes` on text (UTF-8 in, UTF-8 out).
pub fn apply_edits(text: &str, edits: &[Edit]) -> String {
    let out = apply_edits_bytes(text.as_bytes(), edits);
    String::from_utf8(out).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

/// Applies the edits to the file as it is now (missing: empty), through a
/// temporary file and a rename; the directory is created if needed.
pub fn write_edits(path: &Path, edits: &[Edit]) -> io::Result<()> {
    let text = match std::fs::read(path) {
        Ok(t) => t,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => return Err(e),
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    std::fs::write(&tmp, apply_edits_bytes(&text, edits))?;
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
            // Python changed the first line only; the plugin reads the last (see below).
            ("[device \"dev\"]\nmode = a\nmode = b\n", Some("dev"), "mode", "c", "[device \"dev\"]\nmode = c\n"),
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

    fn rm(device: Option<&str>, key: &str) -> Edit {
        Edit::Remove { device: device.map(str::to_string), key: key.into() }
    }

    /// What the plugin reads from `settings` for device `dev`.
    fn plugin(dev: &str, settings: &str) -> Config {
        Config::from_text(&format!("[spatial-audio-active]\nserial=1\ndevice={dev}\npositions=FL,FR\ntype=speakers\n"), settings)
    }

    #[test]
    fn a_set_replaces_every_line_of_the_key_in_its_scope() {
        // The plugin reads the last line of a key in every section of its
        // scope (`[device "dev"]` with any spacing, `[global]` too): a set
        // that left one behind would not take effect.
        let cases: &[(&str, Option<&str>, &str)] = &[
            ("[device \"dev\"]\nhrtf = /a\nhrtf = /b\n", Some("dev"), "[device \"dev\"]\nhrtf = /c\n"),
            (
                "[device \"dev\"]\nhrtf = /a\n\n[global]\nhrtf = /g\n\n[device \"dev\"]\nlatency_ms = 1\nhrtf = /b\n",
                Some("dev"),
                "[device \"dev\"]\nhrtf = /c\n\n[global]\nhrtf = /g\n\n[device \"dev\"]\nlatency_ms = 1\n",
            ),
            ("[device  \"dev\"]\nhrtf = /a\n", Some("dev"), "[device  \"dev\"]\nhrtf = /c\n"),
            ("[device\"dev\"]\nhrtf = /a\n[device \"dev\" ]\nhrtf = /b\n", Some("dev"), "[device\"dev\"]\nhrtf = /c\n[device \"dev\" ]\n"),
            ("[device \"dev\" ]\nlatency_ms = 1\n", Some("dev"), "[device \"dev\" ]\nlatency_ms = 1\nhrtf = /c\n"),
            ("[ global ]\nhrtf = /a\n[global]\nhrtf = /b\n", None, "[ global ]\nhrtf = /c\n[global]\n"),
        ];
        for &(input, device, want) in cases {
            let out = apply_edits(input, &[set(device, "hrtf", "/c")]);
            assert_eq!(out, want, "{input:?}");
            assert_eq!(plugin("dev", &out).hrtf, "/c", "{input:?}");
            assert_eq!(Settings::parse(&out).setting(device, "hrtf"), Some("/c"), "{input:?}");
        }
    }

    #[test]
    fn a_remove_clears_every_line_of_the_key_in_its_scope() {
        let text = "[global]\nhrtf = /g\n[device \"dev\"]\nhrtf = /a\nhrtf = /b\n[device  \"dev\"]\nhrtf = /c\n";
        let out = apply_edits(text, &[rm(Some("dev"), "hrtf")]);
        assert_eq!(out, "[global]\nhrtf = /g\n[device \"dev\"]\n[device  \"dev\"]\n");
        assert_eq!(plugin("dev", &out).hrtf, "/g", "back to the [global] value");
        let out = apply_edits("[ global ]\nhrtf = /a\n[global]\nhrtf = /b\n", &[rm(None, "hrtf")]);
        assert_eq!(out, "[ global ]\n[global]\n");
    }

    #[test]
    fn reading_scopes_and_lists_as_config_rs_does() {
        // Header spellings config.rs accepts name the same scope, and a list
        // adds up over its lines and sections.
        let s = Settings::parse("[ global ]\nmode = a\n[device  \"dev\"]\nmode = b\ndistances = FL:2\n[device \"dev\"]\ndistances = FR:3,\n");
        assert_eq!(s.get("global", "mode"), Some("a"));
        assert_eq!(s.setting(Some("dev"), "mode"), Some("b"));
        assert_eq!(s.device_items("dev", "distances"), "FL:2, FR:3,");
        assert_eq!(s.device_names(), vec!["dev"]);
        let c = plugin("dev", "[device  \"dev\"]\ndistances = FL:2\n[device \"dev\"]\ndistances = FR:3,\n");
        assert_eq!((c.distances[0], c.distances[1]), (Some(2.0), Some(3.0)));
    }

    #[test]
    fn a_latin1_file_reads_and_keeps_its_bytes() {
        // One Latin-1 byte (a degree sign in a comment): the readers see the
        // keys (the byte as U+FFFD, as the plugin reads it), and an edit keeps
        // the lines it does not change byte for byte.
        let dir = std::env::temp_dir().join(format!("sa-ini-latin1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.ini");
        std::fs::write(&path, b"[device \"dev\"]\n# FL at 30\xb0\nmode = speakers\nangles = FL:30\n").unwrap();
        let s = Settings::read(&path);
        assert_eq!(s.setting(Some("dev"), "mode"), Some("speakers"));
        write_edits(&path, &[set(Some("dev"), "mode", "headphones")]).expect("an edit of a Latin-1 file");
        assert_eq!(std::fs::read(&path).unwrap(), b"[device \"dev\"]\n# FL at 30\xb0\nmode = headphones\nangles = FL:30\n");
        std::fs::remove_dir_all(&dir).unwrap();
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
