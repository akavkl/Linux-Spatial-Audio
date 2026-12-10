//! The GUI's model of one scope (`[global]` or a device): the settings as they
//! are in the file, the edits held until Apply, and the speaker layout of a
//! connected device as structs of arrays over the 35 positions. Effective
//! values come from the plugin's own `config.rs`.

use crate::config::{CROSSOVER_RANGE, Config, ELEVATION_RANGE, LFE_GAIN_DB_RANGE, MIN_DISTANCE_M, MIN_LEVEL_DB, Mode, OBJECT_MAX_DISTANCE_RANGE, OBJECT_MIN_DISTANCE_RANGE};
use crate::eq::Kind;
use crate::fmt::g;
use crate::ini::{Edit, Settings, apply_edits, section_name};
use crate::layouts::mirrored;
use crate::lists::{angle_item, item_value, merge_angles, merge_items, number, position_list, wrap_azimuth};
use crate::positions::{IS_LFE, N_POS, NAMES};

/// The scalar settings the panel edits, in display order.
/// There is no target layout (user, 2026-12-07).
pub const KEYS: [&str; 7] = ["mode", "virtual", "latency_ms", "hrtf", "lfe_gain_db", "object_max_distance", "object_min_distance"];
pub const MODE: usize = 0;
pub const VIRTUAL: usize = 1;
pub const LATENCY: usize = 2;
pub const HRTF: usize = 3;
pub const LFE_GAIN: usize = 4;
pub const OBJ_MAX: usize = 5;
pub const OBJ_MIN: usize = 6;

#[derive(Clone, Debug, PartialEq)]
pub enum Scope {
    Global,
    Device(String),
}

/// A held edit of a scalar key.
#[derive(Clone, Debug, PartialEq)]
pub enum Held {
    Set(String),
    /// Remove the key: a device falls back to `[global]`, `[global]` to the default.
    Remove,
}

/// The per-speaker EQ's slot for the all-channels curve (`eq_all`), after
/// the positions; the slots per type.
pub const EQ_ALL: usize = N_POS;
pub const EQ_SLOTS: usize = N_POS + 1;

/// Where `kind`'s curve of `slot` is in the curve tables (graphic, then parametric).
pub fn eq_index(kind: Kind, slot: usize) -> usize {
    match kind {
        Kind::Graphic => slot,
        Kind::Parametric => EQ_SLOTS + slot,
    }
}

/// A speaker layout as structs of arrays over the positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    pub az: [f64; N_POS],
    pub el: [f64; N_POS],
    /// Valid where `dist_set` has the bit.
    pub dist: [f64; N_POS],
    pub level: [f64; N_POS],
    /// Bit i: the device has position i.
    pub present: u64,
    /// Bit i: the device's own `angles` list has an item for position i.
    pub angle_item: u64,
    pub dist_set: u64,
    pub level_set: u64,
    /// Crossover in Hz, valid where `xover_set` has the bit (bass management).
    pub xover: [f64; N_POS],
    pub xover_set: u64,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            az: [0.0; N_POS],
            el: [0.0; N_POS],
            dist: [0.0; N_POS],
            level: [0.0; N_POS],
            present: 0,
            angle_item: 0,
            dist_set: 0,
            level_set: 0,
            xover: [0.0; N_POS],
            xover_set: 0,
        }
    }
}

/// The active-device text the plugin reads, for a device the GUI describes
/// from PipeWire's facts.
pub fn active_text(device: &str, positions: &str, type_: &str) -> String {
    format!("[spatial-audio-active]\ndevice={device}\npositions={positions}\ntype={type_}\n")
}

const MODES: [&str; 4] = ["auto", "headphones", "speakers", "passthrough"];

/// What `g` writes, read back: held values are exactly what the file will hold.
fn written(x: f64) -> f64 {
    g(x).parse().unwrap_or(x)
}

fn bit(i: usize) -> u64 {
    1 << i
}

/// Bit `b` of `from` into `to`.
fn take_bit(to: u64, from: u64, b: u64) -> u64 {
    (to & !b) | (from & b)
}

pub struct Model {
    pub scope: Scope,
    base_text: String,
    base: Settings,
    active: Option<String>,
    applied: Layout,
    /// The angles a device would have without its own `angles` list.
    inherited_angles: [(f64, f64); N_POS],
    held: Layout,
    held_keys: [Option<Held>; KEYS.len()],
    /// Bit i: position i's angle, distance, level, crossover is edited (held
    /// until Apply); the other positions follow the file.
    dirty_angles: u64,
    dirty_dists: u64,
    dirty_levels: u64,
    dirty_xovers: u64,
    /// The per-speaker EQ: the device's curve files as read (`set_eq_files`)
    /// and the held curve texts, by `eq_index`; the held `eq` and `eq_all`.
    eq_files: Vec<Option<String>>,
    eq_held: Vec<Option<String>>,
    held_eq: Option<Held>,
    held_eq_all: Option<Held>,
}

/// `text` is what `file` holds (blank: no file).
fn same_curve(text: &str, file: Option<&str>) -> bool {
    match file {
        Some(f) => text == f,
        None => text.trim().is_empty(),
    }
}

impl Model {
    /// `active_text`: the device's facts as the plugin reads them; `None` for
    /// `[global]` and for devices that are not connected (no layout).
    pub fn load(scope: Scope, settings_text: &str, active_text: Option<&str>) -> Model {
        let mut m = Model {
            scope,
            base_text: String::new(),
            base: Settings::default(),
            active: active_text.map(str::to_string),
            applied: Layout::default(),
            inherited_angles: [(0.0, 0.0); N_POS],
            held: Layout::default(),
            held_keys: Default::default(),
            dirty_angles: 0,
            dirty_dists: 0,
            dirty_levels: 0,
            dirty_xovers: 0,
            eq_files: vec![None; 2 * EQ_SLOTS],
            eq_held: vec![None; 2 * EQ_SLOTS],
            held_eq: None,
            held_eq_all: None,
        };
        m.reload(settings_text);
        m
    }

    fn device(&self) -> Option<&str> {
        match &self.scope {
            Scope::Global => None,
            Scope::Device(d) => Some(d),
        }
    }

    fn section(&self) -> String {
        section_name(self.device())
    }

    /// The file changed outside the GUI: re-read it, keeping the held edits
    /// (per position for the speakers' values).
    pub fn reload(&mut self, settings_text: &str) {
        self.base_text = settings_text.to_string();
        self.base = Settings::parse(settings_text);
        // Without device facts there is no layout to read. Keep both layouts
        // as they are: the held edits must survive the facts going (a device
        // disconnecting, a profile switch) and coming back.
        let Some(active) = self.active.clone().filter(|_| self.device().is_some()) else { return };
        let c = Config::from_text(&active, settings_text);
        let dev = self.device().unwrap_or_default().to_string();
        let mut l = Layout { present: c.positions, ..Layout::default() };
        for i in 0..N_POS {
            (l.az[i], l.el[i]) = c.angles[i];
            if let Some(d) = c.distances[i] {
                l.dist[i] = d;
                l.dist_set |= bit(i);
            }
            l.level[i] = c.levels[i];
            if let Some(x) = c.crossover[i] {
                l.xover[i] = x;
                l.xover_set |= bit(i);
            }
        }
        for item in self.base.device_items(&dev, "angles").split(',') {
            if let Some(i) = angle_item(item) {
                l.angle_item |= bit(i);
            }
        }
        for item in self.base.device_items(&dev, "levels").split(',') {
            if let Some((i, _)) = item_value(item, MIN_LEVEL_DB, 0.0) {
                l.level_set |= bit(i);
            }
        }
        let without = apply_edits(settings_text, &[Edit::Remove { device: Some(dev), key: "angles".into() }]);
        self.inherited_angles = Config::from_text(&active, &without).angles;
        // The file's layout, with the edited positions' held values on top.
        self.applied = l;
        let held = self.held;
        for i in 0..N_POS {
            let b = bit(i);
            if self.dirty_angles & b != 0 {
                (l.az[i], l.el[i], l.angle_item) = (held.az[i], held.el[i], take_bit(l.angle_item, held.angle_item, b));
            }
            if self.dirty_dists & b != 0 {
                (l.dist[i], l.dist_set) = (held.dist[i], take_bit(l.dist_set, held.dist_set, b));
            }
            if self.dirty_levels & b != 0 {
                (l.level[i], l.level_set) = (held.level[i], take_bit(l.level_set, held.level_set, b));
            }
            if self.dirty_xovers & b != 0 {
                (l.xover[i], l.xover_set) = (held.xover[i], take_bit(l.xover_set, held.xover_set, b));
            }
        }
        self.held = l;
    }

    /// The device's facts changed (a profile switch, a reconnect): re-read
    /// the layout with them, keeping the held edits.
    pub fn set_active(&mut self, active_text: Option<&str>) {
        self.active = active_text.map(str::to_string);
        let text = self.base_text.clone();
        self.reload(&text);
    }

    /// The device's facts as given (`None`: no layout).
    pub fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// The scope's own value of `KEYS[k]` with the held edit applied.
    pub fn own(&self, k: usize) -> Option<String> {
        match &self.held_keys[k] {
            Some(Held::Set(v)) => Some(v.clone()),
            Some(Held::Remove) => None,
            None => self.base.get(&self.section(), KEYS[k]).map(str::to_string),
        }
    }

    /// What a device scope falls back to (the `[global]` value); `None` for `[global]`.
    pub fn inherited(&self, k: usize) -> Option<String> {
        self.device()?;
        self.base.get("global", KEYS[k]).map(str::to_string)
    }

    pub fn set_key(&mut self, k: usize, value: String) {
        // The SOFA file as the command resolves it (`~`, relative paths):
        // PipeWire reads it from its own working directory.
        let value = if KEYS[k] == "hrtf" && !value.is_empty() { crate::cli::abspath(&value).to_string_lossy().to_string() } else { value };
        self.held_keys[k] = Some(Held::Set(value));
    }

    pub fn reset_key(&mut self, k: usize) {
        self.held_keys[k] = Some(Held::Remove);
    }

    /// Held as `config.rs` takes it (the azimuth modulo 360 into (-180, 180],
    /// the elevation clamped to -90..90), so what is shown and checked for
    /// pairs is the direction the plugin uses.
    pub fn set_angle(&mut self, i: usize, az: f64, el: f64) {
        self.held.az[i] = written(wrap_azimuth(az));
        self.held.el[i] = written(el.clamp(ELEVATION_RANGE.0, ELEVATION_RANGE.1));
        self.held.angle_item |= bit(i);
        self.dirty_angles |= bit(i);
    }

    pub fn reset_angle(&mut self, i: usize) {
        (self.held.az[i], self.held.el[i]) = self.inherited_angles[i];
        self.held.angle_item &= !bit(i);
        self.dirty_angles |= bit(i);
    }

    pub fn set_distance(&mut self, i: usize, d: f64) {
        self.held.dist[i] = written(d.max(MIN_DISTANCE_M));
        self.held.dist_set |= bit(i);
        self.dirty_dists |= bit(i);
    }

    pub fn reset_distance(&mut self, i: usize) {
        self.held.dist[i] = 0.0;
        self.held.dist_set &= !bit(i);
        self.dirty_dists |= bit(i);
    }

    pub fn set_level(&mut self, i: usize, l: f64) {
        self.held.level[i] = written(l.clamp(MIN_LEVEL_DB, 0.0));
        self.held.level_set |= bit(i);
        self.dirty_levels |= bit(i);
    }

    /// Held as the plugin takes it (clamped into 40-250 Hz); the subs
    /// (LFE-type positions) play the bass and take none.
    pub fn set_crossover(&mut self, i: usize, hz: f64) {
        if IS_LFE[i] {
            return;
        }
        self.held.xover[i] = written(hz.clamp(CROSSOVER_RANGE.0, CROSSOVER_RANGE.1));
        self.held.xover_set |= bit(i);
        self.dirty_xovers |= bit(i);
    }

    /// Full range: no crossover.
    pub fn reset_crossover(&mut self, i: usize) {
        self.held.xover[i] = 0.0;
        self.held.xover_set &= !bit(i);
        self.dirty_xovers |= bit(i);
    }

    pub fn reset_level(&mut self, i: usize) {
        self.held.level[i] = 0.0;
        self.held.level_set &= !bit(i);
        self.dirty_levels |= bit(i);
    }

    fn present(&self) -> impl Iterator<Item = usize> + use<> {
        let mask = self.applied.present;
        (0..N_POS).filter(move |&i| mask & bit(i) != 0)
    }

    pub fn reset_all_angles(&mut self) {
        for i in self.present() {
            self.reset_angle(i);
        }
    }

    pub fn reset_all_distances(&mut self) {
        for i in self.present() {
            self.reset_distance(i);
        }
    }

    pub fn reset_all_levels(&mut self) {
        for i in self.present() {
            self.reset_level(i);
        }
    }

    pub fn reset_all_crossovers(&mut self) {
        for i in self.present() {
            self.reset_crossover(i);
        }
    }

    pub fn applied(&self) -> &Layout {
        &self.applied
    }

    pub fn held(&self) -> &Layout {
        &self.held
    }

    fn key_edits(&self) -> Vec<Edit> {
        let device = self.device().map(str::to_string);
        (0..KEYS.len())
            .filter_map(|k| match &self.held_keys[k] {
                Some(Held::Set(v)) => Some(Edit::Set { device: device.clone(), key: KEYS[k].into(), value: v.clone() }),
                Some(Held::Remove) => Some(Edit::Remove { device: device.clone(), key: KEYS[k].into() }),
                None => None,
            })
            .collect()
    }

    /// The mode the plugin would render with the held edits; `None` without
    /// device facts (`[global]`, a device that is not connected).
    pub fn effective_mode(&self) -> Option<Mode> {
        let active = self.active.as_deref().filter(|_| self.device().is_some())?;
        Some(Config::from_text(active, &apply_edits(&self.base_text, &self.key_edits())).mode)
    }

    pub fn has_edits(&self) -> bool {
        self.held_keys.iter().any(Option::is_some)
            || self.dirty_angles | self.dirty_dists | self.dirty_levels | self.dirty_xovers != 0
            || self.held_eq.is_some()
            || self.held_eq_all.is_some()
            || self.eq_held.iter().any(Option::is_some)
    }

    pub fn discard(&mut self) {
        self.held = self.applied;
        self.held_keys = Default::default();
        (self.dirty_angles, self.dirty_dists, self.dirty_levels, self.dirty_xovers) = (0, 0, 0, 0);
        (self.held_eq, self.held_eq_all) = (None, None);
        self.eq_held.fill(None);
    }

    /// The held edits as settings writes on `current`, the file as it is when
    /// they are written (`ini::update`): a speaker list gets the edited
    /// positions' values and keeps every other position's items as `current`
    /// has them. Also the items of the rewritten lists that the plugin cannot
    /// read (dropped).
    pub fn edits(&self, current: &Settings) -> (Vec<Edit>, Vec<String>) {
        let mut edits = self.key_edits();
        edits.extend(self.eq_key_edits());
        let mut dropped = Vec::new();
        let Some(dev) = self.device().map(str::to_string) else { return (edits, dropped) };
        let mut put = |key: &str, value: Option<String>| {
            edits.push(match value {
                Some(value) => Edit::Set { device: Some(dev.clone()), key: key.into(), value },
                None => Edit::Remove { device: Some(dev.clone()), key: key.into() },
            })
        };
        let h = &self.held;
        if self.dirty_angles != 0 {
            let item = |i: usize| (h.angle_item & bit(i) != 0).then(|| format!("{}:{}:{}", NAMES[i], g(h.az[i]), g(h.el[i])));
            let (v, bad) = merge_angles(&current.device_items(&dev, "angles"), self.dirty_angles, item);
            put("angles", v);
            dropped.extend(bad);
        }
        let changes = |dirty: u64, set: u64, value: &[f64; N_POS]| -> Vec<(usize, Option<f64>)> {
            (0..N_POS).filter(|&i| dirty & bit(i) != 0).map(|i| (i, (set & bit(i) != 0).then_some(value[i]))).collect()
        };
        if self.dirty_dists != 0 {
            let (v, bad) = merge_items(&current.device_items(&dev, "distances"), &changes(self.dirty_dists, h.dist_set, &h.dist), MIN_DISTANCE_M, f64::INFINITY);
            put("distances", (!v.is_empty()).then_some(v));
            dropped.extend(bad);
        }
        if self.dirty_levels != 0 {
            let (v, bad) = merge_items(&current.device_items(&dev, "levels"), &changes(self.dirty_levels, h.level_set, &h.level), MIN_LEVEL_DB, 0.0);
            put("levels", (!v.is_empty()).then_some(v));
            dropped.extend(bad);
        }
        if self.dirty_xovers != 0 {
            // Items already there keep any finite value: the plugin clamps a crossover.
            let (v, bad) = merge_items(&current.device_items(&dev, "crossover"), &changes(self.dirty_xovers, h.xover_set, &h.xover), f64::NEG_INFINITY, f64::INFINITY);
            put("crossover", (!v.is_empty()).then_some(v));
            dropped.extend(bad);
        }
        (edits, dropped)
    }

    /// The device's curve files as the App read them, by `eq_index` (no
    /// file: None). A held text that is now the file's is no longer an edit.
    pub fn set_eq_files(&mut self, files: Vec<Option<String>>) {
        debug_assert_eq!(files.len(), 2 * EQ_SLOTS);
        self.eq_files = files;
        for (held, file) in self.eq_held.iter_mut().zip(&self.eq_files) {
            if held.as_deref().is_some_and(|t| same_curve(t, file.as_deref())) {
                *held = None;
            }
        }
    }

    fn eq_key_edits(&self) -> Vec<Edit> {
        let Some(dev) = self.device() else { return Vec::new() };
        let mut out = Vec::new();
        for (key, held) in [("eq", &self.held_eq), ("eq_all", &self.held_eq_all)] {
            match held {
                Some(Held::Set(v)) => out.push(Edit::Set { device: Some(dev.into()), key: key.into(), value: v.clone() }),
                Some(Held::Remove) => out.push(Edit::Remove { device: Some(dev.into()), key: key.into() }),
                None => {}
            }
        }
        out
    }

    /// `config.rs`'s reading of the device's `eq` and `eq_all`, held edits applied.
    fn eq_config(&self) -> Option<Config> {
        let dev = self.device()?;
        Some(Config::from_text(&active_text(dev, "", "speakers"), &apply_edits(&self.base_text, &self.eq_key_edits())))
    }

    /// The type that plays on the device (None: off).
    pub fn eq_type(&self) -> Option<Kind> {
        self.eq_config()?.eq
    }

    /// One curve (`EQ_ALL`) on every channel.
    pub fn eq_all(&self) -> bool {
        self.eq_config().is_some_and(|c| c.eq_all)
    }

    /// Holds the device's EQ type (None: off, the key removed, as `spatial-audio
    /// eq off` does); nothing is held when the file says so already.
    pub fn set_eq_type(&mut self, kind: Option<Kind>) {
        let file = self.base.get(&self.section(), "eq").map(str::to_string);
        self.held_eq = match kind {
            Some(k) if file.as_deref() == Some(k.name()) => None,
            Some(k) => Some(Held::Set(k.name().into())),
            None if file.is_none() => None,
            None => Some(Held::Remove),
        };
    }

    /// Holds the all-channels toggle (off: the key removed).
    pub fn set_eq_all(&mut self, on: bool) {
        let file = self.base.get(&self.section(), "eq_all").map(str::to_string);
        self.held_eq_all = match on {
            true if file.as_deref() == Some("on") => None,
            true => Some(Held::Set("on".into())),
            false if file.is_none() => None,
            false => Some(Held::Remove),
        };
    }

    /// `slot`'s `kind` curve as Apply leaves it: the held text, else the file's.
    pub fn curve(&self, kind: Kind, slot: usize) -> &str {
        let i = eq_index(kind, slot);
        self.eq_held[i].as_deref().or(self.eq_files[i].as_deref()).unwrap_or("")
    }

    /// Holds `text` as `slot`'s `kind` curve, as written (blank: no curve).
    /// The file's own text is no edit.
    pub fn set_curve(&mut self, kind: Kind, slot: usize, text: String) {
        let i = eq_index(kind, slot);
        self.eq_held[i] = (!same_curve(&text, self.eq_files[i].as_deref())).then_some(text);
    }

    /// What Apply writes for the held curves: (type, the position or None
    /// for the all-channels curve, the text or None to remove the file).
    pub fn curve_writes(&self) -> Vec<(Kind, Option<usize>, Option<String>)> {
        let mut out = Vec::new();
        for kind in [Kind::Graphic, Kind::Parametric] {
            for slot in 0..EQ_SLOTS {
                if let Some(t) = &self.eq_held[eq_index(kind, slot)] {
                    out.push((kind, (slot != EQ_ALL).then_some(slot), (!t.trim().is_empty()).then(|| t.clone())));
                }
            }
        }
        out
    }

    /// Held curves that may not be written: those with nothing that plays,
    /// as the command refuses them. (type, slot, message)
    pub fn eq_errors(&self) -> Vec<(Kind, usize, String)> {
        let mut out = Vec::new();
        for kind in [Kind::Graphic, Kind::Parametric] {
            for slot in 0..EQ_SLOTS {
                if let Some(t) = &self.eq_held[eq_index(kind, slot)]
                    && !t.trim().is_empty()
                    && crate::eq::parse(kind, t).is_empty()
                {
                    out.push((kind, slot, format!("nothing in it plays as a {} curve", kind.name())));
                }
            }
        }
        out
    }

    /// The channels a curve is set for: the device's positions, in headphones
    /// mode its ears (FL, FR); without device facts, those with a curve.
    pub fn eq_channels(&self) -> Vec<usize> {
        if self.active.is_some() && self.device().is_some() {
            let ears = self.effective_mode() == Some(Mode::Headphones);
            return self.present().filter(|&i| !ears || NAMES[i] == "FL" || NAMES[i] == "FR").collect();
        }
        (0..N_POS).filter(|&i| [Kind::Graphic, Kind::Parametric].iter().any(|&k| !self.curve(k, i).trim().is_empty())).collect()
    }

    /// The device's rate (its `clock_rate`; 48 kHz without one): the rate a
    /// ParametricEQ's plot is evaluated at, as the plugin designs it.
    pub fn eq_rate(&self) -> f64 {
        self.active.as_deref().map_or(48000, |a| Config::from_text(a, "").clock_rate) as f64
    }

    /// Held values that may not be written: (key index, message).
    pub fn field_errors(&self) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        for (k, h) in self.held_keys.iter().enumerate() {
            let Some(Held::Set(v)) = h else { continue };
            let range = |lo: f64, hi: f64| match number(v) {
                Some(x) if x.is_finite() && (lo..=hi).contains(&x) => None,
                _ => Some(format!("a number from {} to {}", g(lo), g(hi))),
            };
            let err = match KEYS[k] {
                "mode" => (!MODES.contains(&v.as_str())).then(|| format!("one of {}", MODES.join(", "))),
                "virtual" if v == "auto" || v == "none" => None,
                "virtual" => position_list(v).err(),
                "latency_ms" => range(0.0, 400.0),
                "hrtf" => (!std::path::Path::new(v).is_file()).then(|| format!("no such file: {v}")),
                "lfe_gain_db" => range(LFE_GAIN_DB_RANGE.0, LFE_GAIN_DB_RANGE.1),
                "object_max_distance" => range(OBJECT_MAX_DISTANCE_RANGE.0, OBJECT_MAX_DISTANCE_RANGE.1),
                "object_min_distance" => range(OBJECT_MIN_DISTANCE_RANGE.0, OBJECT_MIN_DISTANCE_RANGE.1),
                _ => None,
            };
            if let Some(e) = err {
                out.push((k, e));
            }
        }
        out
    }

    /// Where the view draws each present speaker: its distance; unset, the
    /// farthest distance set; none set, 2 m.
    pub fn display_dist(&self) -> [f64; N_POS] {
        let h = &self.held;
        let set = h.present & h.dist_set;
        let far = (0..N_POS).filter(|&i| set & bit(i) != 0).map(|i| h.dist[i]).fold(None, |m: Option<f64>, d| Some(m.map_or(d, |m| m.max(d))));
        std::array::from_fn(|i| if h.present & bit(i) == 0 { 0.0 } else if set & bit(i) != 0 { h.dist[i] } else { far.unwrap_or(2.0) })
    }

    /// Left/right pairs that mirror in the applied layout and not in the held one.
    pub fn broken_pairs(&self) -> Vec<(usize, usize)> {
        let real: Vec<usize> = self.present().filter(|&i| !IS_LFE[i]).collect();
        let (a, h) = (&self.applied, &self.held);
        let mut out = Vec::new();
        for &l in &real {
            for &r in &real {
                if mirrored((a.az[l], a.el[l]), (a.az[r], a.el[r])) && !mirrored((h.az[l], h.el[l]), (h.az[r], h.el[r])) {
                    out.push((l, r));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::position_index;
    use crate::eq::Kind;
    use crate::ini::apply_edits;

    const DEV: &str = "dev";

    fn p(n: &str) -> usize {
        position_index(n).unwrap()
    }

    fn active() -> String {
        active_text(DEV, "FL,FR,LFE", "speakers")
    }

    fn model(settings: &str) -> Model {
        Model::load(Scope::Device(DEV.into()), settings, Some(&active()))
    }

    /// The settings text after Apply, read back by the plugin's parser.
    fn after(m: &Model, base: &str) -> Config {
        let (edits, _) = m.edits(&Settings::parse(base));
        Config::from_text(&active(), &apply_edits(base, &edits))
    }

    const PEQ: &str = "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1\n";
    const PEQ_FR: &str = "Filter 1: ON PK Fc 200 Hz Gain -2 dB Q 1\n";

    /// Curve files as the App reads them: (type, slot, text).
    fn eq_files(entries: &[(Kind, usize, &str)]) -> Vec<Option<String>> {
        let mut f = vec![None; 2 * EQ_SLOTS];
        for &(k, slot, t) in entries {
            f[eq_index(k, slot)] = Some(t.into());
        }
        f
    }

    #[test]
    fn eq_edits_are_held_per_channel_and_applied() {
        let base = "[device \"dev\"]\nmode = speakers\n";
        let mut m = model(base);
        m.set_eq_files(eq_files(&[(Kind::Parametric, p("FR"), PEQ_FR)]));
        assert_eq!((m.eq_type(), m.eq_all()), (None, false));
        m.set_eq_type(None);
        m.set_eq_all(false);
        assert!(!m.has_edits(), "off as the file has it: nothing held");
        m.set_eq_type(Some(Kind::Parametric));
        m.set_eq_all(true);
        m.set_curve(Kind::Parametric, p("FL"), PEQ.into());
        assert!(m.has_edits());
        assert_eq!(m.curve(Kind::Parametric, p("FL")), PEQ, "held");
        assert_eq!(m.curve(Kind::Parametric, p("FR")), PEQ_FR, "FR's file");
        assert_eq!(m.curve(Kind::Graphic, p("FL")), "", "per type");
        // The file changed outside: the held edits stay.
        m.reload("[device \"dev\"]\nmode = headphones\n");
        assert_eq!((m.eq_type(), m.eq_all()), (Some(Kind::Parametric), true));
        // At Apply: the type and the toggle as settings, only the held curve.
        let c = after(&m, base);
        assert_eq!((c.eq, c.eq_all), (Some(Kind::Parametric), true));
        assert_eq!(m.curve_writes(), vec![(Kind::Parametric, Some(p("FL")), Some(PEQ.to_string()))]);
        // Typed back to what the file has: nothing to write.
        m.set_curve(Kind::Parametric, p("FL"), String::new());
        m.set_curve(Kind::Parametric, p("FR"), PEQ_FR.into());
        assert!(m.curve_writes().is_empty(), "{:?}", m.curve_writes());
        // Emptied: the file goes; the all-channels curve is the slot EQ_ALL.
        m.set_curve(Kind::Parametric, p("FR"), " \n".into());
        m.set_curve(Kind::Parametric, EQ_ALL, PEQ.into());
        assert_eq!(m.curve_writes(), vec![(Kind::Parametric, Some(p("FR")), None), (Kind::Parametric, None, Some(PEQ.to_string()))]);
        // Off removes the keys the file has.
        let on = "[device \"dev\"]\neq = graphic\neq_all = on\n";
        m.reload(on);
        m.set_eq_type(None);
        m.set_eq_all(false);
        let c = after(&m, on);
        assert_eq!((c.eq, c.eq_all), (None, false));
        m.discard();
        assert!(!m.has_edits());
        assert_eq!(m.curve(Kind::Parametric, p("FR")), PEQ_FR, "discarded: the file's again");
    }

    #[test]
    fn a_held_curve_with_nothing_that_plays_is_marked() {
        let mut m = model("");
        m.set_curve(Kind::Graphic, p("FL"), PEQ.into());
        assert_eq!(m.eq_errors(), vec![(Kind::Graphic, p("FL"), "nothing in it plays as a graphic curve".to_string())]);
        m.set_curve(Kind::Graphic, p("FL"), "\n  \n".into());
        assert!(m.eq_errors().is_empty(), "blank: no curve, not an error");
    }

    #[test]
    fn eq_channels_are_the_devices_or_the_ears() {
        let mut m = model("");
        assert_eq!(m.eq_channels(), vec![p("FL"), p("FR"), p("LFE")]);
        m.set_key(MODE, "headphones".into());
        assert_eq!(m.eq_channels(), vec![p("FL"), p("FR")], "headphones: the ears");
        let a = format!("{}clock_rate=96000\n", active());
        assert_eq!(Model::load(Scope::Device(DEV.into()), "", Some(&a)).eq_rate(), 96000.0);
        assert_eq!(m.eq_rate(), 48000.0);
        // A device that is not connected: the channels that have a curve.
        let mut off = Model::load(Scope::Device(DEV.into()), "", None);
        off.set_eq_files(eq_files(&[(Kind::Graphic, p("SL"), "GraphicEQ: 20 1\n")]));
        off.set_curve(Kind::Parametric, p("FC"), PEQ.into());
        assert_eq!(off.eq_channels(), vec![p("FC"), p("SL")]);
    }

    #[test]
    fn active_text_is_what_the_plugin_reads() {
        let c = Config::from_text(&active_text("x", "FL,FR,SL", "headphones"), "");
        assert_eq!((c.device.as_str(), c.position_names(), c.mode), ("x", "FL,FR,SL".to_string(), Mode::Headphones));
    }

    #[test]
    fn held_edits_read_back_through_config_rs() {
        let base = "[global]\nmode = headphones\n";
        let mut m = model(base);
        m.set_angle(p("FL"), 25.0, 5.0);
        m.set_distance(p("FL"), 2.4);
        m.set_level(p("FR"), -3.0);
        m.set_key(MODE, "speakers".into());
        let c = after(&m, base);
        assert_eq!(c.angles[p("FL")], (25.0, 5.0));
        assert_eq!(c.distances[p("FL")], Some(2.4));
        assert_eq!(c.levels[p("FR")], -3.0);
        assert_eq!(c.mode, Mode::Speakers);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(m.applied().az[p("FL")], 30.0, "the applied layout is untouched until Apply");
    }

    #[test]
    fn held_values_are_what_is_written() {
        let mut m = model("");
        m.set_angle(p("FL"), 29.734567891, 0.0);
        m.set_distance(p("FL"), 2.123456789);
        assert_eq!((m.held().az[p("FL")], m.held().dist[p("FL")]), (29.7346, 2.12346));
        m.set_distance(p("FR"), 0.05);
        assert_eq!(m.held().dist[p("FR")], 0.2, "distances stay at least 0.2 m");
    }

    #[test]
    fn reset_angle_falls_back_to_global_item() {
        let base = "[global]\nangles = FL:20\n\n[device \"dev\"]\nangles = FL:25, FR:-25\n";
        let mut m = model(base);
        assert_eq!(m.applied().az[p("FL")], 25.0);
        m.reset_angle(p("FL"));
        assert_eq!((m.held().az[p("FL")], m.held().el[p("FL")]), (20.0, 0.0));
        let c = after(&m, base);
        assert_eq!((c.angles[p("FL")], c.angles[p("FR")]), ((20.0, 0.0), (-25.0, 0.0)));
    }

    #[test]
    fn reset_all_removes_the_key() {
        let base = "[device \"dev\"]\nangles = FL:25\ndistances = FL:2\nlevels = FR:-1\nlatency_ms = 3\n";
        let mut m = model(base);
        m.reset_all_angles();
        m.reset_all_distances();
        m.reset_all_levels();
        m.reset_key(LATENCY);
        let (edits, _) = m.edits(&Settings::parse(base));
        assert_eq!(apply_edits(base, &edits), "[device \"dev\"]\n");
    }

    #[test]
    fn items_for_missing_positions_are_kept() {
        let base = "[device \"dev\"]\nangles = SL:100, FL:25, XX:3\ndistances = SL:3, FL:2, bogus\nlevels = SR:-2\n";
        let mut m = model(base);
        m.set_angle(p("FR"), -25.0, 0.0);
        m.set_distance(p("FR"), 2.5);
        m.set_level(p("FL"), -1.0);
        let (edits, dropped) = m.edits(&Settings::parse(base));
        let out = apply_edits(base, &edits);
        assert!(out.contains("angles = FL:25, FR:-25:0, SL:100"), "{out}");
        assert!(out.contains("distances = FL:2, FR:2.5, SL:3"), "{out}");
        assert!(out.contains("levels = FL:-1, SR:-2"), "{out}");
        assert_eq!(dropped, vec!["XX:3".to_string(), "bogus".into()]);
    }

    #[test]
    fn crossover_edits_are_held_per_position() {
        let base = "[device \"dev\"]\ncrossover = FL:80, FR:90\n";
        let mut m = model(base);
        let (fl, fr) = (p("FL"), p("FR"));
        assert_eq!((m.held().xover[fl], m.held().xover_set & bit(fl) != 0), (80.0, true));
        m.set_crossover(fl, 300.0);
        m.set_crossover(p("LFE"), 80.0);
        assert_eq!(m.held().xover[fl], 250.0, "held within 40-250, as the plugin takes it");
        assert_eq!(m.held().xover_set & bit(p("LFE")), 0, "the sub takes no crossover");
        // Meanwhile the command sets FR's and SL's; Apply writes FL's only.
        let outside = "[device \"dev\"]\ncrossover = FL:80, FR:95, SL:70\n";
        m.reload(outside);
        assert_eq!(m.held().xover[fr], 95.0, "the held layout shows the command's change");
        let c = after(&m, outside);
        assert_eq!((c.crossover[fl], c.crossover[fr], c.crossover[p("SL")]), (Some(250.0), Some(95.0), Some(70.0)));
        m.reset_crossover(fr);
        let c = after(&m, outside);
        assert_eq!((c.crossover[fl], c.crossover[fr]), (Some(250.0), None), "reset: full range");
        m.discard();
        assert_eq!(m.held().xover[fl], 80.0, "discarded");
    }

    #[test]
    fn apply_keeps_an_outside_edit_to_another_key() {
        let dir = std::env::temp_dir().join(format!("sa-model-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("settings.ini");
        crate::ini::write_edits(&path, &[Edit::Set { device: Some(DEV.into()), key: "mode".into(), value: "auto".into() }]).unwrap();
        let mut m = model(&std::fs::read_to_string(&path).unwrap());
        m.set_key(LATENCY, "10".into());
        // Outside the GUI: the command sets the mode.
        crate::ini::write_edits(&path, &[Edit::Set { device: Some(DEV.into()), key: "mode".into(), value: "headphones".into() }]).unwrap();
        m.reload(&std::fs::read_to_string(&path).unwrap());
        assert_eq!(m.own(MODE).as_deref(), Some("headphones"), "the shown value follows the file");
        crate::ini::update(&path, |s| m.edits(s)).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("mode = headphones") && text.contains("latency_ms = 10"), "{text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_outside_change_to_another_speaker_survives_apply() {
        // The GUI moves FL; meanwhile the command sets FR's distance, angle
        // and level. Apply writes FL's and leaves FR's as the command set them.
        let base = "[device \"dev\"]\ndistances = FL:1, FR:1\nangles = FL:30:0, FR:-30:0\nlevels = FL:-1, FR:-1\n";
        let mut m = model(base);
        m.set_distance(p("FL"), 3.0);
        m.set_angle(p("FL"), 25.0, 0.0);
        m.set_level(p("FL"), -2.0);
        let outside = "[device \"dev\"]\ndistances = FL:1, FR:2\nangles = FL:30:0, FR:-20:0\nlevels = FL:-1, FR:-3\n";
        m.reload(outside);
        let c = after(&m, outside);
        let (fl, fr) = (p("FL"), p("FR"));
        assert_eq!((c.distances[fl], c.angles[fl], c.levels[fl]), (Some(3.0), (25.0, 0.0), -2.0), "the GUI's edits");
        assert_eq!((c.distances[fr], c.angles[fr], c.levels[fr]), (Some(2.0), (-20.0, 0.0), -3.0), "the command's change stays");
        let h = m.held();
        assert_eq!((h.dist[fr], h.az[fr], h.level[fr]), (2.0, -20.0, -3.0), "the held layout shows the command's change");
    }

    #[test]
    fn the_device_own_angles_are_the_items_config_rs_takes() {
        // config.rs takes an item with a known name and a finite azimuth (an
        // unreadable elevation keeps the one there); the others it refuses.
        for item in ["FL:inf", "FL:-inf", "FL:nan", "FL:1e999", "FL:x", "XX:3", "FL", "FL:25", "FL:25:x", "FL:25:5:7", "FL:390", "fl : 25 : 5"] {
            let text = format!("[device \"dev\"]\nangles = {item}\n");
            let refused = Config::from_text(&active(), &text).warnings.iter().any(|w| w.starts_with("angles: cannot read"));
            let m = model(&text);
            assert_eq!(m.applied().angle_item & 1 != 0, !refused, "{item}");
        }
        // A refused item is dropped when the list is written again.
        let base = "[device \"dev\"]\nangles = FL:inf, FR:-25\n";
        let mut m = model(base);
        m.set_angle(p("FR"), -20.0, 0.0);
        let (edits, dropped) = m.edits(&Settings::parse(base));
        assert_eq!(dropped, vec!["FL:inf".to_string()]);
        assert!(apply_edits(base, &edits).contains("angles = FR:-20:0\n"), "{edits:?}");
    }

    #[test]
    fn held_angles_follow_config_rs_rules() {
        // Azimuths modulo 360 into (-180, 180], elevations clamped to -90..90:
        // what is held (and shown and checked for pairs) is what the plugin uses.
        let mut m = model("");
        let fl = p("FL");
        for (az, el, want) in [(330.0, 0.0, (-30.0, 0.0)), (-180.0, 0.0, (180.0, 0.0)), (540.0, 10.0, (180.0, 10.0)), (-390.5, 95.0, (-30.5, 90.0)), (25.0, -100.0, (25.0, -90.0))] {
            m.set_angle(fl, az, el);
            assert_eq!((m.held().az[fl], m.held().el[fl]), want, "{az}:{el}");
            let c = after(&m, "");
            assert_eq!(c.angles[fl], want, "{az}:{el}: read back by config.rs");
        }
        m.discard();
        m.set_angle(fl, 330.0, 0.0);
        m.set_angle(p("FR"), 30.0, 0.0);
        assert_eq!(m.broken_pairs(), vec![(p("FL"), p("FR"))], "FL at 330 is FL at -30, on the right: the FL/FR pair is gone");
    }

    #[test]
    fn held_edits_survive_the_device_facts_going_and_coming_back() {
        let base = "[device \"dev\"]\ndistances = FL:2, FR:2\nangles = FR:-25\n";
        let mut m = model(base);
        m.set_distance(p("FL"), 3.0);
        m.set_angle(p("FL"), 28.0, 0.0);
        m.set_active(None);
        m.set_active(Some(&active()));
        let h = m.held();
        assert_eq!((h.dist[p("FL")], h.dist[p("FR")]), (3.0, 2.0));
        assert_eq!((h.az[p("FL")], h.az[p("FR")]), (28.0, -25.0));
        let out = apply_edits(base, &m.edits(&Settings::parse(base)).0);
        assert!(out.contains("distances = FL:3, FR:2"), "{out}");
        assert!(out.contains("angles = FL:28:0, FR:-25\n"), "{out}");
    }

    #[test]
    fn hrtf_paths_resolve_as_the_command_does() {
        let mut m = model("");
        m.set_key(HRTF, "~/x.sofa".into());
        let home = std::env::var("HOME").unwrap();
        assert_eq!(m.own(HRTF), Some(format!("{home}/x.sofa")));
        m.set_key(HRTF, "a/../b.sofa".into());
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(m.own(HRTF), Some(cwd.join("b.sofa").to_string_lossy().to_string()));
        m.set_key(HRTF, String::new());
        assert_eq!(m.own(HRTF).as_deref(), Some(""), "an emptied field stays empty (and is marked)");
    }

    #[test]
    fn there_is_no_target_layout() {
        assert!(!KEYS.contains(&"target"), "the GUI shows no target layout (user, 2026-12-07)");
    }

    #[test]
    fn own_and_inherited() {
        let base = "[global]\nlatency_ms = 5\nmode = headphones\n\n[device \"dev\"]\nmode = speakers\n";
        let mut m = model(base);
        assert_eq!((m.own(MODE).as_deref(), m.inherited(MODE).as_deref()), (Some("speakers"), Some("headphones")));
        assert_eq!((m.own(LATENCY), m.inherited(LATENCY).as_deref()), (None, Some("5")));
        m.reset_key(MODE);
        assert_eq!(m.own(MODE), None);
        assert_eq!(m.effective_mode(), Some(Mode::Headphones), "falls back to [global]");
        let g = Model::load(Scope::Global, base, None);
        assert_eq!((g.own(LATENCY).as_deref(), g.inherited(LATENCY)), (Some("5"), None));
        assert_eq!(g.effective_mode(), None, "no device facts");
    }

    #[test]
    fn has_edits_and_discard() {
        let mut m = model("");
        assert!(!m.has_edits());
        m.set_level(p("FL"), -2.0);
        assert!(m.has_edits());
        m.discard();
        assert!(!m.has_edits());
        assert_eq!(m.held(), m.applied());
        assert!(m.edits(&Settings::default()).0.is_empty());
    }

    #[test]
    fn display_dist_rules() {
        let mut m = model("");
        let d = m.display_dist();
        assert_eq!((d[p("FL")], d[p("FR")], d[p("LFE")]), (2.0, 2.0, 2.0), "none set: 2 m");
        m.set_distance(p("FL"), 3.5);
        let d = m.display_dist();
        assert_eq!((d[p("FL")], d[p("FR")]), (3.5, 3.5), "unset: the farthest set");
        m.set_distance(p("FR"), 1.0);
        assert_eq!(m.display_dist()[p("LFE")], 3.5);
    }

    #[test]
    fn broken_pairs_after_moving_fl() {
        let mut m = model("");
        assert!(m.broken_pairs().is_empty());
        m.set_angle(p("FL"), 30.6, 0.0);
        assert_eq!(m.broken_pairs(), vec![(p("FL"), p("FR"))]);
        m.set_angle(p("FR"), -30.6, 0.0);
        assert!(m.broken_pairs().is_empty(), "moved mirrored");
        m.discard();
        m.set_angle(p("FL"), 30.4, 0.0);
        assert!(m.broken_pairs().is_empty(), "within 0.5 degrees");
    }

    #[test]
    fn field_errors_block() {
        let mut m = model("");
        assert!(m.field_errors().is_empty());
        m.set_key(HRTF, "/nonexistent.sofa".into());
        m.set_key(VIRTUAL, "SL,XX".into());
        m.set_key(LATENCY, "500".into());
        let keys: Vec<usize> = m.field_errors().iter().map(|e| e.0).collect();
        assert_eq!(keys, vec![VIRTUAL, LATENCY, HRTF]);
        m.set_key(VIRTUAL, "SL,SR".into());
        m.set_key(LATENCY, "400".into());
        m.reset_key(HRTF);
        assert!(m.field_errors().is_empty());
    }

    #[test]
    fn lfe_gain_has_the_plugins_range() {
        let mut m = model("");
        for (v, ok) in [("-40", true), ("20", true), ("-3.5", true), ("20.5", false), ("-41", false), ("inf", false), ("x", false)] {
            m.set_key(LFE_GAIN, v.into());
            assert_eq!(m.field_errors().is_empty(), ok, "lfe_gain_db = {v}: {:?}", m.field_errors());
        }
    }
}
