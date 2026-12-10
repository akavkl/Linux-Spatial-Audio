//! The `spatial-audio` command: the Python command's commands, flags, help
//! text, messages and exit codes, on the shared library.

use std::ffi::OsString;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use crate::apply::{MSG_NOTHING, MSG_REACTIVATE, MSG_TIMEOUT, MSG_UNREACHABLE, Outcome, Settle, TIMEOUT};
use crate::fmt::{g, repr};
use crate::eq::Kind;
use crate::ini::{Edit, Settings, section_name, update, write_beside, write_edits};
use crate::lists::{angle_item, merge_items, number, parse_items, position_list};
use crate::positions::{IS_LFE, NAMES};
use crate::pw::{OBJ_CONTROLS, ObjValues, Session, next_commit};
use crate::state::{Kv, PLUGINS, Paths, read_statuses};
use crate::watch::Watcher;

/// The help text: the Python command's docstring, verbatim.
pub const USAGE: &str = r#"spatial-audio: settings of the PipeWire Master (Linux Spatial Audio).

Settings live in ~/.config/spatial-audio/settings.ini (a [global] section and
[device "<node.name>"] sections, which override [global]); the file can also be
edited by hand. After a change this command pokes the "spatial-audio"
metadata, so the WirePlumber script applies it at once; hand edits apply
within about a second.

usage:
  spatial-audio status
  spatial-audio mode [MODE] [--device NAME | --global]
      MODE: auto | headphones | speakers | passthrough
  spatial-audio latency [MS] [--device NAME | --global]
      Added latency for the filter modes (headphones, virtual speakers);
      0 = none (default). Pass-through is never delayed.
  spatial-audio hrtf [FILE.sofa] [--device NAME | --global]
      The HRTF set (default /usr/share/libmysofa/default.sofa).
  spatial-audio angles [NAME:AZ[:EL],...] [--device NAME | --global]
      Where the device's speakers are (degrees; azimuth positive to the left),
      e.g. FL:25,FR:-25 for a soundbar's real spread; also places virtual
      speakers. "standard" clears the overrides.
  spatial-audio virtual [auto | none | NAME,...] [--device NAME | --global]
      Speakers mode: which directions become virtual speakers (auto: the
      Master's positions the device's speakers can't cover).
  spatial-audio distance [NAME:M,... | standard] [--device NAME]
      Speakers mode: each speaker's distance from the listener in metres
      (0.2 or more), e.g. FL:2.4,FR:2.6,LFE:3.1. Closer speakers are delayed
      and turned down, so every speaker arrives as the farthest one does.
      Sets the speakers named and keeps the others; "standard" clears the
      list. Per device only (no --global).
  spatial-audio level [NAME:DB,... | standard] [--device NAME]
      Speakers mode: a level trim per speaker in dB, from 0 to -20, e.g.
      SL:-3. Sets the speakers named and keeps the others; "standard" clears
      the list. Per device only (no --global).
  spatial-audio crossover [NAME:HZ,... | standard] [--device NAME]
      Bass management (pass-through and speakers mode): the crossover of each
      small speaker in Hz, from 40 to 250 (at most 120 with virtual
      speakers), e.g. FL:80,FR:80. Below it, what the speaker would play goes
      to the LFE outputs (without one, to the speakers without a crossover).
      Sets the speakers named and keeps the others; "standard" clears the
      list. Per device only (no --global).
  spatial-audio eq [off | graphic | parametric] [--all on|off] [--device NAME]
      Per-speaker EQ: which type plays on the device (off: none), and --all
      on for one curve on every channel. Per device only (no --global).
  spatial-audio eq-curve (NAME | all) [--graphic | --parametric]
                         [--file PATH | - | TEXT... | standard] [--device NAME]
      A channel's curve (or the all-channels one) of a type (default: the
      device's), in EqualizerAPO / AutoEQ text, kept as written: from a file,
      from standard input (-, a paste) or as words (one line), e.g.
      "GraphicEQ: 20 2; 150 2; 400 -3" or "Filter 1: ON PK Fc 100 Hz Gain -3
      dB Q 2". Lines that are not curve lines are ignored with a warning, and
      Preamp is not applied; a curve with nothing that plays is refused.
      "standard" removes it; without a value: show it.
  Without a value: show the setting. Default device: the one the Master
  plays into now.
  spatial-audio object N [X Y Z] [--gain G] [--ramp MS] [--distance on|off]
      Master Objects, object N (1-64): position in metres, listener-relative
      (x right, y up, z back: Windows' convention), gain (linear), how long
      the move takes (ms), distance effects (level, air absorption, travel
      time and Doppler). Applied together (its Commit is bumped last).
      Without values: show the object's controls.

After a change that alters a plugin's latency, PipeWire only reads it when the
plugin is activated again: the command then asks the WirePlumber script to
re-activate the Master (a short gap in the sound).

If a running plugin rejects a change (speaker distances that differ by more
than it can delay at the current sample rate, for example), the command prints
the plugin's error and exits with status 1; the plugin keeps rendering as
before. When nothing is playing the command says so: the plugins check the
setting when playback starts. A plugin that starts with rejected speaker
distances or levels renders without them and keeps the error in its status
(spatial-audio status)."#;

const MODES: [&str; 4] = ["auto", "headphones", "speakers", "passthrough"];
const DEFAULT_HRTF: &str = "/usr/share/libmysofa/default.sofa";
const MIN_DISTANCE_M: f64 = crate::config::MIN_DISTANCE_M;
const MIN_LEVEL_DB: f64 = crate::config::MIN_LEVEL_DB;
const CROSSOVER_RANGE: (f64, f64) = crate::config::CROSSOVER_RANGE;

/// What the command needs from PipeWire and the files, behind a trait so the
/// tests can stand in for it.
pub trait Live {
    /// The running plugins as a bitmask over `state::PLUGINS`; `None` when
    /// PipeWire cannot be asked.
    fn running_plugins(&mut self) -> Option<u8>;
    /// Sets a key of the `spatial-audio` metadata; false when that failed.
    fn poke(&mut self, key: &str) -> bool;
    /// Waits for a watched file to change or `timeout` (the changed bits, or 0).
    fn wait(&mut self, timeout: Duration) -> u8;
    fn objects(&mut self) -> Option<(u32, ObjValues)>;
    fn set_objects(&mut self, changes: &[(usize, [f32; 7])]) -> Result<(), String>;
}

pub struct Io<'a> {
    pub out: &'a mut dyn Write,
    pub err: &'a mut dyn Write,
    /// Standard input (`eq-curve NAME -`: a pasted curve).
    pub inp: &'a mut dyn std::io::Read,
}

/// PipeWire and inotify for real: connected on first use (a failed connection
/// is not retried), the file watcher created before the first poke so no
/// status write after it can be missed.
pub struct RealLive {
    paths: Paths,
    session: Option<Session>,
    tried: bool,
    watcher: Option<Watcher>,
}

impl RealLive {
    pub fn new(paths: &Paths) -> RealLive {
        RealLive { paths: paths.clone(), session: None, tried: false, watcher: None }
    }

    fn session(&mut self) -> Option<&Session> {
        if !self.tried {
            self.tried = true;
            self.session = Session::connect().ok();
        }
        self.session.as_ref()
    }
}

impl Live for RealLive {
    fn running_plugins(&mut self) -> Option<u8> {
        self.session().map(|s| s.graph().master_running)
    }

    fn poke(&mut self, key: &str) -> bool {
        if self.watcher.is_none() {
            self.watcher = Watcher::new(&self.paths).ok();
        }
        self.session().is_some_and(|s| s.poke(key))
    }

    fn wait(&mut self, timeout: Duration) -> u8 {
        let watcher = self.watcher.as_mut();
        match (self.session.as_ref(), watcher) {
            (Some(s), Some(w)) => s.wait(w, timeout),
            _ => {
                std::thread::sleep(timeout.min(Duration::from_millis(100)));
                0
            }
        }
    }

    fn objects(&mut self) -> Option<(u32, ObjValues)> {
        self.session().and_then(|s| s.graph().objects)
    }

    fn set_objects(&mut self, changes: &[(usize, [f32; 7])]) -> Result<(), String> {
        self.session().ok_or("PipeWire is not reachable")?.set_objects(changes)
    }
}

/// A command's early end: the message for stderr, exit status 1 (Python's
/// `sys.exit(msg)`).
type Res = Result<i32, String>;

struct Cmd<'a, 'b> {
    paths: &'a Paths,
    live: &'a mut dyn Live,
    io: &'a mut Io<'b>,
}

/// Exactly what `spatial-audio status` prints.
pub fn status_text(paths: &Paths, settings: &Settings) -> String {
    let mut out = String::new();
    let a = Kv::read(&paths.active);
    let get = |kv: &Kv, k: &str, d: &str| kv.get(k).unwrap_or(d).to_string();
    if a.is_empty() {
        out += &format!("no active device yet ({} missing): is the v2 WirePlumber script running?\n", paths.active.display());
    } else {
        out += &format!("device:    {}\n", get(&a, "device", "?"));
        out += &format!("channels:  {}\n", get(&a, "positions", "?"));
        out += &format!("detected:  {}\n", get(&a, "type", "?"));
        out += &format!("mode:      {} (setting)\n", settings.setting(a.get("device"), "mode").unwrap_or("auto"));
        out += &format!("serial:    {}\n", get(&a, "serial", "?"));
    }
    for (i, label) in PLUGINS.iter().enumerate() {
        let st = Kv::read(&paths.status(i));
        if st.is_empty() {
            continue;
        }
        let none = |k: &str| st.get(k).unwrap_or("None").to_string();
        out += &format!("\n{label}: serial {}, mode {}, rendering {}\n", none("serial"), none("mode"), none("rendering"));
        out += &format!("  outputs:   {}\n", get(&st, "outputs", ""));
        out += &format!("  latency:   {} samples (PipeWire last read {})\n", get(&st, "latency_samples", "?"), get(&st, "reported_latency", "-"));
        if let Some(v) = st.get("imaginary").filter(|v| !v.is_empty()) {
            out += &format!("  imaginary: {v}\n");
        }
        if let Some(v) = st.get("hrtf_tables").filter(|v| !v.is_empty()) {
            out += &format!("  tables:    {v} (where the HRTF tables came from: memory, disk cache, or built)\n");
        }
        if let Some(v) = st.get("speaker_correction").filter(|v| !v.is_empty()) {
            out += &format!("  correction: {v}\n");
        }
        if let Some(v) = st.get("bass").filter(|v| !v.is_empty()) {
            out += &format!("  bass:      {v}\n");
        }
        if let Some(v) = st.get("eq").filter(|v| !v.is_empty()) {
            out += &format!("  eq:        {v}\n");
        }
        if let Some(cached) = st.get("sh_cached_rates") {
            let todo = st.get("sh_prebuild_rates").unwrap_or("");
            let building = if todo.is_empty() { String::new() } else { format!(", building {todo}") };
            out += &format!("  prebuilt:  {} Hz{building}\n", if cached.is_empty() { "none" } else { cached });
        }
        if let Some(v) = st.get("nonfinite_replaced") {
            out += &format!("  replaced:  {v} non-finite samples or values (NaN, inf)\n");
        }
        for k in ["warning", "error"] {
            for v in st.all(k) {
                out += &format!("  {k}: {v}\n");
            }
        }
    }
    out
}

/// Python's `os.path.abspath(os.path.expanduser(p))`: a leading `~` becomes
/// `$HOME`, a relative path is joined to the current directory, `.` and `..`
/// are removed lexically.
pub fn abspath(p: &str) -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_default();
    let expanded = if p == "~" {
        PathBuf::from(&home)
    } else if let Some(rest) = p.strip_prefix("~/") {
        Path::new(&home).join(rest)
    } else {
        PathBuf::from(p)
    };
    let joined = if expanded.is_absolute() { expanded } else { std::env::current_dir().unwrap_or_default().join(expanded) };
    let mut out = PathBuf::from("/");
    for c in joined.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(x) => out.push(x),
            _ => {}
        }
    }
    out
}

impl Cmd<'_, '_> {
    fn say(&mut self, line: &str) {
        let _ = writeln!(self.io.out, "{line}");
    }

    fn settings(&self) -> Settings {
        Settings::read(&self.paths.settings)
    }

    fn active_device(&self) -> Option<String> {
        Kv::read(&self.paths.active).get("device").filter(|d| !d.is_empty()).map(str::to_string)
    }

    fn write(&self, dev: Option<&str>, key: &str, value: &str) -> Result<(), String> {
        let e = Edit::Set { device: dev.map(str::to_string), key: key.into(), value: value.into() };
        write_edits(&self.paths.settings, &[e]).map_err(|e| format!("cannot write {}: {e}", self.paths.settings.display()))
    }

    /// `--global` (the first one) or `--device NAME`, else the active device.
    fn target_device(&self, mut args: Vec<String>) -> Result<(Option<String>, Vec<String>), String> {
        if let Some(i) = args.iter().position(|a| a == "--global") {
            args.remove(i);
            return Ok((None, args));
        }
        if let Some(i) = args.iter().position(|a| a == "--device") {
            let dev = args.get(i + 1).cloned().ok_or("--device needs a NAME")?;
            args.drain(i..i + 2);
            return Ok((Some(dev), args));
        }
        match self.active_device() {
            Some(d) => Ok((Some(d), args)),
            None => Err("no active device known; use --device NAME or --global".into()),
        }
    }

    /// Pokes the script, then waits for the running plugins (Python's
    /// `apply_change` and `settle`).
    fn apply_change(&mut self) -> i32 {
        let before = Kv::read(&self.paths.active).serial();
        if !self.live.poke("spatial-audio.changed") {
            self.say(MSG_UNREACHABLE);
            return 0;
        }
        let settle = Settle::new(before, self.live.running_plugins());
        let start = Instant::now();
        loop {
            let outcome = settle.step(Kv::read(&self.paths.active).serial(), &read_statuses(self.paths), start.elapsed());
            match outcome {
                Outcome::Wait => {
                    self.live.wait(TIMEOUT.saturating_sub(start.elapsed()));
                }
                Outcome::NothingPlaying => {
                    self.say(MSG_NOTHING);
                    return 0;
                }
                Outcome::TimedOut => {
                    self.say(MSG_TIMEOUT);
                    return 0;
                }
                Outcome::Done { reactivate, errors } => {
                    if reactivate {
                        self.say(MSG_REACTIVATE);
                        self.live.poke("spatial-audio.reactivate");
                    }
                    for e in &errors {
                        let _ = writeln!(self.io.err, "error: {e}");
                    }
                    return if errors.is_empty() { 0 } else { 1 };
                }
            }
        }
    }

    fn status(&mut self) -> Res {
        let text = status_text(self.paths, &self.settings());
        let _ = write!(self.io.out, "{text}");
        Ok(0)
    }

    fn mode(&mut self, args: Vec<String>) -> Res {
        let (dev, args) = self.target_device(args)?;
        let who = shown(&dev);
        if args.is_empty() {
            let v = self.settings().setting(dev.as_deref(), "mode").unwrap_or("auto").to_string();
            self.say(&format!("{who}: mode {v}"));
            return Ok(0);
        }
        let mode = &args[0];
        if !MODES.contains(&mode.as_str()) {
            return Err(format!("mode must be one of: {}", MODES.join(", ")));
        }
        self.write(dev.as_deref(), "mode", mode)?;
        self.say(&format!("{who}: mode {mode}"));
        Ok(self.apply_change())
    }

    fn latency(&mut self, args: Vec<String>) -> Res {
        let (dev, args) = self.target_device(args)?;
        let who = shown(&dev);
        if args.is_empty() {
            let v = self.settings().setting(dev.as_deref(), "latency_ms").unwrap_or("0").to_string();
            self.say(&format!("{who}: latency {v} ms"));
            return Ok(0);
        }
        let ms = number(&args[0]).ok_or("latency must be a number of milliseconds")?;
        if !(0.0..=400.0).contains(&ms) {
            return Err("latency must be between 0 and 400 ms".into());
        }
        self.write(dev.as_deref(), "latency_ms", &g(ms))?;
        self.say(&format!("{who}: latency {} ms", g(ms)));
        Ok(self.apply_change())
    }

    fn hrtf(&mut self, args: Vec<String>) -> Res {
        let (dev, args) = self.target_device(args)?;
        let who = shown(&dev);
        if args.is_empty() {
            let v = self.settings().setting(dev.as_deref(), "hrtf").unwrap_or(DEFAULT_HRTF).to_string();
            self.say(&format!("{who}: hrtf {v}"));
            return Ok(0);
        }
        let path = abspath(&args[0]);
        if !path.is_file() {
            return Err(format!("no such file: {}", path.display()));
        }
        // The plugin reads settings.ini as UTF-8: a path that is not cannot be written there.
        let path = path.to_str().ok_or_else(|| format!("{path:?} is not valid UTF-8, and settings.ini is UTF-8 text"))?.to_string();
        self.write(dev.as_deref(), "hrtf", &path)?;
        self.say(&format!("{who}: hrtf {path}"));
        Ok(self.apply_change())
    }

    /// The scope's own `angles` list; for a device, also the `[global]` items
    /// the plugin takes with it (`from_global`).
    fn angles(&mut self, args: Vec<String>) -> Res {
        let (dev, args) = self.target_device(args)?;
        let who = shown(&dev);
        if args.is_empty() {
            let s = self.settings();
            let own = s.list(&section_name(dev.as_deref()), "angles");
            let v = if own.is_empty() { "standard" } else { own.as_str() };
            self.say(&format!("{who}: angles {v}{}", from_global(&s, dev.as_deref())));
            return Ok(0);
        }
        if args[0] == "standard" {
            self.write(dev.as_deref(), "angles", "")?;
            self.say(&format!("{who}: angles standard{}", from_global(&self.settings(), dev.as_deref())));
            return Ok(self.apply_change());
        }
        let mut items = Vec::new();
        for item in args.join(" ").split(',') {
            let parts: Vec<&str> = item.split(':').map(str::trim).collect();
            if parts[0].is_empty() {
                continue;
            }
            if !(2..=3).contains(&parts.len()) {
                return Err(format!("angles: expected NAME:AZ[:EL], got {}", repr(item.trim())));
            }
            let name = NAMES[position_list(parts[0])?[0]];
            let nums: Vec<f64> = parts[1..].iter().map(|x| number(x)).collect::<Option<_>>().ok_or_else(|| format!("angles: {} is not a number", repr(item.trim())))?;
            if !(-180.0..=360.0).contains(&nums[0]) || (nums.len() > 1 && !(-90.0..=90.0).contains(&nums[1])) {
                return Err(format!("angles: {} out of range", repr(item.trim())));
            }
            items.push(std::iter::once(name.to_string()).chain(nums.iter().map(|x| g(*x))).collect::<Vec<_>>().join(":"));
        }
        let value = items.join(", ");
        self.write(dev.as_deref(), "angles", &value)?;
        self.say(&format!("{who}: angles {value}{}", from_global(&self.settings(), dev.as_deref())));
        Ok(self.apply_change())
    }

    /// `virtual` and `target`: a keyword (`allowed`) or a position list.
    fn list_setting(&mut self, args: Vec<String>, key: &str, default: &str, allowed: &[&str]) -> Res {
        let (dev, args) = self.target_device(args)?;
        let who = shown(&dev);
        if args.is_empty() {
            let v = self.settings().setting(dev.as_deref(), key).unwrap_or(default).to_string();
            self.say(&format!("{who}: {key} {v}"));
            return Ok(0);
        }
        let mut value = args.join(" ").trim().to_string();
        if !allowed.contains(&value.as_str()) {
            value = position_list(&value)?.iter().map(|&i| NAMES[i]).collect::<Vec<_>>().join(",");
        }
        self.write(dev.as_deref(), key, &value)?;
        self.say(&format!("{who}: {key} {value}"));
        Ok(self.apply_change())
    }

    /// The device a per-device command acts on (`--device NAME`, else the
    /// active one; `--global` refused), and the other arguments.
    fn device_only(&self, args: Vec<String>, what: &str) -> Result<(String, Vec<String>), String> {
        if args.iter().any(|a| a == "--global") {
            return Err(format!("{what} is set per device only (no --global)"));
        }
        if !args.iter().any(|a| a == "--device") && self.active_device().is_none() {
            return Err("no active device known; use --device NAME".into());
        }
        let (dev, args) = self.target_device(args)?;
        Ok((dev.unwrap_or_default(), args))
    }

    /// The device's `eq` type as the plugin reads it.
    fn eq_type(&self, dev: &str) -> Option<Kind> {
        match self.settings().get(&section_name(Some(dev)), "eq").map(|v| v.trim().to_ascii_lowercase()) {
            Some(v) if v == "graphic" => Some(Kind::Graphic),
            Some(v) if v == "parametric" => Some(Kind::Parametric),
            _ => None,
        }
    }

    /// `eq [off | graphic | parametric] [--all on|off]`.
    fn eq(&mut self, args: Vec<String>) -> Res {
        let (dev, mut args) = self.device_only(args, "eq")?;
        let mut all = None;
        if let Some(i) = args.iter().position(|a| a == "--all") {
            all = Some(match args.get(i + 1).map(String::as_str) {
                Some("on") => true,
                Some("off") => false,
                _ => return Err("--all on|off".into()),
            });
            args.drain(i..(i + 2).min(args.len()));
        }
        let kind = match args.first().map(String::as_str) {
            None => None,
            Some("off") => Some(None),
            Some("graphic") => Some(Some(Kind::Graphic)),
            Some("parametric") => Some(Some(Kind::Parametric)),
            Some(x) => return Err(format!("eq: {} is not off, graphic or parametric", repr(x))),
        };
        if args.len() > 1 {
            return Err("usage: spatial-audio eq [off | graphic | parametric] [--all on|off] [--device NAME]".into());
        }
        let section = section_name(Some(&dev));
        if kind.is_none() && all.is_none() {
            let s = self.settings();
            let curves = |k: Kind| -> String {
                let names: Vec<&str> = NAMES
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| crate::config::eq_file_in(&self.paths.settings, &dev, k, Some(*i)).exists())
                    .map(|(_, n)| *n)
                    .chain(crate::config::eq_file_in(&self.paths.settings, &dev, k, None).exists().then_some("all"))
                    .collect();
                if names.is_empty() { "none".into() } else { names.join(",") }
            };
            let t = self.eq_type(&dev).map_or("off", |k| k.name());
            let a = if s.get(&section, "eq_all").is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "on" | "true" | "yes" | "1")) { "on" } else { "off" };
            self.say(&format!("{dev}: eq {t}, all channels {a}; curves: parametric {}, graphic {}", curves(Kind::Parametric), curves(Kind::Graphic)));
            return Ok(0);
        }
        let mut edits = Vec::new();
        let device = Some(dev.clone());
        match kind {
            Some(None) => edits.push(Edit::Remove { device: device.clone(), key: "eq".into() }),
            Some(Some(k)) => edits.push(Edit::Set { device: device.clone(), key: "eq".into(), value: k.name().into() }),
            None => {}
        }
        match all {
            Some(true) => edits.push(Edit::Set { device: device.clone(), key: "eq_all".into(), value: "on".into() }),
            Some(false) => edits.push(Edit::Remove { device, key: "eq_all".into() }),
            None => {}
        }
        write_edits(&self.paths.settings, &edits).map_err(|e| format!("cannot write {}: {e}", self.paths.settings.display()))?;
        let t = self.eq_type(&dev).map_or("off", |k| k.name());
        self.say(&format!("{dev}: eq {t}"));
        Ok(self.apply_change())
    }

    /// `eq-curve (NAME | all) [--graphic | --parametric] [--file PATH | - | TEXT... | standard]`.
    fn eq_curve(&mut self, args: Vec<String>) -> Res {
        let usage = "usage: spatial-audio eq-curve (NAME | all) [--graphic | --parametric] [--file PATH | - | TEXT... | standard] [--device NAME]";
        let (dev, mut args) = self.device_only(args, "eq-curve")?;
        let mut kind = None;
        for (flag, k) in [("--graphic", Kind::Graphic), ("--parametric", Kind::Parametric)] {
            if let Some(i) = args.iter().position(|a| a == flag) {
                args.remove(i);
                kind = Some(k);
            }
        }
        let mut file = None;
        if let Some(i) = args.iter().position(|a| a == "--file") {
            file = Some(args.get(i + 1).cloned().ok_or("--file needs a PATH")?);
            args.drain(i..i + 2);
        }
        if args.is_empty() {
            return Err(usage.into());
        }
        let name = args.remove(0);
        let pos = if name.eq_ignore_ascii_case("all") {
            None
        } else {
            match position_list(&name)?.as_slice() {
                [i] => Some(*i),
                _ => return Err("eq-curve: one channel per call (a position name, or all)".into()),
            }
        };
        let label = pos.map_or("all", |i| NAMES[i]);
        let kind = kind.or_else(|| self.eq_type(&dev)).ok_or("eq-curve: say --graphic or --parametric (the device has no `eq` type)")?;
        let path = crate::config::eq_file_in(&self.paths.settings, &dev, kind, pos);
        let text = match (file, args.as_slice()) {
            (Some(p), []) => Some(String::from_utf8_lossy(&std::fs::read(&p).map_err(|e| format!("cannot read {p}: {e}"))?).into_owned()),
            (None, [x]) if x == "-" => {
                let mut b = Vec::new();
                self.io.inp.read_to_end(&mut b).map_err(|e| format!("cannot read standard input: {e}"))?;
                Some(String::from_utf8_lossy(&b).into_owned())
            }
            (None, [x]) if x == "standard" => None,
            (None, []) => {
                let shown = std::fs::read(&path).ok().map(|b| String::from_utf8_lossy(&b).into_owned());
                match shown {
                    Some(t) => {
                        let _ = write!(self.io.out, "{dev}: eq-curve {label} {}:\n{t}", kind.name());
                    }
                    None => self.say(&format!("{dev}: eq-curve {label} {}: none", kind.name())),
                }
                return Ok(0);
            }
            (None, words) => Some(words.join(" ") + "\n"),
            _ => return Err(usage.into()),
        };
        let what = match &text {
            Some(t) => {
                let c = crate::eq::parse(kind, t);
                for w in &c.warnings {
                    self.say(&format!("warning: {w}"));
                }
                if c.is_empty() {
                    return Err(format!("eq-curve: nothing in it plays as a {} curve", kind.name()));
                }
                match kind {
                    Kind::Graphic => format!("{} point{}", c.points.len(), if c.points.len() == 1 { "" } else { "s" }),
                    Kind::Parametric => format!("{} filter{}", c.filters.len(), if c.filters.len() == 1 { "" } else { "s" }),
                }
            }
            None => "standard".into(),
        };
        write_beside(&self.paths.settings, &path, text.as_deref().map(str::as_bytes)).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        self.say(&format!("{dev}: eq-curve {label} {}: {what}", kind.name()));
        Ok(self.apply_change())
    }

    /// `distance` and `level`: a per-device NAME:VALUE list; the speakers
    /// named are set, the others kept.
    fn items(&mut self, args: Vec<String>, key: &str, what: &str, lo: f64, hi: f64) -> Res {
        if args.iter().any(|a| a == "--global") {
            return Err(format!("{what} is set per device only (no --global)"));
        }
        if !args.iter().any(|a| a == "--device") && self.active_device().is_none() {
            return Err("no active device known; use --device NAME".into());
        }
        let (dev, args) = self.target_device(args)?;
        let dev = dev.unwrap_or_default();
        if args.is_empty() {
            let current = self.settings().device_items(&dev, key);
            let v = if current.is_empty() { "standard" } else { current.as_str() };
            self.say(&format!("{dev}: {what} {v}"));
            return Ok(0);
        }
        if args[0] == "standard" {
            self.write(Some(&dev), key, "")?;
            self.say(&format!("{dev}: {what} standard"));
            return Ok(self.apply_change());
        }
        let new: Vec<(usize, Option<f64>)> = parse_items(&args.join(" "), what, lo, hi)?.into_iter().map(|(i, v)| (i, Some(v))).collect();
        // Crossovers: the subs play the bass, they are not high-passed. The
        // plugin clamps a crossover out of range (an out-of-range distance or
        // level it ignores), so the items already there keep any finite value.
        let keep = if key == "crossover" {
            // `parse_items` gave one entry per item, in order.
            if let Some(k) = new.iter().position(|(i, _)| IS_LFE[*i]) {
                let joined = args.join(" ");
                let item = joined.split(',').map(str::trim).filter(|x| !x.is_empty()).nth(k).unwrap_or_default();
                return Err(format!("crossover: {}: LFE-type positions play the bass and take no crossover", repr(item)));
            }
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (lo, hi)
        };
        // Merged into the list as it is when written (`update`: one writer at a time).
        let (value, dropped) = update(&self.paths.settings, |s| {
            let (value, dropped) = merge_items(&s.device_items(&dev, key), &new, keep.0, keep.1);
            (vec![Edit::Set { device: Some(dev.clone()), key: key.into(), value: value.clone() }], (value, dropped))
        })
        .map_err(|e| format!("cannot write {}: {e}", self.paths.settings.display()))?;
        for item in dropped {
            self.say(&format!("dropped unreadable item {item}"));
        }
        self.say(&format!("{dev}: {what} {value}"));
        Ok(self.apply_change())
    }

    fn object(&mut self, args: Vec<String>) -> Res {
        if args.is_empty() {
            return Err("usage: spatial-audio object N [X Y Z] [--gain G] [--ramp MS] [--distance on|off]".into());
        }
        let n: usize = args[0].trim().parse().map_err(|_| "object number must be 1-64")?;
        if !(1..=64).contains(&n) {
            return Err("object number must be 1-64".into());
        }
        let mut rest: Vec<String> = args[1..].to_vec();
        let mut take = |flag: &str| -> Result<Option<String>, String> {
            match rest.iter().position(|a| a == flag) {
                None => Ok(None),
                Some(i) if i + 1 >= rest.len() => Err(format!("{flag} needs a value")),
                Some(i) => Ok(Some(rest.drain(i..i + 2).nth(1).expect("value"))),
            }
        };
        let gain = take("--gain")?.map(|v| number(&v).ok_or("--gain needs a number")).transpose()?;
        let ramp = take("--ramp")?.map(|v| number(&v).ok_or("--ramp needs a number")).transpose()?;
        let distance = match take("--distance")?.as_deref() {
            None => None,
            Some("on") => Some(1.0),
            Some("off") => Some(0.0),
            Some(_) => return Err("--distance on|off".into()),
        };
        let Some((_, values)) = self.live.objects() else {
            return Err("no master_objects node: is the v2 PipeWire config (with Master Objects) installed?".into());
        };
        let mut cur: [f64; 7] = std::array::from_fn(|c| values[n - 1][c] as f64);
        let onoff = |d: f64| if d >= 0.5 { "on" } else { "off" };
        if rest.is_empty() && gain.is_none() && ramp.is_none() && distance.is_none() {
            self.say(&format!(
                "object {n}: x {} y {} z {} m, gain {}, ramp {} ms, distance {}, commit {}",
                g(cur[0]), g(cur[1]), g(cur[2]), g(cur[3]), g(cur[4]), onoff(cur[5]), cur[6].trunc() as i64
            ));
            return Ok(0);
        }
        if !rest.is_empty() {
            if rest.len() != 3 {
                return Err("position needs X Y Z (metres)".into());
            }
            for (c, v) in rest.iter().enumerate() {
                cur[c] = number(v).ok_or("X Y Z must be numbers")?;
            }
        }
        if let Some(v) = gain {
            cur[3] = v;
        }
        if let Some(v) = ramp {
            cur[4] = v;
        }
        if let Some(v) = distance {
            cur[5] = v;
        }
        let mut sent: [f32; 7] = std::array::from_fn(|c| cur[c] as f32);
        sent[6] = next_commit(values[n - 1][6]);
        debug_assert_eq!(OBJ_CONTROLS.len(), 7);
        self.live.set_objects(&[(n - 1, sent)]).map_err(|e| format!("pw-cli failed: {e}"))?;
        self.say(&format!(
            "object {n}: x {} y {} z {} m, gain {}, ramp {} ms, distance {}",
            g(cur[0]), g(cur[1]), g(cur[2]), g(cur[3]), g(cur[4]), onoff(cur[5])
        ));
        Ok(0)
    }
}

/// `dev or "global"` in the Python messages.
fn shown(dev: &Option<String>) -> &str {
    dev.as_deref().filter(|d| !d.is_empty()).unwrap_or("global")
}

/// For a device, " (and ITEMS from [global])": the `[global]` angles items
/// for the positions the device's own list leaves out, which the plugin
/// takes for it; "" when there are none, and for `[global]` itself.
fn from_global(s: &Settings, device: Option<&str>) -> String {
    let Some(d) = device else { return String::new() };
    let own = s.device_items(d, "angles").split(',').filter_map(angle_item).fold(0u64, |m, i| m | 1 << i);
    let global = s.list("global", "angles");
    let left: Vec<&str> = global.split(',').map(str::trim).filter(|item| angle_item(item).is_some_and(|i| own >> i & 1 == 0)).collect();
    if left.is_empty() { String::new() } else { format!(" (and {} from [global])", left.join(", ")) }
}

/// The command line as text: an argument that is not UTF-8 is refused
/// (settings.ini, where values go, is UTF-8 text).
pub fn utf8_args(args: impl IntoIterator<Item = OsString>) -> Result<Vec<String>, String> {
    args.into_iter().map(|a| a.into_string().map_err(|a| format!("argument {a:?} is not valid UTF-8"))).collect()
}

/// Runs the command line `args` (without the program name); the exit code.
pub fn run(args: &[String], paths: &Paths, live: &mut dyn Live, io: &mut Io) -> i32 {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        let _ = writeln!(io.out, "{USAGE}");
        return 0;
    }
    let rest = args[1..].to_vec();
    let mut c = Cmd { paths, live, io };
    let res = match args[0].as_str() {
        "status" => c.status(),
        "mode" => c.mode(rest),
        "latency" => c.latency(rest),
        "hrtf" => c.hrtf(rest),
        "angles" => c.angles(rest),
        "virtual" => c.list_setting(rest, "virtual", "auto", &["auto", "none"]),
        "distance" => c.items(rest, "distances", "distance", MIN_DISTANCE_M, f64::INFINITY),
        "level" => c.items(rest, "levels", "level", MIN_LEVEL_DB, 0.0),
        "crossover" => c.items(rest, "crossover", "crossover", CROSSOVER_RANGE.0, CROSSOVER_RANGE.1),
        "eq" => c.eq(rest),
        "eq-curve" => c.eq_curve(rest),
        "object" => c.object(rest),
        other => Err(format!("unknown command {}; see spatial-audio --help", repr(other))),
    };
    match res {
        Ok(code) => code,
        Err(msg) => {
            let _ = writeln!(c.io.err, "{msg}");
            1
        }
    }
}
