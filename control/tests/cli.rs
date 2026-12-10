//! The command in-process, with private files and a stand-in for PipeWire.
//! Ported from tests/check_cli.py, plus the settle, object and status paths.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use spatial_audio::apply::{MSG_NOTHING, MSG_REACTIVATE, MSG_UNREACHABLE};
use spatial_audio::cli::{Io, Live, USAGE, run};
use spatial_audio::config::{Config, Mode, position_index};
use spatial_audio::pw::ObjValues;
use spatial_audio::state::Paths;

struct Files {
    root: PathBuf,
    paths: Paths,
}

impl Files {
    fn new(name: &str) -> Files {
        let root = std::env::temp_dir().join(format!("sa-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("run/spatial-audio")).unwrap();
        let paths = Paths { settings: root.join("settings.ini"), active: root.join("active"), status_dir: root.join("run/spatial-audio") };
        Files { root, paths }
    }
    fn write(&self, p: &Path, text: &str) {
        std::fs::write(p, text).unwrap();
    }
    fn settings(&self) -> String {
        std::fs::read_to_string(&self.paths.settings).unwrap_or_default()
    }
    fn status(&self, label: &str, text: &str) {
        self.write(&self.paths.status_dir.join(format!("{label}.status")), text);
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[derive(Default)]
struct Stub {
    running: Option<u8>,
    poke_ok: bool,
    pokes: Vec<String>,
    /// Run on every poke of spatial-audio.changed (e.g. the script bumping the serial).
    on_change: Option<Box<dyn FnMut()>>,
    wait_panics: bool,
    /// Run on every wait (e.g. the plugins writing their status meanwhile).
    on_wait: Option<Box<dyn FnMut()>>,
    waits: usize,
    objects: Option<(u32, ObjValues)>,
    sent: Rc<RefCell<Vec<Vec<(usize, [f32; 7])>>>>,
}

impl Live for Stub {
    fn running_plugins(&mut self) -> Option<u8> {
        self.running
    }
    fn poke(&mut self, key: &str) -> bool {
        self.pokes.push(key.to_string());
        if key == "spatial-audio.changed"
            && let Some(f) = &mut self.on_change
        {
            f();
        }
        self.poke_ok
    }
    fn wait(&mut self, _timeout: Duration) -> u8 {
        assert!(!self.wait_panics, "the command waited");
        self.waits += 1;
        if let Some(f) = &mut self.on_wait {
            f();
        }
        std::thread::sleep(Duration::from_millis(1));
        0
    }
    fn objects(&mut self) -> Option<(u32, ObjValues)> {
        self.objects
    }
    fn set_objects(&mut self, changes: &[(usize, [f32; 7])]) -> Result<(), String> {
        self.sent.borrow_mut().push(changes.to_vec());
        Ok(())
    }
}

/// (exit code, stdout, stderr)
fn cmd(f: &Files, live: &mut Stub, args: &str) -> (i32, String, String) {
    cmd_in(f, live, args, "")
}

/// `cmd` with `input` on standard input.
fn cmd_in(f: &Files, live: &mut Stub, args: &str, input: &str) -> (i32, String, String) {
    let args: Vec<String> = args.split_whitespace().map(str::to_string).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let mut inp = input.as_bytes();
    let code = run(&args, &f.paths, live, &mut Io { out: &mut out, err: &mut err, inp: &mut inp });
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

/// A stub with nothing to poke (as the Python tests stubbed apply_change).
fn quiet() -> Stub {
    Stub { poke_ok: false, wait_panics: true, ..Stub::default() }
}

#[test]
fn global_is_refused_for_distance_and_level() {
    let f = Files::new("global");
    for c in ["distance FL:2 --global", "level FL:-2 --global"] {
        let (code, _, err) = cmd(&f, &mut quiet(), c);
        assert_eq!(code, 1, "{c}");
        assert!(err.contains("is set per device only (no --global)"), "{err}");
    }
    assert!(!f.paths.settings.exists(), "refused before anything was written");
}

#[test]
fn distance_and_level_lists_like_check_cli() {
    let f = Files::new("lists");
    f.write(&f.paths.settings, "[global]\ndistances = FC:9\n\n[device \"dev\"]\ndistances = FL:2, FR:abc\n");
    let (code, out, _) = cmd(&f, &mut quiet(), "distance SL:1.8 --device dev");
    assert_eq!(code, 0);
    assert!(out.contains("dropped unreadable item FR:abc"), "{out}");
    assert!(f.settings().contains("distances = FL:2, SL:1.8"), "{}", f.settings());
    cmd(&f, &mut quiet(), "level sl:-3 --device dev");
    cmd(&f, &mut quiet(), "distance FL:2.5 --device dev");
    let s = f.settings();
    assert!(s.contains("levels = SL:-3") && s.contains("distances = FL:2.5, SL:1.8"), "{s}");
    let (_, a, _) = cmd(&f, &mut quiet(), "distance --device dev");
    let (_, b, _) = cmd(&f, &mut quiet(), "distance standard --device dev");
    let (_, c, _) = cmd(&f, &mut quiet(), "distance --device dev");
    assert_eq!(a + &b.lines().next().unwrap().to_string() + "\n" + &c, "dev: distance FL:2.5, SL:1.8\ndev: distance standard\ndev: distance standard\n");
    assert!(f.settings().starts_with("[global]\ndistances = FC:9\n"), "[global] untouched");
    // A device without a list of its own starts from nothing, not from a [global] value.
    cmd(&f, &mut quiet(), "distance SL:1.8 --device other");
    assert!(f.settings().contains("[device \"other\"]\ndistances = SL:1.8"), "{}", f.settings());
    let before = f.settings();
    let (code, _, err) = cmd(&f, &mut quiet(), "distance FL:0.1 --device dev");
    assert_eq!((code, err.as_str()), (1, "distance: 'FL:0.1' must be a number 0.2 or more\n"));
    assert_eq!(f.settings(), before, "a refused value writes nothing");
}

#[test]
fn crossover_merges_like_distance() {
    let f = Files::new("xover");
    f.write(&f.paths.settings, "[device \"dev\"]\ncrossover = FL:80, FR:abc, SL:300\n");
    let (code, out, _) = cmd(&f, &mut quiet(), "crossover SR:100 --device dev");
    assert_eq!(code, 0);
    assert!(out.contains("dropped unreadable item FR:abc"), "{out}");
    // A value out of range stays as written: the plugin clamps it (SL:300 plays at 250).
    assert!(f.settings().contains("crossover = FL:80, SL:300, SR:100"), "{}", f.settings());
    let (_, shown, _) = cmd(&f, &mut quiet(), "crossover --device dev");
    assert_eq!(shown, "dev: crossover FL:80, SL:300, SR:100\n");
    let c = plugin(&f, "dev");
    assert_eq!((c.crossover[0], c.crossover[1]), (Some(80.0), None), "what the plugin reads");
}

#[test]
fn crossover_standard_clears_the_list() {
    let f = Files::new("xover-standard");
    f.write(&f.paths.settings, "[global]\nmode = speakers\n\n[device \"dev\"]\ncrossover = FL:80, FR:80\n");
    let (code, out, _) = cmd(&f, &mut quiet(), "crossover standard --device dev");
    assert_eq!((code, out.lines().next()), (0, Some("dev: crossover standard")));
    assert!(!f.settings().contains("crossover = FL"), "{}", f.settings());
    let (_, shown, _) = cmd(&f, &mut quiet(), "crossover --device dev");
    assert_eq!(shown, "dev: crossover standard\n");
    assert_eq!(plugin(&f, "dev").crossover[0], None);
}

#[test]
fn crossover_out_of_range_is_refused_with_status_1() {
    let f = Files::new("xover-range");
    for (arg, msg) in [
        ("FL:300", "crossover: 'FL:300' must be a number from 40 to 250\n"),
        ("FL:20", "crossover: 'FL:20' must be a number from 40 to 250\n"),
        ("FL:nan", "crossover: 'FL:nan' must be a number from 40 to 250\n"),
        ("LFE:80", "crossover: 'LFE:80': LFE-type positions play the bass and take no crossover\n"),
    ] {
        let (code, _, err) = cmd(&f, &mut quiet(), &format!("crossover {arg} --device dev"));
        assert_eq!((code, err.as_str()), (1, msg), "{arg}");
    }
    let (code, _, err) = cmd(&f, &mut quiet(), "crossover FL:80 --global");
    assert_eq!(code, 1);
    assert!(err.contains("is set per device only (no --global)"), "{err}");
    assert!(!f.paths.settings.exists(), "refused before anything was written");
}

/// What the plugin reads from the settings file for device `dev`.
fn plugin(f: &Files, dev: &str) -> Config {
    Config::from_text(&format!("[spatial-audio-active]\nserial=1\ndevice={dev}\npositions=FL,FR\ntype=speakers\n"), &f.settings())
}

#[test]
fn a_list_split_over_lines_is_merged_as_the_plugin_reads_it() {
    // The plugin adds a device's distances up over every line and section;
    // the command sets FR in that list and writes it as one line.
    let f = Files::new("split-list");
    f.write(&f.paths.settings, "[device \"dev\"]\ndistances = FL:2\ndistances = FR:3\n\n[device  \"dev\"]\ndistances = SL:2.5\n");
    let (code, out, _) = cmd(&f, &mut quiet(), "distance FR:4 --device dev");
    assert_eq!((code, out.lines().next()), (0, Some("dev: distance FL:2, FR:4, SL:2.5")));
    let c = plugin(&f, "dev");
    let sl = position_index("SL").unwrap();
    assert_eq!((c.distances[0], c.distances[1], c.distances[sl]), (Some(2.0), Some(4.0), Some(2.5)), "{}", f.settings());
    assert_eq!(cmd(&f, &mut quiet(), "distance --device dev").1, "dev: distance FL:2, FR:4, SL:2.5\n");
    cmd(&f, &mut quiet(), "distance standard --device dev");
    assert!(plugin(&f, "dev").distances.iter().all(Option::is_none), "{}", f.settings());
}

#[test]
fn distance_commands_at_once_keep_every_speaker() {
    // Each command reads the list and writes it back with its speaker set:
    // one at a time, so none writes back a list without another's speaker.
    let f = Files::new("at-once");
    let names = ["FL", "FR", "FC", "SL", "SR", "RL", "RR", "TFL", "TFR", "TRL", "TRR", "RC"];
    for round in 0..10 {
        let _ = std::fs::remove_file(&f.paths.settings);
        std::thread::scope(|s| {
            for n in names {
                let f = &f;
                s.spawn(move || {
                    let (code, _, err) = cmd(f, &mut quiet(), &format!("distance {n}:2 --device dev"));
                    assert_eq!(code, 0, "{err}");
                });
            }
        });
        let c = plugin(&f, "dev");
        for n in names {
            assert_eq!(c.distances[position_index(n).unwrap()], Some(2.0), "round {round}, {n}: {}", f.settings());
        }
    }
}

#[test]
fn a_repeated_key_is_set_where_the_plugin_reads_it() {
    let f = Files::new("repeated-key");
    f.write(&f.paths.settings, "[device \"dev\"]\nmode = speakers\nmode = headphones\n\n[device  \"dev\"]\nmode = speakers\n");
    let (code, _, _) = cmd(&f, &mut quiet(), "mode passthrough --device dev");
    assert_eq!(code, 0);
    assert_eq!(plugin(&f, "dev").mode, Mode::Passthrough, "{}", f.settings());
    assert_eq!(cmd(&f, &mut quiet(), "mode --device dev").1, "dev: mode passthrough\n");
}

#[test]
fn poke_unreachable_prints_the_note_and_does_not_wait() {
    let f = Files::new("unreachable");
    let (code, out, err) = cmd(&f, &mut quiet(), "mode headphones --device dev");
    assert_eq!((code, err.as_str()), (0, ""));
    assert_eq!(out, format!("dev: mode headphones\n{MSG_UNREACHABLE}\n"));
}

#[test]
fn settle_error_exits_1_after_reactivation() {
    let f = Files::new("settle");
    f.write(&f.paths.active, "[spatial-audio-active]\nserial=5\ndevice=dev\n");
    let active = f.paths.active.clone();
    let status_dir = f.paths.status_dir.clone();
    let mut live = Stub {
        running: Some(0b011),
        poke_ok: true,
        on_change: Some(Box::new(move || {
            std::fs::write(&active, "[spatial-audio-active]\nserial=6\ndevice=dev\n").unwrap();
            std::fs::write(status_dir.join("master.status"), "plugin=master\nserial=6\nerror=filter too long\n").unwrap();
            std::fs::write(status_dir.join("master_decoder.status"), "plugin=master_decoder\nserial=6\nlatency_samples=188\nreported_latency=48\n").unwrap();
        })),
        ..Stub::default()
    };
    let (code, out, err) = cmd(&f, &mut live, "distance FL:2 --device dev");
    assert_eq!(code, 1);
    assert_eq!(out, format!("dev: distance FL:2\n{MSG_REACTIVATE}\n"));
    assert_eq!(err, "error: master: filter too long\n");
    assert_eq!(live.pokes, ["spatial-audio.changed", "spatial-audio.reactivate"]);
}

#[test]
fn settle_success_waits_for_the_serial() {
    // The script bumps the serial and the plugin reports it only after the
    // poke, while the command waits: it must wait for them, then succeed.
    let f = Files::new("success");
    f.write(&f.paths.active, "serial=5\ndevice=dev\n");
    f.status("master", "serial=5\n");
    let (active, status_dir) = (f.paths.active.clone(), f.paths.status_dir.clone());
    let mut live = Stub {
        running: Some(0b001),
        poke_ok: true,
        on_wait: Some(Box::new(move || {
            std::fs::write(&active, "serial=6\ndevice=dev\n").unwrap();
            std::fs::write(status_dir.join("master.status"), "serial=6\nlatency_samples=44\nreported_latency=44\n").unwrap();
        })),
        ..Stub::default()
    };
    let (code, out, err) = cmd(&f, &mut live, "latency 3");
    assert_eq!((code, out.as_str(), err.as_str()), (0, "dev: latency 3 ms\n", ""));
    assert_eq!(live.waits, 1, "waited until the plugin reported the new serial, then stopped");
    assert_eq!(live.pokes, ["spatial-audio.changed"], "no re-activation: the latency is unchanged");
}

#[test]
fn nothing_playing_message() {
    let f = Files::new("nothing");
    f.write(&f.paths.active, "serial=5\ndevice=dev\n");
    let mut live = Stub { running: Some(0), poke_ok: true, wait_panics: true, ..Stub::default() };
    let (code, out, _) = cmd(&f, &mut live, "level FR:-2");
    assert_eq!((code, out), (0, format!("dev: level FR:-2\n{MSG_NOTHING}\n")));
}

#[test]
fn help_is_the_docstring() {
    let f = Files::new("help");
    for a in ["", "-h", "--help"] {
        let (code, out, _) = cmd(&f, &mut quiet(), a);
        assert_eq!((code, out.clone()), (0, format!("{USAGE}\n")), "{a:?}");
    }
    assert!(USAGE.starts_with("spatial-audio: settings of the PipeWire Master (Linux Spatial Audio).\n"));
    assert!(USAGE.ends_with("(spatial-audio status)."));
    let (code, _, err) = cmd(&f, &mut quiet(), "bogus");
    assert_eq!((code, err.as_str()), (1, "unknown command 'bogus'; see spatial-audio --help\n"));
}

#[test]
fn there_is_no_target_command() {
    let f = Files::new("notarget");
    let (code, _, err) = cmd(&f, &mut quiet(), "target 7.1.4 --device dev");
    assert_eq!((code, err.as_str()), (1, "unknown command 'target'; see spatial-audio --help\n"));
    assert!(!USAGE.contains("target"), "the help has no target layout");
    assert!(!f.paths.settings.exists());
}

#[test]
fn object_shows_and_sets() {
    let f = Files::new("object");
    let mut values: ObjValues = [[0.0; 7]; 64];
    values[2] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0];
    let mut live = Stub { objects: Some((52, values)), ..Stub::default() };
    let (code, out, _) = cmd(&f, &mut live, "object 3");
    assert_eq!((code, out.as_str()), (0, "object 3: x 0 y 0 z 0 m, gain 1, ramp 0 ms, distance off, commit 3\n"));
    let (code, out, _) = cmd(&f, &mut live, "object 3 1 2 -1 --gain 0.5");
    assert_eq!((code, out.as_str()), (0, "object 3: x 1 y 2 z -1 m, gain 0.5, ramp 0 ms, distance off\n"));
    assert_eq!(*live.sent.borrow(), vec![vec![(2usize, [1.0f32, 2.0, -1.0, 0.5, 0.0, 0.0, 4.0])]]);
    let (code, _, err) = cmd(&f, &mut live, "object 65");
    assert_eq!((code, err.as_str()), (1, "object number must be 1-64\n"));
    let (code, _, err) = cmd(&f, &mut live, "object 3 1 2");
    assert_eq!((code, err.as_str()), (1, "position needs X Y Z (metres)\n"));
    let (code, _, err) = cmd(&f, &mut quiet(), "object 3");
    assert_eq!((code, err.as_str()), (1, "no master_objects node: is the v2 PipeWire config (with Master Objects) installed?\n"));
}

#[test]
fn object_commit_always_changes_and_is_finite() {
    // From 2^24 up one more is the same f32, and a Commit an app left NaN or
    // infinite stays so: the plugin would apply neither (it counts a
    // non-finite Commit as unchanged).
    let f = Files::new("commit");
    for cur in [16_777_216.0f32, 3.0e38, f32::MAX, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values: ObjValues = [[0.0; 7]; 64];
        values[0][6] = cur;
        let mut live = Stub { objects: Some((52, values)), ..Stub::default() };
        assert_eq!(cmd(&f, &mut live, "object 1 1 0 0").0, 0);
        let sent = live.sent.borrow()[0][0].1[6];
        assert!(sent.is_finite() && sent != cur, "{cur} -> {sent}");
    }
}

#[test]
fn angles_shows_what_global_still_sets() {
    // The plugin takes [global]'s angles for the positions the device's own
    // list leaves out: shown with the device's, also after "standard".
    let f = Files::new("angles-global");
    f.write(&f.paths.settings, "[global]\nangles = FR:-20, SL:100\n\n[device \"dev\"]\nangles = FL:25, SL:110\nangles = FC:5\n");
    assert_eq!(cmd(&f, &mut quiet(), "angles --device dev").1, "dev: angles FL:25, SL:110, FC:5 (and FR:-20 from [global])\n");
    let (code, out, _) = cmd(&f, &mut quiet(), "angles standard --device dev");
    assert_eq!((code, out.lines().next()), (0, Some("dev: angles standard (and FR:-20, SL:100 from [global])")));
    let c = plugin(&f, "dev");
    let (fr, sl) = (position_index("FR").unwrap(), position_index("SL").unwrap());
    assert_eq!((c.angles[fr].0, c.angles[sl].0), (-20.0, 100.0), "what the plugin uses");
    let (_, out, _) = cmd(&f, &mut quiet(), "angles FL:20 --device dev");
    assert_eq!(out.lines().next(), Some("dev: angles FL:20 (and FR:-20, SL:100 from [global])"));
    assert_eq!(cmd(&f, &mut quiet(), "angles --global").1, "global: angles FR:-20, SL:100\n");
    assert_eq!(cmd(&f, &mut quiet(), "angles --device other").1, "other: angles standard (and FR:-20, SL:100 from [global])\n");
    f.write(&f.paths.settings, "[device \"dev\"]\nangles = FL:25\n");
    assert_eq!(cmd(&f, &mut quiet(), "angles --device dev").1, "dev: angles FL:25\n", "nothing from [global]: as before");
}

/// The command itself, with private files and no PipeWire to reach.
fn binary(f: &Files) -> std::process::Command {
    let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_spatial-audio"));
    c.env("SPATIAL_AUDIO_SETTINGS", &f.paths.settings)
        .env("SPATIAL_AUDIO_CONFIG", &f.paths.active)
        .env("XDG_RUNTIME_DIR", f.root.join("run"))
        .env("PIPEWIRE_RUNTIME_DIR", f.root.join("run"))
        .env("PIPEWIRE_REMOTE", "no-such-daemon");
    c
}

#[test]
fn an_argument_that_is_not_utf8_is_refused_with_status_1() {
    use std::os::unix::ffi::OsStrExt;
    let f = Files::new("not-utf8");
    let out = binary(&f).args(["mode", "--device"]).arg(std::ffi::OsStr::from_bytes(b"caf\xe9")).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert_eq!(err, "argument \"caf\\xE9\" is not valid UTF-8\n");
    assert!(!f.paths.settings.exists());
}

#[test]
fn hrtf_refuses_a_path_that_is_not_utf8() {
    // Run from a directory whose name is not UTF-8, the file's absolute path
    // is not UTF-8 either: settings.ini, which the plugin reads as UTF-8,
    // cannot name it.
    use std::os::unix::ffi::OsStrExt;
    let f = Files::new("hrtf-not-utf8");
    let dir = f.root.join(std::ffi::OsStr::from_bytes(b"caf\xe9"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("x.sofa"), "").unwrap();
    let out = binary(&f).current_dir(&dir).args(["hrtf", "x.sofa", "--device", "dev"]).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.ends_with("x.sofa\" is not valid UTF-8, and settings.ini is UTF-8 text\n"), "{err}");
    assert!(!f.paths.settings.exists(), "nothing written");
}

fn curve_file(f: &Files, kind: &str, name: &str) -> PathBuf {
    f.root.join("eq").join("dev").join(kind).join(format!("{name}.txt"))
}

#[test]
fn eq_sets_the_type_and_the_toggle() {
    let f = Files::new("eq-type");
    let (code, out, _) = cmd(&f, &mut quiet(), "eq parametric --device dev");
    assert_eq!((code, out.lines().next()), (0, Some("dev: eq parametric")));
    cmd(&f, &mut quiet(), "eq --all on --device dev");
    let s = f.settings();
    assert!(s.contains("eq = parametric") && s.contains("eq_all = on"), "{s}");
    assert_eq!(plugin(&f, "dev").eq, Some(spatial_audio::eq::Kind::Parametric));
    let (_, shown, _) = cmd(&f, &mut quiet(), "eq --device dev");
    assert!(shown.starts_with("dev: eq parametric, all channels on"), "{shown}");
    cmd(&f, &mut quiet(), "eq off --all off --device dev");
    let s = f.settings();
    assert!(!s.contains("eq =") && !s.contains("eq_all"), "{s}");
    let (code, _, err) = cmd(&f, &mut quiet(), "eq loud --device dev");
    assert_eq!((code, err.as_str()), (1, "eq: 'loud' is not off, graphic or parametric\n"));
    let (code, _, err) = cmd(&f, &mut quiet(), "eq graphic --global");
    assert_eq!(code, 1);
    assert!(err.contains("per device only"), "{err}");
}

#[test]
fn eq_curve_writes_reads_and_removes() {
    let f = Files::new("eq-curve");
    cmd(&f, &mut quiet(), "eq parametric --device dev");
    // Words: one line, the device's active type.
    let (code, out, _) = cmd(&f, &mut quiet(), "eq-curve FL --device dev Filter: ON PK Fc 100 Hz Gain 3 dB Q 1");
    assert_eq!((code, out.lines().next()), (0, Some("dev: eq-curve FL parametric: 1 filter")));
    assert_eq!(std::fs::read_to_string(curve_file(&f, "parametric", "FL")).unwrap(), "Filter: ON PK Fc 100 Hz Gain 3 dB Q 1\n");
    // A paste on standard input, kept as written.
    let paste = "Preamp: -2 dB\nFilter 1: ON LSC Fc 105 Hz Gain 2 dB Q 0.7\nFilter 2: ON PK Fc 900 Hz Gain -1 dB Q 1.4\n";
    let (code, out, _) = cmd_in(&f, &mut quiet(), "eq-curve sl - --device dev", paste);
    assert_eq!(code, 0);
    assert!(out.contains("warning: Preamp -2 dB is not applied") && out.contains("dev: eq-curve SL parametric: 2 filters"), "{out}");
    assert_eq!(std::fs::read_to_string(curve_file(&f, "parametric", "SL")).unwrap(), paste);
    // A file, as a GraphicEQ for all channels.
    let g = f.root.join("g.txt");
    f.write(&g, "GraphicEQ: 20 1; 20000 -1\n");
    let (code, out, _) = cmd(&f, &mut quiet(), &format!("eq-curve all --graphic --file {} --device dev", g.display()));
    assert_eq!((code, out.lines().next()), (0, Some("dev: eq-curve all graphic: 2 points")));
    assert_eq!(std::fs::read_to_string(curve_file(&f, "graphic", "all")).unwrap(), "GraphicEQ: 20 1; 20000 -1\n");
    // Shown as written.
    let (_, shown, _) = cmd(&f, &mut quiet(), "eq-curve SL --device dev");
    assert_eq!(shown, format!("dev: eq-curve SL parametric:\n{paste}"));
    // Removed.
    cmd(&f, &mut quiet(), "eq-curve SL standard --device dev");
    assert!(!curve_file(&f, "parametric", "SL").exists());
    let (_, shown, _) = cmd(&f, &mut quiet(), "eq-curve SL --device dev");
    assert_eq!(shown, "dev: eq-curve SL parametric: none\n");
}

#[test]
fn a_curve_with_nothing_playable_is_refused_with_status_1() {
    let f = Files::new("eq-refused");
    let (code, out, err) = cmd(&f, &mut quiet(), "eq-curve FL --parametric --device dev GraphicEQ: 20 1; 20000 1");
    assert_eq!(code, 1);
    assert!(out.contains("warning: ignored (a GraphicEQ line in a ParametricEQ curve)"), "{out}");
    assert_eq!(err, "eq-curve: nothing in it plays as a parametric curve\n");
    assert!(!curve_file(&f, "parametric", "FL").exists(), "nothing written");
    let (code, _, err) = cmd(&f, &mut quiet(), "eq-curve XX --parametric --device dev Filter: ON PK Fc 1 Hz Gain 1 dB Q 1");
    assert_eq!(code, 1);
    assert!(err.contains("unknown position"), "{err}");
    let (code, _, err) = cmd(&f, &mut quiet(), "eq-curve FL --device dev Filter: ON PK Fc 100 Hz Gain 3 dB Q 1");
    assert_eq!(code, 1, "no type set and none given");
    assert!(err.contains("--graphic or --parametric"), "{err}");
}

#[test]
fn status_shows_every_warning() {
    let f = Files::new("status-warnings");
    f.write(&f.paths.active, "[spatial-audio-active]\ndevice=dev\npositions=FL,FR\nserial=3\ntype=speakers\n");
    let st = "plugin=master\nserial=3\nmode=passthrough\nrendering=x\noutputs=FL,FR\nlatency_samples=0\n";
    f.status("master", &format!("{st}eq=parametric FR\nwarning=eq FL: nothing in it plays\nwarning=eq FR: Preamp -6 dB is not applied (the EQ plays as written)\nwarning=latency_ms: clamped\n"));
    let (_, out, _) = cmd(&f, &mut quiet(), "status");
    for w in ["eq FL: nothing in it plays", "eq FR: Preamp -6 dB is not applied", "latency_ms: clamped"] {
        assert!(out.contains(&format!("  warning: {w}")), "{w}:\n{out}");
    }
}

#[test]
fn eq_curve_takes_one_channel() {
    let f = Files::new("eq-one");
    let (code, _, err) = cmd(&f, &mut quiet(), "eq-curve FL,FR --parametric --device dev Filter: ON PK Fc 100 Hz Gain 3 dB Q 1");
    assert_eq!(code, 1);
    assert!(err.contains("one channel"), "{err}");
    assert!(!curve_file(&f, "parametric", "FL").exists(), "nothing written");
}

#[test]
fn eq_shows_the_toggle_as_the_plugin_reads_it() {
    let f = Files::new("eq-toggle");
    f.write(&f.paths.settings, "[device \"dev\"]\neq = parametric\neq_all = On\n");
    let (_, out, _) = cmd(&f, &mut quiet(), "eq --device dev");
    assert!(out.starts_with("dev: eq parametric, all channels on"), "{out}");
}

#[test]
fn status_shows_the_eq_line() {
    let f = Files::new("status-eq");
    f.write(&f.paths.active, "[spatial-audio-active]\ndevice=dev\npositions=FL,FR\nserial=3\ntype=speakers\n");
    let st = "plugin=master\nserial=3\nmode=passthrough\nrendering=x\noutputs=FL,FR\nlatency_samples=0\n";
    f.status("master", &format!("{st}eq=parametric FL\n"));
    let (_, out, _) = cmd(&f, &mut quiet(), "status");
    assert!(out.contains("  latency:   0 samples (PipeWire last read -)\n  eq:        parametric FL\n"), "{out}");
}

#[test]
fn status_shows_bass_management() {
    let f = Files::new("status-bass");
    f.write(&f.paths.active, "[spatial-audio-active]\ndevice=dev\npositions=FL,FR,LFE\nserial=3\ntype=speakers\n");
    let st = "plugin=master\nserial=3\nmode=passthrough\nrendering=x\noutputs=FL,FR,LFE\nlatency_samples=0\n";
    f.status("master", &format!("{st}bass=FL,FR -> LFE (80 Hz)\n"));
    let (code, out, _) = cmd(&f, &mut quiet(), "status");
    assert_eq!(code, 0);
    assert!(out.contains("  latency:   0 samples (PipeWire last read -)\n  bass:      FL,FR -> LFE (80 Hz)\n"), "{out}");
    f.status("master", st);
    assert!(!cmd(&f, &mut quiet(), "status").1.contains("bass:"));
}

#[test]
fn status_shows_replaced_non_finite_values() {
    let f = Files::new("status-nonfinite");
    f.write(&f.paths.active, "[spatial-audio-active]\ndevice=dev\npositions=FL,FR\nserial=3\ntype=speakers\n");
    let st = "plugin=master\nserial=3\nmode=speakers\nrendering=x\noutputs=FL,FR\nlatency_samples=0\n";
    f.status("master", &format!("{st}nonfinite_replaced=6\nwarning=w\n"));
    let (code, out, _) = cmd(&f, &mut quiet(), "status");
    assert_eq!(code, 0);
    assert!(out.contains("  outputs:   FL,FR\n  latency:   0 samples (PipeWire last read -)\n  replaced:  6 non-finite samples or values (NaN, inf)\n  warning: w\n"), "{out}");
    f.status("master", st);
    assert!(!cmd(&f, &mut quiet(), "status").1.contains("replaced:"));
}

#[test]
fn status_prints_like_python() {
    let f = Files::new("status");
    f.write(&f.paths.active, "[spatial-audio-active]\nallowed_rates=44100,48000\nclock_rate=48000\ndevice=dev\nmin_quantum=32\npositions=FL,FR\nserial=58\ntype=speakers\n");
    f.write(&f.paths.settings, "[device \"dev\"]\nmode = headphones\n");
    f.status("master", "plugin=master\nserial=58\ndevice=dev\npositions=FL,FR\nmode=speakers\nrendering=speakers: virtual SL,SR on FL/FR (549 taps, 1.0 ms modelling delay, ZeroLatency)\noutputs=FL,FR\nlatency_samples=44\nreported_latency=44\nheadroom_db=-1.67\nimaginary=-180:0,0:90,0:-90\nhrtf_tables=memory\nspeaker_correction=FL:+2.92ms:-3.5dB\nwarning=unknown setting \"x\"\n");
    f.status("master_decoder", "plugin=master_decoder\nserial=58\nmode=speakers\nrendering=x\noutputs=FL,FR\nlatency_samples=48\nsh_cached_rates=48000\nsh_prebuild_rates=96000\nerror=filter too long\n");
    // The Python command's output on the same files.
    let want = "device:    dev\nchannels:  FL,FR\ndetected:  speakers\nmode:      headphones (setting)\nserial:    58\n\nmaster: serial 58, mode speakers, rendering speakers: virtual SL,SR on FL/FR (549 taps, 1.0 ms modelling delay, ZeroLatency)\n  outputs:   FL,FR\n  latency:   44 samples (PipeWire last read 44)\n  imaginary: -180:0,0:90,0:-90\n  tables:    memory (where the HRTF tables came from: memory, disk cache, or built)\n  correction: FL:+2.92ms:-3.5dB\n  warning: unknown setting \"x\"\n\nmaster_decoder: serial 58, mode speakers, rendering x\n  outputs:   FL,FR\n  latency:   48 samples (PipeWire last read -)\n  prebuilt:  48000 Hz, building 96000\n  error: filter too long\n";
    assert_eq!(cmd(&f, &mut quiet(), "status"), (0, want.to_string(), String::new()));
    std::fs::remove_file(&f.paths.active).unwrap();
    for l in ["master", "master_decoder"] {
        std::fs::remove_file(f.paths.status_dir.join(format!("{l}.status"))).unwrap();
    }
    let want = format!("no active device yet ({} missing): is the v2 WirePlumber script running?\n", f.paths.active.display());
    assert_eq!(cmd(&f, &mut quiet(), "status").1, want);
}
