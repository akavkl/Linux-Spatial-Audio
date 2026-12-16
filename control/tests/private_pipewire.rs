//! The PipeWire side against a private PipeWire daemon (its own socket,
//! runtime and config directories; a dummy driver and null sinks, no real
//! device).
//!
//! `against_a_private_daemon`: the command's PipeWire code, in this process.
//! Skipped when the `pipewire` binary is missing. It sets the PipeWire
//! environment variables, which are process-wide, so it is the only test here
//! that uses PipeWire in this process.
//!
//! `the_script_and_generated_config_in_a_private_session`: generate.py's
//! install into a temporary HOME, then the PipeWire config it writes and the
//! WirePlumber script it installs, in a private PipeWire and WirePlumber. Only
//! child processes, each given an environment of its own (nothing of the
//! user's session), so it runs beside the other. Needs a built plugin:
//! `SPATIAL_AUDIO_TEST_PLUGIN=<built .so>`; skipped without it.
//!
//! `installs_keep_the_configuration_unless_clean`: generate.py's dirty and
//! clean installs into a temporary HOME, with stand-ins for everything built.
//! `stages_run_from_one_on_or_alone`: its `--from` and `--only`, the same way.
//! In all three, the `systemctl` generate.py restarts the services with is a
//! stand-in that logs its calls.

use std::collections::{HashMap, HashSet};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pipewire as pw;
use pw::spa as libspa;
use libspa::pod::{Object, Property, PropertyFlags, Value};
use spatial_audio::pw::{Cmd, Graph, Session, Shared, serve};
use spatial_audio::state::Paths;
use spatial_audio::watch::STATUS;

struct Daemon {
    dir: PathBuf,
    child: Option<Child>,
}

impl Daemon {
    fn start(&mut self) {
        let conf = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/private-pipewire.conf");
        let child = Command::new("pipewire")
            .arg("-c")
            .arg(conf)
            .env("PIPEWIRE_RUNTIME_DIR", self.dir.join("run"))
            .env("PIPEWIRE_CONFIG_DIR", self.dir.join("conf"))
            .env("XDG_CONFIG_HOME", self.dir.join("xdg"))
            .env_remove("PIPEWIRE_REMOTE")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("pipewire starts");
        self.child = Some(child);
        let sock = self.dir.join("run/private-0");
        let start = Instant::now();
        while !sock.exists() {
            assert!(start.elapsed() < Duration::from_secs(5), "the private daemon's socket appears");
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = std::fs::remove_file(self.dir.join("run/private-0"));
        let _ = std::fs::remove_file(self.dir.join("run/private-0.lock"));
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn wait_until(what: &str, secs: u64, mut f: impl FnMut() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(start.elapsed() < Duration::from_secs(secs), "{what} within {secs} s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn test_sink(g: &Graph) -> Option<&spatial_audio::pw::Sink> {
    g.sinks.iter().find(|s| s.name == "test_sink")
}

/// From a second connection: set the sink's volume (its info then changes
/// with PARAMS, without props).
fn change_volume() {
    let ml = pw::main_loop::MainLoopRc::new(None).unwrap();
    let ctx = pw::context::ContextRc::new(&ml, None).unwrap();
    let core = ctx.connect_rc(None).unwrap();
    let reg = core.get_registry_rc().unwrap();
    let node: std::rc::Rc<std::cell::RefCell<Option<pw::node::Node>>> = Default::default();
    let (n2, r2) = (node.clone(), reg.downgrade());
    let _l = reg
        .add_listener_local()
        .global(move |g| {
            if g.props.and_then(|p| p.get("node.name")) == Some("test_sink")
                && let Some(r) = r2.upgrade()
            {
                *n2.borrow_mut() = r.bind::<pw::node::Node, _>(g).ok();
            }
        })
        .register();
    let run = |ms| {
        let w = ml.downgrade();
        let t = ml.loop_().add_timer(move |_| {
            if let Some(m) = w.upgrade() {
                m.quit();
            }
        });
        t.update_timer(Some(Duration::from_millis(ms)), None);
        ml.run();
    };
    run(300);
    let value = Value::Object(Object {
        type_: libspa::sys::SPA_TYPE_OBJECT_Props,
        id: libspa::sys::SPA_PARAM_Props,
        properties: vec![Property { key: libspa::sys::SPA_PROP_volume, flags: PropertyFlags::empty(), value: Value::Float(0.5) }],
    });
    let bytes = libspa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &value).unwrap().0.into_inner();
    node.borrow().as_ref().expect("test_sink bound").set_param(libspa::param::ParamType::Props, 0, libspa::pod::Pod::from_bytes(&bytes).unwrap());
    run(300);
}

#[test]
fn against_a_private_daemon() {
    if Command::new("pipewire").arg("--version").output().is_err() {
        eprintln!("skipped: no pipewire binary");
        return;
    }
    let dir = std::env::temp_dir().join(format!("sa-private-pw-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["run", "conf", "xdg", "files/run/spatial-audio"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::fs::copy("/usr/share/pipewire/client.conf", dir.join("conf/client.conf")).unwrap();
    // SAFETY: the only test in this binary; set before any PipeWire use.
    unsafe {
        std::env::set_var("PIPEWIRE_RUNTIME_DIR", dir.join("run"));
        std::env::set_var("PIPEWIRE_REMOTE", "private-0");
        std::env::set_var("PIPEWIRE_CONFIG_DIR", dir.join("conf"));
        std::env::set_var("XDG_CONFIG_HOME", dir.join("xdg"));
    }
    let mut daemon = Daemon { dir: dir.clone(), child: None };
    daemon.start();

    // Info events without props (a volume change) keep the sink's facts.
    let s = Session::connect().expect("a session on the private daemon");
    let before = test_sink(&s.graph()).cloned().expect("test_sink listed");
    assert_eq!((before.positions.as_str(), before.device_id, before.profile_device), ("FL,FR", Some(4242), Some(1)));
    assert!(s.graph().metadata);
    change_volume();
    s.roundtrip().unwrap();
    s.roundtrip().unwrap();
    let after = test_sink(&s.graph()).cloned().expect("test_sink still listed");
    assert_eq!(after, before, "a volume change must not wipe the sink's facts");
    drop(s);

    // The GUI's service survives a PipeWire restart: reconnects, pokes, watches files.
    let paths = Paths { settings: dir.join("files/settings.ini"), active: dir.join("files/active"), status_dir: dir.join("files/run/spatial-audio") };
    let svc = serve(paths.clone(), Arc::new(|| {}));
    let shared: Arc<Mutex<Shared>> = svc.shared();
    let graph = || shared.lock().unwrap().graph.clone();
    wait_until("connected with test_sink and the metadata", 5, || {
        let g = graph();
        g.connected && g.metadata && test_sink(&g).is_some()
    });
    daemon.stop();
    wait_until("the loss of the connection noticed", 5, || !graph().connected);
    daemon.start();
    wait_until("reconnected after the restart", 8, || {
        let g = graph();
        g.connected && g.metadata && test_sink(&g).is_some()
    });
    svc.send(Cmd::Poke { id: 7 });
    wait_until("the poke acknowledged", 3, || shared.lock().unwrap().poked == Some((7, true)));
    let tmp = paths.status(0).with_extension("tmp");
    std::fs::write(&tmp, "serial=1\n").unwrap();
    std::fs::rename(&tmp, paths.status(0)).unwrap();
    wait_until("the status file seen", 3, || shared.lock().unwrap().files & STATUS != 0);

    // WirePlumber stops: the spatial-audio metadata it holds goes away. The
    // service notices, so Apply says so and a poke fails at once (no 15 s
    // wait for a script that is not there).
    destroy_metadata();
    wait_until("the metadata's removal noticed", 3, || !graph().metadata);
    svc.send(Cmd::Poke { id: 8 });
    wait_until("the poke refused", 3, || shared.lock().unwrap().poked == Some((8, false)));
}

/// From a second connection: destroy the `spatial-audio` metadata, as when
/// WirePlumber, which creates it, stops.
fn destroy_metadata() {
    let ml = pw::main_loop::MainLoopRc::new(None).unwrap();
    let ctx = pw::context::ContextRc::new(&ml, None).unwrap();
    let core = ctx.connect_rc(None).unwrap();
    let reg = core.get_registry_rc().unwrap();
    let id: std::rc::Rc<std::cell::Cell<Option<u32>>> = Default::default();
    let id2 = id.clone();
    let _l = reg
        .add_listener_local()
        .global(move |g| {
            if g.type_ == pw::types::ObjectType::Metadata && g.props.and_then(|p| p.get("metadata.name")) == Some("spatial-audio") {
                id2.set(Some(g.id));
            }
        })
        .register();
    let run = |ms| {
        let w = ml.downgrade();
        let t = ml.loop_().add_timer(move |_| {
            if let Some(m) = w.upgrade() {
                m.quit();
            }
        });
        t.update_timer(Some(Duration::from_millis(ms)), None);
        ml.run();
    };
    run(300);
    reg.destroy_global(id.get().expect("the spatial-audio metadata listed"));
    run(300);
}

// ---------------------------------------------------------------- the session

/// generate.py's own `main()`, with its two build steps swapped for built
/// files and positions.rs written to a path of the test's.
const INSTALL: &str = "\
import sys
project, so, cli, gui, positions, last = sys.argv[1:7]
sys.path.insert(0, project)
import generate as g
g.build_plugin = lambda intrinsics, target_dir=None: so
g.build_control = lambda: (cli, gui)
g.POSITIONS_RS = positions
g.LAST = {'plugin': [last + '/plugin/p.so'], 'control': [last + '/control/cli', last + '/control/gui']}
sys.argv = ['generate.py'] + sys.argv[7:]
g.main()
";

/// `INSTALL`, interrupted (as by Ctrl-C or a full disk): the first file
/// written into `pipewire.conf.d/` gets half its text, then the run stops.
const INTERRUPTED_INSTALL: &str = "\
import sys
project, so, cli, gui, positions, last = sys.argv[1:7]
sys.path.insert(0, project)
import generate as g
g.build_plugin = lambda intrinsics, target_dir=None: so
g.build_control = lambda: (cli, gui)
g.POSITIONS_RS = positions
class Interrupted(Exception):
    pass
class Half:
    def __init__(self, f):
        self.f = f
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.f.close()
    def write(self, text):
        self.f.write(text[:len(text) // 2])
        raise Interrupted('half of ' + self.f.name)
def interrupted_open(path, mode='r', *args, **kwargs):
    f = open(path, mode, *args, **kwargs)
    return Half(f) if 'w' in mode and '/pipewire.conf.d/' in str(path) else f
g.open = interrupted_open
g.LAST = {'plugin': [last + '/plugin/p.so'], 'control': [last + '/control/cli', last + '/control/gui']}
sys.argv = ['generate.py'] + sys.argv[7:]
g.main()
";

/// `INSTALL` with a build that fails.
const FAILED_BUILD: &str = "\
import sys
project, so, cli, gui, positions, last = sys.argv[1:7]
sys.path.insert(0, project)
import generate as g
def failed(intrinsics, target_dir=None):
    raise RuntimeError('the build failed')
g.build_plugin = failed
g.POSITIONS_RS = positions
g.LAST = {'plugin': [last + '/plugin/p.so'], 'control': [last + '/control/cli', last + '/control/gui']}
sys.argv = ['generate.py'] + sys.argv[7:]
g.main()
";

/// The `systemctl` generate.py finds in these tests: it logs its arguments,
/// and whether the PipeWire config was in place by then, to `systemctl.log`
/// beside it, and fails if a file `fail` is there.
const SYSTEMCTL: &str = r#"#!/bin/sh
here=$(dirname "$0")
[ -e "$HOME/.config/pipewire/pipewire.conf.d/60-spatial-audio.conf" ] && conf=installed || conf=missing
echo "$* ($conf)" >> "$here/systemctl.log"
[ ! -e "$here/fail" ]
"#;

/// What an install runs at its end, as `SYSTEMCTL` logs it.
const RESTART: &str = "--user daemon-reload (installed)\n\
    --user restart pipewire.service pipewire-pulse.service wireplumber.service (installed)\n";

/// The private daemon's socket name (`session-pipewire.conf`).
const REMOTE: &str = "session-0";

/// A `wpexec` script: removes sink16 and makes it again (with its own
/// dither, rectangular) on one connection at once, so PipeWire gives the new
/// node the id just freed. Its properties are `session-pipewire.conf`'s.
const RECREATE_SINK16: &str = r#"
recreate_om = ObjectManager {
  Interest { type = "node", Constraint { "node.name", "=", "sink16" } },
}
recreate_om:connect ("installed", function (om)
  local old = om:lookup ()
  if not old then
    print ("no sink16")
    Core.quit ()
    return
  end
  old:request_destroy ()
  sink16 = Node ("adapter", {
    ["factory.name"] = "support.null-audio-sink",
    ["node.name"] = "sink16",
    ["node.description"] = "Sink S16",
    ["media.class"] = "Audio/Sink",
    ["priority.session"] = "100",
    ["audio.format"] = "S16",
    ["audio.position"] = "[ FL FR ]",
    ["dither.method"] = "rectangular",
    ["object.linger"] = "true",
  })
  sink16:activate (Feature.Proxy.BOUND, function (n, e)
    if e then print ("cannot make sink16: " .. tostring (e)) end
    Core.quit ()
  end)
end)
recreate_om:activate ()
"#;

/// v1's files, which generate.py removes (its `V1_FILES`, under HOME).
const V1_FILES: [&str; 3] = [
    ".config/pipewire/pipewire.conf.d/60-master-ambisonics.conf",
    ".local/share/wireplumber/scripts/master-ambisonics.lua",
    ".config/wireplumber/wireplumber.conf.d/60-master-ambisonics.conf",
];

/// The plugin sinks and their Serial controls.
const SERIAL_CONTROLS: [(&str, &str); 3] =
    [("master_position", "master:Serial"), ("master_ambisonics", "dec:Serial"), ("master_objects", "obj:Serial")];

/// A temporary HOME and runtime dir, and the processes started in them.
struct PrivateSession {
    dir: PathBuf,
    children: Vec<Child>,
}

impl PrivateSession {
    fn home(&self) -> PathBuf {
        self.dir.join("home")
    }

    fn run_dir(&self) -> PathBuf {
        self.dir.join("run")
    }

    /// `program` with this session's environment only.
    fn cmd(&self, program: &str) -> Command {
        let mut c = Command::new(program);
        c.env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", self.home())
            .env("XDG_RUNTIME_DIR", self.run_dir())
            .env("PIPEWIRE_RUNTIME_DIR", self.run_dir())
            .env("PIPEWIRE_CONFIG_DIR", self.home().join(".config/pipewire"))
            .env("PIPEWIRE_REMOTE", REMOTE)
            .env("DBUS_SESSION_BUS_ADDRESS", format!("unix:path={}", self.run_dir().join("no-bus").display()))
            .stdin(Stdio::null());
        c
    }

    /// Runs `program` to its end; its standard output.
    fn out(&self, program: &str, args: &[&str]) -> String {
        let o = self.cmd(program).args(args).output().unwrap_or_else(|e| panic!("{program} runs: {e}"));
        assert!(o.status.success(), "{program} {args:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).into_owned()
    }

    /// Runs generate.py's `main()` (`INSTALL` or a variant of it) in this
    /// session's HOME with `options`: the built files are `so` and stand-ins
    /// for the command and the GUI (`built/`), `systemctl` is `SYSTEMCTL`.
    fn generate(&self, code: &str, so: &Path, options: &[&str]) -> std::process::Output {
        let (bin, built) = (self.dir.join("bin"), self.dir.join("built"));
        for d in [&bin, &built] {
            std::fs::create_dir_all(d).unwrap();
        }
        let systemctl = bin.join("systemctl");
        if !systemctl.exists() {
            std::fs::write(&systemctl, SYSTEMCTL).unwrap();
            std::fs::set_permissions(&systemctl, std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::write(built.join("spatial-audio"), "#!/bin/sh\necho the command's stand-in\n").unwrap();
            std::fs::write(built.join("spatial-audio-gui"), "#!/bin/sh\necho the GUI's stand-in\n").unwrap();
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        let path = std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path))).unwrap();
        self.cmd("python3")
            .env("PATH", path)
            // Bytecode only in the session's dir: none read from or left in the project.
            .args(["-I", "-X", &format!("pycache_prefix={}", self.dir.join("pycache").display()), "-c", code])
            .args([Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap(), so])
            .args(["spatial-audio", "spatial-audio-gui", "positions.rs"].map(|f| built.join(f)))
            .arg(self.dir.join("last"))
            .args(options)
            .output()
            .expect("python3 runs")
    }

    /// The `systemctl` calls logged since the last look.
    fn systemctl_calls(&self) -> String {
        let log = self.dir.join("bin/systemctl.log");
        let calls = std::fs::read_to_string(&log).unwrap_or_default();
        let _ = std::fs::remove_file(&log);
        calls
    }

    /// Starts `program`, its output to `log` in the session's dir; its index
    /// in `children`.
    fn spawn(&mut self, program: &str, args: &[&str], log: &str) -> usize {
        let log = std::fs::File::create(self.dir.join(log)).unwrap();
        let child = self
            .cmd(program)
            .args(args)
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap_or_else(|e| panic!("{program} starts: {e}"));
        self.children.push(child);
        self.children.len() - 1
    }

    /// Whether child `k` is still running.
    fn running(&mut self, k: usize) -> bool {
        self.children[k].try_wait().expect("the child's status").is_none()
    }

    /// Stops child `k`.
    fn stop(&mut self, k: usize) {
        let _ = self.children[k].kill();
        let _ = self.children[k].wait();
    }

    /// The script's state file.
    fn active(&self) -> HashMap<String, String> {
        keyfile(&self.home().join(".local/state/wireplumber/spatial-audio-active"))
    }

    fn serial(&self) -> u64 {
        self.active().get("serial").and_then(|v| v.parse().ok()).expect("a serial in the state file")
    }

    /// Whether the state file holds all of `want`.
    fn active_has(&self, want: &[(&str, &str)]) -> bool {
        let a = self.active();
        want.iter().all(|(k, v)| a.get(*k).map(String::as_str) == Some(*v))
    }

    /// node.name -> (id, object.serial), from `pw-cli ls Node`.
    fn nodes(&self) -> HashMap<String, (u32, String)> {
        let mut out = HashMap::new();
        let (mut id, mut serial) = (None, None);
        for l in self.out("pw-cli", &["ls", "Node"]).lines().map(str::trim) {
            if let Some(rest) = l.strip_prefix("id ") {
                id = rest.split(',').next().and_then(|v| v.parse().ok());
                serial = None;
            } else if let Some(v) = l.strip_prefix("object.serial = ") {
                serial = Some(v.trim_matches('"').to_string());
            } else if let Some(v) = l.strip_prefix("node.name = ")
                && let (Some(i), Some(s)) = (id, serial.clone())
            {
                out.insert(v.trim_matches('"').to_string(), (i, s));
            }
        }
        out
    }

    /// The value that follows `String "<key>"` in a node's Props
    /// (`pw-cli enum-params`): `Int 3` gives "3", `String "none"` gives "none".
    fn props_value(&self, node: &str, key: &str) -> Option<String> {
        let (id, _) = self.nodes().get(node).cloned()?;
        let text = self.out("pw-cli", &["enum-params", &id.to_string(), "Props"]);
        let want = format!("String \"{key}\"");
        let mut lines = text.lines().map(str::trim);
        while let Some(l) = lines.next() {
            if l == want {
                let v = lines.next()?;
                return Some(v.split_once(' ').map_or(v, |(_, x)| x).trim_matches('"').to_string());
            }
        }
        None
    }

    /// Subject id -> `target.object`, from the default metadata.
    fn targets(&self) -> HashMap<u32, String> {
        self.out("pw-metadata", &["-n", "default"])
            .lines()
            .filter_map(|l| {
                let (id, rest) = l.strip_prefix("update: id:")?.split_once(' ')?;
                let value = rest.strip_prefix("key:'target.object' value:'")?.split('\'').next()?;
                Some((id.parse().ok()?, value.to_string()))
            })
            .collect()
    }

    /// (output node, input node) of every link, from `pw-link -l`.
    fn links(&self) -> HashSet<(String, String)> {
        let node = |port: &str| port.rsplit_once(':').map_or(port, |(n, _)| n).to_string();
        let mut out = HashSet::new();
        let mut port = String::new();
        for l in self.out("pw-link", &["-l"]).lines() {
            match l.trim_start().strip_prefix("|<- ") {
                Some(from) => {
                    out.insert((node(from), node(&port)));
                }
                None if !l.trim_start().starts_with('|') => port = l.trim().to_string(),
                None => {}
            }
        }
        out
    }

    /// How many input ports `pw-link -i` lists for `node`.
    fn input_ports(&self, node: &str) -> usize {
        self.out("pw-link", &["-i"]).lines().filter(|l| l.split_once(':').is_some_and(|(n, _)| n == node)).count()
    }

    /// Waits until the three plugins' Serial controls hold `serial`.
    fn wait_serial_controls(&self, serial: u64) {
        wait_until(&format!("the Serial controls at {serial}"), 5, || {
            SERIAL_CONTROLS.iter().all(|(node, control)| {
                self.props_value(node, control).and_then(|v| v.parse::<f64>().ok()) == Some(serial as f64)
            })
        });
    }

    /// Waits until Master Ambisonics' and Master Objects' outputs target
    /// `device` and the three outputs are linked to it.
    fn wait_routed_to(&self, device: &str) {
        wait_until(&format!("the outputs routed to {device}"), 5, || {
            let (nodes, targets, links) = (self.nodes(), self.targets(), self.links());
            let Some((_, dserial)) = nodes.get(device) else { return false };
            let targeted = ["master_ambisonics.output", "master_objects.output"]
                .iter()
                .all(|o| nodes.get(*o).and_then(|(id, _)| targets.get(id)) == Some(dserial));
            let linked = ["master_position.output", "master_ambisonics.output", "master_objects.output"]
                .iter()
                .all(|o| links.contains(&(o.to_string(), device.to_string())));
            targeted && linked
        });
    }

    /// Makes `name` the default sink.
    fn set_default_sink(&self, name: &str) {
        let value = format!("{{ \"name\": \"{name}\" }}");
        self.out("pw-metadata", &["0", "default.configured.audio.sink", &value, "Spa:String:JSON"]);
    }

    /// Links (or with `unlink`, unlinks) the Master's output to `node`'s
    /// ports by hand, one per position (`input` names them: `playback` for a
    /// sink, `input` for a stream). Links made with pw-link stay after it
    /// exits, and WirePlumber leaves them alone.
    fn link_master(&self, node: &str, input: &str, positions: &[&str], unlink: bool) {
        for p in positions {
            let (from, to) = (format!("master_position.output:output_{p}"), format!("{node}:{input}_{p}"));
            let mut args = vec![from.as_str(), to.as_str()];
            if unlink {
                args.insert(0, "-d");
            }
            self.out("pw-link", &args);
        }
    }
}

impl Drop for PrivateSession {
    fn drop(&mut self) {
        for c in self.children.iter_mut().rev() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if std::thread::panicking() {
            eprintln!("the session test's files and logs are kept in {}", self.dir.display());
        } else {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// `key=value` lines (a keyfile or a plugin status file); empty when missing.
fn keyfile(path: &Path) -> HashMap<String, String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect()
}

/// A WAV file of `secs` seconds of silence (16-bit stereo, 48 kHz).
fn write_silence(path: &Path, secs: u32) {
    let (rate, channels, bytes) = (48_000u32, 2u16, 2u16);
    let frame = u32::from(channels * bytes);
    let data = rate * secs * frame;
    let mut w = Vec::with_capacity(44 + data as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&channels.to_le_bytes());
    w.extend_from_slice(&rate.to_le_bytes());
    w.extend_from_slice(&(rate * frame).to_le_bytes());
    w.extend_from_slice(&(channels * bytes).to_le_bytes());
    w.extend_from_slice(&(bytes * 8).to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    w.resize(44 + data as usize, 0);
    std::fs::write(path, w).unwrap();
}

/// Dirty and clean installs: a plain run keeps the configuration of an
/// install it finds, `--clean` resets it, and neither touches anyone else's.
#[test]
fn installs_keep_the_configuration_unless_clean() {
    let dir = std::env::temp_dir().join(format!("sa-install-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["home", "run"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    let s = PrivateSession { dir: dir.clone(), children: Vec::new() };
    let home = s.home();
    let so = dir.join("plugin.so");
    std::fs::write(&so, "the plugin's stand-in\n").unwrap();
    let put = |files: &[&str]| {
        for f in files {
            let p = home.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, format!("the user's {f}\n")).unwrap();
        }
    };
    let kept = |files: &[&str], when: &str| {
        for f in files {
            let text = std::fs::read_to_string(home.join(f)).unwrap_or_default();
            assert_eq!(text, format!("the user's {f}\n"), "{f} {when}");
        }
    };
    // A run that succeeds: its output.
    let run = |options: &[&str]| {
        let o = s.generate(INSTALL, &so, options);
        assert!(o.status.success(), "generate.py {options:?}: {}", String::from_utf8_lossy(&o.stderr));
        String::from_utf8_lossy(&o.stdout).into_owned()
    };
    const CONFIG: [&str; 3] = [
        ".config/spatial-audio/settings.ini",
        ".config/spatial-audio/gui.ini",
        ".config/spatial-audio/eq/some device/graphic/FL.txt",
    ];
    // LSA's own PipeWire and WirePlumber files.
    const OWN: [&str; 4] = [
        ".config/pipewire/pipewire.conf.d/60-spatial-audio.conf",
        ".config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf",
        ".local/share/wireplumber/scripts/spatial-audio.lua",
        ".config/systemd/user/pipewire.service.d/60-spatial-audio.conf",
    ];
    const OTHERS: [&str; 7] = [
        ".config/pipewire/pipewire.conf.d/10-allowed-rates.conf",
        ".config/pipewire/pipewire-pulse.conf.d/60-default-7.1.conf",
        ".config/wireplumber/wireplumber.conf.d/20-bluetooth-audio.conf",
        ".config/systemd/user/pipewire.service.d/10-other.conf",
        ".local/state/wireplumber/default-nodes",
        ".cache/spatial-audio/a.set",
        ".local/share/spatial-audio/backups/v0/settings.ini",
    ];
    let own = || OWN.map(|f| std::fs::read_to_string(home.join(f)).unwrap_or_else(|e| panic!("{f}: {e}")));

    // Nothing of LSA's there: a clean install, found by itself.
    put(&OTHERS);
    let out = run(&[]);
    assert!(out.contains("clean install") && !out.contains("dirty install"), "{out}");
    let fresh = own();
    assert_eq!(s.systemctl_calls(), RESTART);
    let positions = dir.join("built/positions.rs");
    let written = || std::fs::metadata(&positions).map(|m| (m.ino(), m.modified().unwrap())).expect("positions.rs");
    let first = written();

    // An install there: a dirty one, the configuration kept, LSA's own
    // PipeWire files written over.
    put(&CONFIG);
    put(&OWN);
    let out = run(&[]);
    assert!(out.contains("dirty install") && !out.contains("clean install"), "{out}");
    kept(&CONFIG, "after a dirty install");
    // Written again, cargo would build everything again.
    assert_eq!(written(), first, "positions.rs left alone while its text is the same");
    assert!(own() == fresh, "LSA's PipeWire files written over");
    assert_eq!(s.systemctl_calls(), RESTART);

    // Uninstalled as the README says, the settings left: still a dirty one.
    for f in OWN.iter().chain(&[
        ".local/lib/ladspa/master-ambisonics.so",
        ".local/bin/spatial-audio",
        ".local/bin/spatial-audio-gui",
        ".local/share/applications/spatial-audio.desktop",
    ]) {
        std::fs::remove_file(home.join(f)).unwrap();
    }
    let out = run(&[]);
    assert!(out.contains("dirty install"), "{out}");
    kept(&CONFIG, "after an install over left settings");
    assert_eq!(s.systemctl_calls(), RESTART);

    // --clean deletes nothing when nothing is installed: --build, a build
    // that fails.
    run(&["--clean", "--build"]);
    let o = s.generate(FAILED_BUILD, &so, &["--clean"]);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("the build failed"));
    kept(&CONFIG, "after --clean without an install");
    assert!(own() == fresh, "LSA's PipeWire files after --clean without an install");
    assert_eq!(s.systemctl_calls(), "", "nothing restarted without an install");

    // Nor when it is interrupted (here half-way through the PipeWire config):
    // every file there is whole, the Master's still there at the next start.
    let o = s.generate(INTERRUPTED_INSTALL, &so, &["--clean"]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && err.contains("Interrupted: half of"), "{err}");
    assert!(own() == fresh, "LSA's PipeWire files after an interrupted --clean");
    kept(&CONFIG, "after an interrupted --clean");
    assert_eq!(s.systemctl_calls(), "", "an interrupted --clean restarts nothing");

    // An option it does not know: refused before anything is done. --help
    // only prints.
    for options in [&["--claen"][..], &["--clean", "--bulid"], &["clean"]] {
        let o = s.generate(INSTALL, &so, options);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success() && err.contains("unrecognized arguments") && err.contains("--clean"), "{options:?}: {err}");
        assert!(o.stdout.is_empty(), "{options:?}: {}", String::from_utf8_lossy(&o.stdout));
    }
    let out = run(&["--help"]);
    assert!(out.contains("--clean") && !out.contains("\ninstalled "), "{out}");
    kept(&CONFIG, "after refused options");
    assert_eq!(s.systemctl_calls(), "", "refused options restart nothing");

    // --clean waits for a settings writer (the command, the GUI: a lock on
    // the directory for each read-modify-write), then deletes what it wrote.
    let settings_dir = home.join(".config/spatial-audio");
    let lock = std::fs::File::open(&settings_dir).unwrap();
    lock.lock().unwrap();
    std::thread::scope(|t| {
        let clean = t.spawn(|| s.generate(INSTALL, &so, &["--clean"]));
        std::thread::sleep(Duration::from_millis(1500));
        assert!(!clean.is_finished(), "--clean waits for the settings' lock");
        kept(&CONFIG, "while a writer holds the lock");
        std::fs::write(settings_dir.join(".settings.ini.1.0.tmp"), "half written").unwrap();
        lock.unlock().unwrap();
        let o = clean.join().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    });
    assert!(!settings_dir.exists(), "deleted once the writer is done");
    assert_eq!(s.systemctl_calls(), RESTART);

    // --clean: the configuration gone, LSA's PipeWire files new.
    put(&CONFIG);
    put(&OWN);
    let out = run(&["--clean"]);
    assert!(out.contains("clean install") && !out.contains("dirty install"), "{out}");
    assert!(!home.join(".config/spatial-audio").exists(), "LSA's configuration deleted");
    assert!(own() == fresh, "LSA's PipeWire files written fresh");
    assert_eq!(s.systemctl_calls(), RESTART);

    // A settings directory that is a link (dotfiles): the link goes, not what
    // it points at.
    let target = home.join("dotfiles/spatial-audio");
    std::fs::create_dir_all(&target).unwrap();
    std::fs::write(target.join("settings.ini"), "mode = speakers\n").unwrap();
    std::os::unix::fs::symlink(&target, home.join(".config/spatial-audio")).unwrap();
    run(&["--clean"]);
    assert!(std::fs::symlink_metadata(home.join(".config/spatial-audio")).is_err(), "the link deleted");
    assert!(target.join("settings.ini").exists(), "what it points at kept");
    s.systemctl_calls();

    // A restart that fails: the run says so, with the files in place.
    std::fs::write(dir.join("bin/fail"), "").unwrap();
    let o = s.generate(INSTALL, &so, &[]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && err.contains("not restarted") && err.contains("systemctl --user restart pipewire.service"), "{err}");
    assert!(own() == fresh);

    kept(&OTHERS, "after every install");
}

/// generate.py's stages: all of them, those from one on (`--from`), one alone
/// (`--only`).
#[test]
fn stages_run_from_one_on_or_alone() {
    const STAGES: [&str; 5] = ["check", "plugin", "control", "install", "restart"];
    let dir = std::env::temp_dir().join(format!("sa-stages-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["home", "run"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    let s = PrivateSession { dir: dir.clone(), children: Vec::new() };
    let home = s.home();
    let so = dir.join("plugin.so");
    std::fs::write(&so, "the plugin's stand-in\n").unwrap();
    let (cli, gui) = (dir.join("built/spatial-audio"), dir.join("built/spatial-audio-gui"));
    let (positions, settings) = (dir.join("built/positions.rs"), home.join(".config/spatial-audio/settings.ini"));
    let installed_so = home.join(".local/lib/ladspa/master-ambisonics.so");
    // Where the build stages keep what they built.
    let [last_so, last_cli, last_gui] = ["plugin/p.so", "control/cli", "control/gui"].map(|f| dir.join("last").join(f));
    // A run that succeeds: the stages it ran, by what each one leaves, and
    // its output.
    let ran = |options: &[&str]| {
        for f in [&positions, &installed_so] {
            let _ = std::fs::remove_file(f);
        }
        let o = s.generate(INSTALL, &so, options);
        assert!(o.status.success(), "generate.py {options:?}: {}", String::from_utf8_lossy(&o.stderr));
        let out = String::from_utf8_lossy(&o.stdout).into_owned();
        let calls = s.systemctl_calls();
        assert!(calls.is_empty() || calls.replace("missing", "installed") == RESTART, "{options:?}: {calls}");
        let did = [
            out.contains("self-test:"),
            out.contains(&format!("built {}\n", so.display())),
            out.contains(&format!("built {} and {}\n", cli.display(), gui.display())),
            installed_so.exists(),
            !calls.is_empty(),
        ];
        assert_eq!(positions.exists(), did[1] || did[2], "both build stages compile positions.rs: {options:?}");
        (STAGES.iter().zip(did).filter(|(_, d)| *d).map(|(s, _)| *s).collect::<Vec<_>>(), out)
    };

    assert_eq!(ran(&[]).0, STAGES);
    assert_eq!(ran(&["--check"]).0, ["check"]);
    assert_eq!(ran(&["--build"]).0, ["check", "plugin", "control"]);
    for (i, stage) in STAGES.into_iter().enumerate() {
        let (only, only_out) = ran(&["--only", stage]);
        assert_eq!(only, [stage], "--only {stage}");
        let (from, from_out) = ran(&["--from", stage]);
        assert_eq!(from, STAGES[i..], "--from {stage}");
        // An install says which files it did not build itself, and when they
        // were built; one without a restart says that it is not in use yet.
        for (out, stages) in [(&only_out, &only), (&from_out, &from)] {
            let installs = stages.contains(&"install");
            for (file, by) in [(&last_so, "plugin"), (&last_cli, "control"), (&last_gui, "control")] {
                let uses = out.lines().any(|l| l.starts_with("using ") && l.contains(", built 20") && l.ends_with(&*file.to_string_lossy()));
                assert_eq!(uses, installs && !stages.contains(&by), "{stages:?}, {}: {out}", file.display());
            }
            assert_eq!(out.contains("--only restart"), installs && !stages.contains(&"restart"), "{stages:?}: {out}");
        }
    }

    // What cargo builds later in the same place (its tests do) is not what an
    // install takes: that is what the build stages built.
    let texts = [&so, &cli, &gui].map(|f| std::fs::read(f).unwrap());
    for f in [&so, &cli, &gui] {
        std::fs::write(f, "built by cargo test\n").unwrap();
    }
    for options in [["--only", "install"], ["--from", "install"]] {
        ran(&options);
        for (f, text) in [".local/lib/ladspa/master-ambisonics.so", ".local/bin/spatial-audio", ".local/bin/spatial-audio-gui"].iter().zip(&texts) {
            assert!(std::fs::read(home.join(f)).unwrap() == *text, "{options:?}: {f} is what the build stage built");
        }
    }
    for (f, text) in [&so, &cli, &gui].iter().zip(&texts) {
        std::fs::write(f, text).unwrap();
    }

    // --clean goes with the install stage, with or without the others.
    for options in [&["--clean", "--only", "install"][..], &["--from", "install", "--clean"]] {
        std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
        std::fs::write(&settings, "[global]\n").unwrap();
        ran(&["--from", "install"]);
        assert!(settings.exists(), "the configuration kept without --clean");
        ran(options);
        assert!(!settings.parent().unwrap().exists(), "{options:?}");
    }

    // Refused before anything is done: options that do not go together, a
    // stage it does not know, a built file that is not there.
    std::fs::create_dir_all(settings.parent().unwrap()).unwrap();
    std::fs::write(&settings, "[global]\n").unwrap();
    std::fs::write(&installed_so, "the one before\n").unwrap();
    let refused = |options: &[&str], why: &str| {
        let _ = std::fs::remove_file(&positions);
        let o = s.generate(INSTALL, &so, options);
        let (out, err) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(!o.status.success() && err.contains(why), "{options:?}: {err}");
        assert!(!err.contains("Traceback"), "{options:?}: {err}");
        assert!(out.is_empty() && !positions.exists(), "{options:?}: {out}");
        assert_eq!(std::fs::read_to_string(&installed_so).unwrap(), "the one before\n", "{options:?}");
        assert!(settings.exists(), "{options:?}");
        assert_eq!(s.systemctl_calls(), "", "{options:?}");
    };
    refused(&["--from"], "--from");
    refused(&["--only", "instal"], "instal");
    refused(&["--from", "install", "--only", "install"], "--only");
    for one in ["--from", "--only"] {
        refused(&[one, "install", "--check"], "--check");
        refused(&[one, "install", "--build"], "--build");
        refused(&[one, "control", "--intrinsics"], "--intrinsics needs the plugin stage");
        refused(&[one, "restart", "--clean"], "--clean needs the install stage");
    }
    refused(&["--only", "plugin", "--clean"], "--clean needs the install stage");
    refused(&["--check", "--clean"], "--clean needs the install stage");
    refused(&["--check", "--intrinsics"], "--intrinsics needs the plugin stage");
    // Built from other positions than the configuration about to be written:
    // PipeWire would find ports the plugin does not have, and no Master.
    for (file, stage) in [(&last_gui, "control"), (&last_so, "plugin")] {
        let table = file.with_file_name("positions.rs");
        let text = std::fs::read_to_string(&table).expect("the positions a build was made from");
        std::fs::write(&table, text.replace("\"BLC\"", "\"XXX\"")).unwrap();
        refused(&["--only", "install", "--clean"], &format!("--only {stage}"));
        refused(&["--from", "install"], &format!("--only {stage}"));
        std::fs::write(&table, text).unwrap();
    }
    for (file, stage) in [(&last_gui, "control"), (&last_so, "plugin")] {
        std::fs::remove_file(file).unwrap();
        refused(&["--only", "install", "--clean"], &format!("--only {stage}"));
        refused(&["--from", "install"], &format!("--only {stage}"));
    }
    // The plugin is what is missing: not after building the rest.
    refused(&["--from", "control"], "--only plugin");
}

#[test]
fn the_script_and_generated_config_in_a_private_session() {
    let Some(plugin) = std::env::var_os("SPATIAL_AUDIO_TEST_PLUGIN") else {
        eprintln!("skipped: SPATIAL_AUDIO_TEST_PLUGIN=<built .so> runs the session test");
        return;
    };
    let plugin = std::fs::canonicalize(&plugin).expect("SPATIAL_AUDIO_TEST_PLUGIN names a built plugin");
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (project, data) = (crate_dir.parent().unwrap().to_path_buf(), crate_dir.join("tests/data"));
    let dir = std::env::temp_dir().join(format!("sa-session-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["home", "run", "built"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    let mut s = PrivateSession { dir: dir.clone(), children: Vec::new() };
    let home = s.home();

    // generate.py's install: its main() into the temporary HOME, with the
    // given plugin and stand-ins for the command and the GUI.
    for f in V1_FILES {
        let p = home.join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, "v1\n").unwrap();
    }
    let (cli, gui, positions) = (dir.join("built/spatial-audio"), dir.join("built/spatial-audio-gui"), dir.join("built/positions.rs"));
    let project_positions = project.join("core/src/positions.rs");
    let positions_mtime = std::fs::metadata(&project_positions).unwrap().modified().unwrap();
    let o = s.generate(INSTALL, &plugin, &[]);
    assert!(o.status.success(), "generate.py's main(): {}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(s.systemctl_calls(), RESTART, "the services restarted after the install");
    let same = |a: &Path, b: &Path| matches!((std::fs::read(a), std::fs::read(b)), (Ok(x), Ok(y)) if x == y);
    let installed_so = home.join(".local/lib/ladspa/master-ambisonics.so");
    assert!(same(&installed_so, &plugin), "the plugin installed");
    let script = home.join(".local/share/wireplumber/scripts/spatial-audio.lua");
    assert!(same(&script, &project.join("wireplumber/spatial-audio.lua")), "the script installed");
    for (dest, built) in [(".local/bin/spatial-audio", &cli), (".local/bin/spatial-audio-gui", &gui)] {
        let p = home.join(dest);
        assert!(same(&p, built), "{dest} installed");
        assert_eq!(std::fs::metadata(&p).unwrap().permissions().mode() & 0o777, 0o755, "{dest} is executable");
    }
    let pw_conf = std::fs::read_to_string(home.join(".config/pipewire/pipewire.conf.d/60-spatial-audio.conf")).expect("the PipeWire config");
    assert!(pw_conf.contains(&format!("plugin = \"{}\"", installed_so.display())), "the config loads the installed plugin");
    assert!(home.join(".config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf").exists(), "the WirePlumber config");
    // PipeWire's memory never goes to swap: the plugins run in the daemon.
    let dropin = std::fs::read_to_string(home.join(".config/systemd/user/pipewire.service.d/60-spatial-audio.conf")).expect("the pipewire.service drop-in");
    let lines: Vec<&str> = dropin.lines().map(str::trim).collect();
    assert!(lines.contains(&"[Service]") && lines.contains(&"MemorySwapMax=0"), "the drop-in keeps PipeWire out of swap:\n{dropin}");
    let desktop = std::fs::read_to_string(home.join(".local/share/applications/spatial-audio.desktop")).expect("the menu entry");
    assert!(desktop.contains(&format!("Exec={}", home.join(".local/bin/spatial-audio-gui").display())), "the menu entry starts the GUI");
    for f in V1_FILES {
        assert!(!home.join(f).exists(), "v1's {f} removed");
    }
    assert!(std::fs::read_to_string(&positions).unwrap().contains("pub const"), "positions.rs written where it was sent");
    assert_eq!(std::fs::metadata(&project_positions).unwrap().modified().unwrap(), positions_mtime, "the project's positions.rs untouched");

    // An interrupted run leaves each file whole (the old one or the new one):
    // here the PipeWire config's write stops half-way.
    let conf = home.join(".config/pipewire/pipewire.conf.d/60-spatial-audio.conf");
    let before = std::fs::read(&conf).unwrap();
    let o = s.generate(INTERRUPTED_INSTALL, &plugin, &[]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success() && err.contains("Interrupted: half of"), "the run is interrupted in a config write: {err}");
    assert!(std::fs::read(&conf).unwrap() == before, "the PipeWire config is whole after an interrupted run");
    assert_eq!(s.systemctl_calls(), "", "an interrupted run restarts nothing");

    // A private PipeWire with what generate.py wrote, and WirePlumber with the
    // script it installed (no hardware monitors, no session bus).
    let pw_dir = home.join(".config/pipewire");
    std::fs::copy(data.join("session-pipewire.conf"), pw_dir.join("pipewire.conf")).unwrap();
    std::fs::copy("/usr/share/pipewire/client.conf", pw_dir.join("client.conf")).unwrap();
    std::fs::copy(data.join("session-wireplumber.conf"), home.join(".config/wireplumber/wireplumber.conf.d/10-session-test.conf")).unwrap();
    s.spawn("pipewire", &["-c", "pipewire.conf"], "pipewire.log");
    wait_until("the private daemon's socket", 5, || s.run_dir().join(REMOTE).exists());

    // A script that cannot load (a syntax error, a missing file, an API change
    // after an update) must not stop WirePlumber, as a plugin that cannot load
    // does not stop PipeWire (nofail): it runs without the script, and the
    // Master still plays into the default device.
    std::fs::write(&script, "this is not Lua (\n").unwrap();
    let wp = s.spawn("wireplumber", &[], "wireplumber-broken-script.log");
    wait_until("the Master's output linked by WirePlumber without the script", 5, || {
        assert!(s.running(wp), "WirePlumber exited with the broken script (wireplumber-broken-script.log)");
        s.links().contains(&("master_position.output".to_string(), "sink71".to_string()))
    });
    assert!(s.running(wp), "WirePlumber runs without the script");
    assert!(s.active().is_empty(), "the broken script wrote no state file");
    s.stop(wp);
    std::fs::copy(project.join("wireplumber/spatial-audio.lua"), &script).unwrap();
    s.spawn("wireplumber", &[], "wireplumber.log");

    // The generated config: the three plugin sinks with their channels,
    // their outputs linked to the default sink (the outputs' ports follow the
    // device's channels once linked).
    s.wait_routed_to("sink71");
    for (node, n) in [("master_position", 35), ("master_ambisonics", 64), ("master_objects", 64)] {
        assert_eq!(s.input_ports(node), n, "{node}'s input ports");
    }

    // The state file: the device's facts and PipeWire's clock settings, with
    // a serial that the three plugins' Serial controls get.
    wait_until("the state file for sink71", 5, || {
        s.active_has(&[
            ("device", "sink71"),
            ("positions", "FL,FR,FC,LFE,RL,RR,SL,SR"),
            ("type", "speakers"),
            ("allowed_rates", "44100,48000"),
            ("min_quantum", "64"),
            ("clock_rate", "48000"),
        ])
    });
    let mut serial = s.serial();
    s.wait_serial_controls(serial);

    // A poke (what the command sets after a settings change): a new serial.
    s.out("pw-metadata", &["-n", "spatial-audio", "0", "spatial-audio.changed", "1"]);
    wait_until("a new serial after the poke", 5, || s.serial() > serial);
    serial = s.serial();
    s.wait_serial_controls(serial);

    // Following the device: headphones by form factor, outputs moved.
    s.set_default_sink("phones");
    wait_until("the state file for phones", 5, || s.active_has(&[("device", "phones"), ("positions", "FL,FR"), ("type", "headphones")]));
    assert!(s.serial() > serial, "a new serial for a new device");
    serial = s.serial();
    s.wait_serial_controls(serial);
    s.wait_routed_to("phones");

    // PipeWire's clock settings followed.
    s.out("pw-metadata", &["-n", "settings", "0", "clock.min-quantum", "128"]);
    wait_until("min_quantum 128 in the state file", 5, || s.active_has(&[("min_quantum", "128")]));
    assert!(s.serial() > serial, "a new serial for a new min-quantum");
    serial = s.serial();
    s.wait_serial_controls(serial);

    // A 16-bit device: shaped5 while the Master plays into it; the plugin
    // runs from the generated config, its status in the private runtime dir.
    s.set_default_sink("sink16");
    wait_until("the state file for sink16", 5, || s.active_has(&[("device", "sink16")]));
    s.wait_routed_to("sink16");
    let silence = dir.join("silence.wav");
    write_silence(&silence, 60);
    s.spawn("pw-play", &[silence.to_str().unwrap()], "pw-play.log");
    wait_until("dither shaped5 on sink16", 5, || s.props_value("sink16", "dither.method").as_deref() == Some("shaped5"));
    let status = s.run_dir().join("spatial-audio/master.status");
    wait_until("the Master's status for sink16, tables built", 10, || {
        let k = keyfile(&status);
        k.get("device").map(String::as_str) == Some("sink16") && k.get("hrtf_tables").map(String::as_str) == Some("built")
    });

    // spatial-audio.reactivate suspends the Master's sinks: a new plugin
    // instance writes its status anew; nothing rewrites it without the key.
    // The status read first is kept open, so no new file can get its inode.
    // The suspend keeps the serial: a new serial (what any other key does)
    // also rewrites the status, through a rebuild.
    let held = std::fs::File::open(&status).expect("the Master's status");
    let held_ino = held.metadata().unwrap().ino();
    let same = || std::fs::metadata(&status).is_ok_and(|m| m.ino() == held_ino);
    std::thread::sleep(Duration::from_millis(1500));
    assert!(same(), "the status file stays while nothing changes");
    let before = s.serial();
    s.out("pw-metadata", &["-n", "spatial-audio", "0", "spatial-audio.reactivate", "1"]);
    wait_until("a new plugin instance after the reactivate", 5, || !same());
    assert_eq!(s.serial(), before, "the reactivate made a new serial instead of suspending the sinks");
    drop(held);

    // Moving on from the 16-bit device restores its dither.
    s.set_default_sink("sink71");
    wait_until("the state file for sink71 again", 5, || s.active_has(&[("device", "sink71")]));
    wait_until("sink16's dither restored", 5, || s.props_value("sink16", "dither.method").as_deref() == Some("none"));

    // Only a sink is the device: a recorder linked to the Master's output (OBS,
    // qpwgraph) is not, also when its links are the only ones left. Here the
    // Master's output is linked to a recorder, then unlinked from sink71 by
    // hand (WirePlumber leaves hand-made links alone): the device stays sink71
    // while the Master plays into no sink (the script reacts within
    // milliseconds; the window is 1 s), then follows the sink linked next.
    const SINK71: [&str; 8] = ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"];
    let rec = "rec_master_out";
    s.spawn("pw-record", &["-P", &format!("{{ node.autoconnect = false node.name = {rec} }}"), "--channels", "2", "/dev/null"], "pw-record.log");
    wait_until("the recorder's input ports", 5, || s.input_ports(rec) == 2);
    s.link_master(rec, "input", &["FL", "FR"], false);
    s.link_master("sink71", "playback", &SINK71, true);
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(1) {
        assert!(s.active_has(&[("device", "sink71")]), "the Master's device is no longer sink71: {:?}", s.active());
        std::thread::sleep(Duration::from_millis(20));
    }
    s.link_master("phones", "playback", &["FL", "FR"], false);
    wait_until("the state file for phones, linked after the recorder", 5, || {
        s.active_has(&[("device", "phones"), ("positions", "FL,FR"), ("type", "headphones")])
    });
    s.wait_routed_to("phones");

    // PipeWire reuses ids: a 16-bit device made again (a USB DAC plugged back)
    // can get the old node's id. The dither follows the node itself: the new
    // sink16 gets shaped5, and its own dither back when the Master moves on,
    // not the old node's. sink16 is made again while the Master plays into no
    // sink (only the recorder is linked, the default stays sink71), so the
    // script sees nothing in between.
    let dither = |s: &PrivateSession| s.props_value("sink16", "dither.method");
    s.link_master("phones", "playback", &["FL", "FR"], true);
    s.link_master("sink16", "playback", &["FL", "FR"], false);
    wait_until("dither shaped5 on sink16 linked by hand", 5, || dither(&s).as_deref() == Some("shaped5"));
    s.link_master("sink16", "playback", &["FL", "FR"], true);
    let (old_id, old_serial) = s.nodes()["sink16"].clone();
    let recreate = dir.join("recreate-sink16.lua");
    std::fs::write(&recreate, RECREATE_SINK16).unwrap();
    s.out("timeout", &["10", "wpexec", recreate.to_str().unwrap()]);
    wait_until("sink16 made again", 5, || s.nodes().get("sink16").is_some_and(|(_, serial)| *serial != old_serial));
    assert_eq!(s.nodes()["sink16"].0, old_id, "the new sink16 has the old one's id (the case under test)");
    assert_eq!(dither(&s).as_deref(), Some("rectangular"), "the new sink16's own dither");
    s.link_master("sink16", "playback", &["FL", "FR"], false);
    wait_until("dither shaped5 on the new sink16", 5, || dither(&s).as_deref() == Some("shaped5"));
    s.link_master("sink16", "playback", &["FL", "FR"], true);
    s.link_master("phones", "playback", &["FL", "FR"], false);
    wait_until("the new sink16's own dither restored", 5, || dither(&s).as_deref() == Some("rectangular"));
}
