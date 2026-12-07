//! The PipeWire side against a private PipeWire daemon (its own socket,
//! runtime and config directories; a dummy driver and a null sink, no real
//! device). Skipped when the `pipewire` binary is missing. One test function:
//! the PipeWire environment variables are process-wide.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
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
}
