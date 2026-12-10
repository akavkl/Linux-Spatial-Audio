//! The PipeWire side: the graph facts the command and the GUI need (sinks,
//! their devices' routes, the Master's sinks' states, the `spatial-audio`
//! metadata, the Master Objects controls), the metadata pokes, and object
//! values sent as one Props message.

use libspa::pod::{Object, Property, PropertyFlags, Value};
use pipewire::spa as libspa;

/// Master Objects: 64 objects of seven controls each, in this order.
pub const N_OBJ: usize = 64;
pub const OBJ_CONTROLS: [&str; 7] = ["X", "Y", "Z", "Gain", "Ramp", "Distance", "Commit"];
pub type ObjValues = [[f32; 7]; N_OBJ];

/// An audio sink other than the Master's own three.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sink {
    pub id: u32,
    pub name: String,
    pub description: String,
    /// The known position names of `audio.position`, joined with ",".
    pub positions: String,
    pub running: bool,
    pub device_id: Option<u32>,
    pub profile_device: Option<i32>,
    pub form_factor: Option<String>,
}

/// An output or input route of a device (its Route param).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Route {
    pub output: bool,
    pub device: i32,
    pub port_type: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Device {
    pub id: u32,
    pub form_factor: Option<String>,
    pub routes: Vec<Route>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub connected: bool,
    pub sinks: Vec<Sink>,
    pub devices: Vec<Device>,
    /// Bit i: the sink `state::SINKS[i]` is running.
    pub master_running: u8,
    /// The `spatial-audio` metadata exists (the WirePlumber script runs).
    pub metadata: bool,
    /// The `master_objects` node's id and its controls.
    pub objects: Option<(u32, ObjValues)>,
}

/// The Commit to send after `cur` so the plugin applies an object's new
/// values: it must differ from `cur` and be finite (the plugin counts a
/// non-finite Commit as unchanged). One more while that is another f32
/// (below 2^24); from 2^24 up, for a negative and for a non-finite Commit, 1.
pub fn next_commit(cur: f32) -> f32 {
    let next = cur + 1.0;
    if cur >= 0.0 && next.is_finite() && next != cur { next } else { 1.0 }
}

/// A Props param setting the given objects' controls: one params Struct of
/// (`obj:<Control> <n>`, Float) pairs, each object's Commit last.
pub fn props_pod(changes: &[(usize, [f32; 7])]) -> Vec<u8> {
    let mut params = Vec::with_capacity(changes.len() * 14);
    for (n, values) in changes {
        for (c, v) in OBJ_CONTROLS.iter().zip(values) {
            params.push(Value::String(format!("obj:{c} {}", n + 1)));
            params.push(Value::Float(*v));
        }
    }
    let value = Value::Object(Object {
        type_: libspa::sys::SPA_TYPE_OBJECT_Props,
        id: libspa::sys::SPA_PARAM_Props,
        properties: vec![Property { key: libspa::sys::SPA_PROP_params, flags: PropertyFlags::empty(), value: Value::Struct(params) }],
    });
    libspa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &value)
        .expect("a Props pod serialises")
        .0
        .into_inner()
}

/// A number pod of any numeric type.
fn number(v: &Value) -> Option<f32> {
    match *v {
        Value::Float(x) => Some(x),
        Value::Double(x) => Some(x as f32),
        Value::Int(x) => Some(x as f32),
        Value::Long(x) => Some(x as f32),
        Value::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `obj:<Control> <n>` -> (object index, control index).
fn object_control(name: &str) -> Option<(usize, usize)> {
    let (c, n) = name.strip_prefix("obj:")?.split_once(' ')?;
    let c = OBJ_CONTROLS.iter().position(|x| *x == c)?;
    let n: usize = n.parse().ok()?;
    (1..=N_OBJ).contains(&n).then_some((n - 1, c))
}

/// The Master Objects controls in a node's Props param (missing ones read 0).
pub fn parse_props(value: &Value) -> Option<ObjValues> {
    let Value::Object(o) = value else { return None };
    let Value::Struct(items) = &o.properties.iter().find(|p| p.key == libspa::sys::SPA_PROP_params)?.value else { return None };
    let mut out = [[0.0f32; 7]; N_OBJ];
    for pair in items.chunks_exact(2) {
        if let (Value::String(name), Some(v)) = (&pair[0], number(&pair[1]))
            && let Some((n, c)) = object_control(name)
        {
            out[n][c] = v;
        }
    }
    Some(out)
}

/// A device's Route param: direction, device and the info's `port.type`.
pub fn parse_route(value: &Value) -> Option<Route> {
    let Value::Object(o) = value else { return None };
    let prop = |key| o.properties.iter().find(|p| p.key == key).map(|p| &p.value);
    let output = match prop(libspa::sys::SPA_PARAM_ROUTE_direction)? {
        Value::Id(id) => id.0 == libspa::sys::SPA_DIRECTION_OUTPUT,
        _ => return None,
    };
    let Value::Int(device) = *prop(libspa::sys::SPA_PARAM_ROUTE_device)? else { return None };
    // The info is a Struct: a count, then key / value strings (the Lua `info_value`).
    let port_type = match prop(libspa::sys::SPA_PARAM_ROUTE_info) {
        Some(Value::Struct(info)) => info.get(1..).unwrap_or(&[]).chunks_exact(2).find_map(|kv| match (&kv[0], &kv[1]) {
            (Value::String(k), Value::String(v)) if k == "port.type" => Some(v.clone()),
            _ => None,
        }),
        _ => None,
    };
    Some(Route { output, device, port_type })
}

// ---------------------------------------------------------------- session

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, RawFd};
use std::rc::Rc;
use std::time::Duration;

use pipewire::context::ContextRc;
use pipewire::core::CoreRc;
use pipewire::device::{Device as PwDevice, DeviceListener};
use pipewire::main_loop::MainLoopRc;
use pipewire::metadata::Metadata;
use pipewire::node::{Node, NodeListener, NodeState};
use pipewire::registry::RegistryRc;
use pipewire::types::ObjectType;

use crate::positions::NAMES;
use crate::state::SINKS;
use crate::watch::Watcher;

/// The known position names of an `audio.position` value ("[ FL, FR ]", "FL,FR").
pub fn known_positions(v: &str) -> String {
    v.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|n| NAMES.contains(n))
        .collect::<Vec<_>>()
        .join(",")
}

/// What the GUI asks the PipeWire thread to do.
#[derive(Clone, Debug, PartialEq)]
pub enum Cmd {
    /// Set `spatial-audio.changed`; acknowledged in `Shared::poked` with this id.
    Poke { id: u64 },
    /// Set `spatial-audio.reactivate`.
    Reactivate,
    SetObjects(Vec<(usize, [f32; 7])>),
}

/// What the PipeWire thread publishes to the GUI.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shared {
    /// Bumped on every graph or file change.
    pub generation: u64,
    pub graph: Graph,
    /// `watch` bits of the files changed since the GUI last took them.
    pub files: u8,
    /// The last poke: its id, and whether it reached the script's metadata.
    pub poked: Option<(u64, bool)>,
}

/// A pod's value, if it parses.
fn pod_value(pod: Option<&libspa::pod::Pod>) -> Option<Value> {
    let pod = pod?;
    libspa::pod::deserialize::PodDeserializer::deserialize_from::<Value>(pod.as_bytes()).ok().map(|(_, v)| v)
}

/// What the listeners keep up to date, behind the session's `Rc<RefCell<_>>`.
#[derive(Default)]
struct Inner {
    connected: bool,
    sinks: BTreeMap<u32, Sink>,
    devices: BTreeMap<u32, Device>,
    /// Global id -> index into `SINKS` for the Master's own sinks.
    master: BTreeMap<u32, (usize, bool)>,
    /// The `spatial-audio` metadata's global id and proxy.
    metadata: Option<(u32, Metadata)>,
    objects: Option<(u32, ObjValues)>,
    nodes: BTreeMap<u32, (Node, NodeListener)>,
    pw_devices: BTreeMap<u32, (PwDevice, DeviceListener)>,
    /// The `master_objects` node's global id (its proxy is in `nodes`).
    objects_node: Option<u32>,
    /// Called after every change with the new graph (the GUI's service).
    on_change: Option<Box<dyn Fn(Graph)>>,
}

impl Inner {
    fn graph(&self) -> Graph {
        let mut master_running = 0;
        for &(i, running) in self.master.values() {
            if running {
                master_running |= 1 << i;
            }
        }
        Graph {
            connected: self.connected,
            sinks: self.sinks.values().cloned().collect(),
            devices: self.devices.values().cloned().collect(),
            master_running,
            metadata: self.metadata.is_some(),
            objects: self.objects,
        }
    }

    fn changed(&self) {
        if let Some(f) = &self.on_change {
            f(self.graph());
        }
    }
}

/// A file descriptor the loop watches but does not own (the watcher keeps it).
struct Fd(RawFd);

impl AsRawFd for Fd {
    fn as_raw_fd(&self) -> RawFd {
        self.0
    }
}

/// A connection to PipeWire with the graph facts kept current by listeners.
pub struct Session {
    mainloop: MainLoopRc,
    _context: ContextRc,
    core: CoreRc,
    _registry: RegistryRc,
    _listeners: (pipewire::registry::Listener, pipewire::core::Listener),
    inner: Rc<RefCell<Inner>>,
    pending: Rc<Cell<Option<i32>>>,
}

impl Session {
    /// Connects (honouring `PIPEWIRE_REMOTE`) and waits until the globals,
    /// the node infos, the devices' routes and the objects' Props are in.
    pub fn connect() -> Result<Session, String> {
        init();
        let mainloop = MainLoopRc::new(None).map_err(|e| format!("PipeWire main loop: {e}"))?;
        let s = Session::on(&mainloop)?;
        // Globals; then the infos and params of what was bound; then the params those asked for.
        for _ in 0..3 {
            s.roundtrip()?;
        }
        Ok(s)
    }

    /// Connects on `mainloop` without waiting: the listeners fill the graph
    /// as the events arrive while the loop runs.
    pub fn on(mainloop: &MainLoopRc) -> Result<Session, String> {
        let mainloop = mainloop.clone();
        let context = ContextRc::new(&mainloop, None).map_err(|e| format!("PipeWire context: {e}"))?;
        let core = context.connect_rc(None).map_err(|e| format!("cannot connect to PipeWire: {e}"))?;
        let registry = core.get_registry_rc().map_err(|e| format!("PipeWire registry: {e}"))?;
        let inner = Rc::new(RefCell::new(Inner { connected: true, ..Inner::default() }));
        let pending: Rc<Cell<Option<i32>>> = Rc::new(Cell::new(None));

        let core_listener = {
            let (ml, ml2, pending, pending2, inner2) = (mainloop.downgrade(), mainloop.downgrade(), pending.clone(), pending.clone(), Rc::downgrade(&inner));
            core.add_listener_local()
                .done(move |id, seq| {
                    if id == pipewire::core::PW_ID_CORE && pending.get() == Some(seq.seq()) {
                        pending.set(None);
                        if let Some(ml) = ml.upgrade() {
                            ml.quit();
                        }
                    }
                })
                .error(move |id, _seq, _res, _msg| {
                    if id == pipewire::core::PW_ID_CORE {
                        if let Some(inner) = inner2.upgrade() {
                            let mut i = inner.borrow_mut();
                            i.connected = false;
                            i.changed();
                        }
                        // Only a roundtrip waits in this loop for an answer that
                        // will not come; a loop that runs for good (the GUI's
                        // service) keeps running and reconnects.
                        if pending2.get().is_some()
                            && let Some(ml) = ml2.upgrade()
                        {
                            ml.quit();
                        }
                    }
                })
                .register()
        };

        let reg_listener = {
            let (reg, inner_g, inner_r) = (registry.downgrade(), Rc::downgrade(&inner), Rc::downgrade(&inner));
            registry
                .add_listener_local()
                .global(move |g| {
                    let (Some(reg), Some(inner)) = (reg.upgrade(), inner_g.upgrade()) else { return };
                    let Some(props) = g.props else { return };
                    match g.type_ {
                        ObjectType::Node => {
                            let name = props.get("node.name").unwrap_or("");
                            let master = SINKS.iter().position(|s| *s == name);
                            if master.is_none() && props.get("media.class") != Some("Audio/Sink") {
                                return;
                            }
                            let Ok(node) = reg.bind::<Node, _>(g) else { return };
                            bind_node(&inner, g.id, node, master, name == "master_objects");
                        }
                        ObjectType::Device if props.get("media.class") == Some("Audio/Device") => {
                            let Ok(dev) = reg.bind::<PwDevice, _>(g) else { return };
                            bind_device(&inner, g.id, dev);
                        }
                        ObjectType::Metadata if props.get("metadata.name") == Some("spatial-audio") => {
                            if let Ok(m) = reg.bind::<Metadata, _>(g) {
                                let mut i = inner.borrow_mut();
                                i.metadata = Some((g.id, m));
                                i.changed();
                            }
                        }
                        _ => {}
                    }
                })
                .global_remove(move |id| {
                    let Some(inner) = inner_r.upgrade() else { return };
                    let mut i = inner.borrow_mut();
                    let was = i.sinks.remove(&id).is_some() | i.devices.remove(&id).is_some() | i.master.remove(&id).is_some();
                    i.nodes.remove(&id);
                    i.pw_devices.remove(&id);
                    // WirePlumber stopped (it holds the metadata): pokes go nowhere now.
                    let metadata = i.metadata.as_ref().is_some_and(|(m, _)| *m == id);
                    if metadata {
                        i.metadata = None;
                    }
                    if i.objects.is_some_and(|(n, _)| n == id) {
                        i.objects = None;
                        i.objects_node = None;
                    }
                    if was || metadata {
                        i.changed();
                    }
                })
                .register()
        };

        Ok(Session {
            mainloop,
            _context: context,
            core,
            _registry: registry,
            _listeners: (reg_listener, core_listener),
            inner,
            pending,
        })
    }

    /// Called with the new graph after every change.
    pub fn set_on_change(&self, f: Box<dyn Fn(Graph)>) {
        self.inner.borrow_mut().on_change = Some(f);
    }

    /// Sets `key` without waiting for the server; false when the metadata is
    /// missing or the connection is lost.
    pub fn send_poke(&self, key: &str) -> bool {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        let i = self.inner.borrow();
        match (&i.metadata, i.connected) {
            (Some((_, m)), true) => {
                m.set_property(0, key, None, Some(&now.to_string()));
                true
            }
            _ => false,
        }
    }

    /// Sends the objects' controls without waiting for the server.
    pub fn send_objects(&self, changes: &[(usize, [f32; 7])]) -> Result<(), String> {
        let bytes = props_pod(changes);
        let i = self.inner.borrow();
        let node = i.objects_node.and_then(|id| i.nodes.get(&id)).map(|(n, _)| n).ok_or("no master_objects node")?;
        let pod = libspa::pod::Pod::from_bytes(&bytes).ok_or("cannot build the Props param")?;
        node.set_param(libspa::param::ParamType::Props, 0, pod);
        Ok(())
    }

    /// Runs the loop until the server answered everything sent so far.
    pub fn roundtrip(&self) -> Result<(), String> {
        let seq = self.core.sync(0).map_err(|e| format!("PipeWire sync: {e}"))?;
        self.pending.set(Some(seq.seq()));
        let ml = self.mainloop.downgrade();
        let timer = self.mainloop.loop_().add_timer(move |_| {
            if let Some(ml) = ml.upgrade() {
                ml.quit();
            }
        });
        timer.update_timer(Some(Duration::from_secs(3)), None);
        self.mainloop.run();
        if !self.inner.borrow().connected {
            return Err("PipeWire went away".into());
        }
        if self.pending.get().is_some() {
            self.pending.set(None);
            return Err("PipeWire did not answer within 3 s".into());
        }
        Ok(())
    }

    pub fn graph(&self) -> Graph {
        self.inner.borrow().graph()
    }

    /// Sets `key` (subject 0) in the `spatial-audio` metadata to the current
    /// time, as `pw-metadata` did. False when the metadata is missing or the
    /// server did not answer.
    pub fn poke(&self, key: &str) -> bool {
        self.send_poke(key) && self.roundtrip().is_ok()
    }

    /// Sends the objects' controls as one Props param to `master_objects`.
    pub fn set_objects(&self, changes: &[(usize, [f32; 7])]) -> Result<(), String> {
        self.send_objects(changes)?;
        self.roundtrip()
    }

    /// Runs the loop until a watched file changes (its bits) or `timeout` (0).
    pub fn wait(&self, watcher: &mut Watcher, timeout: Duration) -> u8 {
        let bits = watcher.drain();
        if bits != 0 {
            return bits;
        }
        let ready = Rc::new(Cell::new(false));
        let (ml, ml2, r) = (self.mainloop.downgrade(), self.mainloop.downgrade(), ready.clone());
        let lp = self.mainloop.loop_();
        let _io = lp.add_io(Fd(watcher.fd()), libspa::support::system::IoFlags::IN, move |_| {
            r.set(true);
            if let Some(ml) = ml.upgrade() {
                ml.quit();
            }
        });
        let timer = lp.add_timer(move |_| {
            if let Some(ml) = ml2.upgrade() {
                ml.quit();
            }
        });
        timer.update_timer(Some(timeout.max(Duration::from_millis(1))), None);
        self.mainloop.run();
        if ready.get() { watcher.drain() } else { 0 }
    }
}

fn init() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(pipewire::init);
}

// ---------------------------------------------------------------- service (the GUI's thread)

use std::sync::{Arc, Mutex};

/// The GUI's PipeWire thread: commands in, `Shared` out.
pub struct Service {
    shared: Arc<Mutex<Shared>>,
    tx: pipewire::channel::Sender<Cmd>,
}

impl Service {
    pub fn send(&self, cmd: Cmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn shared(&self) -> Arc<Mutex<Shared>> {
        self.shared.clone()
    }
}

/// Starts the GUI's PipeWire thread: one loop with the session's listeners,
/// the file watcher's fd, the command channel and a reconnect timer (armed
/// every 2 s only while PipeWire is away). `wake` runs after every change.
pub fn serve(paths: crate::state::Paths, wake: Arc<dyn Fn() + Send + Sync>) -> Service {
    let shared = Arc::new(Mutex::new(Shared::default()));
    let (tx, rx) = pipewire::channel::channel::<Cmd>();
    let sh = shared.clone();
    std::thread::Builder::new()
        .name("spatial-audio-pw".into())
        .spawn(move || service_thread(paths, wake, sh, rx))
        .expect("the PipeWire thread starts");
    Service { shared, tx }
}

fn service_thread(paths: crate::state::Paths, wake: Arc<dyn Fn() + Send + Sync>, shared: Arc<Mutex<Shared>>, rx: pipewire::channel::Receiver<Cmd>) {
    init();
    let Ok(ml) = MainLoopRc::new(None) else { return };
    // The loop lives as long as the process: its sources can be 'static.
    let ml: &'static MainLoopRc = Box::leak(Box::new(ml));
    let lp: &'static pipewire::loop_::Loop = ml.loop_();
    let publish = {
        let (sh, wake) = (shared.clone(), wake.clone());
        Rc::new(move |f: &dyn Fn(&mut Shared)| {
            f(&mut sh.lock().unwrap());
            sh.lock().unwrap().generation += 1;
            wake();
        })
    };
    let session: Rc<RefCell<Option<Session>>> = Rc::new(RefCell::new(None));
    let timer: Rc<std::cell::OnceCell<pipewire::loop_::TimerSource<'static>>> = Rc::new(std::cell::OnceCell::new());
    let retry = |t: &Rc<std::cell::OnceCell<pipewire::loop_::TimerSource<'static>>>, on: bool| {
        if let Some(t) = t.get() {
            let d = on.then_some(Duration::from_secs(2));
            t.update_timer(d, d);
        }
    };
    let connect: Rc<dyn Fn()> = {
        let (session, timer, publish) = (session.clone(), timer.clone(), publish.clone());
        Rc::new(move || match Session::on(ml) {
            Ok(s) => {
                let (t, p) = (timer.clone(), publish.clone());
                s.set_on_change(Box::new(move |g: Graph| {
                    let lost = !g.connected;
                    p(&|sh: &mut Shared| sh.graph = g.clone());
                    if lost {
                        retry(&t, true);
                    }
                }));
                let g = s.graph();
                publish(&|sh: &mut Shared| sh.graph = g.clone());
                *session.borrow_mut() = Some(s);
                retry(&timer, false);
            }
            Err(_) => {
                publish(&|sh: &mut Shared| sh.graph = Graph::default());
                retry(&timer, true);
            }
        })
    };
    let c = connect.clone();
    let _ = timer.set(lp.add_timer(move |_| c()));
    connect();

    let _io = Watcher::new(&paths).ok().map(|w| {
        let fd = w.fd();
        let w = RefCell::new(w);
        let p = publish.clone();
        lp.add_io(Fd(fd), libspa::support::system::IoFlags::IN, move |_| {
            let bits = w.borrow_mut().drain();
            if bits != 0 {
                p(&|sh: &mut Shared| sh.files |= bits);
            }
        })
    });
    let _rx = rx.attach(lp, {
        let (session, publish) = (session.clone(), publish.clone());
        move |cmd| {
            let s = session.borrow();
            match cmd {
                Cmd::Poke { id } => {
                    let ok = s.as_ref().is_some_and(|s| s.send_poke("spatial-audio.changed"));
                    publish(&|sh: &mut Shared| sh.poked = Some((id, ok)));
                }
                Cmd::Reactivate => {
                    if let Some(s) = s.as_ref() {
                        s.send_poke("spatial-audio.reactivate");
                    }
                }
                Cmd::SetObjects(changes) => {
                    if let Some(s) = s.as_ref() {
                        let _ = s.send_objects(&changes);
                    }
                }
            }
        }
    });
    // The service runs for the life of the process; a quit (if anything
    // asks for one) only ends one turn.
    loop {
        ml.run();
    }
}

fn bind_node(inner: &Rc<RefCell<Inner>>, id: u32, node: Node, master: Option<usize>, objects: bool) {
    let weak = Rc::downgrade(inner);
    let weak_p = weak.clone();
    let listener = node
        .add_listener_local()
        .info(move |info| {
            let Some(inner) = weak.upgrade() else { return };
            let mut i = inner.borrow_mut();
            let running = matches!(info.state(), NodeState::Running);
            if let Some(m) = master {
                i.master.insert(id, (m, running));
            } else {
                let sink = i.sinks.entry(id).or_insert_with(|| Sink { id, ..Sink::default() });
                sink.running = running;
                // Props come only when they changed: an info for a state or
                // param change has none, and must not wipe them.
                if info.change_mask().contains(pipewire::node::NodeChangeMask::PROPS) {
                    let p = info.props();
                    let get = |k: &str| p.and_then(|p| p.get(k)).map(str::to_string);
                    sink.name = get("node.name").unwrap_or_default();
                    sink.description = get("node.description").or_else(|| get("node.nick")).unwrap_or_default();
                    sink.positions = known_positions(&get("audio.position").unwrap_or_default());
                    sink.device_id = get("device.id").and_then(|v| v.parse().ok());
                    sink.profile_device = get("card.profile.device").and_then(|v| v.parse().ok());
                    sink.form_factor = get("device.form-factor");
                }
            }
            i.changed();
        })
        .param(move |_seq, kind, _index, _next, pod| {
            if kind != libspa::param::ParamType::Props {
                return;
            }
            let Some(inner) = weak_p.upgrade() else { return };
            if let Some(v) = pod_value(pod).as_ref().and_then(parse_props) {
                let mut i = inner.borrow_mut();
                i.objects = Some((id, v));
                i.changed();
            }
        })
        .register();
    if objects {
        node.subscribe_params(&[libspa::param::ParamType::Props]);
        node.enum_params(0, Some(libspa::param::ParamType::Props), 0, u32::MAX);
    }
    let mut i = inner.borrow_mut();
    if objects {
        i.objects_node = Some(id);
    }
    i.nodes.insert(id, (node, listener));
}

fn bind_device(inner: &Rc<RefCell<Inner>>, id: u32, dev: PwDevice) {
    let weak = Rc::downgrade(inner);
    let weak_p = weak.clone();
    let listener = dev
        .add_listener_local()
        .info(move |info| {
            let Some(inner) = weak.upgrade() else { return };
            let mut i = inner.borrow_mut();
            let d = i.devices.entry(id).or_insert_with(|| Device { id, ..Device::default() });
            if info.change_mask().contains(pipewire::device::DeviceChangeMask::PROPS) {
                d.form_factor = info.props().and_then(|p| p.get("device.form-factor")).map(str::to_string);
            }
            i.changed();
        })
        .param(move |_seq, kind, index, _next, pod| {
            if kind != libspa::param::ParamType::Route {
                return;
            }
            let Some(inner) = weak_p.upgrade() else { return };
            let mut i = inner.borrow_mut();
            let d = i.devices.entry(id).or_insert_with(|| Device { id, ..Device::default() });
            if index == 0 {
                d.routes.clear();
            }
            if let Some(r) = pod_value(pod).as_ref().and_then(parse_route) {
                d.routes.push(r);
            }
            i.changed();
        })
        .register();
    dev.subscribe_params(&[libspa::param::ParamType::Route]);
    dev.enum_params(0, Some(libspa::param::ParamType::Route), 0, u32::MAX);
    inner.borrow_mut().pw_devices.insert(id, (dev, listener));
}

#[cfg(test)]
mod tests {
    use super::*;
    use libspa::pod::deserialize::PodDeserializer;
    use libspa::sys as spa_sys;
    use libspa::utils::Id;

    fn deserialize(bytes: &[u8]) -> Value {
        PodDeserializer::deserialize_from::<Value>(bytes).expect("a pod").1
    }

    #[test]
    fn props_pod_round_trips() {
        let bytes = props_pod(&[(0, [1.0, 2.0, 3.0, 0.5, 10.0, 1.0, 7.0]), (63, [0.0; 7])]);
        let v = parse_props(&deserialize(&bytes)).expect("objects");
        assert_eq!(v[0], [1.0, 2.0, 3.0, 0.5, 10.0, 1.0, 7.0]);
        assert_eq!(v[63], [0.0; 7]);
        assert!(v[1..63].iter().all(|o| *o == [0.0; 7]));
    }

    #[test]
    fn props_pod_orders_controls_commit_last() {
        let bytes = props_pod(&[(0, [0.0; 7]), (63, [0.0; 7])]);
        let Value::Object(o) = deserialize(&bytes) else { panic!("an object") };
        assert_eq!((o.type_, o.id), (spa_sys::SPA_TYPE_OBJECT_Props, spa_sys::SPA_PARAM_Props));
        let Value::Struct(items) = &o.properties.iter().find(|p| p.key == spa_sys::SPA_PROP_params).expect("params").value else {
            panic!("a struct")
        };
        let names: Vec<&str> = items.iter().filter_map(|v| if let Value::String(s) = v { Some(s.as_str()) } else { None }).collect();
        let want: Vec<String> = [1, 64].iter().flat_map(|n| OBJ_CONTROLS.iter().map(move |c| format!("obj:{c} {n}"))).collect();
        assert_eq!(names, want);
        assert!(items.iter().skip(1).step_by(2).all(|v| matches!(v, Value::Float(_))), "values are Float pods");
    }

    #[test]
    fn parse_props_reads_doubles_and_ignores_other_controls() {
        let v = Value::Object(Object {
            type_: spa_sys::SPA_TYPE_OBJECT_Props,
            id: spa_sys::SPA_PARAM_Props,
            properties: vec![Property {
                key: spa_sys::SPA_PROP_params,
                flags: PropertyFlags::empty(),
                value: Value::Struct(vec![
                    Value::String("dec:Serial".into()),
                    Value::Float(58.0),
                    Value::String("obj:Gain 2".into()),
                    Value::Double(0.25),
                    Value::String("obj:Commit 2".into()),
                    Value::Int(3),
                ]),
            }],
        });
        let o = parse_props(&v).unwrap();
        assert_eq!((o[1][3], o[1][6]), (0.25, 3.0));
        assert_eq!(parse_props(&Value::Int(1)), None);
    }

    fn route(direction: u32, device: i32, info: Vec<Value>) -> Value {
        let prop = |key, value| Property { key, flags: PropertyFlags::empty(), value };
        Value::Object(Object {
            type_: spa_sys::SPA_TYPE_OBJECT_ParamRoute,
            id: spa_sys::SPA_PARAM_Route,
            properties: vec![
                prop(spa_sys::SPA_PARAM_ROUTE_direction, Value::Id(Id(direction))),
                prop(spa_sys::SPA_PARAM_ROUTE_device, Value::Int(device)),
                prop(spa_sys::SPA_PARAM_ROUTE_info, Value::Struct(info)),
            ],
        })
    }

    #[test]
    fn parse_route_reads_direction_device_and_port_type() {
        let s = |x: &str| Value::String(x.into());
        let info = vec![Value::Int(2), s("port.type"), s("headset"), s("port.availability"), s("yes")];
        assert_eq!(
            parse_route(&route(spa_sys::SPA_DIRECTION_OUTPUT, 3, info.clone())),
            Some(Route { output: true, device: 3, port_type: Some("headset".into()) })
        );
        assert_eq!(parse_route(&route(spa_sys::SPA_DIRECTION_INPUT, 3, info)).map(|r| r.output), Some(false));
        let no_type = vec![Value::Int(1), s("port.availability"), s("yes")];
        assert_eq!(parse_route(&route(spa_sys::SPA_DIRECTION_OUTPUT, 1, no_type)).and_then(|r| r.port_type), None);
        assert_eq!(parse_route(&Value::Int(1)), None);
    }
}
