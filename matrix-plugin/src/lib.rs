//! LADSPA plugins for the PipeWire Master, v2 (see docs/plan-v2.md):
//!
//! - `master`: channel beds on the 35 PipeWire positions -> the device's
//!   speakers.
//! - `master_decoder`: a 64-channel 7th-order Ambisonics scene (ACN/SN3D) ->
//!   the device's speakers, for apps that send Ambisonics.
//! - `master_objects`: positioned mono objects -> the 7th-order scene -> the
//!   device's speakers.
//!
//! All have 35 outputs (`Out <pos>`); only the device's positions carry
//! signal. The renderer is lsa-core's (`../core`, `render::Instance`); this
//! crate is the LADSPA, PipeWire and WirePlumber glue: the descriptors and
//! ports here, the WirePlumber script's state file, settings.ini and the
//! status file in `wp_state.rs`. The script bumps the `Serial` control when
//! the files change. `run()` never allocates, frees, locks or does I/O.
//!
//! Ports: inputs, then 35 outputs, then `Serial` (in), `Applied` (out: the
//! serial being rendered) and `latency` (out: added latency in samples), then
//! Master Objects' controls.

#[doc(hidden)]
pub mod ffi; // public only so the Rust tests can call the plugin through its C ABI
#[cfg(test)]
mod headphone_tests;
mod wp_state;

// lsa-core's modules, under the paths the plugin's own code and tests use
// (`crate::config`, `crate::hrtf`, ...).
#[allow(unused_imports)]
use lsa_core::{cache, config, crossover, ctc, design, engine, eq, eqk, fused, geometry, hash, hrtf, kernel, limiter, objects, positions, render, sh, virt, worker};

use std::ffi::{CString, c_char, c_int, c_ulong, c_void};
use std::ptr;
use std::sync::OnceLock;

use positions::{NAMES, N_POS};
use render::{DenormalGuard, Instance, Sink};

/// The three plugins in this library, in descriptor order (their
/// `implementation_data`).
fn from_data(data: *mut c_void) -> Sink {
    match data as usize {
        1 => Sink::Decoder,
        2 => Sink::Objects,
        _ => Sink::Master,
    }
}

fn data(kind: Sink) -> *mut c_void {
    (kind as usize) as *mut c_void
}

fn inputs(kind: Sink) -> Vec<String> {
    match kind {
        Sink::Master => NAMES.iter().map(|s| format!("In {s}")).collect(),
        Sink::Decoder => (0..sh::NCH).map(|c| format!("ACN {c}")).collect(),
        Sink::Objects => (1..=objects::MAX_OBJECTS).map(|k| format!("Object {k}")).collect(),
    }
}

/// Control ports after Serial, Applied, latency.
fn extra_controls(kind: Sink) -> usize {
    if kind == Sink::Objects { objects::MAX_OBJECTS * objects::CONTROLS } else { 0 }
}

// ---------------------------------------------------------------- descriptors

/// A descriptor plus the storage its pointers refer to.
struct Plugin {
    desc: ffi::Descriptor,
    _strings: Vec<CString>,
    _port_names: Vec<CString>,
    _name_ptrs: Vec<*const c_char>,
    _port_desc: Vec<c_int>,
    _hints: Vec<ffi::PortRangeHint>,
}

// Built once and never mutated; the raw pointers refer to heap data owned by
// the same `Plugin`.
unsafe impl Send for Plugin {}
unsafe impl Sync for Plugin {}

fn build(kind: Sink) -> Plugin {
    let (id, name) = match kind {
        Sink::Master => (1, "Master: channel beds -> the device's speakers"),
        Sink::Decoder => (2, "Master Ambisonics: 7th-order scene -> the device's speakers"),
        Sink::Objects => (3, "Master Objects: positioned mono objects -> 7th-order scene -> the device's speakers"),
    };
    let strings: Vec<CString> = [kind.label(), name, "Linux Spatial Audio (generate.py)", "None"]
        .iter()
        .map(|s| CString::new(*s).unwrap())
        .collect();

    let mut port_names = Vec::new();
    let mut port_desc = Vec::new();
    let mut hints = Vec::new();
    let no_hint = || ffi::PortRangeHint { hint_descriptor: 0, lower_bound: 0.0, upper_bound: 0.0 };
    let mut add = |n: String, d: c_int, h: ffi::PortRangeHint| {
        port_names.push(CString::new(n).unwrap());
        port_desc.push(d);
        hints.push(h);
    };
    for n in inputs(kind) {
        add(n, ffi::PORT_INPUT | ffi::PORT_AUDIO, no_hint());
    }
    for s in NAMES {
        add(format!("Out {s}"), ffi::PORT_OUTPUT | ffi::PORT_AUDIO, no_hint());
    }
    let serial_hint = ffi::PortRangeHint {
        hint_descriptor: ffi::HINT_BOUNDED_BELOW | ffi::HINT_INTEGER | ffi::HINT_DEFAULT_0,
        lower_bound: 0.0,
        upper_bound: 0.0,
    };
    add("Serial".into(), ffi::PORT_INPUT | ffi::PORT_CONTROL, serial_hint);
    add("Applied".into(), ffi::PORT_OUTPUT | ffi::PORT_CONTROL, no_hint());
    add("latency".into(), ffi::PORT_OUTPUT | ffi::PORT_CONTROL, no_hint());
    if kind == Sink::Objects {
        let bounded = |lo: f32, hi: f32, d: c_int| ffi::PortRangeHint {
            hint_descriptor: ffi::HINT_BOUNDED_BELOW | ffi::HINT_BOUNDED_ABOVE | d,
            lower_bound: lo,
            upper_bound: hi,
        };
        for k in 1..=objects::MAX_OBJECTS {
            for (c, name) in objects::CONTROL_NAMES.iter().enumerate() {
                let h = match c {
                    0..=2 => bounded(-10_000.0, 10_000.0, ffi::HINT_DEFAULT_0), // metres
                    3 => bounded(0.0, 16.0, ffi::HINT_DEFAULT_1),              // gain
                    4 => bounded(0.0, 60_000.0, ffi::HINT_DEFAULT_0),          // ramp, ms
                    5 => bounded(0.0, 1.0, ffi::HINT_TOGGLED | ffi::HINT_DEFAULT_0),
                    _ => serial_hint,                                          // commit
                };
                add(format!("{name} {k}"), ffi::PORT_INPUT | ffi::PORT_CONTROL, h);
            }
        }
    }
    let name_ptrs: Vec<*const c_char> = port_names.iter().map(|s| s.as_ptr()).collect();

    let desc = ffi::Descriptor {
        unique_id: id,
        label: strings[0].as_ptr(),
        properties: ffi::PROPERTY_REALTIME | ffi::PROPERTY_HARD_RT_CAPABLE | ffi::PROPERTY_INPLACE_BROKEN,
        name: strings[1].as_ptr(),
        maker: strings[2].as_ptr(),
        copyright: strings[3].as_ptr(),
        port_count: port_desc.len() as c_ulong,
        port_descriptors: port_desc.as_ptr(),
        port_names: name_ptrs.as_ptr(),
        port_range_hints: hints.as_ptr(),
        implementation_data: data(kind),
        instantiate: Some(instantiate),
        connect_port: Some(connect_port),
        activate: Some(activate),
        run: Some(run),
        run_adding: None,
        set_run_adding_gain: None,
        deactivate: None,
        cleanup: Some(cleanup),
    };
    Plugin {
        desc,
        _strings: strings,
        _port_names: port_names,
        _name_ptrs: name_ptrs,
        _port_desc: port_desc,
        _hints: hints,
    }
}

static PLUGINS: OnceLock<[Plugin; 3]> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const ffi::Descriptor {
    let plugins = PLUGINS.get_or_init(|| {
        engine::map_code();
        [build(Sink::Master), build(Sink::Decoder), build(Sink::Objects)]
    });
    plugins.get(index as usize).map_or(ptr::null(), |p| &p.desc)
}

// ---------------------------------------------------------------- instances

/// One plugin instance: the renderer and the ports it reads and writes.
struct Handle {
    inst: Instance,
    n_in: usize,
    /// Audio inputs, 35 outputs, Serial, Applied, latency, then Master
    /// Objects' controls.
    ports: Vec<*mut f32>,
}

unsafe extern "C" fn instantiate(desc: *const ffi::Descriptor, rate: c_ulong) -> ffi::Handle {
    let sink = from_data(unsafe { (*desc).implementation_data });
    let rate_hz = rate.clamp(1, u32::MAX as c_ulong) as u32;
    // Never builds HRTF tables here (a pending stand-in instead): instantiate
    // runs on PipeWire's main thread.
    let Some(inst) = Instance::new(sink, rate_hz, Box::new(wp_state::WpSource::new(sink.label()))) else {
        return ptr::null_mut();
    };
    let n_in = sink.n_in();
    let h = Handle { inst, n_in, ports: vec![ptr::null_mut(); n_in + N_POS + 3 + extra_controls(sink)] };
    Box::into_raw(Box::new(h)) as ffi::Handle
}

unsafe extern "C" fn connect_port(h: ffi::Handle, port: c_ulong, data: *mut f32) {
    let s = unsafe { &mut *(h as *mut Handle) };
    if let Some(p) = s.ports.get_mut(port as usize) {
        *p = data;
    }
}

unsafe extern "C" fn activate(h: ffi::Handle) {
    let s = unsafe { &mut *(h as *mut Handle) };
    let latency = s.inst.activate();
    // filter-graph reads the latency port right after activate.
    let lat = s.ports[s.n_in + N_POS + 2];
    if !lat.is_null() {
        unsafe { *lat = latency as f32 };
    }
}

/// Real-time safe: no allocation, no frees, no locks, no I/O.
unsafe extern "C" fn run(h: ffi::Handle, n: c_ulong) {
    let s = unsafe { &mut *(h as *mut Handle) };
    let n = n as usize;
    if n == 0 || s.ports.iter().any(|p| p.is_null()) {
        return;
    }
    let _denormals = DenormalGuard::new();
    let n_in = s.n_in;
    s.inst.begin(unsafe { *s.ports[n_in + N_POS] });
    if let Some(o) = s.inst.objects_mut() {
        unsafe { o.read_controls(&s.ports[n_in + N_POS + 3..]) };
    }
    let mut ins = [ptr::null::<f32>(); 64];
    for (d, &p) in ins.iter_mut().zip(&s.ports[..n_in]) {
        *d = p;
    }
    let (applied, latency) = unsafe { s.inst.render(&ins[..n_in], &s.ports[n_in..n_in + N_POS], n) };
    unsafe {
        *s.ports[n_in + N_POS + 1] = applied as f32;
        *s.ports[n_in + N_POS + 2] = latency as f32;
    }
}

unsafe extern "C" fn cleanup(h: ffi::Handle) {
    // The renderer stops its worker and frees what it holds (`Instance`'s Drop).
    drop(unsafe { Box::from_raw(h as *mut Handle) });
}
