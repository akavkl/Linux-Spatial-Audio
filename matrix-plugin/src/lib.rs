//! LADSPA plugins for the PipeWire Master (built and configured by generate.py):
//!
//! - `master`: the named positions -> 7th-order Ambisonics (ACN/SN3D) -> the
//!   speaker outputs. The Ambisonics bus is internal: each tile of samples is
//!   encoded into an L1-resident bus tile and decoded from it straight away.
//! - `master_decoder`: Ambisonics -> the speaker outputs, for apps that send
//!   Ambisonics themselves.
//!
//! Both have a control port `Layout` that selects the speaker layout (an
//! index into `coeffs::LAYOUTS`). The gain matrices are compiled in from
//! `coeffs.rs`, which generate.py writes.

mod coeffs;
#[doc(hidden)]
pub mod ffi; // public only so the Rust tests can call the plugin through its C ABI
mod kernel;

use std::ffi::{CString, c_char, c_int, c_ulong, c_void};
use std::ptr;
use std::sync::OnceLock;

use kernel::{Plan, TILE};

const N_POS: usize = coeffs::ENC_INPUTS.len();
const NCH: usize = coeffs::NCH;
const N_SPK: usize = coeffs::DEC_OUTPUTS.len();
const N_LAYOUTS: usize = coeffs::LAYOUTS.len();
const ALL: u64 = u64::MAX;

const _: () = assert!(N_POS <= 64 && NCH <= 64 && N_SPK <= 64, "channels must fit the u64 masks");
const _: () = assert!(coeffs::ENC_GAIN.len() == NCH * N_POS);
const _: () = assert!(coeffs::DEC_GAIN.len() == N_LAYOUTS * N_SPK * NCH);

/// Decoder gains `[N_SPK][NCH]` of one layout.
fn dec_gains(layout: usize) -> &'static [f32] {
    &coeffs::DEC_GAIN[layout * N_SPK * NCH..(layout + 1) * N_SPK * NCH]
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Master,
    Decoder,
}

impl Kind {
    fn from_data(data: *mut c_void) -> Kind {
        if data as usize == 1 { Kind::Decoder } else { Kind::Master }
    }

    fn data(self) -> *mut c_void {
        (self as usize) as *mut c_void
    }

    fn inputs(self) -> Vec<String> {
        match self {
            Kind::Master => coeffs::ENC_INPUTS.iter().map(|s| format!("In {s}")).collect(),
            Kind::Decoder => (0..NCH).map(|c| format!("ACN {c}")).collect(),
        }
    }

    fn outputs(self) -> Vec<String> {
        coeffs::DEC_OUTPUTS.iter().map(|s| format!("Out {s}")).collect()
    }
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

// The descriptor is built once and never mutated; the raw pointers only refer
// to heap data owned by the same `Plugin`.
unsafe impl Send for Plugin {}
unsafe impl Sync for Plugin {}

fn build(kind: Kind) -> Plugin {
    let (id, label, name) = match kind {
        Kind::Master => (1, "master", "Master: positions -> 7th-order Ambisonics -> speakers"),
        Kind::Decoder => (2, "master_decoder", "Master Ambisonics decoder (speaker layouts)"),
    };
    let strings: Vec<CString> = [label, name, "Linux Spatial Audio (generate.py)", "None"]
        .iter()
        .map(|s| CString::new(*s).unwrap())
        .collect();

    let mut port_names = Vec::new();
    let mut port_desc = Vec::new();
    let mut hints = Vec::new();
    let no_hint = || ffi::PortRangeHint { hint_descriptor: 0, lower_bound: 0.0, upper_bound: 0.0 };
    for n in kind.inputs() {
        port_names.push(CString::new(n).unwrap());
        port_desc.push(ffi::PORT_INPUT | ffi::PORT_AUDIO);
        hints.push(no_hint());
    }
    for n in kind.outputs() {
        port_names.push(CString::new(n).unwrap());
        port_desc.push(ffi::PORT_OUTPUT | ffi::PORT_AUDIO);
        hints.push(no_hint());
    }
    port_names.push(CString::new("Layout").unwrap());
    port_desc.push(ffi::PORT_INPUT | ffi::PORT_CONTROL);
    hints.push(ffi::PortRangeHint {
        hint_descriptor: ffi::HINT_BOUNDED_BELOW | ffi::HINT_BOUNDED_ABOVE | ffi::HINT_INTEGER | ffi::HINT_DEFAULT_0,
        lower_bound: 0.0,
        upper_bound: (N_LAYOUTS - 1) as f32,
    });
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
        implementation_data: kind.data(),
        instantiate: Some(instantiate),
        connect_port: Some(connect_port),
        activate: None,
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

static PLUGINS: OnceLock<[Plugin; 2]> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const ffi::Descriptor {
    let plugins = PLUGINS.get_or_init(|| [build(Kind::Master), build(Kind::Decoder)]);
    plugins.get(index as usize).map_or(ptr::null(), |p| &p.desc)
}

// ---------------------------------------------------------------- instances

/// One tile of one Ambisonics channel, aligned for vector loads.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct BusTile([f32; TILE]);

struct Instance {
    kind: Kind,
    n_in: usize,
    /// Audio inputs, audio outputs, then the Layout control.
    ports: Vec<*mut f32>,
    ins: Vec<*const f32>,
    outs: Vec<*mut f32>,
    tile: kernel::TileFn,
    /// Ambisonics channels each layout's decoder reads.
    needed_bus: [u64; N_LAYOUTS],
    /// Positions -> Ambisonics bus (Master only), and the (active-input mask,
    /// layout) it was built for.
    enc: Plan,
    enc_key: Option<(u64, usize)>,
    /// Storage of the Master's internal bus, one tile per Ambisonics channel;
    /// only accessed through `bus_out` / `bus_in`.
    _bus: Vec<BusTile>,
    bus_out: Vec<*mut f32>,
    bus_in: Vec<*const f32>,
    /// Ambisonics -> speakers, and the (active-channel mask, layout) it was built for.
    dec: Plan,
    dec_key: Option<(u64, usize)>,
}

unsafe extern "C" fn instantiate(desc: *const ffi::Descriptor, _rate: c_ulong) -> ffi::Handle {
    let kind = Kind::from_data(unsafe { (*desc).implementation_data });
    let n_in = kind.inputs().len();
    let mut needed_bus = [0u64; N_LAYOUTS];
    for (layout, mask) in needed_bus.iter_mut().enumerate() {
        for row in dec_gains(layout).chunks_exact(NCH) {
            for (c, &g) in row.iter().enumerate() {
                if g != 0.0 {
                    *mask |= 1 << c;
                }
            }
        }
    }
    let master = kind == Kind::Master;
    let mut bus = vec![BusTile([0.0; TILE]); if master { NCH } else { 0 }];
    let bus_out: Vec<*mut f32> = bus.iter_mut().map(|t| t.0.as_mut_ptr()).collect();
    let bus_in: Vec<*const f32> = bus_out.iter().map(|&p| p as *const f32).collect();
    let inst = Instance {
        kind,
        n_in,
        ports: vec![ptr::null_mut(); n_in + N_SPK + 1],
        ins: vec![ptr::null(); n_in],
        outs: vec![ptr::null_mut(); N_SPK],
        tile: kernel::select(),
        needed_bus,
        enc: Plan::with_capacity(if master { N_POS } else { 0 }, if master { NCH } else { 0 }),
        enc_key: None,
        _bus: bus,
        bus_out,
        bus_in,
        dec: Plan::with_capacity(NCH, N_SPK),
        dec_key: None,
    };
    Box::into_raw(Box::new(inst)) as ffi::Handle
}

unsafe extern "C" fn connect_port(h: ffi::Handle, port: c_ulong, data: *mut f32) {
    let s = unsafe { &mut *(h as *mut Instance) };
    if let Some(p) = s.ports.get_mut(port as usize) {
        *p = data;
    }
}

/// Real-time safe: no allocation, no locks.
unsafe extern "C" fn run(h: ffi::Handle, n: c_ulong) {
    let s = unsafe { &mut *(h as *mut Instance) };
    let n = n as usize;
    if n == 0 || s.ports.iter().any(|p| p.is_null()) {
        return;
    }
    let n_in = s.n_in;
    for (d, &p) in s.ins.iter_mut().zip(&s.ports[..n_in]) {
        *d = p;
    }
    s.outs.copy_from_slice(&s.ports[n_in..n_in + N_SPK]);
    let v = unsafe { *s.ports[n_in + N_SPK] };
    let layout = (v.round().max(0.0) as usize).min(N_LAYOUTS - 1);
    let active = unsafe { kernel::active_mask(&s.ins, n) };

    match s.kind {
        Kind::Decoder => {
            if s.dec_key != Some((active, layout)) {
                s.dec.rebuild(dec_gains(layout), NCH, active, ALL);
                s.dec_key = Some((active, layout));
            }
            unsafe { kernel::clear_dead(&s.outs, &s.dec, n) };
            let mut t = 0;
            while t + TILE <= n {
                unsafe { (s.tile)(&s.ins, t, &s.outs, t, &s.dec) };
                t += TILE;
            }
            if t < n {
                unsafe { kernel::part(&s.ins, t, &s.outs, t, &s.dec, n - t) };
            }
        }
        Kind::Master => {
            // Encode only the Ambisonics channels this layout's decoder reads,
            // and decode only the channels the encoder produced.
            if s.enc_key != Some((active, layout)) {
                s.enc.rebuild(&coeffs::ENC_GAIN, N_POS, active, s.needed_bus[layout]);
                s.enc_key = Some((active, layout));
            }
            let bus_mask = s.enc.live_mask;
            if s.dec_key != Some((bus_mask, layout)) {
                s.dec.rebuild(dec_gains(layout), NCH, bus_mask, ALL);
                s.dec_key = Some((bus_mask, layout));
            }
            unsafe { kernel::clear_dead(&s.outs, &s.dec, n) };
            if s.dec.live_out.is_empty() {
                return;
            }
            let mut t = 0;
            while t + TILE <= n {
                unsafe {
                    (s.tile)(&s.ins, t, &s.bus_out, 0, &s.enc);
                    (s.tile)(&s.bus_in, 0, &s.outs, t, &s.dec);
                }
                t += TILE;
            }
            if t < n {
                unsafe {
                    kernel::part(&s.ins, t, &s.bus_out, 0, &s.enc, n - t);
                    kernel::part(&s.bus_in, 0, &s.outs, t, &s.dec, n - t);
                }
            }
        }
    }
}

unsafe extern "C" fn cleanup(h: ffi::Handle) {
    drop(unsafe { Box::from_raw(h as *mut Instance) });
}
