//! LADSPA plugins for the PipeWire Master, v2 (see docs/plan-v2.md):
//!
//! - `master`: channel beds on the 35 PipeWire positions -> the device's
//!   speakers.
//! - `master_decoder`: a 64-channel 7th-order Ambisonics scene (ACN/SN3D) ->
//!   the device's speakers, for apps that send Ambisonics.
//!
//! Both have 35 outputs (`Out <pos>`); only the device's positions carry
//! signal. What to render comes from two files (see `config.rs`); the
//! WirePlumber script bumps the `Serial` control when they change. A worker
//! thread builds the new design and `run()` crossfades to it. `run()` never
//! allocates, frees, locks or does I/O.
//!
//! Ports: inputs, then 35 outputs, then `Serial` (in), `Applied` (out: the
//! serial being rendered) and `latency` (out: added latency in samples).

mod config;
mod design;
#[doc(hidden)]
pub mod ffi; // public only so the Rust tests can call the plugin through its C ABI
mod geometry;
mod kernel;
mod limiter;
mod positions;
mod sh;
mod worker;

use std::ffi::{CString, c_char, c_int, c_ulong, c_void};
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::thread::{JoinHandle, Thread};

use config::Config;
use design::Kind;
use kernel::{Plan, TILE};
use limiter::Limiter;
use positions::{NAMES, N_POS};
use worker::{RenderSet, Shared};

const _: () = assert!(N_POS <= 64 && sh::NCH <= 64, "channels must fit the u64 masks");

/// Crossfade between designs.
const FADE_S: f32 = 0.020;
/// The old design is rendered in chunks of this many samples during a fade.
const CHUNK: usize = 1024;

impl Kind {
    fn from_data(data: *mut c_void) -> Kind {
        if data as usize == 1 { Kind::Decoder } else { Kind::Master }
    }

    fn data(self) -> *mut c_void {
        (self as usize) as *mut c_void
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Master => "master",
            Kind::Decoder => "master_decoder",
        }
    }

    fn inputs(self) -> Vec<String> {
        match self {
            Kind::Master => NAMES.iter().map(|s| format!("In {s}")).collect(),
            Kind::Decoder => (0..sh::NCH).map(|c| format!("ACN {c}")).collect(),
        }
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

// Built once and never mutated; the raw pointers refer to heap data owned by
// the same `Plugin`.
unsafe impl Send for Plugin {}
unsafe impl Sync for Plugin {}

fn build(kind: Kind) -> Plugin {
    let (id, name) = match kind {
        Kind::Master => (1, "Master: channel beds -> the device's speakers"),
        Kind::Decoder => (2, "Master Ambisonics: 7th-order scene -> the device's speakers"),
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
    for n in kind.inputs() {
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

static PLUGINS: OnceLock<[Plugin; 2]> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const ffi::Descriptor {
    let plugins = PLUGINS.get_or_init(|| [build(Kind::Master), build(Kind::Decoder)]);
    plugins.get(index as usize).map_or(ptr::null(), |p| &p.desc)
}

// ---------------------------------------------------------------- instances

struct Instance {
    n_in: usize,
    /// Audio inputs, 35 outputs, Serial, Applied, latency.
    ports: Vec<*mut f32>,
    ins: Vec<*const f32>,
    outs: Vec<*mut f32>,
    tile: kernel::TileFn,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    worker_thread: Option<Thread>,
    current: *mut RenderSet,
    /// The previous set while a crossfade runs, else null.
    fading: *mut RenderSet,
    fade_pos: usize,
    fade_len: usize,
    /// The old set's outputs during a fade: N_POS x CHUNK.
    scratch: Vec<f32>,
    last_serial: f32,
    limiter: Limiter,
}

impl Instance {
    fn serial_port(&self) -> usize {
        self.n_in + N_POS
    }
}

unsafe extern "C" fn instantiate(desc: *const ffi::Descriptor, rate: c_ulong) -> ffi::Handle {
    let kind = Kind::from_data(unsafe { (*desc).implementation_data });
    let n_in = kind.n_in();
    let cfg = Config::load();
    let design = match worker::build(kind, &cfg) {
        Ok(d) => d,
        Err(e) => {
            worker::write_status(kind.label(), &cfg, None, Some(&e));
            // Fall back to plain stereo so the Master still plays.
            match worker::build(kind, &Config::from_text("", "")) {
                Ok(d) => d,
                Err(_) => return ptr::null_mut(),
            }
        }
    };
    worker::write_status(kind.label(), &cfg, Some(&design), None);
    let shared = Arc::new(Shared::new(kind, kind.label(), cfg.serial));
    let worker = worker::spawn(shared.clone(), cfg.serial).ok();
    let worker_thread = worker.as_ref().map(|h| h.thread().clone());
    let rate = rate.max(1) as f32;
    let inst = Instance {
        n_in,
        ports: vec![ptr::null_mut(); n_in + N_POS + 3],
        ins: vec![ptr::null(); n_in],
        outs: vec![ptr::null_mut(); N_POS],
        tile: kernel::select(),
        shared,
        worker,
        worker_thread,
        current: RenderSet::boxed(design, cfg.serial, n_in),
        fading: ptr::null_mut(),
        fade_pos: 0,
        fade_len: ((FADE_S * rate) as usize).max(1),
        scratch: vec![0.0; N_POS * CHUNK],
        last_serial: cfg.serial as f32,
        limiter: Limiter::new(rate),
    };
    Box::into_raw(Box::new(inst)) as ffi::Handle
}

unsafe extern "C" fn connect_port(h: ffi::Handle, port: c_ulong, data: *mut f32) {
    let s = unsafe { &mut *(h as *mut Instance) };
    if let Some(p) = s.ports.get_mut(port as usize) {
        *p = data;
    }
}

unsafe extern "C" fn activate(h: ffi::Handle) {
    let s = unsafe { &mut *(h as *mut Instance) };
    s.limiter.reset();
    // filter-graph reads the latency port right after activate.
    let lat = s.ports[s.n_in + N_POS + 2];
    if !lat.is_null() {
        unsafe { *lat = (&*s.current).design.latency as f32 };
    }
}

/// Flush-to-zero and denormals-are-zero for the duration of `run()`.
struct DenormalGuard(#[allow(dead_code)] u32);

impl DenormalGuard {
    fn new() -> DenormalGuard {
        #[cfg(target_arch = "x86_64")]
        {
            let mut csr: u32 = 0;
            unsafe {
                std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack, preserves_flags));
                let new = csr | 0x8040;
                std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const new, options(nostack, preserves_flags));
            }
            DenormalGuard(csr)
        }
        #[cfg(not(target_arch = "x86_64"))]
        DenormalGuard(0)
    }
}

impl Drop for DenormalGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const self.0, options(nostack, preserves_flags));
        }
    }
}

/// Renders `set` for `n` samples from `ins` into the live outputs of its plan.
///
/// # Safety
/// Pointers valid for `n` samples; outputs don't alias inputs.
unsafe fn render(tile: kernel::TileFn, plan: &Plan, ins: &[*const f32], outs: &[*mut f32], n: usize) {
    let mut t = 0;
    while t + TILE <= n {
        unsafe { tile(ins, t, outs, t, plan) };
        t += TILE;
    }
    if t < n {
        unsafe { kernel::part(ins, t, outs, t, plan, n - t) };
    }
}

fn rebuild_plan(set: &mut RenderSet, n_in: usize, active: u64) {
    if set.plan_key != Some(active) {
        set.plan.rebuild(&set.design.gains, n_in, active, set.design.live);
        set.plan_key = Some(active);
    }
}

/// Real-time safe: no allocation, no frees, no locks, no I/O.
unsafe extern "C" fn run(h: ffi::Handle, n: c_ulong) {
    let s = unsafe { &mut *(h as *mut Instance) };
    let n = n as usize;
    if n == 0 || s.ports.iter().any(|p| p.is_null()) {
        return;
    }
    let _denormals = DenormalGuard::new();
    let n_in = s.n_in;
    for (d, &p) in s.ins.iter_mut().zip(&s.ports[..n_in]) {
        *d = p;
    }
    s.outs.copy_from_slice(&s.ports[n_in..n_in + N_POS]);

    // A new configuration serial: wake the worker.
    let serial = unsafe { *s.ports[s.serial_port()] };
    if serial != s.last_serial {
        s.last_serial = serial;
        s.shared.requested.store(serial.max(0.0) as u32, Ordering::Release);
        if let Some(t) = &s.worker_thread {
            t.unpark();
        }
    }
    // A new design: start a crossfade to it.
    if s.fading.is_null() && s.shared.retired.load(Ordering::Acquire).is_null() {
        let p = s.shared.pending.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            s.fading = s.current;
            s.current = p;
            s.fade_pos = 0;
        }
    }

    let active = unsafe { kernel::active_mask(&s.ins, n) };
    let cur = unsafe { &mut *s.current };
    rebuild_plan(cur, n_in, active);
    let mut live_mask = cur.design.live;

    if s.fading.is_null() {
        // Outputs without signal are cleared every block: PipeWire's output
        // buffers rotate and nothing guarantees they keep earlier zeros.
        unsafe {
            kernel::clear_dead(&s.outs, &cur.plan, n);
            render(s.tile, &cur.plan, &s.ins, &s.outs, n);
        }
    } else {
        let old = unsafe { &mut *s.fading };
        rebuild_plan(old, n_in, active);
        live_mask |= old.design.live;
        let mut t = 0;
        while t < n {
            let len = (n - t).min(CHUNK);
            let mut ins_off = [ptr::null::<f32>(); 64];
            let mut outs_off = [ptr::null_mut::<f32>(); N_POS];
            let mut old_off = [ptr::null_mut::<f32>(); N_POS];
            for i in 0..n_in {
                ins_off[i] = unsafe { s.ins[i].add(t) };
            }
            for o in 0..N_POS {
                outs_off[o] = unsafe { s.outs[o].add(t) };
                old_off[o] = unsafe { s.scratch.as_mut_ptr().add(o * CHUNK) };
            }
            unsafe {
                kernel::clear_dead(&outs_off, &cur.plan, len);
                render(s.tile, &cur.plan, &ins_off[..n_in], &outs_off, len);
                kernel::clear_dead(&old_off, &old.plan, len);
                render(s.tile, &old.plan, &ins_off[..n_in], &old_off, len);
            }
            let step = 1.0 / s.fade_len as f32;
            for o in (0..N_POS).filter(|o| live_mask >> o & 1 != 0) {
                let new = unsafe { std::slice::from_raw_parts_mut(outs_off[o], len) };
                let prev = unsafe { std::slice::from_raw_parts(old_off[o], len) };
                for (k, (y, &x)) in new.iter_mut().zip(prev).enumerate() {
                    let w = ((s.fade_pos + k) as f32 * step).min(1.0);
                    *y = *y * w + x * (1.0 - w);
                }
            }
            s.fade_pos += len;
            t += len;
        }
        if s.fade_pos >= s.fade_len {
            // Only the worker frees memory.
            s.shared.retired.store(s.fading, Ordering::Release);
            s.fading = ptr::null_mut();
        }
    }

    let mut live = [0u8; N_POS];
    let mut n_live = 0;
    for o in 0..N_POS {
        if live_mask >> o & 1 != 0 {
            live[n_live] = o as u8;
            n_live += 1;
        }
    }
    unsafe { s.limiter.process(&s.outs, &live[..n_live], n) };

    unsafe {
        *s.ports[n_in + N_POS + 1] = cur.serial as f32;
        *s.ports[n_in + N_POS + 2] = cur.design.latency as f32;
    }
}

unsafe extern "C" fn cleanup(h: ffi::Handle) {
    let mut s = unsafe { Box::from_raw(h as *mut Instance) };
    s.shared.shutdown.store(true, Ordering::Release);
    if let Some(t) = &s.worker_thread {
        t.unpark();
    }
    if let Some(w) = s.worker.take() {
        let _ = w.join();
    }
    unsafe {
        worker::free(s.current);
        worker::free(s.fading);
        worker::free(s.shared.pending.swap(ptr::null_mut(), Ordering::AcqRel));
        worker::free(s.shared.retired.swap(ptr::null_mut(), Ordering::AcqRel));
    }
}
