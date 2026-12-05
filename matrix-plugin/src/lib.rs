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
//! thread builds the new design; `run()` prepares its filter state a bounded
//! slice per call while the current design plays (`engine::State::prepare`),
//! then crossfades to it. `run()` never allocates, frees, locks or does I/O.
//!
//! Ports: inputs, then 35 outputs, then `Serial` (in), `Applied` (out: the
//! serial being rendered) and `latency` (out: added latency in samples).

mod cache;
mod config;
mod ctc;
mod design;
mod engine;
#[doc(hidden)]
pub mod ffi; // public only so the Rust tests can call the plugin through its C ABI
mod geometry;
mod hash;
#[cfg(test)]
mod headphone_tests;
mod hrtf;
mod kernel;
mod limiter;
mod mysofa;
mod objects;
mod positions;
mod sh;
mod virt;
mod worker;

use std::ffi::{CString, c_char, c_int, c_ulong, c_void};
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::thread::{JoinHandle, Thread};

use config::Config;
use design::Kind;
use engine::{History, Mixed};
use kernel::{Plan, TILE};
use limiter::Limiter;
use positions::{NAMES, N_POS};
use worker::{RenderSet, Shared};

const _: () = assert!(N_POS <= 64 && sh::NCH <= 64, "channels must fit the u64 masks");

/// Crossfade between designs.
const FADE_S: f32 = 0.020;
/// Headroom (beds): an input counts as carrying signal for this long after
/// its last non-zero sample. The gain goes down to a lower target over DROP_S
/// and up to a higher one over GLIDE_S; after silence (nothing carried signal
/// for HOLD_S, as at an instance's start) it starts at its target.
const HOLD_S: f32 = 2.0;
const GLIDE_S: f32 = 0.5;
const DROP_S: f32 = 0.005;

/// Blocks are rendered in chunks of at most this many samples (crossfades,
/// delayed gain-path inputs).
pub(crate) const CHUNK: usize = 1024;

/// The three plugins in this library. `master_objects` renders its scene
/// with the scene's designs (`Kind::Decoder`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PluginKind {
    Master,
    Decoder,
    Objects,
}

impl PluginKind {
    fn from_data(data: *mut c_void) -> PluginKind {
        match data as usize {
            1 => PluginKind::Decoder,
            2 => PluginKind::Objects,
            _ => PluginKind::Master,
        }
    }

    fn data(self) -> *mut c_void {
        (self as usize) as *mut c_void
    }

    fn label(self) -> &'static str {
        match self {
            PluginKind::Master => "master",
            PluginKind::Decoder => "master_decoder",
            PluginKind::Objects => "master_objects",
        }
    }

    fn design(self) -> Kind {
        match self {
            PluginKind::Master => Kind::Master,
            PluginKind::Decoder | PluginKind::Objects => Kind::Decoder,
        }
    }

    fn n_in(self) -> usize {
        match self {
            PluginKind::Objects => objects::MAX_OBJECTS,
            k => k.design().n_in(),
        }
    }

    fn inputs(self) -> Vec<String> {
        match self {
            PluginKind::Master => NAMES.iter().map(|s| format!("In {s}")).collect(),
            PluginKind::Decoder => (0..sh::NCH).map(|c| format!("ACN {c}")).collect(),
            PluginKind::Objects => (1..=objects::MAX_OBJECTS).map(|k| format!("Object {k}")).collect(),
        }
    }

    /// Control ports after Serial, Applied, latency.
    fn extra_controls(self) -> usize {
        if self == PluginKind::Objects { objects::MAX_OBJECTS * objects::CONTROLS } else { 0 }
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

fn build(kind: PluginKind) -> Plugin {
    let (id, name) = match kind {
        PluginKind::Master => (1, "Master: channel beds -> the device's speakers"),
        PluginKind::Decoder => (2, "Master Ambisonics: 7th-order scene -> the device's speakers"),
        PluginKind::Objects => (3, "Master Objects: positioned mono objects -> 7th-order scene -> the device's speakers"),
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
    if kind == PluginKind::Objects {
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

static PLUGINS: OnceLock<[Plugin; 3]> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn ladspa_descriptor(index: c_ulong) -> *const ffi::Descriptor {
    let plugins = PLUGINS.get_or_init(|| [build(PluginKind::Master), build(PluginKind::Decoder), build(PluginKind::Objects)]);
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
    /// A new set whose filter state is being prepared (`engine::State::prepare`)
    /// before its crossfade, else null.
    preparing: *mut RenderSet,
    /// Time of the next sample (`engine::CLOCK_START` + samples rendered).
    clock: u64,
    fade_pos: usize,
    fade_len: usize,
    /// The old set's outputs during a fade: N_POS x CHUNK.
    scratch: Vec<f32>,
    /// Gain-path inputs read `gain_delay` samples late: n_in x CHUNK.
    delayed: Vec<f32>,
    /// The last RING samples of every input: primes filter engines and feeds
    /// delayed gain paths. Kept only while the current or fading design has
    /// filters (`hist_on`); a filter design swapped in after a gain-only one
    /// starts from silence.
    hist: History,
    hist_on: bool,
    last_serial: f32,
    limiter: Limiter,
    /// `master_objects`: the objects' state, the encoded scene (NCH x MAX_N),
    /// and the latency the encoder adds (half the interpolator).
    objects: Option<Box<objects::Objects>>,
    scene: Vec<f32>,
    extra_latency: u32,
    /// Beds' headroom: on for `master` only (its inputs are independent
    /// channels; the scene's are not). Samples since each input last carried
    /// signal, the current gain, its target and per-sample step, and what the
    /// target was computed for (design, inputs carrying signal).
    headroom: bool,
    quiet: [u32; 64],
    hold: u32,
    glide: f32,
    hr_gain: f32,
    hr_target: f32,
    hr_step: f32,
    hr_key: (usize, u64),
    drop: f32,
}

impl Instance {
    fn serial_port(&self) -> usize {
        self.n_in + N_POS
    }
}

unsafe extern "C" fn instantiate(desc: *const ffi::Descriptor, rate: c_ulong) -> ffi::Handle {
    let plugin = PluginKind::from_data(unsafe { (*desc).implementation_data });
    let kind = plugin.design();
    let n_in = plugin.n_in();
    let cfg = Config::load();
    let rate_hz = rate.clamp(1, u32::MAX as c_ulong) as u32;
    let objs = (plugin == PluginKind::Objects)
        .then(|| Box::new(objects::Objects::new(rate_hz as f64, cfg.object_max_distance, cfg.object_min_distance)));
    let extra_latency = objs.as_ref().map_or(0, |o| o.latency() as u32);
    let mut sh = Shared::new(kind, plugin.label(), rate_hz, cfg.serial);
    sh.extra_latency = extra_latency;
    let shared = Arc::new(sh);
    // Never builds HRTF tables here (a pending stand-in instead): instantiate
    // runs on PipeWire's main thread.
    let design = match worker::build(kind, &cfg, rate_hz, false) {
        Ok(d) => d,
        Err(e) => {
            worker::write_status(&shared, &cfg, None, Some(&e), "");
            // Fall back to plain stereo so the Master still plays.
            match worker::build(kind, &Config::from_text("", ""), rate_hz, false) {
                Ok(d) => d,
                Err(_) => return ptr::null_mut(),
            }
        }
    };
    worker::write_status(&shared, &cfg, Some(&design), None, "");
    let worker = worker::spawn(shared.clone(), cfg.clone(), design.clone()).ok();
    let worker_thread = worker.as_ref().map(|h| h.thread().clone());
    let rate = rate_hz as f32;
    let inst = Instance {
        n_in,
        ports: vec![ptr::null_mut(); n_in + N_POS + 3 + plugin.extra_controls()],
        ins: vec![ptr::null(); n_in],
        outs: vec![ptr::null_mut(); N_POS],
        tile: kernel::select(),
        shared,
        worker,
        worker_thread,
        current: RenderSet::boxed(design, cfg.serial, n_in),
        fading: ptr::null_mut(),
        preparing: ptr::null_mut(),
        clock: engine::CLOCK_START,
        fade_pos: 0,
        fade_len: ((FADE_S * rate) as usize).max(1),
        scratch: vec![0.0; N_POS * CHUNK],
        delayed: vec![0.0; n_in * CHUNK],
        hist: History::new(n_in),
        hist_on: false,
        last_serial: cfg.serial as f32,
        limiter: Limiter::new(rate),
        scene: if objs.is_some() { vec![0.0; sh::NCH * engine::MAX_N] } else { Vec::new() },
        objects: objs,
        extra_latency,
        headroom: plugin == PluginKind::Master,
        quiet: [u32::MAX; 64],
        hold: (HOLD_S * rate) as u32,
        glide: (GLIDE_S * rate).max(1.0),
        hr_gain: 1.0,
        hr_target: 1.0,
        hr_step: 0.0,
        hr_key: (0, 0),
        drop: (DROP_S * rate).max(1.0),
    };
    let mut inst = inst;
    // Touch the large buffers here (PipeWire's main thread), not in the first run().
    engine::prefault(&mut inst.scratch);
    engine::prefault(&mut inst.delayed);
    engine::prefault(&mut inst.scene);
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
    let latency = unsafe { &*s.current }.design.latency + s.extra_latency;
    if !lat.is_null() {
        unsafe { *lat = latency as f32 };
    }
    s.shared.reported_latency.store(latency, Ordering::Release);
    if let Some(t) = &s.worker_thread {
        t.unpark();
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

/// One set's contribution for `len` samples starting at time `now`: gains
/// (from inputs read `gain_delay` samples late when the design has one) into
/// `outs`, then the filters added on top. `after`: samples in the history
/// after this chunk. `active`: inputs with signal in the enclosing sub-block
/// (a superset of this chunk's, which is still exact: a silent input in the
/// plan adds zeros). `want_n`: the caller's block size; `donor`: the set
/// this one was prepared beside, rendered for the same samples just before.
///
/// # Safety
/// `ins` / `outs` valid for `len` samples; `delayed` holds n_in x CHUNK.
#[allow(clippy::too_many_arguments)]
unsafe fn render_one(
    tile: kernel::TileFn,
    n_in: usize,
    set: &mut RenderSet,
    ins: &[*const f32],
    outs: &[*mut f32],
    len: usize,
    after: usize,
    active: u64,
    hist: &History,
    delayed: &mut [f32],
    now: u64,
    want_n: usize,
    donor: Option<&engine::State>,
) {
    let active_in = active; // inputs with signal (not delayed): the feeds use these
    let d = set.design.gain_delay;
    let mut gin = [ptr::null::<f32>(); 64];
    let active = if d == 0 {
        gin[..n_in].copy_from_slice(ins);
        active
    } else {
        for (i, g) in gin.iter_mut().enumerate().take(n_in) {
            let dst = &mut delayed[i * CHUNK..i * CHUNK + len];
            hist.copy_window(i, after + d, dst);
            *g = dst.as_ptr();
        }
        unsafe { kernel::active_mask(&gin[..n_in], len) }
    };
    rebuild_plan(set, n_in, active);
    unsafe {
        kernel::clear_dead(outs, &set.plan, len);
        render(tile, &set.plan, &gin[..n_in], outs, len);
    }
    let RenderSet { design, fir: state, feeds, feed_plan, feed_key, mix_scratch, .. } = set;
    match (design.fir.as_ref(), state.as_mut(), design.feeds.as_ref()) {
        (Some(fir), Some(st), Some(fd)) => {
            // Virtual speakers: inputs (not delayed) -> feeds -> filters.
            let nv = fd.virt.len();
            if *feed_key != Some(active_in) {
                feed_plan.rebuild(&fd.gains, n_in, active_in, u64::MAX);
                *feed_key = Some(active_in);
            }
            let mut fo = [ptr::null_mut::<f32>(); 64];
            let mut fi = [ptr::null::<f32>(); 64];
            for k in 0..nv {
                fo[k] = unsafe { feeds.as_mut_ptr().add(k * CHUNK) };
                fi[k] = fo[k];
            }
            unsafe {
                kernel::clear_dead(&fo[..nv], feed_plan, len);
                render(tile, feed_plan, ins, &fo[..nv], len);
            }
            let mixed = Mixed { hist, gains: &fd.gains, n_in, scratch: mix_scratch };
            unsafe { st.render(fir, &fi[..nv], outs, len, &mixed, after, now, want_n, None) };
        }
        (Some(fir), Some(st), None) => unsafe { st.render(fir, ins, outs, len, hist, after, now, want_n, donor) },
        _ => {}
    }
    if set.design.sum_diff {
        // Mirror-symmetric headphone filters: FL, FR hold A, B.
        let (l, r) = unsafe { (std::slice::from_raw_parts_mut(outs[0], len), std::slice::from_raw_parts_mut(outs[1], len)) };
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = x + y;
            *b = x - y;
        }
    }
}

/// Prepares `set` (not rendering yet) for the `len` samples starting at
/// `now`, beside `donor` (the set rendering now); returns whether it is ready
/// to take over. Sets without filters are ready at once.
fn prepare_one(set: &mut RenderSet, n_in: usize, len: usize, after: usize, hist: &History, now: u64, donor: Option<&engine::State>) -> bool {
    let ready = {
        let RenderSet { design, fir: state, mix_scratch, .. } = &mut *set;
        match (design.fir.as_ref(), state.as_mut(), design.feeds.as_ref()) {
            (Some(fir), Some(st), Some(fd)) => {
                let mixed = Mixed { hist, gains: &fd.gains, n_in, scratch: mix_scratch };
                st.prepare(fir, &mixed, len, after, now, None)
            }
            (Some(fir), Some(st), None) => st.prepare(fir, hist, len, after, now, donor),
            _ => true,
        }
    };
    set.ready = ready;
    ready
}

/// The filter state a set can lend its spectra from: only a set filtering
/// the inputs themselves (virtual speaker feeds differ per design).
fn lender(set: &RenderSet) -> Option<&engine::State> {
    if set.design.feeds.is_some() { None } else { set.fir.as_ref() }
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
    // A new design: prepare it while the current one plays (a newer one
    // replaces a set still being prepared), then crossfade to it.
    if s.fading.is_null() && s.shared.retired.load(Ordering::Acquire).is_null() {
        let p = s.shared.pending.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if !s.preparing.is_null() {
                s.shared.retired.store(s.preparing, Ordering::Release);
            }
            s.preparing = p;
        }
    }
    if !s.preparing.is_null() && s.fading.is_null() && unsafe { (*s.preparing).ready } {
        s.fading = s.current;
        s.current = s.preparing;
        s.preparing = ptr::null_mut();
        s.fade_pos = 0;
    }

    if let Some(o) = s.objects.as_mut() {
        unsafe { o.read_controls(&s.ports[n_in + N_POS + 3..]) };
    }

    let cur = unsafe { &mut *s.current };
    let mut live_mask = cur.design.live;
    let mut need_hist = cur.design.fir.is_some() || cur.design.gain_delay > 0;
    if !s.fading.is_null() {
        let old = unsafe { &*s.fading };
        live_mask |= old.design.live;
        need_hist |= old.design.fir.is_some() || old.design.gain_delay > 0;
    }
    if !s.preparing.is_null() {
        let new = unsafe { &*s.preparing };
        need_hist |= new.design.fir.is_some() || new.design.gain_delay > 0;
    }
    // The engine's block size follows the caller's (chunks are at most CHUNK).
    let want_n = n.min(CHUNK);
    if need_hist && !s.hist_on {
        s.hist.restart();
    }
    s.hist_on = need_hist;
    let step = 1.0 / s.fade_len as f32;
    let mut done = 0;
    while done < n {
        // At most MAX_N samples per history push (the engine's window limits).
        let sub = (n - done).min(engine::MAX_N);
        let mut ins_sub = [ptr::null::<f32>(); 64];
        for i in 0..n_in {
            ins_sub[i] = unsafe { s.ins[i].add(done) };
        }
        // master_objects: the objects become the scene, which is the input from here on.
        if let Some(o) = s.objects.as_mut() {
            let mut sc = [ptr::null_mut::<f32>(); 64];
            for (c, p) in sc.iter_mut().enumerate().take(sh::NCH) {
                *p = unsafe { s.scene.as_mut_ptr().add(c * engine::MAX_N) };
            }
            unsafe { o.encode(&ins_sub[..n_in], &sc[..sh::NCH], sub) };
            for c in 0..sh::NCH {
                ins_sub[c] = sc[c];
            }
        }
        let active = unsafe { kernel::active_mask(&ins_sub[..n_in], sub) };
        for (i, q) in s.quiet.iter_mut().enumerate().take(n_in) {
            *q = if active >> i & 1 != 0 { 0 } else { q.saturating_add(sub as u32) };
        }
        if s.hist_on {
            unsafe { s.hist.push(&ins_sub[..n_in], active, sub) };
        }
        let mut t = 0;
        while t < sub {
            let len = (sub - t).min(CHUNK);
            let after = sub - t - len;
            let at = done + t; // in the plugin's buffers
            let mut ins_at = [ptr::null::<f32>(); 64];
            let mut outs_at = [ptr::null_mut::<f32>(); N_POS];
            for i in 0..n_in {
                ins_at[i] = unsafe { ins_sub[i].add(t) };
            }
            for o in 0..N_POS {
                outs_at[o] = unsafe { s.outs[o].add(at) };
            }
            let now = s.clock + at as u64;
            // The old set first: the new one reuses its spectra of shared inputs.
            let mut old_at = [ptr::null_mut::<f32>(); N_POS];
            if !s.fading.is_null() {
                let old = unsafe { &mut *s.fading };
                for (o, p) in old_at.iter_mut().enumerate() {
                    *p = unsafe { s.scratch.as_mut_ptr().add(o * CHUNK) };
                }
                unsafe {
                    render_one(s.tile, n_in, old, &ins_at[..n_in], &old_at, len, after, active, &s.hist, &mut s.delayed, now, want_n, None)
                };
            }
            let donor = if s.fading.is_null() { None } else { lender(unsafe { &*s.fading }) };
            unsafe { render_one(s.tile, n_in, cur, &ins_at[..n_in], &outs_at, len, after, active, &s.hist, &mut s.delayed, now, want_n, donor) };
            if !s.preparing.is_null() {
                let new = unsafe { &mut *s.preparing };
                if !new.ready || new.fir.is_some() {
                    prepare_one(new, n_in, len, after, &s.hist, now, lender(cur));
                }
            }
            if !s.fading.is_null() {
                for o in (0..N_POS).filter(|o| live_mask >> o & 1 != 0) {
                    let new = unsafe { std::slice::from_raw_parts_mut(outs_at[o], len) };
                    let prev = unsafe { std::slice::from_raw_parts(old_at[o], len) };
                    for (k, (y, &x)) in new.iter_mut().zip(prev).enumerate() {
                        let w = ((s.fade_pos + k) as f32 * step).min(1.0);
                        *y = *y * w + x * (1.0 - w);
                    }
                }
                s.fade_pos += len;
            }
            t += len;
        }
        done += sub;
    }
    if !s.fading.is_null() && s.fade_pos >= s.fade_len {
        // Only the worker frees memory.
        s.shared.retired.store(s.fading, Ordering::Release);
        s.fading = ptr::null_mut();
    }
    s.clock += n as u64;

    let mut live = [0u8; N_POS];
    let mut n_live = 0;
    for o in 0..N_POS {
        if live_mask >> o & 1 != 0 {
            live[n_live] = o as u8;
            n_live += 1;
        }
    }
    if s.headroom {
        unsafe { apply_headroom(s, n_in, &live[..n_live], n) };
    }
    unsafe { s.limiter.process(&s.outs, &live[..n_live], n) };

    unsafe {
        *s.ports[n_in + N_POS + 1] = cur.serial as f32;
        *s.ports[n_in + N_POS + 2] = (cur.design.latency + s.extra_latency) as f32;
    }
}

/// Beds folded onto fewer speakers add up: one gain for all outputs,
/// 1 / sqrt(max over outputs of the energy summed over the inputs that carried
/// signal in the last HOLD_S), never above 1: down to a lower target over
/// DROP_S, up to a higher one over GLIDE_S, and straight at the target when
/// nothing carried signal before (silence, the instance's start), so playback
/// never starts louder than it settles. Exactly 1.0 (outputs untouched) when
/// nothing folds.
///
/// # Safety
/// `s.outs[o]` valid for `n` samples for every `o` in `live`.
unsafe fn apply_headroom(s: &mut Instance, n_in: usize, live: &[u8], n: usize) {
    let mut mask = 0u64;
    for (i, &q) in s.quiet.iter().enumerate().take(n_in) {
        if q < s.hold {
            mask |= 1 << i;
        }
    }
    let key = (s.current as usize, mask);
    if key != s.hr_key {
        let d = &unsafe { &*s.current }.design;
        let mut worst = 0.0f32;
        for &o in live {
            let row = &d.energy[o as usize * n_in..(o as usize + 1) * n_in];
            let p: f32 = row.iter().enumerate().filter(|(i, _)| mask >> i & 1 != 0).map(|(_, e)| e).sum();
            worst = worst.max(p);
        }
        let target = if worst > 1.0 && !d.no_headroom { 1.0 / worst.sqrt() } else { 1.0 };
        // Nothing carried signal before (silence, or the instance's start):
        // start at the target. Otherwise down over DROP_S, up over GLIDE_S.
        let was_silent = s.hr_key.1 == 0;
        s.hr_key = key;
        s.hr_target = target;
        if was_silent {
            s.hr_gain = target;
            s.hr_step = 0.0;
        } else {
            let over = if target < s.hr_gain { s.drop } else { s.glide };
            s.hr_step = (target - s.hr_gain) / over;
        }
        s.shared.headroom_centi_db.store((2000.0 * target.log10()).round() as i32, Ordering::Relaxed);
        if let Some(t) = &s.worker_thread {
            t.unpark();
        }
    }
    if s.hr_gain == 1.0 && s.hr_target == 1.0 {
        return;
    }
    for k in 0..n {
        if s.hr_gain != s.hr_target {
            s.hr_gain += s.hr_step;
            if (s.hr_step > 0.0 && s.hr_gain >= s.hr_target) || (s.hr_step < 0.0 && s.hr_gain <= s.hr_target) || s.hr_step == 0.0 {
                s.hr_gain = s.hr_target;
            }
        }
        let g = s.hr_gain;
        if g != 1.0 {
            for &o in live {
                unsafe { *s.outs[o as usize].add(k) *= g };
            }
        }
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
        worker::free(s.preparing);
        worker::free(s.shared.pending.swap(ptr::null_mut(), Ordering::AcqRel));
        worker::free(s.shared.retired.swap(ptr::null_mut(), Ordering::AcqRel));
    }
}
