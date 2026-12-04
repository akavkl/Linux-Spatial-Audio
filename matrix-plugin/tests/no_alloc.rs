//! The audio thread must never allocate or free: `run()` is called on
//! PipeWire's real-time data thread. A counting global allocator records every
//! allocation, reallocation and free made while `track()` is active on the
//! current thread, and each test drives `run()` through the cases that change
//! the plugin's internal state.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use master_ambisonics::{ffi, ladspa_descriptor};

struct Counting;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
}
static EVENTS: AtomicUsize = AtomicUsize::new(0);

fn note() {
    if TRACKING.with(|t| t.get()) {
        EVENTS.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        note();
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Runs `f` with allocation tracking on and returns how many allocator
/// events it caused on this thread.
fn track(f: impl FnOnce()) -> usize {
    let before = EVENTS.load(Ordering::Relaxed);
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    EVENTS.load(Ordering::Relaxed) - before
}

const MAX_N: usize = 8192;

/// One plugin instance with its own buffers, driven through the C ABI.
struct Instance {
    desc: &'static ffi::Descriptor,
    handle: ffi::Handle,
    audio: Vec<Vec<f32>>,
    controls: Vec<Box<f32>>,
    n_in: usize,
}

impl Instance {
    fn new(label: &str) -> Instance {
        let desc = (0..)
            .map(|i| ladspa_descriptor(i))
            .take_while(|d| !d.is_null())
            .map(|d| unsafe { &*d })
            .find(|d| unsafe { std::ffi::CStr::from_ptr(d.label) }.to_str() == Ok(label))
            .unwrap_or_else(|| panic!("no plugin labelled {label}"));
        let handle = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
        assert!(!handle.is_null());
        let kinds: Vec<i32> =
            (0..desc.port_count as usize).map(|p| unsafe { *desc.port_descriptors.add(p) }).collect();
        let mut audio = Vec::new();
        let mut controls = Vec::new();
        let mut n_in = 0;
        for (p, &k) in kinds.iter().enumerate() {
            let data: *mut f32 = if k & ffi::PORT_AUDIO != 0 {
                if k & ffi::PORT_INPUT != 0 {
                    n_in += 1;
                }
                audio.push(vec![0.0f32; MAX_N]);
                audio.last_mut().unwrap().as_mut_ptr()
            } else {
                controls.push(Box::new(0.0f32));
                &mut **controls.last_mut().unwrap()
            };
            unsafe { (desc.connect_port.unwrap())(handle, p as _, data) };
        }
        Instance { desc, handle, audio, controls, n_in }
    }

    /// Fills the inputs: channel i gets a deterministic signal when its bit is set, else silence.
    fn fill(&mut self, active: u64, n: usize) {
        for (i, buf) in self.audio.iter_mut().take(self.n_in).enumerate() {
            for (k, s) in buf[..n].iter_mut().enumerate() {
                *s = if (active >> i) & 1 != 0 { ((i * 7 + k * 13) % 97) as f32 / 97.0 - 0.5 } else { 0.0 };
            }
        }
    }

    fn run(&self, n: usize) {
        unsafe { (self.desc.run.unwrap())(self.handle, n as _) };
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { (self.desc.cleanup.unwrap())(self.handle) };
    }
}

/// Block lengths PipeWire can hand to `run()`: powers of two from min-quantum to
/// quantum-limit, plus odd lengths from partial cycles.
const LENGTHS: [usize; 9] = [32, 64, 1024, 8192, 1, 63, 1000, 4097, 256];

fn exercise(label: &str) {
    let mut inst = Instance::new(label);
    let all = if inst.n_in >= 64 { u64::MAX } else { (1u64 << inst.n_in) - 1 };
    let patterns = [all, 0b11, 0, 0x0F0F_0F0F, all, 1];
    let layouts = [0.0f32, 3.0, 1.0, 2.0];

    // Warm-up outside tracking: the first call may legitimately set things up
    // in a later design (e.g. lazily); everything after must be allocation-free.
    inst.fill(all, 1024);
    inst.run(1024);

    let mut events = 0;
    for &layout in &layouts {
        if let Some(c) = inst.controls.first_mut() {
            **c = layout;
        }
        for &active in &patterns {
            for &n in &LENGTHS {
                inst.fill(active, n);
                events += track(|| inst.run(n));
            }
        }
    }
    assert_eq!(events, 0, "{label}: run() made {events} allocator calls");
}

#[test]
fn master_run_never_allocates() {
    exercise("master");
}

#[test]
fn decoder_run_never_allocates() {
    exercise("master_decoder");
}

#[test]
fn tracking_counts_allocations() {
    // The harness itself must see an allocation when one happens.
    let events = track(|| {
        let v: Vec<u8> = Vec::with_capacity(16);
        std::hint::black_box(&v);
    });
    assert_eq!(events, 2, "one alloc and one free expected");
}
