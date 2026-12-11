//! The per-speaker EQ's memory through the plugin's C interface (heap bytes
//! held, counted by this binary's allocator): a design change that keeps the
//! EQ leaves no second copy of it in the instance. One test: the
//! configuration files are process-wide.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::{Duration, Instant};

use master_ambisonics::{ffi, ladspa_descriptor};

/// Heap bytes held by the process.
static HELD: AtomicIsize = AtomicIsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        HELD.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        HELD.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        HELD.fetch_add(n as isize - l.size() as isize, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        HELD.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

const N_POS: usize = 35;
const RATE: u32 = 48000;
const SERIAL: usize = 2 * N_POS;
const APPLIED: usize = 2 * N_POS + 1;

fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("spatial-audio-eq-memory-{}", std::process::id()))
}

/// One curve on every channel of 7.1 (`eq_all`), as AutoEQ writes one.
fn configure(serial: u32) {
    let d = dir();
    let line = format!(
        "GraphicEQ: {}\n",
        (0..127)
            .map(|k| {
                let f = (20.0 * 1.0563f64.powi(k)).round();
                format!("{f} {:.1}", 5.0 / (1.0 + (f / 90.0).powi(2)) - 3.5 * (-((f / 3000.0).ln() / 0.35).powi(2)).exp())
            })
            .collect::<Vec<_>>()
            .join("; ")
    );
    let p = d.join("eq").join("d").join("graphic").join("all.txt");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, line).unwrap();
    std::fs::write(d.join("settings.ini"), "[global]\nmode = passthrough\n[device \"d\"]\neq = graphic\neq_all = on\n").unwrap();
    std::fs::write(d.join("active"), format!("[spatial-audio-active]\nserial={serial}\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n")).unwrap();
}

fn status() -> String {
    std::fs::read_to_string(dir().join("spatial-audio").join("master.status")).unwrap_or_default()
}

struct Master {
    desc: &'static ffi::Descriptor,
    h: ffi::Handle,
    ports: Vec<Vec<f32>>,
}

impl Master {
    fn new(serial: u32) -> Master {
        let desc = unsafe { &*ladspa_descriptor(0) };
        let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; 1024]).collect();
        let h = unsafe { (desc.instantiate.unwrap())(desc, RATE as _) };
        assert!(!h.is_null());
        for (p, buf) in ports.iter_mut().enumerate() {
            unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
        }
        unsafe { (desc.activate.unwrap())(h) };
        let mut m = Master { desc, h, ports };
        m.settle(serial);
        m
    }

    /// Plays quiet noise on the 7.1 inputs until `serial` plays (past any
    /// stand-in), then a second more with pauses: what the instance retired
    /// is freed by its worker.
    fn settle(&mut self, serial: u32) {
        self.ports[SERIAL][0] = serial as f32;
        let mut seed = serial;
        let mut call = |m: &mut Master, n: usize| {
            for c in 0..8 {
                for v in m.ports[c][..n].iter_mut() {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *v = ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 1e-3;
                }
            }
            unsafe { (m.desc.run.unwrap())(m.h, n as _) };
        };
        let t = Instant::now();
        while self.ports[APPLIED][0] != serial as f32 || !status().contains(&format!("serial={serial}\n")) || status().contains("being built") {
            call(self, 64);
            assert!(t.elapsed() < Duration::from_secs(120), "serial {serial} never applied:\n{}", status());
            std::thread::sleep(Duration::from_millis(2));
        }
        for _ in 0..4 {
            for _ in 0..RATE as usize / 1024 / 4 {
                call(self, 1024);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Master {
    fn drop(&mut self) {
        unsafe { (self.desc.cleanup.unwrap())(self.h) };
    }
}

/// A design change that keeps the GraphicEQ (here a new serial with the same
/// files, as a poke makes): the new set's copy of the EQ is freed, not kept
/// beside the one playing (on 7.1 it held 5.9 MB, and more for longer curves).
#[test]
fn a_design_change_that_keeps_the_eq_holds_no_second_copy() {
    let d = dir();
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", d.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", d.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &d);
        std::env::set_var("SPATIAL_AUDIO_CACHE", d.join("cache"));
    }
    // The FIR designed and cached before anything is counted.
    configure(1);
    drop(Master::new(1));
    configure(2);
    let mut m = Master::new(2);
    let before = HELD.load(Ordering::Relaxed);
    for serial in [3, 4] {
        configure(serial);
        m.settle(serial);
        let grew = HELD.load(Ordering::Relaxed) - before;
        assert!(grew < 1_000_000, "after the design change to serial {serial} the process holds {:.2} MB more", grew as f64 / 1e6);
    }
    drop(m);
    let _ = std::fs::remove_dir_all(&d);
}
