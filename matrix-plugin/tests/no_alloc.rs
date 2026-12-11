//! The audio thread must never allocate or free: `run()` is called on
//! PipeWire's real-time data thread. A counting global allocator records every
//! allocation, reallocation and free made while `track()` is active on the
//! current thread (the plugin's worker thread is not tracked: it is allowed to
//! allocate). Each test drives `run()` through block-length changes, silence
//! patterns and configuration changes, which make the worker build new
//! designs and `run()` crossfade to them.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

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

/// Runs `f` with allocation tracking on and returns how many allocator calls
/// it made on this thread.
fn track(f: impl FnOnce()) -> usize {
    let before = EVENTS.load(Ordering::Relaxed);
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    EVENTS.load(Ordering::Relaxed) - before
}

const MAX_N: usize = 8192;

/// Points the plugin at private config files (never the user's real ones).
fn config_dir() -> std::path::PathBuf {
    static INIT: Once = Once::new();
    let dir = std::env::temp_dir().join(format!("spatial-audio-test-{}", std::process::id()));
    INIT.call_once(|| {
        std::fs::create_dir_all(&dir).unwrap();
        unsafe {
            std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
            std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
            std::env::set_var("XDG_RUNTIME_DIR", &dir);
            std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
        }
        std::fs::write(dir.join("settings.ini"), "[global]\nmode = auto\n").unwrap();
        write_active(&dir, 1, "FL,FR,FC,LFE,RL,RR,SL,SR");
    });
    dir
}

fn write_active(dir: &std::path::Path, serial: u32, positions: &str) {
    let tmp = dir.join("active.tmp");
    std::fs::write(&tmp, format!("[spatial-audio-active]\nserial={serial}\ndevice=test\npositions={positions}\ntype=speakers\n")).unwrap();
    std::fs::rename(tmp, dir.join("active")).unwrap();
}

/// One plugin instance with its own buffers, driven through the C ABI.
struct Instance {
    desc: &'static ffi::Descriptor,
    handle: ffi::Handle,
    audio: Vec<Vec<f32>>,
    controls: Vec<Box<f32>>, // Serial, Applied, latency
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
        let mut audio = Vec::new();
        let mut controls = Vec::new();
        let mut n_in = 0;
        for p in 0..desc.port_count as usize {
            let k = unsafe { *desc.port_descriptors.add(p) };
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
        unsafe { (desc.activate.unwrap())(handle) };
        Instance { desc, handle, audio, controls, n_in }
    }

    /// Inputs: channel i gets a deterministic signal when its bit is set, else silence.
    fn fill(&mut self, active: u64, n: usize) {
        for (i, buf) in self.audio.iter_mut().take(self.n_in).enumerate() {
            for (k, s) in buf[..n].iter_mut().enumerate() {
                *s = if (active >> i) & 1 != 0 { ((i * 7 + k * 13) % 97) as f32 / 97.0 - 0.5 } else { 0.0 };
            }
        }
    }

    /// Samples that are not finite in input 0 (the rare path: a clean copy,
    /// counted for the status).
    fn poison(&mut self, n: usize) {
        for (k, v) in [(0, f32::NAN), (n / 2, f32::INFINITY), (n - 1, f32::NEG_INFINITY)] {
            self.audio[0][k] = v;
        }
    }

    fn run(&self, n: usize) {
        unsafe { (self.desc.run.unwrap())(self.handle, n as _) };
    }

    /// master_objects: moves the objects (some with Distance on, gliding,
    /// Doppler), bumping their Commit. A no-op for the other plugins.
    fn move_objects(&mut self, step: usize) {
        if self.controls.len() <= 3 {
            return;
        }
        for k in 0..64 {
            if (step + k) % 3 != 0 {
                continue;
            }
            let c = 3 + 7 * k;
            let a = (step * 7 + k * 13) as f32;
            *self.controls[c] = (a * 0.11).sin() * (1.0 + (k % 9) as f32);
            *self.controls[c + 1] = (a * 0.07).cos() * 2.0;
            *self.controls[c + 2] = -(a * 0.05).cos() * (1.0 + (k % 5) as f32 * 7.0);
            *self.controls[c + 3] = 0.5;
            *self.controls[c + 4] = [0.0, 20.0, 300.0][(step + k) % 3];
            *self.controls[c + 5] = if (step / 4 + k) % 2 == 0 { 1.0 } else { 0.0 };
            *self.controls[c + 6] += 1.0;
        }
        // Every fourth step, one object committed this step gets an X that is
        // not finite (it keeps its previous X).
        if step.is_multiple_of(4) {
            *self.controls[3 + 7 * ((3 - step % 3) % 3)] = f32::NAN;
        }
    }

    fn applied(&self) -> u32 {
        *self.controls[1] as u32
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { (self.desc.cleanup.unwrap())(self.handle) };
    }
}

/// Block lengths PipeWire can hand to `run()`.
const LENGTHS: [usize; 9] = [32, 64, 1024, 8192, 1, 63, 1000, 4097, 256];
const LAYOUTS: [&str; 5] = ["FL,FR", "FL,FR,FC,LFE,SL,SR", "FL,FR,FC,LFE,RL,RR,SL,SR,TFL,TFR,TRL,TRR", "MONO", "FL,FR,FC,LFE,RL,RR,SL,SR"];

/// Settings variants: pass-through; the convolution engine via the hidden
/// `test_fir` setting at zero latency and at two fixed latencies; headphones
/// and speakers (virtual speakers), without and with a latency; speakers with
/// distances and levels set, without virtual speakers on any layout (the
/// gain path grouped by delay) and with them (delayed crosstalk filters);
/// bass management (crossovers) with distances, without and with virtual
/// speakers; per-speaker EQ, a ParametricEQ per channel with distances and a
/// GraphicEQ on all channels (consecutive configurations switch it on, change
/// its type and turn it off: an edit's transition each time; the GraphicEQ is
/// also edited in place, the layout kept: its new filter takes over).
const VARIANTS: usize = 14;

fn write_settings(dir: &std::path::Path, variant: usize) {
    let fir = dir.join("fir.txt");
    if !fir.exists() {
        // 3 filters of 700 taps (two partitions at 512): inputs 0,1,4 -> outputs 0,1.
        let mut s = String::new();
        for (i, o) in [(0, 0), (1, 1), (4, 0)] {
            s += &format!("{i} {o}");
            for k in 0..700 {
                s += &format!(" {}", ((k * 37 + i * 11) % 101) as f32 / 1010.0 - 0.05);
            }
            s += "\n";
        }
        std::fs::write(&fir, s).unwrap();
    }
    // HRTF variants only in optimised builds (unoptimised, the tables take minutes).
    let kemar = !cfg!(debug_assertions) && std::path::Path::new("/usr/share/libmysofa/default.sofa").exists();
    let extra = match variant {
        0 => String::new(),
        1 => format!("test_fir = {}\n", fir.display()),
        2 => format!("test_fir = {}\nlatency_ms = 10\n", fir.display()),
        3 => format!("test_fir = {}\nlatency_ms = 0.3\n", fir.display()),
        // headphones: HRTF pairs / SH filters (cold build, stand-in, crossfades)
        4 if kemar => "mode = headphones\n".to_string(),
        5 if kemar => "mode = headphones\nlatency_ms = 3\n".to_string(),
        // speakers: virtual speakers through crosstalk cancellation where the layout has gaps
        6 if kemar => "mode = speakers\n".to_string(),
        7 if kemar => "mode = speakers\nlatency_ms = 3\ntarget = 9.1.6\n".to_string(),
        // speakers with distances and levels (the device's own section)
        8 => format!("mode = speakers\nvirtual = none\n{DISTANCES}"),
        9 if kemar => format!("mode = speakers\nlatency_ms = 3\n{DISTANCES}"),
        // bass management: with crosstalk filters (stereo and MONO: no sub, the
        // bass dropped); bus rows into LFE by delay group (5.1 and 7.1)
        10 if kemar => format!("mode = speakers\n{DISTANCES}crossover = FL:100, FR:100\n"),
        11 => format!("mode = speakers\nvirtual = none\n{DISTANCES}{CROSSOVERS}"),
        12 => {
            curves(dir);
            format!("mode = speakers\nvirtual = none\n{DISTANCES}eq = parametric\n")
        }
        13 => {
            curves(dir);
            "mode = passthrough\n[device \"test\"]\neq = graphic\neq_all = on\n".to_string()
        }
        _ => "mode = passthrough\n".to_string(),
    };
    std::fs::write(dir.join("settings.ini"), format!("[global]\n{extra}")).unwrap();
}

/// Three distances (three delay groups where the layout has the speakers) and a level.
const DISTANCES: &str = "[device \"test\"]\ndistances = FL:1.5, FR:3, FC:2\nlevels = SL:-3\n";
/// The curve files of device "test" (per-speaker EQ): ParametricEQ per
/// channel and for all, GraphicEQ for all.
fn curves(dir: &std::path::Path) {
    let base = dir.join("eq").join("test");
    if base.exists() {
        return;
    }
    let peq = "Preamp: -4 dB\nFilter 1: ON LSC Fc 105 Hz Gain 3 dB Q 0.7\nFilter 2: ON PK Fc 900 Hz Gain -2 dB Q 1.4\nFilter 3: ON HSC Fc 9000 Hz Gain 2 dB Q 0.7\n";
    for name in ["FL", "FR", "LFE", "SL", "all"] {
        let p = base.join("parametric").join(format!("{name}.txt"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, peq).unwrap();
    }
    let geq: Vec<String> = (0..127).map(|k| format!("{} {:.1}", (20.0 * 1.0563f64.powi(k)).round(), 4.0 / (1.0 + (20.0 * 1.0563f64.powi(k) / 90.0).powi(2)))).collect();
    let p = base.join("graphic").join("all.txt");
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, format!("GraphicEQ: {}\n", geq.join("; "))).unwrap();
}

/// Every speaker of 7.1 small (in a device section, after DISTANCES).
const CROSSOVERS: &str = "crossover = FL:80, FR:80, FC:80, SL:80, SR:80, RL:80, RR:100\n";

fn exercise(label: &str) {
    let dir = config_dir();
    let mut inst = Instance::new(label);
    let all = if inst.n_in >= 64 { u64::MAX } else { (1u64 << inst.n_in) - 1 };
    let patterns = [all, 0b11, 0, 0x0F0F_0F0F, all, 1];

    let mut events = 0;
    let mut serial = 100 + if label == "master" { 0 } else { 1000 };
    for k in 0..2 * VARIANTS {
        // A new configuration: the worker builds it, run() crossfades to it.
        // Each variant meets two layouts (with `k % LAYOUTS.len()` alone,
        // twelve variants and five layouts would pair some with one layout).
        let layout = LAYOUTS[(k + k / VARIANTS) % LAYOUTS.len()];
        serial += 1;
        write_settings(&dir, k % VARIANTS);
        write_active(&dir, serial, layout);
        *inst.controls[0] = serial as f32;
        let start = Instant::now();
        // Applied, and past any stand-in (headphones before the HRTF tables exist).
        let status = dir.join("spatial-audio").join(format!("{label}.status"));
        let stand_in = || std::fs::read_to_string(&status).unwrap_or_default().contains("while the HRTF tables are built");
        let mut hrtf_seen = false;
        while inst.applied() != serial || stand_in() {
            assert!(start.elapsed() < Duration::from_secs(60), "{label}: serial {serial} never applied");
            hrtf_seen |= stand_in();
            inst.fill(all, 256);
            events += track(|| inst.run(256));
            std::thread::sleep(Duration::from_millis(2));
        }
        if hrtf_seen {
            eprintln!("{label}: rendered a headphones stand-in, then crossfaded to the HRTF design");
        }
        let rendering = std::fs::read_to_string(&status).unwrap_or_default();
        if let Some(r) = rendering.lines().find(|l| l.starts_with("rendering=headphones") || l.starts_with("rendering=speakers")) {
            eprintln!("{label} serial {serial}: {}", &r[..r.len().min(90)]);
        }
        if let Some(c) = rendering.lines().find(|l| l.starts_with("speaker_correction=")) {
            eprintln!("{label} serial {serial}: {c}");
        }
        if let Some(c) = rendering.lines().find(|l| l.starts_with("bass=")) {
            eprintln!("{label} serial {serial} ({layout}): {c}");
        }
        for (p, &active) in patterns.iter().enumerate() {
            for (q, &n) in LENGTHS.iter().enumerate() {
                inst.fill(active, n);
                if (p * LENGTHS.len() + q).is_multiple_of(5) {
                    inst.poison(n);
                }
                inst.move_objects(k * 100 + p * 10 + q);
                events += track(|| inst.run(n));
            }
        }
        if k % VARIANTS == 13 {
            // The GraphicEQ edited in place, the layout kept: its new filter
            // takes over the running state, then the state is handed over.
            let geq: Vec<String> = (0..127)
                .map(|j| format!("{} {:.1}", (20.0 * 1.0563f64.powi(j)).round(), (3.0 + k as f64 * 0.5) / (1.0 + (20.0 * 1.0563f64.powi(j) / 150.0).powi(2))))
                .collect();
            std::fs::write(dir.join("eq").join("test").join("graphic").join("all.txt"), format!("GraphicEQ: {}\n", geq.join("; "))).unwrap();
            serial += 1;
            write_active(&dir, serial, layout);
            *inst.controls[0] = serial as f32;
            let start = Instant::now();
            while inst.applied() != serial {
                assert!(start.elapsed() < Duration::from_secs(60), "{label}: serial {serial} (the GraphicEQ edited) never applied");
                inst.fill(all, 256);
                events += track(|| inst.run(256));
                std::thread::sleep(Duration::from_millis(2));
            }
            for (p, &active) in patterns.iter().enumerate() {
                for (q, &n) in LENGTHS.iter().enumerate() {
                    inst.fill(active, n);
                    inst.move_objects(k * 100 + p * 10 + q);
                    events += track(|| inst.run(n));
                }
            }
        }
    }
    assert_eq!(events, 0, "{label}: run() made {events} allocator calls");
    // The rare path ran: every configuration after the first was built (and its
    // status written) after calls that replaced samples that are not finite.
    let status = std::fs::read_to_string(dir.join("spatial-audio").join(format!("{label}.status"))).unwrap_or_default();
    assert!(status.contains("nonfinite_replaced="), "{label}: no samples were replaced:\n{status}");
}

/// Hands a new configuration to `inst` the same way in every run: the active
/// file (device and serial) written whole, the Serial control set, one call
/// (the request), then no calls until the worker has published the design,
/// so the samples the instance runs before taking it do not depend on the
/// worker's speed. Returns the allocator calls of that call.
fn switch(inst: &mut Instance, label: &str, serial: u32, device: &str) -> usize {
    let dir = config_dir();
    let tmp = dir.join("active.tmp");
    std::fs::write(&tmp, format!("[spatial-audio-active]\nserial={serial}\ndevice={device}\npositions=FL,FR,FC,LFE,RL,RR,SL,SR\ntype=speakers\n")).unwrap();
    std::fs::rename(tmp, dir.join("active")).unwrap();
    *inst.controls[0] = serial as f32;
    let all = if inst.n_in >= 64 { u64::MAX } else { (1u64 << inst.n_in) - 1 };
    inst.fill(all, 64);
    let events = track(|| inst.run(64));
    let status = dir.join("spatial-audio").join(format!("{label}.status"));
    let start = Instant::now();
    loop {
        let s = std::fs::read_to_string(&status).unwrap_or_default();
        if s.contains(&format!("serial={serial}\n")) && !s.contains("being built") {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(60), "{label}: serial {serial} never built");
        std::thread::sleep(Duration::from_millis(5));
    }
    // The worker writes the status just before it publishes the set.
    std::thread::sleep(Duration::from_millis(200));
    events
}

/// `calls` calls of `n` samples, every input carrying signal.
fn play(inst: &mut Instance, step: &mut usize, calls: usize, n: usize) -> usize {
    let all = if inst.n_in >= 64 { u64::MAX } else { (1u64 << inst.n_in) - 1 };
    let mut events = 0;
    for _ in 0..calls {
        inst.fill(all, n);
        inst.move_objects(*step);
        *step += 1;
        events += track(|| inst.run(n));
    }
    events
}

/// The per-speaker EQ's hand-offs the configurations of `exercise` never
/// make, each in its own branch of the instance's EQ switch (mutants that
/// allocate in one of them pass `exercise` and fail here): design changes
/// that keep the EQ (the new design's copy is freed, not kept); a
/// GraphicEQ edit on the same channels while the engine's state is younger
/// than the new filter (a takeover that waits); another edit while that one
/// still waits (it is abandoned for the new one). The curves are four
/// devices' files, written once: a switch only rewrites the active file.
fn eq_handoffs(label: &str, first_serial: u32) {
    let dir = config_dir();
    let base = dir.join("eq");
    let autoeq: Vec<String> = (0..127).map(|k| format!("{} {:.1}", (20.0 * 1.0563f64.powi(k)).round(), 4.0 / (1.0 + (20.0 * 1.0563f64.powi(k) / 90.0).powi(2)))).collect();
    // About 15600 taps at 48 kHz: longer than the state is old at the edit.
    let long = |a: f64| format!("GraphicEQ: {}\n", (0..21).map(|k| format!("{:.2} {:.2}", 20.0 * 2f64.powf(k as f64 / 2.0), a * (k as f64).sin())).collect::<Vec<_>>().join("; "));
    // One tap: its edit from silence is over after the 20 ms fade.
    let flat = |db: f64| format!("GraphicEQ: 20 {db}; 20000 {db}\n");
    let files = [
        ("eq-all", "all", format!("GraphicEQ: {}\n", autoeq.join("; "))),
        ("eq-flat", "FL", flat(0.5)),
        ("eq-flat", "FR", flat(-0.5)),
        ("eq-flat", "SL", flat(1.0)),
        ("eq-flat", "SR", flat(-1.0)),
        ("eq-long", "FL", long(3.0)),
        ("eq-long", "FR", flat(0.5)),
        ("eq-long", "SL", long(2.0)),
        ("eq-long", "SR", flat(-1.0)),
        ("eq-long2", "FL", long(2.5)),
        ("eq-long2", "FR", long(1.5)),
        ("eq-long2", "SL", flat(1.0)),
        ("eq-long2", "SR", long(2.0)),
    ];
    for (device, name, text) in &files {
        let p = base.join(device).join("graphic").join(format!("{name}.txt"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
    std::fs::write(
        dir.join("settings.ini"),
        "[global]\nmode = passthrough\n[device \"eq-all\"]\neq = graphic\neq_all = on\n[device \"eq-flat\"]\neq = graphic\n[device \"eq-long\"]\neq = graphic\n[device \"eq-long2\"]\neq = graphic\n",
    )
    .unwrap();
    let mut inst = Instance::new(label);
    let (mut events, mut step, mut serial) = (0, 0, first_serial);
    let rounds = |inst: &mut Instance, step: &mut usize| LENGTHS.iter().map(|&n| play(inst, step, 1, n)).sum::<usize>();
    // A GraphicEQ on every channel; then two design changes that keep it.
    for device in ["eq-all", "eq-all", "eq-all"] {
        serial += 1;
        events += switch(&mut inst, label, serial, device);
        events += rounds(&mut inst, &mut step);
        assert_eq!(inst.applied(), serial, "{label}: serial {serial} not applied");
    }
    // Four channels, from silence: over after its fade (24 x 256 samples).
    serial += 1;
    events += switch(&mut inst, label, serial, "eq-flat");
    events += play(&mut inst, &mut step, 24, 256);
    // The same channels, longer filters: a takeover that waits; within the
    // wait another edit (the first abandoned); then to the end.
    serial += 1;
    events += switch(&mut inst, label, serial, "eq-long");
    events += play(&mut inst, &mut step, 4, 256);
    serial += 1;
    events += switch(&mut inst, label, serial, "eq-long2");
    for _ in 0..3 {
        events += rounds(&mut inst, &mut step);
    }
    assert_eq!(inst.applied(), serial, "{label}: serial {serial} not applied");
    assert_eq!(events, 0, "{label}: run() made {events} allocator calls in the EQ's hand-offs");
}

/// One test for both plugins: they share the (process-wide) config files.
#[test]
fn run_never_allocates() {
    exercise("master");
    eq_handoffs("master", 5000);
    exercise("master_decoder");
    eq_handoffs("master_decoder", 6000);
    exercise("master_objects");
    eq_handoffs("master_objects", 7000);
}

#[test]
fn tracking_counts_allocations() {
    let events = track(|| {
        let v: Vec<u8> = Vec::with_capacity(16);
        std::hint::black_box(&v);
    });
    assert_eq!(events, 2, "one alloc and one free expected");
}
