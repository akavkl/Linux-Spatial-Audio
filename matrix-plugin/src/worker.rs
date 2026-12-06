//! The worker thread: builds render sets off the audio thread and hands them
//! over without locks.
//!
//! - The worker publishes a new set with `pending.swap(new)`. A non-null old
//!   value was never seen by the audio thread, so the worker frees it.
//! - `run()` takes `pending` only when no crossfade is running and `retired` is
//!   empty, prepares its filter state a bounded slice per call (a set still
//!   being prepared goes to `retired`), crossfades from its current set once
//!   it is ready, then stores the old set in `retired`. Only the worker frees
//!   it: the audio thread never frees memory.
//! - The worker wakes when `run()` sees the `Serial` control change (unpark),
//!   and every second to notice hand edits of the settings files (mtime).
//! - A pending design (headphones before the HRTF tables exist) is replaced
//!   at once: the worker builds the real one first thing.
//! - The status file also records the latency the plugin last reported at
//!   activation (`reported_latency`), so the `spatial-audio` command can tell
//!   when PipeWire needs a re-activation to read a new latency.
//! - Prebuilding (M7): once a headphones design of the scene (`Kind::Decoder`)
//!   is in place, the worker builds the SH filters for every rate PipeWire
//!   allows (`allowed_rates`, from the script) that the disk cache lacks, one
//!   rate per step, into the disk cache only. A step is cancelled by a new
//!   serial or shutdown (and redone later); one plugin prebuilds at a time
//!   (`PREBUILD`), the others then find the files on disk.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::config::{self, Config, Mode};
use crate::design::{self, Design, Kind};
use crate::engine;
use crate::hrtf;
use crate::kernel::Plan;
use crate::positions::{NAMES, N_POS};

/// One design plus the per-instance state needed to render it.
pub struct RenderSet {
    pub design: Arc<Design>,
    /// The configuration serial it was built for (reported on `Applied`).
    pub serial: u32,
    pub plan: Plan,
    /// The active-input mask `plan` was built for.
    pub plan_key: Option<u64>,
    /// Inputs with a non-zero gain at a live output: the only ones a delayed
    /// gain path reads from the history.
    pub gain_inputs: u64,
    /// The convolution engine's state for the design's filters (prepared
    /// from the instance's input history before the set starts rendering).
    pub fir: Option<engine::State>,
    /// Ready to take over: its filter state is prepared (always, without filters).
    pub ready: bool,
    /// Virtual speaker feeds (speakers mode): V x CHUNK samples, their gain
    /// plan and its active-input key, and the scratch for priming from mixed
    /// history.
    pub feeds: Vec<f32>,
    pub feed_plan: Plan,
    pub feed_key: Option<u64>,
    pub mix_scratch: std::cell::RefCell<Vec<f32>>,
}

impl RenderSet {
    pub fn boxed(design: Arc<Design>, serial: u32, n_in: usize) -> *mut RenderSet {
        let fir = design.fir.as_ref().map(engine::State::new);
        let nv = design.feeds.as_ref().map_or(0, |f| f.virt.len());
        let scratch = if nv > 0 { 2 * engine::MAX_B } else { 0 };
        let mut feeds = vec![0.0; nv * crate::CHUNK];
        let mut mix = vec![0.0; scratch];
        engine::prefault(&mut feeds);
        engine::prefault(&mut mix);
        let mut gain_inputs = 0u64;
        for (o, row) in design.gains.chunks_exact(n_in).enumerate() {
            if design.live >> o & 1 != 0 {
                for (i, &g) in row.iter().enumerate() {
                    if g != 0.0 {
                        gain_inputs |= 1 << i;
                    }
                }
            }
        }
        Box::into_raw(Box::new(RenderSet {
            design,
            serial,
            plan: Plan::with_capacity(n_in, N_POS),
            plan_key: None,
            gain_inputs,
            ready: fir.is_none(),
            fir,
            feeds,
            feed_plan: Plan::with_capacity(n_in, nv.max(1)),
            feed_key: None,
            mix_scratch: std::cell::RefCell::new(mix),
        }))
    }
}

/// Frees a set made by `RenderSet::boxed`. Never called on the audio thread.
///
/// # Safety
/// `p` is null or came from `RenderSet::boxed` and is not used afterwards.
pub unsafe fn free(p: *mut RenderSet) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
    }
}

pub struct Shared {
    pub kind: Kind,
    pub label: &'static str,
    pub rate: u32,
    pub pending: AtomicPtr<RenderSet>,
    pub retired: AtomicPtr<RenderSet>,
    /// Latest `Serial` control value seen by `run()`.
    pub requested: AtomicU32,
    /// The latency `activate()` last wrote to the `latency` port (u32::MAX: none yet).
    pub reported_latency: AtomicU32,
    /// Latency the plugin adds on top of its designs' (master_objects' encoder).
    pub extra_latency: u32,
    /// The beds' headroom target in hundredths of a dB (0 = unity), for the status.
    pub headroom_centi_db: AtomicI32,
    pub shutdown: AtomicBool,
}

impl Shared {
    pub fn new(kind: Kind, label: &'static str, rate: u32, serial: u32) -> Shared {
        Shared {
            kind,
            label,
            rate,
            pending: AtomicPtr::new(ptr::null_mut()),
            retired: AtomicPtr::new(ptr::null_mut()),
            requested: AtomicU32::new(serial),
            reported_latency: AtomicU32::new(u32::MAX),
            extra_latency: 0,
            headroom_centi_db: AtomicI32::new(0),
            shutdown: AtomicBool::new(false),
        }
    }
}

/// The design for a configuration; a panic while computing it becomes an error.
pub fn build(kind: Kind, cfg: &Config, rate: u32, allow_slow: bool) -> Result<Arc<Design>, String> {
    catch_unwind(AssertUnwindSafe(|| design::get(kind, cfg, rate, allow_slow)))
        .map_err(|e| {
            e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic while building the design".to_string())
        })
        .and_then(|r| r)
}

/// Held while a worker prebuilds, so plugins in one process take turns.
static PREBUILD: Mutex<()> = Mutex::new(());

/// The headphone SH filters per allowed rate: on disk, still to build, failed.
#[derive(Default)]
struct Prebuild {
    on_disk: Vec<u32>,
    todo: Vec<u32>,
    failed: Vec<String>,
}

impl Prebuild {
    /// After a design is in place. Only headphones designs of the scene use SH
    /// filters; the current rate is never prebuilt (it is in memory already).
    fn plan(shared: &Shared, cfg: &Config, d: &Design) -> Prebuild {
        let mut p = Prebuild::default();
        if shared.kind != Kind::Decoder || cfg.mode != Mode::Headphones || d.tables.is_none() {
            return p;
        }
        for (&r, on) in cfg.allowed_rates.iter().zip(hrtf::sh_rates_on_disk(&cfg.hrtf, &cfg.allowed_rates)) {
            if on {
                p.on_disk.push(r);
            } else if r != shared.rate {
                p.todo.push(r);
            }
        }
        p
    }

    fn lines(&self) -> String {
        if self.on_disk.is_empty() && self.todo.is_empty() && self.failed.is_empty() {
            return String::new();
        }
        let list = |v: &[u32]| v.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        let mut s = format!("sh_cached_rates={}
sh_prebuild_rates={}
", list(&self.on_disk), list(&self.todo));
        for f in &self.failed {
            s += &format!("warning=prebuilding headphone filters at {f}\n");
        }
        s
    }
}

/// One prebuild step; a panic becomes an error.
fn prebuild(path: &str, rate: u32, cancel: &dyn Fn() -> bool) -> Result<bool, String> {
    catch_unwind(AssertUnwindSafe(|| hrtf::prebuild_sh(path, rate, cancel)))
        .map_err(|_| "panic while prebuilding".to_string())
        .and_then(|r| r)
}

pub fn spawn(shared: Arc<Shared>, cfg: Config, design: Arc<Design>) -> std::io::Result<JoinHandle<()>> {
    // What the status file shows now (written by `instantiate`), read here and
    // not in the thread: PipeWire may call `activate` before the new thread
    // first runs, and the worker must still see that as a change.
    let mut shown_latency = shared.reported_latency.load(Ordering::Acquire);
    let mut shown_headroom = shared.headroom_centi_db.load(Ordering::Relaxed);
    thread::Builder::new().name(format!("spatial-{}", shared.label)).spawn(move || {
        let mut last_serial = cfg.serial;
        let mut last_stamps = config::stamps();
        let mut pending = design.pending;
        let mut shown = (cfg, design);
        let mut pb = Prebuild::plan(&shared, &shown.0, &shown.1);
        let mut pb_waiting = false;
        loop {
            if !pending && (pb.todo.is_empty() || pb_waiting) {
                thread::park_timeout(Duration::from_secs(1));
            }
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            unsafe { free(shared.retired.swap(ptr::null_mut(), Ordering::AcqRel)) };
            let reported = shared.reported_latency.load(Ordering::Acquire);
            let headroom = shared.headroom_centi_db.load(Ordering::Relaxed);
            if reported != shown_latency || headroom != shown_headroom {
                shown_latency = reported;
                shown_headroom = headroom;
                write_status(&shared, &shown.0, Some(&shown.1), None, &pb.lines());
            }
            let serial = shared.requested.load(Ordering::Acquire);
            let stamps = config::stamps();
            if serial != last_serial || stamps != last_stamps || pending {
                pending = false;
                last_serial = serial;
                last_stamps = stamps;
                let cfg = Config::load();
                match build(shared.kind, &cfg, shared.rate, true) {
                    Ok(d) => {
                        pb = Prebuild::plan(&shared, &cfg, &d);
                        write_status(&shared, &cfg, Some(&d), None, &pb.lines());
                        let set = RenderSet::boxed(d.clone(), cfg.serial, shared.kind.n_in());
                        unsafe { free(shared.pending.swap(set, Ordering::AcqRel)) };
                        shown = (cfg, d);
                    }
                    Err(e) => {
                        pb = Prebuild::default();
                        write_status(&shared, &cfg, None, Some(&e), "");
                    }
                }
                continue;
            }
            // One prebuild step, unless another plugin's worker is prebuilding.
            let Some(&rate) = pb.todo.first() else { continue };
            let _guard = match PREBUILD.try_lock() {
                Ok(g) => g,
                Err(TryLockError::Poisoned(e)) => e.into_inner(),
                Err(TryLockError::WouldBlock) => {
                    pb_waiting = true;
                    continue;
                }
            };
            pb_waiting = false;
            let cancel = || shared.shutdown.load(Ordering::Acquire) || shared.requested.load(Ordering::Acquire) != last_serial;
            match prebuild(&shown.0.hrtf, rate, &cancel) {
                Err(e) if e == hrtf::CANCELLED => continue,
                Ok(_) => {
                    pb.todo.remove(0);
                    pb.on_disk.push(rate);
                    pb.on_disk.sort_unstable();
                }
                Err(e) => {
                    pb.todo.remove(0);
                    pb.failed.push(format!("{rate} Hz: {e}"));
                }
            }
            write_status(&shared, &shown.0, Some(&shown.1), None, &pb.lines());
        }
    })
}

/// `$XDG_RUNTIME_DIR/spatial-audio/<label>.status`, replaced atomically.
/// `extra`: more `key=value` lines (the prebuild state).
pub fn write_status(shared: &Shared, cfg: &Config, d: Option<&Design>, error: Option<&str>, extra: &str) {
    let label = shared.label;
    let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") else { return };
    let dir = std::path::Path::new(&dir).join("spatial-audio");
    let _ = std::fs::create_dir_all(&dir);
    let mut s = format!(
        "plugin={label}\nserial={}\ndevice={}\npositions={}\nmode={}\n",
        cfg.serial,
        cfg.device,
        cfg.position_names(),
        cfg.mode.name()
    );
    if let Some(d) = d {
        let live: Vec<&str> = (0..N_POS).filter(|i| d.live >> i & 1 != 0).map(|i| NAMES[i]).collect();
        s += &format!("rendering={}\noutputs={}\nlatency_samples={}\n", d.rendering, live.join(","), d.latency + shared.extra_latency);
        let r = shared.reported_latency.load(Ordering::Acquire);
        if r != u32::MAX {
            s += &format!("reported_latency={r}\n");
        }
        if shared.label == "master" {
            s += &format!("headroom_db={:.2}\n", shared.headroom_centi_db.load(Ordering::Relaxed) as f64 / 100.0);
        }
        let imag: Vec<String> = d.imaginary.iter().map(|(a, e)| format!("{a}:{e}")).collect();
        s += &format!("imaginary={}\n", imag.join(","));
        if let Some(t) = d.tables {
            s += &format!("hrtf_tables={}\n", t.name());
        }
    }
    s += extra;
    for w in &cfg.warnings {
        s += &format!("warning={w}\n");
    }
    if let Some(e) = error {
        s += &format!("error={e}\n");
    }
    let tmp = dir.join(format!("{label}.status.tmp"));
    if std::fs::write(&tmp, s).is_ok() {
        let _ = std::fs::rename(&tmp, dir.join(format!("{label}.status")));
    }
}
