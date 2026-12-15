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
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::config::{Config, Mode};
use crate::design::{self, Design, Kind};
use crate::engine;
use crate::hrtf;
use crate::kernel::{Plan, TILE};
use crate::positions::{NAMES, N_POS};

/// Where an instance's configuration comes from and where its status goes:
/// the host's side of the worker. The plugin's (`wp_state.rs`): the
/// WirePlumber script's state file and settings.ini, their modification
/// times, and the status file in `$XDG_RUNTIME_DIR`. Called on the worker
/// thread, and once from `render::Instance::new`.
pub trait ConfigSource: Send + 'static {
    /// What the worker compares to notice a change it was not told about (the
    /// plugin: the modification times of the state file, settings.ini and the
    /// device's curve directory, `config::stamps_in`).
    fn stamps(&mut self, device: &str) -> [Option<std::time::SystemTime>; 3];
    /// The configuration as it is now.
    fn load(&mut self) -> Config;
    /// The instance's status: `key=value` lines (`status_text`).
    fn status(&mut self, text: &str);
}

/// The outputs of a set whose direct sound shares one delay (speaker distance
/// compensation gives the speakers different ones), with their own gain plan.
pub struct DelayGroup {
    /// Samples the group's inputs are read late: the design's `gain_delay`
    /// plus its outputs' compensation delay.
    pub delay: usize,
    /// (The set's largest group delay - `delay`) / TILE: the round in which
    /// the group renders its first tile, so that every round reads one band
    /// of input time across the groups (`render_groups`).
    pub skew: usize,
    pub outs: u64,
    /// Inputs with a non-zero gain to `outs`.
    pub inputs: u64,
    pub plan: Plan,
    /// The active-input mask `plan` was built for.
    pub plan_key: Option<u64>,
}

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
    /// How the direct sound is delayed, from the distinct values of
    /// `gain_delay + comp.delay[o]` over the live outputs: `delay` is that
    /// value when there is one (0: undelayed), `groups` hold them, most
    /// delayed first, when there are two or more (else empty); `max_delay`
    /// is the largest. `idle_out`: the outputs that are not live (the grouped
    /// path clears them; the others' plans list them as dead).
    pub delay: usize,
    pub max_delay: usize,
    pub groups: Vec<DelayGroup>,
    pub idle_out: Vec<u8>,
    /// The convolution engine's state for the design's filters (prepared
    /// from the instance's input history before the set starts rendering).
    pub fir: Option<engine::State>,
    /// Ready to take over: its filter state is prepared (always, without
    /// filters), and, with compensation delays among its live outputs, the
    /// history reaches back as far as they read (`prepare_one`).
    pub ready: bool,
    /// Virtual speaker feeds (speakers mode): V x CHUNK samples, their gain
    /// plan and its active-input key, and the scratch for priming from mixed
    /// history.
    pub feeds: Vec<f32>,
    pub feed_plan: Plan,
    pub feed_key: Option<u64>,
    pub mix_scratch: std::cell::RefCell<Vec<f32>>,
    /// The gain plans' rows: the design's 35, then its bass bus rows
    /// (`Bass::rows`, rendered like outputs N_POS..), and the rows they may
    /// write (the live outputs and the bus rows).
    pub gains: Vec<f32>,
    pub live: u64,
    /// The bus rows' samples for one chunk (rows x CHUNK; they never reach
    /// an output port) and bass management's stage (None without one).
    pub bus: Vec<f32>,
    pub stage: Option<crate::fused::BassState>,
    /// The device's per-speaker EQ for this design (`attach_eq`): the
    /// instance takes it to play, or keeps the one playing when it is the
    /// same; a copy left here is freed with the set.
    pub eq: Option<Box<crate::eqk::EqRun>>,
    /// A design that follows the listener (`Design::track`): its filters as
    /// they are now.
    pub follow: Option<Box<Follow>>,
}

/// The filters of a design that follows the listener: two copies of the
/// design's filter set, the one that plays and the one written for the
/// listener's rotation, and which rotation each pair of each copy was made
/// for. All of it is the audio thread's after the set is built.
pub struct Follow {
    pub firs: [engine::Fir; 2],
    /// The copy that plays.
    pub cur: usize,
    /// Per copy and pair: the serial of the rotation its filter was made
    /// for (0: facing the stage, the design's own filter).
    pair_ver: [Vec<u32>; 2],
    /// Per position: the mesh face its direction was last found in.
    hint: [usize; N_POS],
    /// The other copy was written for this call: both render its first
    /// chunk, crossfaded, and the other one plays on.
    pub turning: bool,
    /// Nothing of this set has been heard yet (a new set, or the signal
    /// started over): its first filters go straight into the playing copy.
    fresh: bool,
    /// Among the pairs that wait for the listener's rotation, where the
    /// next call starts: they take turns when a call cannot afford them all.
    next_pair: usize,
    /// An input counts for this many samples after it last carried signal:
    /// the filters' length and the window a block reads.
    horizon: u32,
    scratch: engine::Replace,
    taps: Vec<f32>,
    tmp: Vec<f32>,
    /// Both copies' outputs for a chunk: 2 x outputs x CHUNK.
    pub y: Vec<f32>,
}

/// A turn's new filters are all in place within this long: a call that
/// long writes them all, a shorter one its share (two at least). A filter
/// costs tens of microseconds to make, whatever the call's length: all of a
/// bed's at once fit a mixer's 20 ms cycle and overrun a 4 ms one.
const FOLLOW_SPREAD_S: f32 = 0.02;

impl Follow {
    fn new(t: &design::Track, fir: &engine::Fir) -> Follow {
        let pairs = fir.pairs();
        let len = (0..pairs).map(|p| fir.pair(p).2).max().unwrap_or(1);
        let mut y = vec![0.0; 2 * fir.outputs.len() * crate::CHUNK];
        engine::prefault(&mut y);
        debug_assert!(t.pad + t.bank.taps <= len);
        Follow {
            firs: [fir.copy(), fir.copy()],
            cur: 0,
            pair_ver: [vec![0; pairs], vec![0; pairs]],
            hint: [0; N_POS],
            turning: false,
            fresh: true,
            next_pair: 0,
            horizon: (len + fir.window()) as u32,
            scratch: fir.replace_scratch(),
            taps: vec![0.0; len],
            tmp: vec![0.0; t.bank.taps],
            y,
        }
    }

    /// The signal starts over (`render::Instance::restart`): the filters stay.
    pub fn restart(&mut self) {
        (self.turning, self.fresh) = (false, true);
    }

    /// Before the set renders a sub-block of `n` samples: if a pair whose
    /// input carried signal within `horizon` (`quiet`: samples since each
    /// input last did) plays a filter made for another rotation than the
    /// listener's (`rot`, `serial`; 0: facing the stage), the other copy is
    /// made ready and `turning` set: those pairs' filters for the
    /// listener's rotation, as many as the call affords
    /// (`FOLLOW_SPREAD_S`), every other pair as it plays. A set that has not
    /// been heard yet takes them straight into the copy that plays: it
    /// starts where the listener faces, with no crossfade from the stage.
    /// `base`: the design's own filter set (a listener facing the stage).
    /// Real-time safe.
    pub fn update(&mut self, t: &design::Track, base: &engine::Fir, rot: &[[f64; 3]; 3], serial: u32, quiet: &[u32; 64], n: usize) {
        if self.turning {
            return;
        }
        // (heard from this call on, whether or not a filter is made in it)
        let fresh = std::mem::take(&mut self.fresh);
        let (cur, next) = (self.cur, self.cur ^ 1);
        let pairs = self.pair_ver[cur].len();
        let (mut live, mut waiting) = (0, 0);
        for p in 0..pairs {
            if quiet[self.firs[cur].pair(p).0] < self.horizon {
                live += 1;
                waiting += usize::from(self.pair_ver[cur][p] != serial);
            }
        }
        if waiting == 0 {
            return;
        }
        // (the design's own filters are copied, not made: all at once)
        let spread = ((t.bank.rate as f32 * FOLLOW_SPREAD_S) as usize).max(1);
        let mut budget = if serial == 0 { usize::MAX } else { (live * n).div_ceil(spread).max(2) };
        let first = self.next_pair % pairs;
        if fresh {
            for k in 0..pairs {
                let p = (first + k) % pairs;
                let (input, ear, _) = self.firs[cur].pair(p);
                if budget > 0 && quiet[input] < self.horizon && self.pair_ver[cur][p] != serial {
                    budget -= 1;
                    self.next_pair = p + 1;
                    self.pair_ver[cur][p] = serial;
                    self.make(t, base, cur, p, input, ear, rot, serial);
                }
            }
            return;
        }
        for k in 0..pairs {
            let p = (first + k) % pairs;
            let (input, ear, _) = self.firs[next].pair(p);
            if budget > 0 && quiet[input] < self.horizon && self.pair_ver[cur][p] != serial {
                budget -= 1;
                self.next_pair = p + 1;
                if self.pair_ver[next][p] != serial {
                    self.pair_ver[next][p] = serial;
                    self.make(t, base, next, p, input, ear, rot, serial);
                }
            } else if self.pair_ver[next][p] != self.pair_ver[cur][p] {
                // As it plays (a pair that waits its turn, or one whose input is silent).
                let (a, b) = self.firs.split_at_mut(1);
                let (dst, src) = if next == 0 { (&mut a[0], &b[0]) } else { (&mut b[0], &a[0]) };
                dst.copy_pair(src, p);
                self.pair_ver[next][p] = self.pair_ver[cur][p];
            }
        }
        self.turning = true;
    }

    /// Pair `p` of copy `which`: the filter of its position's direction as
    /// the rotation turns it (the design's own for a listener facing the stage).
    #[allow(clippy::too_many_arguments)]
    fn make(&mut self, t: &design::Track, base: &engine::Fir, which: usize, p: usize, input: usize, ear: usize, r: &[[f64; 3]; 3], serial: u32) {
        if serial == 0 {
            self.firs[which].copy_pair(base, p);
            return;
        }
        let d = t.dirs[input];
        let u = [0, 1, 2].map(|i| r[i][0] * d[0] + r[i][1] * d[1] + r[i][2] * d[2]);
        let (face, w) = t.set.weights_unit(u, self.hint[input]);
        self.hint[input] = face;
        let n = t.pad + t.bank.taps;
        self.taps[..t.pad].iter_mut().for_each(|x| *x = 0.0);
        t.bank.filter(&t.set, &w, ear, &mut self.tmp, &mut self.taps[t.pad..n]);
        self.firs[which].set_pair(p, &self.taps[..n], &mut self.scratch);
    }
}

impl RenderSet {
    /// Bass bus rows (outputs N_POS.. of the gain plans).
    pub fn rows(&self) -> usize {
        self.bus.len() / crate::CHUNK
    }
}

impl RenderSet {
    /// The filter state a set of `design` renders with.
    pub fn new_state(design: &Design) -> Option<engine::State> {
        // (a design that follows the listener renders two filter sets at a turn)
        design.fir.as_ref().map(|f| if design.track.is_some() { engine::State::new_pair(f) } else { engine::State::new(f) })
    }

    pub fn boxed(design: Arc<Design>, serial: u32, n_in: usize) -> *mut RenderSet {
        let fir = RenderSet::new_state(&design);
        let follow = design.track.as_ref().zip(design.fir.as_ref()).map(|(t, f)| Box::new(Follow::new(t, f)));
        let nv = design.feeds.as_ref().map_or(0, |f| f.virt.len());
        let scratch = if nv > 0 { 2 * engine::MAX_B } else { 0 };
        let mut feeds = vec![0.0; nv * crate::CHUNK];
        let mut mix = vec![0.0; scratch];
        engine::prefault(&mut feeds);
        engine::prefault(&mut mix);
        // Bass bus rows: more rows of the gain plans, each with its bass
        // speaker's delay (so they join that speaker's delay group).
        let bass = design.bass.as_ref();
        let rows = bass.map_or(&[][..], |b| &b.rows[..]);
        let n_out = N_POS + rows.len();
        let mut gains = design.gains.clone();
        if let Some(b) = bass {
            gains.extend_from_slice(&b.bus_gains);
        }
        let live = design.live | ((1u64 << rows.len()) - 1) << N_POS;
        let mut bus = vec![0.0; rows.len() * crate::CHUNK];
        engine::prefault(&mut bus);
        // Per row: the inputs with a non-zero gain to it.
        let mut row_inputs = [0u64; crate::OUT_ROWS];
        for (o, row) in gains.chunks_exact(n_in).enumerate() {
            for (i, &g) in row.iter().enumerate() {
                if g != 0.0 {
                    row_inputs[o] |= 1 << i;
                }
            }
        }
        let is_live = |o: &usize| live >> *o & 1 != 0;
        let gain_inputs = (0..n_out).filter(is_live).fold(0u64, |m, o| m | row_inputs[o]);
        let out_delay = |o: usize| if o < N_POS { design.gain_delay + design.comp.delay[o] as usize } else { rows[o - N_POS].delay as usize };
        let mut delays: Vec<usize> = (0..n_out).filter(is_live).map(out_delay).collect();
        delays.sort_unstable();
        delays.dedup();
        let max_delay = delays.last().copied().unwrap_or(0);
        let groups: Vec<DelayGroup> = if delays.len() < 2 {
            Vec::new()
        } else {
            delays
                .iter()
                .rev()
                .map(|&d| {
                    let outs = (0..n_out).filter(is_live).filter(|&o| out_delay(o) == d).fold(0u64, |m, o| m | 1 << o);
                    DelayGroup {
                        delay: d,
                        skew: (max_delay - d) / TILE,
                        outs,
                        inputs: (0..n_out).filter(|o| outs >> o & 1 != 0).fold(0u64, |m, o| m | row_inputs[o]),
                        plan: Plan::with_capacity(n_in, outs.count_ones() as usize),
                        plan_key: None,
                    }
                })
                .collect()
        };
        // With compensation delays the set first waits for the history to cover them.
        let waits = max_delay > design.gain_delay;
        Box::into_raw(Box::new(RenderSet {
            delay: if delays.len() == 1 { delays[0] } else { 0 },
            max_delay,
            groups,
            idle_out: (0..N_POS).filter(|o| !is_live(o)).map(|o| o as u8).collect(),
            stage: bass.map(crate::fused::BassState::new),
            eq: None,
            gains,
            live,
            bus,
            design,
            serial,
            plan: Plan::with_capacity(n_in, n_out),
            plan_key: None,
            gain_inputs,
            ready: fir.is_none() && !waits,
            fir,
            feeds,
            feed_plan: Plan::with_capacity(n_in, nv.max(1)),
            feed_key: None,
            mix_scratch: std::cell::RefCell::new(mix),
            follow,
        }))
    }
}

/// Builds the device's per-speaker EQ into `set` (over its design's live
/// outputs; `allow_slow` on the worker only); returns its status lines: what
/// plays, and the curves' warnings.
pub fn attach_eq(set: *mut RenderSet, cfg: &Config, rate: u32, allow_slow: bool) -> String {
    let s = unsafe { &mut *set };
    s.eq = crate::eqk::build(cfg, rate, s.design.live, allow_slow);
    s.eq.as_ref().map_or(String::new(), |e| {
        let mut out = format!("eq={}\n", e.describe);
        for w in &e.warnings {
            out += &format!("warning={w}\n");
        }
        out
    })
}

/// The GraphicEQ FIRs of `cfg`'s curves at the allowed rates other than
/// `rate` that are not on disk yet: (rate, the curve's points).
fn eq_prebuilds(cfg: &Config, rate: u32) -> Vec<(u32, Vec<(f64, f64)>)> {
    if cfg.eq != Some(crate::eq::Kind::Graphic) {
        return Vec::new();
    }
    let mut todo = Vec::new();
    for (_, text) in &cfg.eq_text {
        let c = crate::eq::parse(crate::eq::Kind::Graphic, text);
        for &r in cfg.allowed_rates.iter().filter(|&&r| r != rate) {
            if !c.points.is_empty() && !crate::eqk::fir_on_disk(&c.points, r) {
                todo.push((r, c.points.clone()));
            }
        }
    }
    todo
}

/// Frees an EQ the instance is done with. Never called on the audio thread.
pub fn free_eq(p: *mut crate::eqk::EqRun) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p) });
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
    /// A per-speaker EQ done with (replaced by an edit), for the worker to free.
    pub retired_eq: AtomicPtr<crate::eqk::EqRun>,
    /// Latest `Serial` control value seen by `run()`.
    pub requested: AtomicU32,
    /// The latency `activate()` last wrote to the `latency` port (u32::MAX: none yet).
    pub reported_latency: AtomicU32,
    /// Latency the plugin adds on top of its designs' (master_objects' encoder).
    pub extra_latency: u32,
    /// The beds' headroom target in hundredths of a dB (0 = unity), for the status.
    pub headroom_centi_db: AtomicI32,
    /// Samples and object values that were not finite (NaN, inf) and were
    /// replaced since the instance started (0 or the previous value), for the
    /// status; `run()` adds to it only when it replaced something.
    pub replaced: AtomicU64,
    pub shutdown: AtomicBool,
    /// `object_min_distance` (m, f64 bits) of the latest design published:
    /// Master Objects' level law follows it.
    pub object_min_distance: AtomicU64,
    /// The instance's input history, for the threads that make its pages
    /// hold memory (`touch_history`): where input 0's ring starts, the floats
    /// from one input's ring to the next and of a ring; the inputs the host
    /// may write (`declare_inputs`; every input unless the host declares
    /// them: `render::HostCalls::lazy_history`), those whose pages have been
    /// touched, and whether a design that reads the history was ever handed
    /// to the audio thread.
    pub hist: AtomicPtr<f32>,
    pub hist_stride: usize,
    pub hist_ring: usize,
    pub hist_declared: AtomicU64,
    pub hist_touched: AtomicU64,
    pub hist_reads: AtomicBool,
}

impl Shared {
    pub fn new(kind: Kind, label: &'static str, rate: u32, serial: u32) -> Shared {
        Shared {
            kind,
            label,
            rate,
            pending: AtomicPtr::new(ptr::null_mut()),
            retired: AtomicPtr::new(ptr::null_mut()),
            retired_eq: AtomicPtr::new(ptr::null_mut()),
            requested: AtomicU32::new(serial),
            reported_latency: AtomicU32::new(u32::MAX),
            extra_latency: 0,
            headroom_centi_db: AtomicI32::new(0),
            replaced: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            object_min_distance: AtomicU64::new(0),
            hist: AtomicPtr::new(ptr::null_mut()),
            hist_stride: 0,
            hist_ring: 0,
            hist_declared: AtomicU64::new(u64::MAX),
            hist_touched: AtomicU64::new(u64::MAX),
            hist_reads: AtomicBool::new(true),
        }
    }
}

/// The pages of the input history that have to hold memory, touched: the
/// rings of the inputs the host may write, once a design reads the history
/// (filters, delays). Called where either changes, never on the audio
/// thread: before a set that reads the history is handed over (`publish`,
/// `Instance::for_host`), and when the host declares inputs
/// (`declare_inputs`). The audio thread writes an input's ring from the
/// first block in which the input carries signal and not before
/// (`History::new_untouched`), so a host that declares an input before it
/// plays leaves that thread no page fault. An instance without
/// `lazy_history` had every page touched when it was made.
pub fn touch_history(shared: &Shared) {
    if !shared.hist_reads.load(Ordering::Acquire) {
        return;
    }
    let need = shared.hist_declared.load(Ordering::Acquire) & !shared.hist_touched.load(Ordering::Acquire);
    let p = shared.hist.load(Ordering::Acquire);
    let mut m = need;
    while m != 0 && !p.is_null() {
        let c = m.trailing_zeros() as usize;
        m &= m - 1;
        if c < shared.kind.n_in() {
            crate::engine::populate_write(unsafe { p.add(c * shared.hist_stride) }, shared.hist_ring);
        }
    }
    shared.hist_touched.fetch_or(need, Ordering::AcqRel);
}

/// A host with a lazy history says which inputs it may write from now on
/// (bit i: input i; added to those it declared before). Any thread but the
/// audio thread, before those inputs carry signal.
pub fn declare_inputs(shared: &Shared, mask: u64) {
    if shared.hist_declared.fetch_or(mask, Ordering::AcqRel) | mask != shared.hist_touched.load(Ordering::Acquire) {
        touch_history(shared);
    }
}

/// Hands `set` to the audio thread (the set it replaces, if that one was
/// never taken, is freed).
fn publish(shared: &Shared, set: *mut RenderSet) {
    if crate::render::needs_history(unsafe { &*set }) && !shared.hist_reads.swap(true, Ordering::AcqRel) {
        touch_history(shared);
    }
    unsafe { free(shared.pending.swap(set, Ordering::AcqRel)) };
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

/// `error`: why `design` is a fallback for `cfg` (the instance's first design
/// was rejected), if it is: shown in the status until a design is built.
/// `object_min_distance` as `Shared` holds it (f64 bits).
pub fn cfg_min_distance(cfg: &Config) -> u64 {
    cfg.object_min_distance.to_bits()
}

/// The configuration of the stereo fallback: plain stereo (pass-through on
/// FL/FR), which needs no HRTF tables and suits speakers and headphones alike.
pub fn stereo_fallback() -> Config {
    Config::from_text("", "[global]\nmode = passthrough\n")
}

/// What an instance renders when `cfg` is rejected with `e` and it has no
/// design of its own to keep: the device's design without its speaker
/// distances and levels when those are what was rejected, else the stereo
/// fallback, so the Master still plays. With the error, saying which.
pub fn fallback(kind: Kind, cfg: &Config, rate: u32, e: &str, allow_slow: bool) -> Option<(Arc<Design>, String)> {
    if let Some(d) = cfg.without_correction().and_then(|c| build(kind, &c, rate, allow_slow).ok()) {
        return Some((d, format!("{e}; rendering without the speaker distances and levels")));
    }
    build(kind, &stereo_fallback(), rate, allow_slow).ok().map(|d| (d, format!("{e}; rendering the stereo fallback")))
}

/// The status as it is rewritten: the rejected configuration while one is,
/// else the one shown with its design.
fn rewrite(source: &mut dyn ConfigSource, shared: &Shared, shown: &(Config, Arc<Design>), shown_error: &Option<String>, rejected: &Option<(Config, String)>, extra: &str) {
    match rejected {
        Some((cfg, e)) => source.status(&status_text(shared, cfg, None, Some(e), "")),
        None => source.status(&status_text(shared, &shown.0, Some(&shown.1), shown_error.as_deref(), extra)),
    }
}

pub fn spawn(shared: Arc<Shared>, cfg: Config, design: Arc<Design>, error: Option<String>, eq_lines: String, eq_pending: bool, mut source: Box<dyn ConfigSource>) -> std::io::Result<JoinHandle<()>> {
    // What the status file shows now (written by `instantiate`), read here and
    // not in the thread: PipeWire may call `activate` before the new thread
    // first runs, and the worker must still see that as a change.
    let mut shown_latency = shared.reported_latency.load(Ordering::Acquire);
    let mut shown_headroom = shared.headroom_centi_db.load(Ordering::Relaxed);
    let mut shown_replaced = shared.replaced.load(Ordering::Relaxed);
    thread::Builder::new().name(format!("spatial-{}", shared.label)).spawn(move || {
        // A build in progress stops when the instance is cleaned up.
        unsafe { hrtf::cancel_builds_on(&shared.shutdown) };
        let mut last_serial = cfg.serial;
        // The serial of the active file the design in place was built from: the
        // 1 s poll can build a newer file than run() has asked for yet.
        let mut built_serial = cfg.serial;
        let mut last_stamps = source.stamps(&cfg.device);
        let mut pending = design.pending || eq_pending;
        let mut shown = (cfg, design);
        // What the status must keep saying when it is rewritten: the error
        // that made the design in place a fallback, or the configuration
        // that was rejected while the design in place keeps playing.
        let mut shown_error = error;
        let mut rejected: Option<(Config, String)> = None;
        let mut pb = Prebuild::plan(&shared, &shown.0, &shown.1);
        let mut pb_waiting = false;
        // The per-speaker EQ's status lines of the set published last, and
        // the GraphicEQ FIRs still to prebuild for the other allowed rates.
        let mut eq_lines = eq_lines;
        let mut eq_todo = eq_prebuilds(&shown.0, shared.rate);
        loop {
            if !pending && (pb.todo.is_empty() || pb_waiting) && eq_todo.is_empty() {
                thread::park_timeout(Duration::from_secs(1));
            }
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            unsafe { free(shared.retired.swap(ptr::null_mut(), Ordering::AcqRel)) };
            free_eq(shared.retired_eq.swap(ptr::null_mut(), Ordering::AcqRel));
            let reported = shared.reported_latency.load(Ordering::Acquire);
            let headroom = shared.headroom_centi_db.load(Ordering::Relaxed);
            let replaced = shared.replaced.load(Ordering::Relaxed);
            if reported != shown_latency || headroom != shown_headroom || replaced != shown_replaced {
                shown_latency = reported;
                shown_headroom = headroom;
                shown_replaced = replaced;
                rewrite(&mut *source, &shared, &shown, &shown_error, &rejected, &format!("{}{eq_lines}", pb.lines()));
            }
            let serial = shared.requested.load(Ordering::Acquire);
            let stamps = source.stamps(&shown.0.device);
            if serial != last_serial && serial == built_serial && stamps == last_stamps && !pending {
                // The poll already built this serial from these files: its request
                // needs no second build (a second, identical design would be
                // crossfaded in later; user, 2026-12-10).
                last_serial = serial;
            }
            if serial != last_serial || stamps != last_stamps || pending {
                pending = false;
                last_serial = serial;
                last_stamps = stamps;
                let cfg = source.load();
                built_serial = cfg.serial;
                match build(shared.kind, &cfg, shared.rate, true) {
                    Ok(d) => {
                        pb = Prebuild::plan(&shared, &cfg, &d);
                        let set = RenderSet::boxed(d.clone(), cfg.serial, shared.kind.n_in());
                        eq_lines = attach_eq(set, &cfg, shared.rate, true);
                        eq_todo = eq_prebuilds(&cfg, shared.rate);
                        source.status(&status_text(&shared, &cfg, Some(&d), None, &format!("{}{eq_lines}", pb.lines())));
                        publish(&shared, set);
                        shown = (cfg, d);
                        shown_error = None;
                        rejected = None;
                        shared.object_min_distance.store(cfg_min_distance(&shown.0), Ordering::Relaxed);
                    }
                    Err(e) if e == hrtf::CANCELLED => {} // the instance is being cleaned up
                    // The design in place was never completed (a fallback, or a
                    // stand-in waiting for tables): nothing of this instance's own
                    // to keep, so the fallback is built for real and plays.
                    Err(e) if shown.1.pending || shown_error.is_some() => match fallback(shared.kind, &cfg, shared.rate, &e, true) {
                        Some((d, fe)) => {
                            pb = Prebuild::plan(&shared, &cfg, &d);
                            let set = RenderSet::boxed(d.clone(), cfg.serial, shared.kind.n_in());
                            eq_lines = attach_eq(set, &cfg, shared.rate, true);
                            source.status(&status_text(&shared, &cfg, Some(&d), Some(&fe), &format!("{}{eq_lines}", pb.lines())));
                            publish(&shared, set);
                            shown = (cfg, d);
                            shown_error = Some(fe);
                            rejected = None;
                            shared.object_min_distance.store(cfg_min_distance(&shown.0), Ordering::Relaxed);
                        }
                        None => {
                            pb = Prebuild::default();
                            source.status(&status_text(&shared, &cfg, None, Some(&e), ""));
                            rejected = Some((cfg, e));
                        }
                    },
                    Err(e) => {
                        pb = Prebuild::default();
                        source.status(&status_text(&shared, &cfg, None, Some(&e), ""));
                        rejected = Some((cfg, e));
                    }
                }
                continue;
            }
            // One prebuild step, unless another plugin's worker is prebuilding.
            // One GraphicEQ FIR for another allowed rate per pass, onto the disk
            // cache, so a new instance at that rate has its EQ from its first sample.
            if !pending && let Some((r, points)) = eq_todo.pop() {
                let _ = crate::eqk::cached_fir(&points, r, true);
                continue;
            }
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
            rewrite(&mut *source, &shared, &shown, &shown_error, &rejected, &format!("{}{eq_lines}", pb.lines()));
        }
    })
}

/// The status, `key=value` lines, as the host publishes it (the plugin:
/// `$XDG_RUNTIME_DIR/spatial-audio/<label>.status`, `wp_state.rs`).
/// `extra`: more `key=value` lines (the prebuild state).
pub fn status_text(shared: &Shared, cfg: &Config, d: Option<&Design>, error: Option<&str>, extra: &str) -> String {
    let label = shared.label;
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
        if let Some(b) = &d.bass {
            s += &format!("bass={}\n", b.describe());
        }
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
        // Speakers mode's distance and level correction, per corrected output.
        let corrected: Vec<String> = (0..N_POS)
            .filter(|&o| d.comp.delay[o] != 0 || d.comp.gain[o] != 1.0)
            .map(|o| {
                let ms = d.comp.delay[o] as f64 * 1000.0 / shared.rate as f64;
                // (+ 0.0: a level that rounds to zero prints as 0.0, not -0.0)
                let db = (200.0 * d.comp.gain[o].log10()).round() / 10.0 + 0.0;
                format!("{}:+{ms:.2}ms:{db:.1}dB", NAMES[o])
            })
            .collect();
        if !corrected.is_empty() {
            s += &format!("speaker_correction={}\n", corrected.join(","));
        }
    }
    s += extra;
    let replaced = shared.replaced.load(Ordering::Relaxed);
    if replaced > 0 {
        s += &format!("nonfinite_replaced={replaced}\n");
    }
    for w in &cfg.warnings {
        s += &format!("warning={w}\n");
    }
    if let Some(e) = error {
        s += &format!("error={e}\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stereo_fallback_is_plain_stereo() {
        // A rejected configuration without distances or levels (a headphones
        // device here) falls back to plain stereo: no filters, no tables.
        let cfg = Config::from_text("[a]\nserial=1\ndevice=hp\npositions=FL,FR\ntype=headphones\n", "[global]\nmode = headphones\n");
        assert!(cfg.without_correction().is_none());
        let (d, msg) = fallback(Kind::Master, &cfg, 48000, "rejected", false).expect("a fallback");
        assert!(d.rendering.contains("pass-through"), "{}", d.rendering);
        assert!(d.fir.is_none() && d.feeds.is_none() && !d.pending);
        assert_eq!(msg, "rejected; rendering the stereo fallback");
    }

    fn set(kind: Kind, device: &str) -> Box<RenderSet> {
        let cfg = Config::from_text(
            "[spatial-audio-active]\ndevice=dev\npositions=FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR\ntype=speakers\n",
            &format!("[global]\nmode = speakers\nvirtual = none\n[device \"dev\"]\n{device}\n"),
        );
        let d = design::get(kind, &cfg, 48000, false).unwrap();
        unsafe { Box::from_raw(RenderSet::boxed(d, 1, kind.n_in())) }
    }

    /// How a set's direct sound is delayed follows the distinct delays among
    /// its live outputs: none, one (today's delayed path), or groups.
    #[test]
    fn delay_kind_follows_the_live_outputs() {
        let s = set(Kind::Decoder, "");
        assert_eq!((s.groups.len(), s.delay, s.max_delay), (0, 0, 0));
        // Only the subwoofer is nearer: the scene has no LFE output, its outputs stay undelayed.
        let s = set(Kind::Decoder, "distances = FL:3, LFE:2");
        assert_eq!((s.groups.len(), s.delay, s.max_delay), (0, 0, 0));
        assert_eq!(set(Kind::Master, "distances = FL:3, LFE:2").groups.len(), 2);
        // The subwoofer is farther than every (equidistant) speaker: one delay for the scene.
        let s = set(Kind::Decoder, "distances = FL:3, FR:3, FC:3, SL:3, SR:3, RL:3, RR:3, TFL:3, TFR:3, TRL:3, TRR:3, LFE:4");
        assert_eq!((s.groups.len(), s.delay, s.max_delay), (0, 140, 140));
        // Two distances among the speakers: groups, most delayed first, skew in whole tiles.
        let s = set(Kind::Decoder, "distances = FL:2, FR:3");
        assert_eq!(s.groups.iter().map(|g| (g.delay, g.skew)).collect::<Vec<_>>(), [(140, 0), (0, 2)]);
        assert_eq!((s.delay, s.max_delay), (0, 140));
        assert_eq!(s.groups[0].outs, 1); // FL alone
    }
}
