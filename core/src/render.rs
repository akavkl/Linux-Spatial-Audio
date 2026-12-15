//! One instance of the renderer, for any host: the LADSPA plugin (matrix-plugin)
//! and the Android port. What used to be the plugin's `run()` minus its ports:
//! the host hands over its input and output pointers per call, reads the
//! serial it is rendering and its latency from the return value, and, for
//! Master Objects, reads its own control ports between `begin` and `render`.
//! A worker thread builds the new design; `render` prepares its filter state
//! a bounded slice per call while the current design plays
//! (`engine::State::prepare`), then crossfades to it. `begin` and `render`
//! never allocate, free, lock or do I/O.

use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::{JoinHandle, Thread};

use crate::design::{self, Design, Kind};
use crate::engine::{self, History, Mixed};
use crate::fused::{self, Bits, GRAN, GWORDS, Headroom, InputPass, OutPass, Silence};
use crate::kernel::{self, Plan, TILE};
use crate::limiter::Limiter;
use crate::positions::N_POS;
use crate::probe;
use crate::worker::{self, ConfigSource, RenderSet, Shared};
use crate::{eqk, objects, rotation, sh};


const _: () = assert!(N_POS <= 64 && sh::NCH <= 64, "channels must fit the u64 masks");

/// A listener facing the stage (`Instance::set_listener`).
const FACING: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Crossfade between designs.
const FADE_S: f32 = 0.020;
/// Headroom (beds): an input counts as carrying signal for this long after
/// its last non-zero sample. The gain goes down to a lower target over DROP_S
/// and up to a higher one over GLIDE_S; after silence (nothing carried signal
/// for HOLD_S, as at an instance's start) it starts at its target.
pub const HOLD_S: f32 = 2.0;
const GLIDE_S: f32 = 0.5;
const DROP_S: f32 = 0.005;

/// Blocks are rendered in chunks of at most this many samples (crossfades,
/// delayed gain-path inputs).
pub const CHUNK: usize = 1024;

/// Rows of a gain plan: the 35 outputs, then at most BUS_MAX bass bus rows.
pub const OUT_ROWS: usize = N_POS + design::BUS_MAX;

/// `master_objects`: distance between two channels of the encoded scene, one
/// cache line more than MAX_N, so a tile of every channel falls in a different
/// cache set when the gain kernel mixes them (at exactly MAX_N, a power of
/// two, 64 channels onto a 7.1 device measured 15.3 us instead of 8.4).
const SCENE_STRIDE: usize = engine::MAX_N + 16;
const _: () = assert!(objects::SCAN_GRAN == GRAN);

/// The three sinks: Master (channel beds), Master Ambisonics (a 64-channel
/// scene) and Master Objects (positioned mono objects, rendered with the
/// scene's designs: `Kind::Decoder`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sink {
    Master,
    Decoder,
    Objects,
}

impl Sink {
    pub fn label(self) -> &'static str {
        match self {
            Sink::Master => "master",
            Sink::Decoder => "master_decoder",
            Sink::Objects => "master_objects",
        }
    }

    pub fn design(self) -> Kind {
        match self {
            Sink::Master => Kind::Master,
            Sink::Decoder | Sink::Objects => Kind::Decoder,
        }
    }

    pub fn n_in(self) -> usize {
        match self {
            Sink::Objects => objects::MAX_OBJECTS,
            k => k.design().n_in(),
        }
    }
}

// ---------------------------------------------------------------- instances

/// What a host that makes its own instances knows about them
/// (`Instance::for_host`: the Android port, one instance per role of a mixer
/// thread). The plugin's instances have neither.
#[derive(Clone, Copy, Default)]
pub struct HostCalls {
    /// No call is longer than this many samples (0: any length): the clean
    /// copies of inputs that held a sample that is not finite are sized for
    /// it, not for MAX_N samples an input (1.1 MB for a Master, 2.1 MB for
    /// 64 inputs).
    pub max_call: usize,
    /// The input history (32768 samples an input: 4.6 MB for a Master, 8.4
    /// MB for 64 inputs) holds memory only for the inputs the host says it
    /// may write (`Instance::inputs`, `Inputs::declare`), and only once a
    /// design reads the history (filters, delays): those inputs' pages are
    /// touched off the audio thread (`worker::touch_history`). An instance
    /// of gains alone (a plain bed) holds none; a Master fed a 7.1.4 bed
    /// holds 1.6 MB. The host declares an input before it carries signal: an
    /// input it did not declare takes its page faults on the audio thread.
    pub lazy_history: bool,
}

/// A host's handle on an instance's inputs, for any thread but the audio
/// thread (`Instance::inputs`).
pub struct Inputs(Arc<Shared>);

impl Inputs {
    /// The inputs the host may write from now on (bit i: input i; for
    /// Master Objects: its scene's channels), added to those declared
    /// before. Nothing to do, and harmless, for an instance without
    /// `HostCalls::lazy_history`.
    pub fn declare(&self, mask: u64) {
        worker::declare_inputs(&self.0, mask);
    }

    /// The inputs whose history holds memory (tests, the status).
    pub fn touched(&self) -> u64 {
        self.0.hist_touched.load(Ordering::Acquire)
    }
}

pub struct Instance {
    n_in: usize,
    ins: Vec<*const f32>,
    outs: Vec<*mut f32>,
    tile: kernel::TileFn,
    /// The kernel for inputs that lie tile-major (`scene_tm`).
    tile_compact: kernel::TileFn,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    worker_thread: Option<Thread>,
    current: *mut RenderSet,
    /// The previous set while a crossfade runs, else null.
    fading: *mut RenderSet,
    /// A new set whose filter state is being prepared (`engine::State::prepare`)
    /// before its crossfade, else null.
    preparing: *mut RenderSet,
    /// A set done with that waits for the worker's `retired` slot (at most one).
    retiring: *mut RenderSet,
    /// Sets done with while `retiring` was taken (`restart`): they go to
    /// `retiring` one at a time (`begin`).
    set_trash: [*mut RenderSet; 4],
    /// Time of the next sample (`engine::CLOCK_START` + samples rendered).
    clock: u64,
    fade_pos: usize,
    fade_len: usize,
    /// The fade's first samples, in which the new set only settles its bass
    /// stage (`BassState::settle`) while the old one still plays alone.
    fade_lead: usize,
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
    /// Clean copies of inputs that held samples that are not finite, for one
    /// sub-block: n_in x (`max_sub` + 16) (`fused::input_pass`).
    clean: Vec<f32>,
    /// Samples a sub-block holds at most: MAX_N, or the host's longest call
    /// (`HostCalls::max_call`).
    max_sub: usize,
    last_serial: f32,
    limiter: Limiter,
    /// The bass speakers' own limiter while a set has a bass stage.
    limiter_bass: Limiter,
    /// `master_objects`: the objects' state, the encoded scene (NCH x SCENE_STRIDE),
    /// and the latency the encoder adds (half the interpolator).
    objects: Option<Box<objects::Objects>>,
    scene: Vec<f32>,
    /// For a host that says how long its calls are: the scene of a sub-block tile-major too
    /// (tile k's channel c at `(k NCH + c) TILE`): a tile's 64 channels are 16 KB in four
    /// pages, where `scene`'s rows are eight pages apart. The encoder writes each tile here
    /// first, and a set's feed matrix reads it here (`SetCall::tm`).
    scene_tm: Vec<f32>,
    extra_latency: u32,
    /// `master_objects`: ACN channels the host adds into the encoded scene
    /// (`set_scene_add`; none on Linux), valid for the next `render`'s samples.
    scene_add: [*const f32; sh::NCH],
    scene_add_n: usize,
    /// The inputs the host may have written this call (`set_live_inputs`):
    /// all ones unless the host says.
    host_live: u64,
    /// A call whose inputs the host writes into the history itself
    /// (`input_rows`): where in the rings and how many samples; and, from
    /// `render_written` to the input pass, what the host found in them.
    fed_at: Option<(usize, usize)>,
    fed: Option<(u64, *const Bits, *const u32)>,
    /// The outputs the host reads (`set_outputs_read`): all unless the host says.
    host_reads: u64,
    /// `master_objects`: the rotation of the encoded scene, objects and
    /// added channels together, before it is rendered (`scene_turn_mut`;
    /// the identity on Linux: nothing).
    turn: Option<Box<rotation::Turn>>,
    /// The listener's rotation (`set_listener`: stage directions into the
    /// listener's frame; the identity until set) and its serial (0: the
    /// identity; another for every other rotation set), and the last serial
    /// given out.
    listener: [[f64; 3]; 3],
    listener_serial: u32,
    listener_count: u32,
    /// Beds' headroom: on for `master` only (its inputs are independent
    /// channels; the scene's are not). Samples since each input last carried
    /// signal, the current gain, its target and per-sample step, and what the
    /// target was computed for (design, inputs carrying signal). Where it is
    /// off, the gain is the host's (`set_output_gain`), 1 until it sets one.
    headroom: bool,
    quiet: [u32; 64],
    hold: u32,
    glide: f32,
    hr: Headroom,
    hr_key: (usize, u64),
    drop: f32,
    /// The input pass's granule bits of the sub-block being rendered.
    bits: [Bits; 64],
    /// Master Objects' scene as its encoder scanned it (`Objects::set_scan`), for a call
    /// whose scene it wrote straight into the history.
    scene_bits: Box<[Bits; 64]>,
    scene_max: [u32; 64],
    /// Per-speaker EQ (v3 item 9), once per instance after the crossfade:
    /// the EQ playing (null: none); an edit's new one, or turning it off,
    /// while it becomes ready and fades in, and the samples since the edit;
    /// whether it takes over the running GraphicEQ's state and the samples
    /// its crossfade waits; the chunk before the EQ for the new one (N_POS x
    /// CHUNK); EQs done with, for the worker to free (`Shared::retired_eq`).
    eq: *mut eqk::EqRun,
    eq_next: *mut eqk::EqRun,
    eq_off: bool,
    eq_pos: usize,
    eq_takeover: bool,
    eq_wait: usize,
    eq_scratch: Vec<f32>,
    eq_trash: [*mut eqk::EqRun; 8],
}

impl Instance {
    /// A new instance at `rate` for `sink`, its configuration from `source`
    /// (which also takes its status). None when neither the configuration nor
    /// a fallback renders. Never builds HRTF tables or designs a GraphicEQ:
    /// it may run on the host's main thread (a pending stand-in instead, which
    /// the worker completes).
    pub fn new(sink: Sink, rate: u32, source: Box<dyn ConfigSource>) -> Option<Instance> {
        Instance::with_objects(sink, rate, source, objects::MAX_OBJECTS)
    }

    /// `new` with Master Objects' object count (`objects::Objects::with_count`:
    /// its delay rings sized for that many; the plugin has MAX_OBJECTS).
    pub fn with_objects(sink: Sink, rate: u32, source: Box<dyn ConfigSource>, n_objects: usize) -> Option<Instance> {
        Instance::for_host(sink, rate, source, n_objects, HostCalls::default())
    }

    /// `with_objects` for a host that knows its calls (`HostCalls`).
    pub fn for_host(sink: Sink, rate: u32, mut source: Box<dyn ConfigSource>, n_objects: usize, host: HostCalls) -> Option<Instance> {
        // Built without the scene (the cargo feature `scene`): the Master alone.
        if !cfg!(feature = "scene") && sink != Sink::Master {
            return None;
        }
        let kind = sink.design();
        let n_in = sink.n_in();
        let cfg = source.load();
        let mut hist = if host.lazy_history { History::new_untouched(n_in) } else { History::new(n_in) };
        let max_sub = if host.max_call == 0 { engine::MAX_N } else { host.max_call.min(engine::MAX_N) };
        let rate_hz = rate.max(1);
        let objs = (sink == Sink::Objects)
            .then(|| Box::new(objects::Objects::with_count(n_objects, rate_hz as f64, cfg.object_max_distance, cfg.object_min_distance)));
        let extra_latency = objs.as_ref().map_or(0, |o| o.latency() as u32);
        let mut sh = Shared::new(kind, sink.label(), rate_hz, cfg.serial);
        sh.object_min_distance = std::sync::atomic::AtomicU64::new(worker::cfg_min_distance(&cfg));
        sh.extra_latency = extra_latency;
        let (hist_mem, hist_stride, hist_ring) = hist.channel_memory();
        (sh.hist, sh.hist_stride, sh.hist_ring) = (std::sync::atomic::AtomicPtr::new(hist_mem), hist_stride, hist_ring);
        if host.lazy_history {
            (sh.hist_declared, sh.hist_touched) = (std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0));
            sh.hist_reads = std::sync::atomic::AtomicBool::new(false);
        }
        let shared = Arc::new(sh);
        let mut error = None;
        let design = match worker::build(kind, &cfg, rate_hz, false) {
            Ok(d) => d,
            Err(e) => {
                // A new instance has no previous design to keep: `worker::fallback`
                // (the design without the speaker distances and levels, or plain
                // stereo). The status keeps the error until the setting is fixed.
                let Some((d, e)) = worker::fallback(kind, &cfg, rate_hz, &e, false) else {
                    source.status(&worker::status_text(&shared, &cfg, None, Some(&e), ""));
                    return None;
                };
                error = Some(e);
                d
            }
        };
        let current = RenderSet::boxed(design.clone(), cfg.serial, n_in);
        // A first design that reads the history (the host declares its inputs next).
        if needs_history(unsafe { &*current }) {
            shared.hist_reads.store(true, Ordering::Release);
        }
        // Never designs a GraphicEQ here either (a pending EQ the worker completes).
        let eq_lines = worker::attach_eq(current, &cfg, rate_hz, false);
        let eq_pending = unsafe { (*current).eq.as_ref() }.is_some_and(|e| e.pending);
        source.status(&worker::status_text(&shared, &cfg, Some(&design), error.as_deref(), &eq_lines));
        let worker = worker::spawn(shared.clone(), cfg.clone(), design.clone(), error, eq_lines, eq_pending, source).ok();
        let worker_thread = worker.as_ref().map(|h| h.thread().clone());
        let rate = rate_hz as f32;
        let inst = Instance {
            n_in,
            ins: vec![ptr::null(); n_in],
            outs: vec![ptr::null_mut(); N_POS],
            tile: kernel::select(),
            tile_compact: kernel::select_compact(),
            shared,
            worker,
            worker_thread,
            // The first design's EQ plays from the first sample (the past is silence).
            eq: unsafe { (*current).eq.take() }.map_or(ptr::null_mut(), |mut e| {
                if let Some(g) = e.geq.as_mut() {
                    g.age = u64::MAX;
                }
                Box::into_raw(e)
            }),
            eq_next: ptr::null_mut(),
            eq_off: false,
            eq_pos: 0,
            eq_takeover: false,
            eq_wait: 0,
            eq_scratch: vec![0.0; N_POS * CHUNK],
            eq_trash: [ptr::null_mut(); 8],
            current,
            fading: ptr::null_mut(),
            preparing: ptr::null_mut(),
            retiring: ptr::null_mut(),
            set_trash: [ptr::null_mut(); 4],
            clock: engine::CLOCK_START,
            fade_pos: 0,
            fade_len: ((FADE_S * rate) as usize).max(1),
            fade_lead: 0,
            scratch: vec![0.0; N_POS * CHUNK],
            delayed: vec![0.0; n_in * CHUNK],
            hist,
            hist_on: false,
            clean: vec![0.0; n_in * (max_sub + 16)],
            max_sub,
            last_serial: cfg.serial as f32,
            limiter: Limiter::new(rate),
            limiter_bass: Limiter::new(rate),
            scene: if objs.is_some() { vec![0.0; sh::NCH * SCENE_STRIDE] } else { Vec::new() },
            // (a measuring build can leave it out, to measure the rows alone: LSA_PROBE_ROWS)
            scene_tm: if objs.is_some() && host.max_call != 0 && !(cfg!(feature = "probe") && std::env::var_os("LSA_PROBE_ROWS").is_some()) {
                vec![0.0; sh::NCH * TILE * max_sub.div_ceil(TILE)]
            } else {
                Vec::new()
            },
            scene_add: [ptr::null(); sh::NCH],
            scene_add_n: 0,
            host_live: u64::MAX,
            fed_at: None,
            fed: None,
            host_reads: u64::MAX,
            turn: objs.is_some().then(|| Box::new(rotation::Turn::new())),
            listener: FACING,
            listener_serial: 0,
            listener_count: 0,
            objects: objs,
            extra_latency,
            headroom: sink == Sink::Master,
            quiet: [u32::MAX; 64],
            hold: (HOLD_S * rate) as u32,
            glide: (GLIDE_S * rate).max(1.0),
            hr: Headroom { gain: 1.0, target: 1.0, step: 0.0 },
            hr_key: (0, 0),
            drop: (DROP_S * rate).max(1.0),
            bits: [[0; GWORDS]; 64],
            scene_bits: Box::new([[0; GWORDS]; 64]),
            scene_max: [0; 64],
        };
        let mut inst = inst;
        // Touch the large buffers here (the host's main thread), not in the first render().
        engine::prefault(&mut inst.scratch);
        engine::prefault(&mut inst.delayed);
        engine::prefault(&mut inst.scene);
        engine::prefault(&mut inst.clean);
        engine::prefault(&mut inst.eq_scratch);
        Some(inst)
    }

    /// Before the first call and after a pause: returns the latency the host
    /// reports (samples). A pause activates the same instance again: it starts
    /// over, as LADSPA says.
    pub fn activate(&mut self) -> u32 {
        let s = self;
        if s.clock != engine::CLOCK_START {
            start_over(s);
        }
        s.limiter.reset();
        s.limiter_bass.reset();
        let latency = unsafe { &*s.current }.design.latency + s.extra_latency;
        s.shared.reported_latency.store(latency, Ordering::Release);
        if let Some(t) = &s.worker_thread {
            t.unpark();
        }
        latency
    }

    /// `activate` without allocating or freeing, for a host that starts the
    /// signal over on its audio thread (the Android port, after standby):
    /// the convolution states reset in place (`engine::State::reset`), the
    /// fading set and replaced EQs handed to the worker instead of freed.
    /// Renders what `activate` would from here on. Returns the latency.
    pub fn restart(&mut self) -> u32 {
        let s = self;
        if s.clock != engine::CLOCK_START {
            s.clock = engine::CLOCK_START;
            s.hist.restart();
            if !s.fading.is_null() {
                let set = std::mem::replace(&mut s.fading, ptr::null_mut());
                if s.retiring.is_null() {
                    if retire(&s.shared, set, &mut s.retiring)
                        && let Some(t) = &s.worker_thread
                    {
                        t.unpark();
                    }
                } else if let Some(slot) = s.set_trash.iter_mut().find(|t| t.is_null()) {
                    *slot = set;
                } else {
                    // Five restarts in a row with fades running and no call between: the
                    // set cannot be handed over without allocating, and is leaked.
                    debug_assert!(false, "no slot for a faded set");
                }
            }
            s.fade_pos = 0;
            s.fade_lead = 0;
            if !s.eq_next.is_null() || s.eq_off {
                let done = std::mem::replace(&mut s.eq, std::mem::replace(&mut s.eq_next, ptr::null_mut()));
                trash_eq(s, done);
                (s.eq_off, s.eq_pos) = (false, 0);
            }
            (s.eq_takeover, s.eq_wait) = (false, 0);
            if let Some(e) = unsafe { s.eq.as_mut() } {
                e.reset();
            }
            for set in [s.current, s.preparing] {
                if let Some(set) = unsafe { set.as_mut() } {
                    if let (Some(st), Some(fir)) = (set.fir.as_mut(), set.design.fir.as_ref()) {
                        st.reset(fir);
                    }
                    if let Some(tn) = set.follow.as_mut() {
                        tn.restart();
                    }
                    set.ready = set.fir.is_none() && set.max_delay <= set.design.gain_delay;
                    if let Some(b) = set.stage.as_mut() {
                        b.reset();
                    }
                }
            }
            s.quiet = [u32::MAX; 64];
            s.hr = Headroom { gain: 1.0, target: 1.0, step: 0.0 };
            s.hr_key = (0, 0);
            if let Some(o) = s.objects.as_mut() {
                o.start_over();
            }
        }
        s.limiter.reset();
        s.limiter_bass.reset();
        let latency = unsafe { &*s.current }.design.latency + s.extra_latency;
        s.shared.reported_latency.store(latency, Ordering::Release);
        latency
    }

    /// Master Objects' state, for the host's control reader (between `begin`
    /// and `render`, as the plugin read its ports there).
    pub fn objects_mut(&mut self) -> Option<&mut objects::Objects> {
        self.objects.as_deref_mut()
    }

    /// Master Objects only: `chans` (ACN/SN3D, at most NCH) are added into the
    /// encoded scene before it is rendered, so the objects and an Ambisonics
    /// scene share one design. They play the encoder's latency (`latency`
    /// samples of the objects' interpolator) early. Kept for every later call
    /// until changed; an empty slice stops it. Real-time safe.
    ///
    /// # Safety
    /// Each pointer must be valid for the `n` samples of every later `render`.
    pub unsafe fn set_scene_add(&mut self, chans: &[*const f32]) {
        let n = if self.objects.is_some() { chans.len().min(sh::NCH) } else { 0 };
        self.scene_add[..n].copy_from_slice(&chans[..n]);
        self.scene_add_n = n;
    }

    /// Master Objects only: the rotation of the encoded scene (the objects
    /// and `set_scene_add`'s channels summed), applied to every `render`
    /// from the matrix at the call's start to the one at its end
    /// (`rotation::Turn::set`, between `begin` and `render`; the identity
    /// until set). A host whose objects all turn together (the Android
    /// port's bed under a head pose) leaves them where they are and turns
    /// the scene: one rotation a call instead of every object's gains
    /// computed again per tile. Real-time safe.
    pub fn scene_turn_mut(&mut self) -> Option<&mut rotation::Turn> {
        self.turn.as_deref_mut()
    }

    /// Not for Master, whose gain at that place is the beds' headroom: a gain
    /// on every output, from `g0` to `g1` in a straight line over the next
    /// `render`'s `n` samples, then `g1` until set again (1 until set). It is
    /// applied ahead of the limiters, so a host whose input is scaled by a
    /// volume (the Android port: its object track's) gives it here: the
    /// limiters then see what is played, not the programme at full scale.
    /// Call it between `begin` and `render`. Real-time safe.
    pub fn set_output_gain(&mut self, g0: f32, g1: f32, n: usize) {
        debug_assert!(!self.headroom, "the beds' headroom owns this gain");
        if !self.headroom {
            self.hr = Headroom { gain: g0, target: g1, step: (g1 - g0) / n.max(1) as f32 };
        }
    }

    /// For a design that follows the listener (`Config::listener_turns`: the
    /// headphones' per-position filters under a head tracker, the Android
    /// port): the rotation that takes stage directions into the listener's
    /// frame (x front, y left, z up); the identity, a listener facing the
    /// stage, until set. From the next `render` the filters of the inputs
    /// that carry signal become those of their positions' directions so
    /// turned, each crossfaded from the one before over a call's first
    /// chunk: all in that call if it is 20 ms long, a shorter call's share
    /// at a time. Any other design ignores it. Real-time safe.
    pub fn set_listener(&mut self, r: &[[f64; 3]; 3]) {
        if *r == self.listener {
            return;
        }
        self.listener = *r;
        self.listener_serial = if *r == FACING {
            0
        } else {
            self.listener_count = self.listener_count.wrapping_add(1).max(1);
            self.listener_count
        };
    }

    /// For a host that knows which of its inputs it wrote (the Android port:
    /// its buses): bit i of `mask` says input i may carry signal in the next
    /// `render`; an input outside it is taken as silent without being read
    /// (its pointer may dangle). The mask stays until set again; all ones
    /// (every input is scanned) until the host sets one. Not for the objects
    /// of Master Objects, which the encoder reads. Real-time safe.
    pub fn set_live_inputs(&mut self, mask: u64) {
        self.host_live = mask;
    }

    /// The handle through which a host with a lazy history declares the
    /// inputs it may write (`HostCalls::lazy_history`, `Inputs::declare`).
    pub fn inputs(&self) -> Inputs {
        Inputs(self.shared.clone())
    }

    /// Whether the next call reads the input history: the playing set, the
    /// fading one or the one being prepared has filters or a delayed gain
    /// path.
    fn reads_history(&self) -> bool {
        [self.current, self.fading, self.preparing].iter().any(|s| !s.is_null() && needs_history(unsafe { &**s }))
    }

    /// For a host that mixes its inputs itself (the Android port: a
    /// track's interleaved frames turned into the inputs' rows): where to
    /// put the next call's `n` samples of every input, `rows[i]` for input
    /// i, so that they are written once, into the input history, and the
    /// input pass has nothing to read or copy. The host writes the inputs
    /// that carry something, scans what it writes in the same pass
    /// (`fused::Written`), and renders the call with `render_written`.
    /// Call it after `begin`. False when this call's inputs cannot go
    /// there (no design reads the history; the samples would wrap around
    /// the ring's end, once in 32768 samples; more than MAX_N samples;
    /// Master Objects, whose inputs are objects): the host then renders
    /// from buffers of its own (`render`). Real-time safe.
    pub fn input_rows(&mut self, n: usize, rows: &mut [*mut f32]) -> bool {
        let s = self;
        s.fed_at = None;
        if s.objects.is_some() || n == 0 || n > s.max_sub || rows.len() < s.n_in || !s.reads_history() {
            return false;
        }
        if !s.hist_on {
            s.hist.restart();
            s.hist_on = true;
        }
        let Some(at) = s.hist.next_run(n) else { return false };
        for (i, r) in rows.iter_mut().enumerate().take(s.n_in) {
            *r = unsafe { s.hist.base_mut(i).add(at) };
        }
        s.fed_at = Some((at, n));
        true
    }

    /// `render` for a call whose inputs the host wrote at `input_rows`'s
    /// rows: bit i of `written` says input i was written (any other is
    /// silent: nothing was written for it); `bits[i]` and `max[i]` are what
    /// the host found in input i's `n` samples (`fused::Written`: the
    /// granule bits as `fused::scan_channel` gives them, and the largest |x|
    /// as bits). The same samples come out as from `render` with those
    /// inputs in buffers.
    ///
    /// # Safety
    /// `input_rows(n, ..)` gave true since the last render and the host
    /// wrote `n` samples of every input in `written` there; `bits` and
    /// `max` hold an entry per input; `outs` as for `render`.
    pub unsafe fn render_written(&mut self, written: u64, bits: &[Bits], max: &[u32], outs: &[*mut f32], n: usize) -> (u32, u32) {
        let (at, fed_n) = self.fed_at.expect("render_written after input_rows");
        assert!(fed_n == n && bits.len() >= self.n_in && max.len() >= self.n_in);
        self.fed = Some((written, bits.as_ptr(), max.as_ptr()));
        let mut ins = [ptr::null::<f32>(); 64];
        for (i, p) in ins.iter_mut().enumerate().take(self.n_in) {
            *p = unsafe { self.hist.base(i).add(at) };
        }
        let n_in = self.n_in;
        unsafe { self.render(&ins[..n_in], outs, n) }
    }

    /// For a host that reads only some of the 35 outputs (the Android port:
    /// the positions its device has): bit o of `mask` says output o is read
    /// after `render`. An output outside it that no design drives is left
    /// unwritten instead of filled with zeros every call (33 of 35 on a
    /// stereo device); its pointer must still be valid. The mask stays until
    /// set again; all ones until the host sets one. Real-time safe.
    pub fn set_outputs_read(&mut self, mask: u64) {
        self.host_reads = mask;
    }

    /// The start of a call: `serial`, the host's configuration serial (a new
    /// one wakes the worker), a new design to prepare or fade in, EQs done
    /// with to the worker. Real-time safe: no allocation, no frees, no locks,
    /// no I/O.
    pub fn begin(&mut self, serial: f32) {
        let s = self;

        // A new configuration serial: wake the worker. One that is not finite never
        // equals the last one: it counts as unchanged, and is counted (user, 2026-12-10).
        if !serial.is_finite() {
            s.shared.replaced.fetch_add(1, Ordering::Relaxed);
        } else if serial != s.last_serial {
            s.last_serial = serial;
            s.shared.requested.store(serial.max(0.0) as u32, Ordering::Release);
            if let Some(t) = &s.worker_thread {
                t.unpark();
            }
        }
        // A set `restart` could not hand over: to `retiring`, when that is free.
        if s.retiring.is_null()
            && let Some(slot) = s.set_trash.iter_mut().find(|t| !t.is_null())
        {
            s.retiring = std::mem::replace(slot, ptr::null_mut());
        }
        // A new design: prepare it while the current one plays (a newer one
        // replaces a set still being prepared), then crossfade to it.
        if take_pending(&s.shared, &mut s.preparing, s.fading, &mut s.retiring)
            && let Some(t) = &s.worker_thread
        {
            t.unpark();
        }
        if !s.preparing.is_null() && s.fading.is_null() && unsafe { (*s.preparing).ready } {
            s.fading = s.current;
            s.current = s.preparing;
            s.preparing = ptr::null_mut();
            s.fade_pos = 0;
            // Its bass stage starts from silence: it settles before the set fades in.
            s.fade_lead = unsafe { (*s.current).stage.as_ref() }.map_or(0, |b| b.settle);
            eq_switch(s);
        }
        // EQs done with go to the worker, one at a time.
        if s.shared.retired_eq.load(Ordering::Acquire).is_null()
            && let Some(slot) = s.eq_trash.iter_mut().find(|t| !t.is_null())
        {
            s.shared.retired_eq.store(std::mem::replace(slot, ptr::null_mut()), Ordering::Release);
            if let Some(t) = &s.worker_thread {
                t.unpark();
            }
        }

        if let Some(o) = s.objects.as_mut() {
            o.set_min_distance(f64::from_bits(s.shared.object_min_distance.load(Ordering::Relaxed)));
        }
    }

    /// Renders `n` samples from `ins` (one per input) into the 35 `outs`
    /// (every one written). Returns the serial of the design rendering and
    /// the latency to report (samples). Real-time safe: no allocation, no
    /// frees, no locks, no I/O.
    ///
    /// # Safety
    /// `ins` holds `n_in` and `outs` N_POS pointers valid for `n` samples;
    /// outputs don't alias inputs. Called after `begin`.
    pub unsafe fn render(&mut self, ins: &[*const f32], outs: &[*mut f32], n: usize) -> (u32, u32) {
        let s = self;
        let n_in = s.n_in;
        s.ins.copy_from_slice(&ins[..n_in]);
        s.outs.copy_from_slice(&outs[..N_POS]);
        // The host wrote this call's inputs into the history itself (`render_written`).
        let fed = s.fed.take().zip(s.fed_at.take());

        let cur = unsafe { &mut *s.current };
        let mut live_mask = cur.design.live;
        let mut need_hist = needs_history(cur);
        if !s.fading.is_null() {
            let old = unsafe { &*s.fading };
            live_mask |= old.design.live;
            need_hist |= needs_history(old);
        }
        if !s.preparing.is_null() {
            need_hist |= needs_history(unsafe { &*s.preparing });
        }
        // Chunks are at most CHUNK samples. Filters with one block size for a
        // host's fixed call (`Fir::new_for`) get chunks of whole blocks: a
        // call of several blocks cut at CHUNK would render every block in
        // two parts, each with a transform of every input (a call of 3840
        // in blocks of 960 took 1.5 times as long on the phone).
        let chunk = cur.design.fir.as_ref().and_then(|f| f.call_block()).map_or(CHUNK, |b| (CHUNK / b).max(1) * b);
        // The engine's block size follows the caller's.
        let want_n = n.min(chunk);
        if need_hist && !s.hist_on {
            s.hist.restart();
        }
        s.hist_on = need_hist;
        // The live outputs, the subs of a bass stage last: they have their own limiter.
        let mut bass_mask = cur.stage.as_ref().map_or(0, |b| b.subs);
        if !s.fading.is_null() {
            bass_mask |= unsafe { &*s.fading }.stage.as_ref().map_or(0, |b| b.subs);
        }
        if bass_mask == 0 {
            s.limiter_bass.reset();
        }
        let mut live = [0u8; N_POS];
        let (mut n_live, mut n_lim) = (0, 0);
        for bass in [false, true] {
            for o in 0..N_POS {
                if live_mask >> o & 1 != 0 && (bass_mask >> o & 1 != 0) == bass {
                    live[n_live] = o as u8;
                    n_live += 1;
                }
            }
            if !bass {
                n_lim = n_live;
            }
        }
        // `out-rows-12` (Android) compiles the output pass for 0..=12 live
        // outputs and for all 35: more than 12 play as 35, every other
        // position joining the main group. Those are not live, so their
        // outputs hold zeros (the sets clear dead outputs), which the pass
        // keeps at zero and no limiter sees.
        #[allow(unused_mut)]
        let mut every_out = false;
        #[cfg(feature = "out-rows-12")]
        if n_live > fused::OUT_ROWS_MAX {
            every_out = true;
            let mut padded = [0u8; N_POS];
            let mut k = 0;
            for &o in &live[..n_lim] {
                padded[k] = o;
                k += 1;
            }
            for o in 0..N_POS {
                if live_mask >> o & 1 == 0 {
                    padded[k] = o as u8;
                    k += 1;
                }
            }
            for &o in &live[n_lim..n_live] {
                padded[k] = o;
                k += 1;
            }
            n_lim += N_POS - n_live;
            (live, n_live) = (padded, k);
        }
        // The outputs the sets fill with zeros when nothing reaches them:
        // those the host reads (`set_outputs_read`; all by default), those
        // the output pass runs over (the live ones, or every output, above)
        // and the bass bus rows behind the 35.
        let clear = if every_out { u64::MAX } else { s.host_reads | live_mask | !((1u64 << N_POS) - 1) };
        // The precompiled variants for this call.
        let input = fused::input_fn(n_in, s.hist_on);
        let render_cur = set_fn(n_in, cur);
        let render_old = if s.fading.is_null() { None } else { Some(set_fn(n_in, unsafe { &*s.fading })) };
        let sd_old = !s.fading.is_null() && unsafe { &*s.fading }.design.sum_diff;
        let step = 1.0 / s.fade_len as f32;
        let mut done = 0;
        while done < n {
            // At most MAX_N samples per history push (the engine's window limits).
            let sub = (n - done).min(s.max_sub);
            let mut ins_sub = [ptr::null::<f32>(); 64];
            for i in 0..n_in {
                ins_sub[i] = unsafe { s.ins[i].add(done) };
            }
            // The sub-block's scene lies tile-major in `scene_tm` as well; and Master Objects'
            // encoder wrote it straight into the history, at this index of every ring.
            let mut tm_valid = false;
            let mut scene_at = None;
            // master_objects: the objects become the scene, which is the input from here on.
            if let Some(o) = s.objects.as_mut() {
                let mut sc = [ptr::null_mut::<f32>(); 64];
                for (c, p) in sc.iter_mut().enumerate().take(sh::NCH) {
                    *p = unsafe { s.scene.as_mut_ptr().add(c * SCENE_STRIDE) };
                }
                // The host's own scene is added as the encoder writes each channel.
                let mut plus = [ptr::null::<f32>(); sh::NCH];
                for (p, &a) in plus.iter_mut().zip(&s.scene_add[..s.scene_add_n]) {
                    *p = unsafe { a.add(done) };
                }
                // The host's turn of the whole scene. At rest, with nothing
                // added in and no object in motion, the encoder writes the
                // scene turned (the matrix in its gains); else it is turned
                // here: every order when an object played, else the orders
                // of what was added in.
                probe::mark(probe::stage::REST);
                // For a host that says how long its calls are, each tile of the scene is
                // written tile-major first (`scene_tm`: the sets mix it on from there), and
                // from there into its rows. Where nothing turns the scene afterwards and the
                // history's rings take the call in one run, those rows are the history's own:
                // the encoder scans each tile as it goes there, and no pass copies or reads
                // the scene again (`fused::accept_written`).
                tm_valid = !s.scene_tm.is_empty();
                if tm_valid {
                    unsafe { o.set_tile_major(s.scene_tm.as_mut_ptr()) };
                    let at = s.hist.next_run(sub).filter(|_| s.hist_on && s.turn.as_deref().is_none_or(rotation::Turn::is_identity));
                    if let Some(at) = at {
                        *s.scene_bits = [[0; GWORDS]; 64];
                        s.scene_max = [0; 64];
                        let mut skip = 0u64;
                        for (c, p) in sc.iter_mut().enumerate().take(sh::NCH) {
                            skip |= (s.hist.ring_silent(c) as u64) << c;
                            *p = unsafe { s.hist.base_mut(c).add(at) };
                        }
                        unsafe { o.set_scan(s.scene_bits.as_mut_ptr().cast(), GWORDS, s.scene_max.as_mut_ptr(), skip) };
                        scene_at = Some(at);
                    }
                }
                let turned = unsafe { o.encode_turned(&ins_sub[..n_in], &sc[..sh::NCH], &plus[..s.scene_add_n], s.turn.as_deref(), sub) };
                probe::mark(probe::stage::ENCODE);
                // (turned in its rows below: the tile-major copy is then not the scene; a
                // sample that is not finite is put right in the rows alone)
                tm_valid &= turned || s.turn.as_deref().is_none_or(rotation::Turn::is_identity);
                tm_valid &= scene_at.is_none() || s.scene_max.iter().all(|&m| m < crate::block::NON_FINITE);
                if let Some(turn) = s.turn.as_deref().filter(|_| !turned) {
                    let chans = if o.busy() { sh::NCH } else { s.scene_add_n };
                    if chans > 0 {
                        let order = (0..=sh::ORDER).find(|l| (l + 1) * (l + 1) >= chans).unwrap_or(sh::ORDER);
                        rotation::rotate_scene_at(turn, order, &mut s.scene, SCENE_STRIDE, done, sub, n);
                    }
                    probe::mark(probe::stage::TURN);
                }
                // Samples and control values (`read_controls`) that were not finite.
                let r = o.take_replaced();
                if r > 0 {
                    s.shared.replaced.fetch_add(r, Ordering::Relaxed);
                }
                for c in 0..sh::NCH {
                    ins_sub[c] = sc[c];
                }
            }
            probe::mark(probe::stage::REST);
            // One pass over the inputs: granule bits, history, quiet counters.
            // Not over inputs the host wrote into the history and scanned.
            let active = if let Some(at) = scene_at {
                // The encoder wrote and scanned every channel of the scene.
                let w = fused::Written { mask: u64::MAX, bits: &s.scene_bits[..], max: &s.scene_max };
                let mut replaced = 0;
                let active = unsafe { fused::accept_written(n_in, at, sub, &w, &mut s.hist, &mut s.bits, &mut s.quiet, &mut replaced) };
                if replaced > 0 {
                    s.shared.replaced.fetch_add(replaced, Ordering::Relaxed);
                }
                active
            } else if let Some(((mask, bits, max), (at, _))) = fed {
                let w = fused::Written { mask, bits: unsafe { std::slice::from_raw_parts(bits, n_in) }, max: unsafe { std::slice::from_raw_parts(max, n_in) } };
                let mut replaced = 0;
                let active = unsafe { fused::accept_written(n_in, at, sub, &w, &mut s.hist, &mut s.bits, &mut s.quiet, &mut replaced) };
                if replaced > 0 {
                    s.shared.replaced.fetch_add(replaced, Ordering::Relaxed);
                }
                active
            } else {
                let mut p = InputPass {
                    ins: &mut ins_sub[..n_in],
                    n: sub,
                    hist: &mut s.hist,
                    bits: &mut s.bits,
                    quiet: &mut s.quiet,
                    clean: &mut s.clean,
                    // (Master Objects' inputs here are its scene's channels)
                    live: if s.objects.is_some() { u64::MAX } else { s.host_live },
                    replaced: 0,
                };
                let active = unsafe { input(&mut p) };
                if p.replaced > 0 {
                    s.shared.replaced.fetch_add(p.replaced, Ordering::Relaxed);
                }
                active
            };
            probe::mark(probe::stage::INPUT);
            probe::count(probe::count::INPUTS, active.count_ones() as usize);
            // A listener who turns: the playing set's filters follow
            // (`Follow::update`), for the inputs that carry signal (the quiet
            // counters are this sub-block's).
            if let (Some(tn), Some(tr), Some(base)) = (cur.follow.as_mut(), cur.design.track.as_ref(), cur.design.fir.as_ref()) {
                tn.update(tr, base, &s.listener, s.listener_serial, &s.quiet, sub);
            }
            if s.headroom {
                // While a new set settles its bass stage, the old one plays alone.
                let playing = if !s.fading.is_null() && s.fade_pos < s.fade_lead { s.fading } else { s.current };
                let d = unsafe { &(*playing).design };
                update_headroom(s, playing as usize, d, n_in, &live[..n_live]);
            }
            let mut t = 0;
            while t < sub {
                let len = (sub - t).min(chunk);
                let after = sub - t - len;
                let at = done + t; // in the plugin's buffers
                let mut ins_at = [ptr::null::<f32>(); 64];
                // The outputs, then the current set's bass bus rows.
                let mut outs_at = [ptr::null_mut::<f32>(); OUT_ROWS];
                for i in 0..n_in {
                    ins_at[i] = unsafe { ins_sub[i].add(t) };
                }
                for o in 0..N_POS {
                    outs_at[o] = unsafe { s.outs[o].add(at) };
                }
                let n_cur = N_POS + cur.rows();
                for r in 0..cur.rows() {
                    outs_at[N_POS + r] = unsafe { cur.bus.as_mut_ptr().add(r * CHUNK) };
                }
                let now = s.clock + at as u64;
                let mut call = SetCall {
                    tile: s.tile,
                    tile_compact: s.tile_compact,
                    tm: if tm_valid && t % TILE == 0 { unsafe { s.scene_tm.as_ptr().add(t / TILE * sh::NCH * TILE) } } else { ptr::null() },
                    ins: &ins_at[..n_in],
                    outs: &outs_at[..n_cur],
                    len,
                    after,
                    active,
                    bits: &s.bits,
                    g0: t / GRAN,
                    hist: &s.hist,
                    delayed: &mut s.delayed,
                    clear,
                    now,
                    want_n,
                    donor: None,
                };
                // The old set first: the new one reuses its spectra of shared inputs.
                let mut old_at = [ptr::null_mut::<f32>(); OUT_ROWS];
                let mut n_old = N_POS;
                if let Some(render_old) = render_old {
                    let old = unsafe { &mut *s.fading };
                    for (o, p) in old_at.iter_mut().take(N_POS).enumerate() {
                        *p = unsafe { s.scratch.as_mut_ptr().add(o * CHUNK) };
                    }
                    n_old += old.rows();
                    for r in 0..old.rows() {
                        old_at[N_POS + r] = unsafe { old.bus.as_mut_ptr().add(r * CHUNK) };
                    }
                    call.outs = &old_at[..n_old];
                    probe::mark(probe::stage::REST);
                    unsafe { render_old(&mut call, old) };
                    probe::count(probe::count::SETS, 1);
                    call.outs = &outs_at[..n_cur];
                    call.donor = lender(old);
                }
                probe::mark(probe::stage::REST);
                unsafe { render_cur(&mut call, cur) };
                probe::count(probe::count::SETS, 1);
                probe::mark(probe::stage::REST);
                if !s.preparing.is_null() {
                    let new = unsafe { &mut *s.preparing };
                    if !new.ready || new.fir.is_some() {
                        prepare_one(new, n_in, len, after, &s.hist, now, lender(cur));
                    }
                }
                // The pass over the outputs: sum_diff, crossfade, headroom, limiter;
                // with a per-speaker EQ in two phases, the EQ over the chunk between.
                let fading = render_old.is_some();
                let out = fused::out_fn(n_live, cur.design.sum_diff, fading, sd_old, fused::hr_mode(&s.hr));
                let bass_old = if fading { unsafe { (*s.fading).stage.as_mut() } } else { None };
                let eq_on = !s.eq_next.is_null() || s.eq_off || unsafe { s.eq.as_ref() }.is_some_and(|e| e.chans != 0);
                let mut p = OutPass {
                    outs: &outs_at[..N_POS],
                    old: &old_at[..N_POS],
                    live: &live[..n_live],
                    len,
                    fade_pos: s.fade_pos,
                    fade_step: step,
                    fade_lead: s.fade_lead,
                    hr: &mut s.hr,
                    lim: &mut s.limiter,
                    n_lim,
                    lim_bass: &mut s.limiter_bass,
                    bass: cur.stage.as_mut().map(|st| fused::Stage { st, rows: &outs_at[N_POS..n_cur] }),
                    bass_old: bass_old.map(|st| fused::Stage { st, rows: &old_at[N_POS..n_old] }),
                    pre: true,
                    post: !eq_on,
                    replaced: 0,
                };
                unsafe { out(&mut p) };
                if eq_on {
                    let mut e = eqk::EqCall {
                        run: unsafe { s.eq.as_mut() },
                        next: unsafe { s.eq_next.as_mut() },
                        off: s.eq_off,
                        pos: &mut s.eq_pos,
                        fade_len: s.fade_len,
                        scratch: &mut s.eq_scratch,
                        takeover: s.eq_takeover,
                        wait: s.eq_wait,
                    };
                    p.replaced += unsafe { eqk::eq_chunk(&mut e, &outs_at[..N_POS], len, want_n) };
                    (p.pre, p.post) = (false, true);
                    unsafe { out(&mut p) };
                }
                if p.replaced > 0 {
                    s.shared.replaced.fetch_add(p.replaced, Ordering::Relaxed);
                }
                probe::mark(probe::stage::OUTPUT);
                // An EQ edit's transition is over: the new EQ alone plays.
                if (!s.eq_next.is_null() || s.eq_off) && eqk::eq_done(s.eq_wait, s.eq_pos, s.fade_len) {
                    if s.eq_takeover {
                        // The new GraphicEQ continues on the state the old one ran.
                        unsafe { eqk::finish_takeover(&mut *s.eq_next, &mut *s.eq) };
                    }
                    let done = std::mem::replace(&mut s.eq, std::mem::replace(&mut s.eq_next, ptr::null_mut()));
                    trash_eq(s, done);
                    (s.eq_off, s.eq_pos, s.eq_takeover, s.eq_wait) = (false, 0, false, 0);
                }
                if fading {
                    s.fade_pos += len;
                }
                t += len;
            }
            done += sub;
        }
        if !s.fading.is_null() && s.fade_pos >= s.fade_len + s.fade_lead {
            if retire(&s.shared, s.fading, &mut s.retiring)
                && let Some(t) = &s.worker_thread
            {
                t.unpark();
            }
            s.fading = ptr::null_mut();
        }
        s.clock += n as u64;
        probe::mark(probe::stage::REST);
        (cur.serial, cur.design.latency + s.extra_latency)
    }
}

impl Drop for Instance {
    /// Stops the worker (a build in progress stops too) and frees every set
    /// and EQ the instance holds.
    fn drop(&mut self) {
        let s = self;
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
            worker::free(s.retiring);
            for p in s.set_trash {
                worker::free(p);
            }
            worker::free(s.shared.pending.swap(ptr::null_mut(), Ordering::AcqRel));
            worker::free(s.shared.retired.swap(ptr::null_mut(), Ordering::AcqRel));
        }
        for p in [s.eq, s.eq_next, s.shared.retired_eq.swap(ptr::null_mut(), Ordering::AcqRel)].into_iter().chain(s.eq_trash) {
            worker::free_eq(p);
        }
    }
}

/// The signal state as a new instance's, keeping the designs: the clock
/// and the history from the start, fresh convolution states (the set being
/// prepared prepares again), no crossfade (the fading set is freed: this
/// runs in `activate`, on PipeWire's main thread, never with `run()`), the
/// headroom and quiet counters as after silence, the objects' delay lines
/// cleared. Nothing played before the pause comes out after it.
fn start_over(s: &mut Instance) {
    s.clock = engine::CLOCK_START;
    s.hist.restart();
    unsafe { worker::free(s.fading) };
    s.fading = ptr::null_mut();
    s.fade_pos = 0;
    s.fade_lead = 0;
    // Per-speaker EQ: an edit's new EQ takes over at once (from silence it is
    // exact), and the EQ playing starts from silence too.
    if !s.eq_next.is_null() || s.eq_off {
        worker::free_eq(std::mem::replace(&mut s.eq, std::mem::replace(&mut s.eq_next, ptr::null_mut())));
        (s.eq_off, s.eq_pos) = (false, 0);
    }
    (s.eq_takeover, s.eq_wait) = (false, 0);
    if let Some(e) = unsafe { s.eq.as_mut() } {
        e.reset();
    }
    for set in [s.current, s.preparing] {
        if let Some(set) = unsafe { set.as_mut() } {
            set.fir = RenderSet::new_state(&set.design);
            if let Some(tn) = set.follow.as_mut() {
                tn.restart();
            }
            set.ready = set.fir.is_none() && set.max_delay <= set.design.gain_delay;
            if let Some(b) = set.stage.as_mut() {
                b.reset();
            }
        }
    }
    s.quiet = [u32::MAX; 64];
    s.hr = Headroom { gain: 1.0, target: 1.0, step: 0.0 };
    s.hr_key = (0, 0);
    if let Some(o) = s.objects.as_mut() {
        o.start_over();
    }
}

/// Flush-to-zero and denormals-are-zero for the duration of a call (x86:
/// MXCSR's FTZ and DAZ; aarch64: FPCR.FZ, which flushes denormal inputs and
/// results alike).
pub struct DenormalGuard(#[allow(dead_code)] u32);

impl DenormalGuard {
    pub fn new() -> DenormalGuard {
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
        #[cfg(target_arch = "aarch64")]
        {
            // FPCR's defined bits are its low 32 (the rest is RES0).
            let fpcr: u64;
            unsafe {
                std::arch::asm!("mrs {}, fpcr", out(reg) fpcr, options(nomem, nostack, preserves_flags));
                std::arch::asm!("msr fpcr, {}", in(reg) fpcr | (1 << 24), options(nostack, preserves_flags));
            }
            DenormalGuard(fpcr as u32)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        DenormalGuard(0)
    }
}

impl Drop for DenormalGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const self.0, options(nostack, preserves_flags));
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) self.0 as u64, options(nostack, preserves_flags));
        }
    }
}

/// Renders `set` for `n` samples from `ins` into the live outputs of its plan.
///
/// # Safety
/// Pointers valid for `n` samples; outputs don't alias inputs.
unsafe fn render(tile: kernel::TileFn, plan: &Plan, ins: &[*const f32], outs: &[*mut f32], n: usize) {
    probe::count(probe::count::TERMS, plan.term_in.len() * n.div_ceil(TILE));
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
        set.plan.rebuild(&set.gains, n_in, active, set.live);
        set.plan_key = Some(active);
    }
}

/// One chunk for one set (see `render_set`).
struct SetCall<'a> {
    tile: kernel::TileFn,
    /// The inputs tile-major, if they lie so too (Master Objects' scene: tile k's input i at
    /// `tm + (k n_in + i) TILE`), and the kernel for them; else null.
    tile_compact: kernel::TileFn,
    tm: *const f32,
    /// The inputs at the chunk's start (n_in valid) and the 35 outputs.
    ins: &'a [*const f32],
    outs: &'a [*mut f32],
    len: usize,
    /// Samples in the history after this chunk.
    after: usize,
    /// Inputs with signal in the enclosing sub-block (a superset of this
    /// chunk's, which is still exact: a silent input in the plan adds zeros).
    active: u64,
    /// The input pass's granule bits for the sub-block; the chunk starts
    /// `g0` granules into them.
    bits: &'a [Bits; 64],
    g0: usize,
    hist: &'a History,
    /// Gain-path inputs read late, where the history can't lend them in place.
    delayed: &'a mut [f32],
    /// The outputs a set fills with zeros when nothing reaches them (bit o;
    /// `Instance::set_outputs_read`).
    clear: u64,
    now: u64,
    /// The caller's block size.
    want_n: usize,
    /// The set this one was prepared beside, rendered for the same samples
    /// just before.
    donor: Option<&'a engine::State>,
}

const FILT_NONE: u8 = 0;
const FILT_DIRECT: u8 = 1;
const FILT_FEEDS: u8 = 2;

/// How a set's gain path (the direct sound) is delayed: not at all, by one
/// delay for every live output, or by groups of outputs with their own
/// delays (speaker distance compensation).
const DELAY_NONE: u8 = 0;
const DELAY_UNIFORM: u8 = 1;
const DELAY_GROUPED: u8 = 2;

/// The gain path of a set whose live outputs have two or more distinct
/// delays (`RenderSet::groups`): every group reads its inputs from the
/// history at its own delay, with its own plan (its outputs, the inputs not
/// silent in its window).
///
/// Tiles are rendered in input-time order: in round r every group renders its
/// tile r - skew (skew: its delay's distance to the largest one, in whole
/// tiles), so all tiles of a round read the same band of at most two tiles of
/// history. Groups whose windows overlap then share them in cache; groups
/// whose windows don't come out one after the other. (Group after group
/// reads the history once per group from the outer caches: measured 25 us
/// against 13 us for 64 inputs to 7 outputs with 7 delays, 1024 samples.)
///
/// A window is read in place: one ring start per channel plus the group's
/// offset. The one tile per lap that crosses the ring's end is copied (TILE
/// samples per input); a group whose window reaches back before the valid
/// samples (an instance's first calls) is rendered at once from a zero-filled
/// copy, as the uniform path does.
///
/// # Safety
/// As `render_set`.
#[inline(always)]
unsafe fn render_groups<const N_IN: usize>(c: &mut SetCall, set: &mut RenderSet) {
    let RenderSet { gains, groups, idle_out, .. } = set;
    let len = c.len;
    let n_t = len.div_ceil(TILE);
    // Where a tile's inputs come from: the history's rings, or the rows of `delayed`.
    let rows = c.delayed.as_mut_ptr();
    let mut base = [ptr::null::<f32>(); 64];
    let mut row = [ptr::null::<f32>(); 64];
    for i in 0..N_IN {
        base[i] = c.hist.base(i);
        row[i] = unsafe { rows.add(i * CHUNK) as *const f32 };
    }
    for &o in idle_out.iter() {
        if c.clear >> o & 1 != 0 {
            unsafe { ptr::write_bytes(c.outs[o as usize], 0, len) };
        }
    }
    // Per group: where its window starts in the rings (NONE: nothing to render in the rounds).
    const NONE: usize = usize::MAX;
    let mut start = [NONE; OUT_ROWS];
    for (g, s) in groups.iter_mut().zip(&mut start) {
        let back = c.after + g.delay;
        let mut act = 0u64;
        let mut m = g.inputs;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if !c.hist.is_zero(i, back, len) {
                act |= 1 << i;
            }
        }
        if g.plan_key != Some(act) {
            g.plan.rebuild_within(gains, N_IN, act, g.outs);
            g.plan_key = Some(act);
        }
        unsafe { kernel::clear_dead(c.outs, &g.plan, len, c.clear) };
        if act == 0 {
            continue;
        }
        match c.hist.span(back, len) {
            Some(at) => *s = at,
            None => {
                let mut m = act;
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    c.hist.copy_window(i, back, unsafe { std::slice::from_raw_parts_mut(rows.add(i * CHUNK), len) });
                }
                unsafe { render(c.tile, &g.plan, &row[..N_IN], c.outs, len) };
            }
        }
    }
    let mut r = 0;
    loop {
        let mut rendered = false;
        let mut next = NONE; // the first later round with a tile, when this one has none
        for (g, &at) in groups.iter().zip(&start) {
            if at == NONE {
                continue;
            }
            if g.skew > r {
                next = g.skew;
                break;
            }
            let k = r - g.skew;
            if k >= n_t {
                continue;
            }
            rendered = true;
            let tl = TILE.min(len - k * TILE);
            let idx = (at + k * TILE) & (engine::RING - 1);
            let (ins, io) = if idx + tl <= engine::RING {
                (&base[..N_IN], idx)
            } else {
                // This tile crosses the ring's end: from a copy.
                let back = c.after + g.delay + len - k * TILE - tl;
                let mut m = g.plan_key.unwrap_or(0);
                while m != 0 {
                    let i = m.trailing_zeros() as usize;
                    m &= m - 1;
                    c.hist.copy_window(i, back, unsafe { std::slice::from_raw_parts_mut(rows.add(i * CHUNK), tl) });
                }
                (&row[..N_IN], 0)
            };
            unsafe {
                if tl == TILE {
                    (c.tile)(ins, io, c.outs, k * TILE, &g.plan);
                } else {
                    kernel::part(ins, io, c.outs, k * TILE, &g.plan, tl);
                }
            }
        }
        if rendered {
            r += 1;
        } else if next != NONE {
            r = next;
        } else {
            break;
        }
    }
}

/// The filters of a set that follows the listener (`worker::Follow`): the
/// playing copy; or, in the chunk after the listener turned, both copies
/// from one set of input transforms, the old one's output crossfaded into
/// the new one's over the chunk, and the new copy plays on.
///
/// # Safety
/// As `render_set`.
unsafe fn render_follow(c: &mut SetCall, st: &mut engine::State, tn: &mut worker::Follow, silence: &Silence) {
    let cur = tn.cur;
    if !tn.turning {
        unsafe { st.render(&tn.firs[cur], c.ins, c.outs, c.len, silence, c.hist, c.after, c.now, c.want_n, c.donor) };
        return;
    }
    let (len, n_out) = (c.len, tn.firs[cur].outputs.len());
    tn.y.iter_mut().for_each(|x| *x = 0.0);
    let rows = tn.y.as_mut_ptr();
    let (mut old, mut new) = ([ptr::null_mut::<f32>(); N_POS], [ptr::null_mut::<f32>(); N_POS]);
    for (k, &o) in tn.firs[cur].outputs.iter().enumerate() {
        old[o] = unsafe { rows.add(k * CHUNK) };
        new[o] = unsafe { rows.add((n_out + k) * CHUNK) };
    }
    unsafe { st.render_pair(&tn.firs[cur], &old, &tn.firs[cur ^ 1], &new, c.ins, len, silence, c.hist, c.after, c.now, c.want_n) };
    let step = 1.0 / len as f32;
    for &o in tn.firs[cur].outputs.iter() {
        let (a, b, out) = unsafe { (std::slice::from_raw_parts(old[o], len), std::slice::from_raw_parts(new[o], len), std::slice::from_raw_parts_mut(c.outs[o], len)) };
        for (t, ((y, &p), &q)) in out.iter_mut().zip(a).zip(b).enumerate() {
            *y += p + (q - p) * ((t + 1) as f32 * step);
        }
    }
    st.switch_to_second();
    (tn.cur, tn.turning) = (cur ^ 1, false);
}

/// One set's contribution for `len` samples starting at time `now`: gains
/// into `outs` (DELAY: from the inputs as they are; from inputs read
/// `set.delay` samples late, only those the gains use and the history doesn't
/// know to be silent, in place where it can; or per delay group,
/// `render_groups`), then the filters added on top (FILT: none, on the
/// inputs, on virtual-speaker feeds), which skip what the granule bits mark
/// silent. A precompiled variant per input count and flags (`set_fn`).
///
/// # Safety
/// `ins` / `outs` valid for `len` samples; `delayed` holds n_in x CHUNK.
unsafe fn render_set<const N_IN: usize, const DELAY: u8, const FILT: u8>(c: &mut SetCall, set: &mut RenderSet) {
    if DELAY == DELAY_GROUPED {
        unsafe { render_groups::<N_IN>(c, set) };
    } else {
        unsafe { render_gains::<N_IN, DELAY>(c, set) };
    }
    if FILT == FILT_NONE {
        probe::mark(probe::stage::MATRIX);
        return;
    }
    let RenderSet { design, fir: state, feeds, feed_plan, feed_key, mix_scratch, follow, .. } = set;
    let (Some(fir), Some(st)) = (design.fir.as_ref(), state.as_mut()) else { return };
    if FILT == FILT_DIRECT {
        probe::mark(probe::stage::MATRIX);
        let silence = Silence { bits: c.bits, g0: c.g0 };
        if let Some(tn) = follow.as_mut() {
            unsafe { render_follow(c, st, tn, &silence) };
            return;
        }
        unsafe { st.render(fir, c.ins, c.outs, c.len, &silence, c.hist, c.after, c.now, c.want_n, c.donor) };
        return;
    }
    // Virtual speakers: inputs (not delayed) -> feeds -> filters.
    let Some(fd) = design.feeds.as_ref() else { return };
    let nv = fd.virt.len();
    if *feed_key != Some(c.active) {
        feed_plan.rebuild(&fd.gains, N_IN, c.active, u64::MAX);
        *feed_key = Some(c.active);
    }
    let mut fo = [ptr::null_mut::<f32>(); 64];
    let mut fi = [ptr::null::<f32>(); 64];
    for k in 0..nv {
        fo[k] = unsafe { feeds.as_mut_ptr().add(k * CHUNK) };
        fi[k] = fo[k];
    }
    unsafe {
        kernel::clear_dead(&fo[..nv], feed_plan, c.len, u64::MAX);
        if c.tm.is_null() {
            render(c.tile, feed_plan, c.ins, &fo[..nv], c.len);
        } else {
            render_compact::<N_IN>(c.tile_compact, feed_plan, c.tm, &fo[..nv], c.len);
        }
    }
    // A feed may carry signal where any input it mixes does.
    let mut fbits = [[0u64; GWORDS]; 64];
    let mut start = 0;
    for (&k, &end) in feed_plan.live_out.iter().zip(&feed_plan.live_end) {
        let end = end as usize;
        let b = &mut fbits[k as usize];
        for &i in &feed_plan.term_in[start..end] {
            for (w, &x) in b.iter_mut().zip(&c.bits[i as usize]) {
                *w |= x;
            }
        }
        start = end;
    }
    let mixed = Mixed { hist: c.hist, gains: &fd.gains, n_in: N_IN, scratch: mix_scratch };
    let silence = Silence { bits: &fbits[..nv], g0: c.g0 };
    probe::mark(probe::stage::MATRIX);
    unsafe { st.render(fir, &fi[..nv], c.outs, c.len, &silence, &mixed, c.after, c.now, c.want_n, None) };
}

/// `render` for inputs that lie tile-major at `tm` (`SetCall::tm`): every tile's inputs are
/// one stretch of memory.
///
/// # Safety
/// As `render`; `tm` holds N_IN x TILE floats for every tile `n` reaches into.
unsafe fn render_compact<const N_IN: usize>(tile: kernel::TileFn, plan: &Plan, tm: *const f32, outs: &[*mut f32], n: usize) {
    probe::count(probe::count::TERMS, plan.term_in.len() * n.div_ceil(TILE));
    let mut ins = [ptr::null::<f32>(); 64];
    for (i, p) in ins.iter_mut().enumerate().take(N_IN) {
        *p = unsafe { tm.add(i * TILE) };
    }
    let mut t = 0;
    while t + TILE <= n {
        unsafe { tile(&ins[..N_IN], t * N_IN, outs, t, plan) };
        t += TILE;
    }
    if t < n {
        unsafe { kernel::part_compact(&ins[..N_IN], t * N_IN, outs, t, plan, n - t) };
    }
}

/// The gain path with no delay or one delay for every live output (see
/// `render_set`).
///
/// # Safety
/// As `render_set`.
#[inline(always)]
unsafe fn render_gains<const N_IN: usize, const DELAY: u8>(c: &mut SetCall, set: &mut RenderSet) {
    let mut gin = [ptr::null::<f32>(); 64];
    let active = if DELAY == DELAY_UNIFORM {
        let back = c.after + set.delay;
        let mut act = 0u64;
        let mut m = set.gain_inputs;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if c.hist.is_zero(i, back, c.len) {
                continue;
            }
            act |= 1 << i;
            gin[i] = match c.hist.window(i, back, c.len) {
                Some(w) => w.as_ptr(),
                None => {
                    let dst = &mut c.delayed[i * CHUNK..i * CHUNK + c.len];
                    c.hist.copy_window(i, back, dst);
                    dst.as_ptr()
                }
            };
        }
        act
    } else {
        gin[..N_IN].copy_from_slice(&c.ins[..N_IN]);
        c.active
    };
    rebuild_plan(set, N_IN, active);
    unsafe {
        kernel::clear_dead(c.outs, &set.plan, c.len, c.clear);
        render(c.tile, &set.plan, &gin[..N_IN], c.outs, c.len);
    }
}

type SetFn = unsafe fn(&mut SetCall, &mut RenderSet);

macro_rules! set_rows {
    ($n:expr) => {
        [
            [render_set::<$n, DELAY_NONE, FILT_NONE>, render_set::<$n, DELAY_NONE, FILT_DIRECT>, render_set::<$n, DELAY_NONE, FILT_FEEDS>],
            [render_set::<$n, DELAY_UNIFORM, FILT_NONE>, render_set::<$n, DELAY_UNIFORM, FILT_DIRECT>, render_set::<$n, DELAY_UNIFORM, FILT_FEEDS>],
            [render_set::<$n, DELAY_GROUPED, FILT_NONE>, render_set::<$n, DELAY_GROUPED, FILT_DIRECT>, render_set::<$n, DELAY_GROUPED, FILT_FEEDS>],
        ]
    };
}

/// `[n_in is NCH][DELAY][FILT]`: every variant, compiled ahead of time. The
/// scene's row (64 inputs) only with the cargo feature `scene`: without it
/// no instance of a scene sink exists (`Instance::for_host`).
#[cfg(feature = "scene")]
static RENDER_SET: [[[SetFn; 3]; 3]; 2] = [set_rows!({ N_POS }), set_rows!({ sh::NCH })];
#[cfg(not(feature = "scene"))]
static RENDER_SET: [[[SetFn; 3]; 3]; 1] = [set_rows!({ N_POS })];

/// The set render for `n_in` inputs (N_POS or NCH) and this set: groups when
/// its live outputs have two or more distinct delays, the uniform delay when
/// they share one, else none.
fn set_fn(n_in: usize, set: &RenderSet) -> SetFn {
    let d = &set.design;
    let filt = match (&d.fir, &d.feeds) {
        (None, _) => FILT_NONE,
        (Some(_), None) => FILT_DIRECT,
        (Some(_), Some(_)) => FILT_FEEDS,
    };
    let delay = if !set.groups.is_empty() {
        DELAY_GROUPED
    } else if set.delay > 0 {
        DELAY_UNIFORM
    } else {
        DELAY_NONE
    };
    RENDER_SET[(n_in == sh::NCH) as usize][delay as usize][filt as usize]
}

/// Whether a set reads the input history: its filters' state, or a delayed
/// gain path.
pub(crate) fn needs_history(set: &RenderSet) -> bool {
    set.design.fir.is_some() || set.max_delay > 0
}

/// Prepares `set` (not rendering yet) for the `len` samples starting at
/// `now`, beside `donor` (the set rendering now); returns whether it is ready
/// to take over. Sets without filters are ready at once, unless they have
/// compensation delays among their live outputs: such a set waits until the
/// history reaches back as far as its most delayed output reads. After a
/// history restart (coming from a design without history) its delayed
/// speakers would otherwise play silence while the others already play.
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
    let covered = set.max_delay <= set.design.gain_delay || hist.filled() >= after + len + set.max_delay;
    set.ready = ready && covered;
    set.ready
}

/// The filter state a set can lend its spectra from: only a set filtering
/// the inputs themselves (virtual speaker feeds differ per design).
fn lender(set: &RenderSet) -> Option<&engine::State> {
    if set.design.feeds.is_some() { None } else { set.fir.as_ref() }
}

/// Beds folded onto fewer speakers add up: one gain for all outputs,
/// 1 / sqrt(max over outputs of the energy summed over the inputs that carried
/// signal in the last HOLD_S), never above 1: down to a lower target over
/// DROP_S, up to a higher one over GLIDE_S, and straight at the target when
/// nothing carried signal before (silence, the instance's start), so playback
/// never starts louder than it settles. Exactly 1.0 (outputs untouched) when
/// nothing folds. Sets the target once per sub-block, after the input pass
/// updated the quiet counters; the output pass glides and applies it.
/// `d`: the current set's design, passed in from `run()`'s own reference to
/// the set (re-deriving it from `s.current` here would alias that `&mut`).
fn update_headroom(s: &mut Instance, owner: usize, d: &Design, n_in: usize, live: &[u8]) {
    let mut mask = 0u64;
    for (i, &q) in s.quiet.iter().enumerate().take(n_in) {
        if q < s.hold {
            mask |= 1 << i;
        }
    }
    let key = (owner, mask);
    if key == s.hr_key {
        return;
    }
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
    s.hr.target = target;
    if was_silent {
        s.hr.gain = target;
        s.hr.step = 0.0;
    } else {
        let over = if target < s.hr.gain { s.drop } else { s.glide };
        s.hr.step = (target - s.hr.gain) / over;
    }
    s.shared.headroom_centi_db.store((2000.0 * target.log10()).round() as i32, Ordering::Relaxed);
    if let Some(t) = &s.worker_thread {
        t.unpark();
    }
}

/// Start of a call: a set waiting to retire goes to the worker once its
/// slot is free; then, with nothing fading or waiting, a new design from the
/// worker replaces the one being prepared (which retires). True when the
/// worker should be woken to free a retired set.
fn take_pending(shared: &Shared, preparing: &mut *mut RenderSet, fading: *mut RenderSet, retiring: &mut *mut RenderSet) -> bool {
    let mut wake = false;
    if !retiring.is_null() && shared.retired.load(Ordering::Acquire).is_null() {
        shared.retired.store(*retiring, Ordering::Release);
        *retiring = ptr::null_mut();
        wake = true;
    }
    if fading.is_null() && retiring.is_null() && shared.retired.load(Ordering::Acquire).is_null() {
        let p = shared.pending.swap(ptr::null_mut(), Ordering::AcqRel);
        if !p.is_null() {
            if !preparing.is_null() {
                shared.retired.store(*preparing, Ordering::Release);
                wake = true;
            }
            *preparing = p;
        }
    }
    wake
}

/// A set the instance no longer renders goes to the worker (only the worker
/// frees memory); while the worker's slot is full it waits in `retiring`
/// (at most one: no new design is taken while one waits). True when the
/// worker should be woken.
fn retire(shared: &Shared, set: *mut RenderSet, retiring: &mut *mut RenderSet) -> bool {
    if shared.retired.load(Ordering::Acquire).is_null() {
        shared.retired.store(set, Ordering::Release);
        true
    } else {
        debug_assert!(retiring.is_null(), "a second set waiting to retire");
        *retiring = set;
        false
    }
}

/// An EQ done with: freed by the worker (`Shared::retired_eq`), never here.
fn trash_eq(s: &mut Instance, p: *mut eqk::EqRun) {
    if p.is_null() {
        return;
    }
    if let Some(slot) = s.eq_trash.iter_mut().find(|t| t.is_null()) {
        *slot = p;
    } else if let Some(set) = unsafe { s.current.as_mut() }.filter(|c| c.eq.is_none()) {
        // All slots waiting for the worker: freed with the current set instead.
        set.eq = Some(unsafe { Box::from_raw(p) });
    }
}

/// A new design came in: the EQ playing stays when the new one is the same
/// (its key), else the transition to it, or to none, starts.
fn eq_switch(s: &mut Instance) {
    let cur = unsafe { &mut *s.current };
    let incoming = cur.eq.as_ref().map(|e| e.key);
    let target = if !s.eq_next.is_null() {
        Some(unsafe { (*s.eq_next).key })
    } else if s.eq_off {
        None
    } else {
        unsafe { s.eq.as_ref() }.map(|e| e.key)
    };
    if incoming == target {
        // The new set's copy of the EQ that plays (or comes) is not needed:
        // freed by the worker, not held beside it.
        let spare = cur.eq.take().map_or(ptr::null_mut(), Box::into_raw);
        trash_eq(s, spare);
        return;
    }
    // An edit's transition still running is abandoned for this one.
    let abandoned = std::mem::replace(&mut s.eq_next, ptr::null_mut());
    trash_eq(s, abandoned);
    s.eq_off = false;
    s.eq_pos = 0;
    let running = unsafe { s.eq.as_ref() }.map(|e| e.key);
    match unsafe { &mut *s.current }.eq.take() {
        Some(new) if Some(new.key) == running => trash_eq(s, Box::into_raw(new)),
        Some(new) => s.eq_next = Box::into_raw(new),
        None => s.eq_off = !s.eq.is_null(),
    }
    // A same-channel GraphicEQ edit takes over the running state (no
    // settle-in but what the state has not run of the new filter); any
    // other starts from silence and waits its settle-in.
    (s.eq_takeover, s.eq_wait) = (false, 0);
    if let Some(n) = unsafe { s.eq_next.as_ref() } {
        match unsafe { s.eq.as_mut() }.and_then(|r| eqk::start_takeover(r, n)) {
            Some(wait) => (s.eq_takeover, s.eq_wait) = (true, wait),
            None => s.eq_wait = n.ready_after,
        }
    }
}

#[cfg(test)]
mod handoff_tests {
    use super::*;
    use crate::config::Config;

    /// One configuration, no files, no status: the tests' source.
    struct Fixed(Config);

    impl ConfigSource for Fixed {
        fn stamps(&mut self, _: &str) -> [Option<std::time::SystemTime>; 3] {
            [None; 3]
        }
        fn load(&mut self) -> Config {
            self.0.clone()
        }
        fn status(&mut self, _: &str) {}
    }

    fn noise(seed: &mut u32, v: &mut [f32]) {
        for s in v.iter_mut() {
            *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *s = ((*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.5;
        }
    }

    /// `call`, the outputs cleared first (the filters add to them).
    unsafe fn call_into(inst: &mut Instance, x: &[Vec<f32>], y: &mut [Vec<f32>], n: usize) {
        for c in y.iter_mut() {
            c[..n].fill(0.0);
        }
        unsafe { call(inst, x, y, n) };
    }

    unsafe fn call(inst: &mut Instance, x: &[Vec<f32>], y: &mut [Vec<f32>], n: usize) {
        inst.begin(1.0);
        let ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
        let outs: Vec<*mut f32> = y.iter_mut().map(|c| c.as_mut_ptr()).collect();
        unsafe { inst.render(&ins, &outs, n) };
    }

    /// `restart` (in place, for the audio thread) renders exactly what
    /// `activate` (new states) renders: a design with filters (the hidden
    /// `test_fir`: the convolution engine's states) and a bass stage.
    #[test]
    fn restart_renders_what_activate_renders() {
        let dir = std::env::temp_dir().join(format!("lsa-restart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fir = dir.join("fir");
        let taps: Vec<String> = (0..300).map(|k| format!("{}", ((k * 37 % 101) as f32 / 101.0 - 0.5) * 0.98f32.powi(k))).collect();
        std::fs::write(&fir, format!("0 0 {}\n2 1 {}\n", taps.join(" "), taps[..150].join(" "))).unwrap();
        let cfg = Config::from_text(
            "[a]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n",
            &format!("[global]\nmode = passthrough\ntest_fir = {}\n[device \"d\"]\ncrossover = FL:80, FR:80\n", fir.display()),
        );
        assert!(cfg.warnings.is_empty(), "{:?}", cfg.warnings);
        let mk = || Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg.clone()))).expect("an instance");
        let (mut a, mut b) = (mk(), mk());
        assert!(unsafe { &*a.current }.design.fir.is_some(), "a design with filters");
        a.activate();
        b.activate();
        let n_in = Sink::Master.n_in();
        let mut x = vec![vec![0.0f32; 4096]; n_in];
        let (mut ya, mut yb) = (vec![vec![0.0f32; 4096]; N_POS], vec![vec![0.0f32; 4096]; N_POS]);
        let mut seed = 7;
        let calls = [480usize, 1024, 33, 4096, 700, 64];
        for &n in &calls {
            for c in x.iter_mut().take(8) {
                noise(&mut seed, &mut c[..n]);
            }
            unsafe { call(&mut a, &x, &mut ya, n) };
            unsafe { call(&mut b, &x, &mut yb, n) };
        }
        assert_eq!(a.activate(), b.restart(), "the same latency");
        for &n in calls.iter().rev() {
            for c in x.iter_mut().take(8) {
                noise(&mut seed, &mut c[..n]);
            }
            unsafe { call(&mut a, &x, &mut ya, n) };
            unsafe { call(&mut b, &x, &mut yb, n) };
            for o in 0..N_POS {
                assert!(ya[o][..n].iter().zip(&yb[o][..n]).all(|(p, q)| p.to_bits() == q.to_bits()), "output {o} after a restart");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The host's hints (`set_live_inputs`, `set_outputs_read`): an input
    /// outside the mask is not read (here it holds NaN), an output the host
    /// does not read and no design drives is not written, and every output
    /// the host reads holds what it holds without the hints. A design with
    /// filters and a bass stage (the history, the bus rows), and a plain one.
    #[test]
    fn the_hosts_hints_change_nothing_it_reads() {
        let dir = std::env::temp_dir().join(format!("lsa-hints-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fir = dir.join("fir");
        let taps: Vec<String> = (0..300).map(|k| format!("{}", ((k * 37 % 101) as f32 / 101.0 - 0.5) * 0.98f32.powi(k))).collect();
        std::fs::write(&fir, format!("0 0 {}\n2 1 {}\n", taps.join(" "), taps[..150].join(" "))).unwrap();
        let cfgs = [
            Config::from_text(
                "[a]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n",
                &format!("[global]\nmode = passthrough\ntest_fir = {}\n[device \"d\"]\ncrossover = FL:80, FR:80\n", fir.display()),
            ),
            Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[global]\nmode = passthrough\n"),
        ];
        for (which, cfg) in cfgs.iter().enumerate() {
            assert!(cfg.warnings.is_empty(), "{:?}", cfg.warnings);
            let mk = || Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg.clone()))).expect("an instance");
            let (mut a, mut b) = (mk(), mk());
            a.activate();
            b.activate();
            // The host reads the device's positions.
            let read = unsafe { &*a.current }.design.live;
            b.set_outputs_read(read);
            let n_in = Sink::Master.n_in();
            let mut xa = vec![vec![0.0f32; 4096]; n_in];
            let mut xb = vec![vec![f32::NAN; 4096]; n_in];
            let (mut ya, mut yb) = (vec![vec![0.0f32; 4096]; N_POS], vec![vec![9.0f32; 4096]; N_POS]);
            let mut seed = 11;
            let calls = [480usize, 1024, 33, 4096, 700, 64, 960, 960, 4096, 1, 4096, 4096, 4096, 4096, 960];
            for (k, &n) in calls.iter().enumerate() {
                // The inputs the host wrote this call: they change, sometimes there are none.
                let live: u64 = [0xff, 0x0f, 0, 0xa5, 0xff, 0x100][k % 6];
                for c in 0..n_in {
                    if live >> c & 1 != 0 {
                        noise(&mut seed, &mut xa[c][..n]);
                        xb[c][..n].copy_from_slice(&xa[c][..n]);
                    } else {
                        xa[c][..n].fill(0.0);
                        xb[c][..n].fill(f32::NAN);
                    }
                }
                b.set_live_inputs(live);
                unsafe { call(&mut a, &xa, &mut ya, n) };
                unsafe { call(&mut b, &xb, &mut yb, n) };
                for o in 0..N_POS {
                    if read >> o & 1 != 0 {
                        assert!(ya[o][..n].iter().zip(&yb[o][..n]).all(|(p, q)| p.to_bits() == q.to_bits()), "design {which} call {k}: output {o}");
                    } else {
                        assert!(yb[o].iter().all(|v| *v == 9.0), "design {which} call {k}: output {o} is not written");
                    }
                }
            }
            assert_eq!(b.shared.replaced.load(Ordering::Relaxed), 0, "design {which}: no input outside the mask was read");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A host that writes its inputs into the history itself (`input_rows`,
    /// `render_written`) gets the samples `render` gives from the same
    /// inputs in buffers, to the bit: a design with filters and a bass stage
    /// (the history), inputs that come and go, a sample that is not finite
    /// (set to 0 and counted, as `render` does), and the calls that cannot
    /// go there (they wrap around the ring's end, or are too long), which
    /// go through `render`. A design that reads no history takes none.
    #[test]
    fn inputs_the_host_writes_into_the_history_render_the_same() {
        let dir = std::env::temp_dir().join(format!("lsa-written-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fir = dir.join("fir");
        let taps: Vec<String> = (0..300).map(|k| format!("{}", ((k * 37 % 101) as f32 / 101.0 - 0.5) * 0.98f32.powi(k))).collect();
        std::fs::write(&fir, format!("0 0 {}\n2 1 {}\n", taps.join(" "), taps[..150].join(" "))).unwrap();
        let cfg = Config::from_text(
            "[a]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n",
            &format!("[global]\nmode = passthrough\ntest_fir = {}\n[device \"d\"]\ncrossover = FL:80, FR:80\n", fir.display()),
        );
        assert!(cfg.warnings.is_empty(), "{:?}", cfg.warnings);
        let mk = |cfg: &Config| Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg.clone()))).expect("an instance");
        let (mut a, mut b) = (mk(&cfg), mk(&cfg));
        a.activate();
        b.activate();
        let n_in = Sink::Master.n_in();
        let mut x = vec![vec![0.0f32; 9000]; n_in];
        let (mut ya, mut yb) = (vec![vec![0.0f32; 9000]; N_POS], vec![vec![0.0f32; 9000]; N_POS]);
        let mut seed = 23;
        let calls = [vec![480usize, 1024, 33, 4096, 700, 64, 9000, 1], vec![480; 60], vec![8192, 960, 960]].concat();
        let (mut written, mut plain) = (0, 0);
        for (k, &n) in calls.iter().enumerate() {
            let live: u64 = [0xff, 0x0f, 0, 0xa5, 0xff, 0x100][k % 6];
            for (c, v) in x.iter_mut().enumerate() {
                if live >> c & 1 != 0 {
                    noise(&mut seed, &mut v[..n]);
                } else {
                    v[..n].fill(0.0);
                }
            }
            // Two samples that are not finite (in inputs the host writes), in a
            // call that goes into the history and in one that does not.
            if k == 9 || k == 6 {
                x[0][n / 2] = f32::NAN;
                x[2][n / 3] = f32::INFINITY;
            }
            unsafe { call(&mut a, &x, &mut ya, n) };
            b.begin(1.0);
            let outs: Vec<*mut f32> = yb.iter_mut().map(|c| c.as_mut_ptr()).collect();
            let mut rows = [ptr::null_mut::<f32>(); 64];
            if b.input_rows(n, &mut rows) {
                let (mut bits, mut max) = ([[0u64; fused::GWORDS]; 64], [0u32; 64]);
                for c in (0..n_in).filter(|c| live >> c & 1 != 0) {
                    unsafe { std::slice::from_raw_parts_mut(rows[c], n) }.copy_from_slice(&x[c][..n]);
                    fused::scan_channel(&x[c][..n], &mut bits[c]);
                    max[c] = x[c][..n].iter().fold(0, |m, v| m.max(v.to_bits() & 0x7fff_ffff));
                }
                unsafe { b.render_written(live, &bits, &max, &outs, n) };
                written += 1;
            } else {
                let ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
                unsafe { b.render(&ins, &outs, n) };
                plain += 1;
            }
            for o in 0..N_POS {
                assert!(ya[o][..n].iter().zip(&yb[o][..n]).all(|(p, q)| p.to_bits() == q.to_bits()), "call {k} of {n}: output {o}");
            }
        }
        assert!(written > 60 && plain >= 2, "{written} calls into the history, {plain} not (too long, around the ring's end)");
        assert_eq!(a.shared.replaced.load(Ordering::Relaxed), 4, "two samples that are not finite, twice");
        assert_eq!(b.shared.replaced.load(Ordering::Relaxed), 4);
        // Nothing reads the history of a design of gains alone.
        let plain_cfg = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[global]\nmode = passthrough\n");
        let mut c = mk(&plain_cfg);
        c.activate();
        c.begin(1.0);
        assert!(!c.input_rows(480, &mut [ptr::null_mut(); 64]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A host's instance (`Instance::for_host`): of the input history only
    /// the rings of the inputs the host declared hold memory, and only once
    /// a design reads the history: none while its design is gains alone,
    /// the declared ones when the host declares them under a design that
    /// reads it, and before the audio thread takes a later design that
    /// does; its clean copies fit its longest call. Whatever it renders in calls of up to that length is
    /// what the plugin's instance renders, to the bit, samples that are not
    /// finite included (a longer call is rendered in parts of that length:
    /// the same to the bit for gains alone, to rounding with filters, whose
    /// blocks then fall elsewhere).
    #[test]
    fn a_hosts_instance_touches_its_history_only_for_a_design_that_reads_it() {
        /// The first configuration until the flag is set, then the second.
        struct Switching([Config; 2], Arc<std::sync::atomic::AtomicBool>);
        impl ConfigSource for Switching {
            fn stamps(&mut self, _: &str) -> [Option<std::time::SystemTime>; 3] {
                [None; 3]
            }
            fn load(&mut self) -> Config {
                self.0[usize::from(self.1.load(Ordering::Acquire))].clone()
            }
            fn status(&mut self, _: &str) {}
        }
        let dir = std::env::temp_dir().join(format!("lsa-lazy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fir = dir.join("fir");
        let taps: Vec<String> = (0..300).map(|k| format!("{}", ((k * 37 % 101) as f32 / 101.0 - 0.5) * 0.98f32.powi(k))).collect();
        std::fs::write(&fir, format!("0 0 {}\n2 1 {}\n", taps.join(" "), taps[..150].join(" "))).unwrap();
        let plain = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[global]\nmode = passthrough\n");
        let filtered = Config::from_text(
            "[a]\nserial=2\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\n",
            &format!("[global]\nmode = passthrough\ntest_fir = {}\n", fir.display()),
        );
        assert!(plain.warnings.is_empty() && filtered.warnings.is_empty());
        let host = HostCalls { max_call: 960, lazy_history: true };
        let touched = |i: &Instance| i.inputs().touched();
        let n_in = Sink::Master.n_in();
        let mut x = vec![vec![0.0f32; 4096]; n_in];
        let (mut ya, mut yb) = (vec![vec![0.0f32; 4096]; N_POS], vec![vec![0.0f32; 4096]; N_POS]);
        let mut seed = 31;
        // The same calls through the plugin's instance and the host's, one of them with
        // samples that are not finite.
        let mut same = |a: &mut Instance, b: &mut Instance, calls: &[usize], what: &str| {
            for (k, &n) in calls.iter().enumerate() {
                for v in x.iter_mut().take(8) {
                    noise(&mut seed, &mut v[..n]);
                }
                if k == 3 {
                    (x[0][5], x[1][n - 1]) = (f32::NAN, f32::NEG_INFINITY);
                }
                unsafe {
                    call_into(a, &x, &mut ya, n);
                    call_into(b, &x, &mut yb, n);
                }
                for o in 0..N_POS {
                    assert!(ya[o][..n].iter().zip(&yb[o][..n]).all(|(p, q)| p.to_bits() == q.to_bits()), "{what}, call {k}: output {o}");
                }
            }
        };
        // Gains alone: nothing of the history is touched, whatever plays.
        let mk = |cfg: &Config, host: Option<HostCalls>| match host {
            Some(h) => Instance::for_host(Sink::Master, 48000, Box::new(Fixed(cfg.clone())), objects::MAX_OBJECTS, h),
            None => Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg.clone()))),
        }
        .expect("an instance");
        let (mut a, mut b) = (mk(&plain, None), mk(&plain, Some(host)));
        a.activate();
        b.activate();
        b.inputs().declare(0xff);
        assert!(touched(&a) == u64::MAX && touched(&b) == 0);
        same(&mut a, &mut b, &[480, 960, 2000, 960, 33, 960], "gains alone");
        assert!(touched(&b) == 0, "a design of gains alone read the history");
        assert_eq!(b.clean.len(), n_in * (960 + 16));
        // A first design with filters: the inputs the host declares, when it declares them.
        // (With the serial the calls below ask for, `begin(1.0)`: asked for another one than
        // its configuration has, the worker loads again and makes the set again, and each new
        // set, of the same design, takes the last one's place with a crossfade: a last bit's
        // difference in some call, in one instance or the other.)
        let first = Config { serial: 1, ..filtered.clone() };
        let (mut a, mut b) = (mk(&first, None), mk(&first, Some(host)));
        a.activate();
        b.activate();
        assert!(touched(&b) == 0);
        b.inputs().declare(0x0f);
        assert!(touched(&b) == 0x0f);
        b.inputs().declare(0xf0);
        assert!(touched(&b) == 0xff);
        same(&mut a, &mut b, &[480, 960, 960, 960, 33, 960], "filters from the start");
        // (started over: a ring that never held a sample is still known as silence)
        a.activate();
        b.activate();
        same(&mut a, &mut b, &[480, 960, 960, 960, 33, 960], "filters, started over");
        assert!(touched(&b) == 0xff);
        // Gains alone, then a design with filters: touched before the audio thread has it.
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut c = Instance::for_host(Sink::Master, 48000, Box::new(Switching([plain.clone(), filtered.clone()], flag.clone())), objects::MAX_OBJECTS, host).expect("an instance");
        c.activate();
        c.inputs().declare(0xff);
        unsafe { call_into(&mut c, &x, &mut yb, 480) };
        assert!(touched(&c) == 0);
        flag.store(true, Ordering::Release);
        let outs: Vec<*mut f32> = yb.iter_mut().map(|c| c.as_mut_ptr()).collect();
        let ins: Vec<*const f32> = x.iter().map(|c| c.as_ptr()).collect();
        let t0 = std::time::Instant::now();
        loop {
            c.begin(2.0);
            // (a set the audio thread holds, playing or being prepared, was published touched)
            assert!(touched(&c) == 0xff || (c.preparing.is_null() && unsafe { &*c.current }.serial == 1));
            let (serial, _) = unsafe { c.render(&ins, &outs, 480) };
            if serial == 2 {
                break;
            }
            assert!(t0.elapsed() < std::time::Duration::from_secs(20), "the second design never arrived");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(touched(&c) == 0xff);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The headphones' bed with mirrored positions folded
    /// (`Config::mirror_pairs`): what the positions' own filters render, to
    /// about -100 dB (the two sides of the set agree to rounding, and the
    /// sums are taken in another order), with every position playing, with
    /// one side alone (one spectrum of a couple) and with the LFE; the same
    /// energies for the headroom; with a host's fixed call and without.
    #[test]
    fn mirrored_positions_are_folded_into_sums_and_differences() {
        const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
        if !std::path::Path::new(KEMAR).exists() {
            eprintln!("skipped: {KEMAR} missing");
            return;
        }
        crate::hrtf::set(KEMAR).unwrap();
        let cfg = |mirror: bool, fixed: bool| {
            let mut c = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=headphones\n", &format!("[global]\nhrtf = {KEMAR}\ntest_no_headroom = true\n"));
            assert!(c.warnings.is_empty(), "{:?}", c.warnings);
            c.mirror_pairs = mirror;
            if fixed {
                (c.fixed_quantum, c.min_quantum, c.clock_rate) = (true, 480, 48000);
            }
            c
        };
        let mk = |mirror: bool, fixed: bool| {
            for _ in 0..200 {
                let mut i = Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg(mirror, fixed)))).expect("an instance");
                let d = &unsafe { &*i.current }.design;
                if d.pending {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                assert!(d.fir.is_some() && d.sum_diff == mirror && d.rendering.contains("mirrored pairs") == mirror, "{}", d.rendering);
                i.activate();
                return i;
            }
            panic!("the headphones design, with its tables in memory");
        };
        let n_in = Sink::Master.n_in();
        for fixed in [true, false] {
            let n = if fixed { 480 } else { 512 };
            let (mut a, mut b) = (mk(false, fixed), mk(true, fixed));
            let (da, db) = (&unsafe { &*a.current }.design, &unsafe { &*b.current }.design);
            assert!(da.energy.iter().zip(&db.energy).all(|(p, q)| p.to_bits() == q.to_bits()), "the same energies");
            // 12 mirrored couples among the 31 bed positions; the other 7 are in the median plane.
            assert!(db.rendering.contains("12 mirrored pairs"), "{}", db.rendering);
            let mut x = vec![vec![0.0f32; n]; n_in];
            let (mut ya, mut yb) = (vec![vec![0.0f32; n]; N_POS], vec![vec![0.0f32; n]; N_POS]);
            let mut seed = 9;
            let (mut err, mut all) = (0.0f64, 0.0f64);
            for call in 0..24 {
                for (c, v) in x.iter_mut().enumerate() {
                    // Calls 8 to 15: the left side and the centre alone; from 16: the right side and the LFE alone.
                    let (right, lfe) = (crate::positions::AZ[c] < 0.0, crate::positions::IS_LFE[c]);
                    let on = match call {
                        0..=7 => c < 12,
                        8..=15 => c < 12 && !right && !lfe,
                        _ => c < 12 && (right || lfe),
                    };
                    if on {
                        noise(&mut seed, &mut v[..n]);
                    } else {
                        v[..n].fill(0.0);
                    }
                }
                unsafe { call_into(&mut a, &x, &mut ya, n) };
                unsafe { call_into(&mut b, &x, &mut yb, n) };
                for o in 0..2 {
                    err += ya[o].iter().zip(&yb[o]).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>();
                    all += ya[o].iter().map(|p| (*p as f64).powi(2)).sum::<f64>();
                }
                for o in 2..N_POS {
                    assert!(yb[o].iter().all(|&v| v == 0.0), "output {o} is no ear");
                }
            }
            let db = 10.0 * (err / all).log10();
            assert!(all > 0.0 && db < -100.0, "fixed {fixed}: folded pairs are {db:.1} dB from the positions' own filters");
        }
    }

    /// A fixed call's filters are cut where its block gets cheaper
    /// (`engine::fitted_cut`), and what that does to the output is measured
    /// here: every position's impulse through the design as a host with a
    /// fixed call gets it, and as it is built without one (the filters
    /// whole); each output's difference as a share of that output's energy,
    /// over all of it and octave by octave, and the change of each octave's
    /// level. The rule the filters' own length follows (`hrtf::TAIL_DB`:
    /// -40 dB of a filter's energy left) holds for every position and
    /// output, and no octave's level moves by a quarter of a decibel. The
    /// default set at 48 kHz: the speakers' 960-sample call runs on 1536
    /// points (2048 uncut: -51.5 dB at the worst path, +0.06 dB the largest
    /// change of an octave), their 480-sample call in one partition of 1024
    /// (two: -43.7 dB, +0.21 dB in the 63 Hz octave); the headphones' calls
    /// of 480 and 960 are not cut (no shorter transform holds what their
    /// filters need) and come out value for value. Calls of 192 (a 4 ms
    /// cycle) on 384 points: the headphones' filters in two partitions
    /// (three: -41.0 dB, 0.03 dB), the speakers' in three (four: -51.0 dB,
    /// +0.06 dB).
    #[test]
    fn a_fixed_calls_cut_filters_stay_within_the_tail_limit() {
        const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
        if !std::path::Path::new(KEMAR).exists() {
            eprintln!("skipped: {KEMAR} missing");
            return;
        }
        crate::hrtf::set(KEMAR).unwrap();
        const OCTAVES: [f64; 9] = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];
        for (kind, n, points, cut) in [("headphones", 480usize, 1024usize, false), ("headphones", 960, 1536, false), ("headphones", 192, 384, true), ("speakers", 192, 384, true), ("speakers", 480, 1024, true), ("speakers", 960, 1536, true)] {
            let cfg = |fixed: bool| {
                let mut c = Config::from_text(&format!("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype={kind}\n"), &format!("[global]\nhrtf = {KEMAR}\ntest_no_headroom = true\n"));
                assert!(c.warnings.is_empty(), "{:?}", c.warnings);
                if fixed {
                    (c.fixed_quantum, c.min_quantum, c.clock_rate) = (true, n as u32, 48000);
                }
                c
            };
            let mk = |fixed: bool| {
                for _ in 0..400 {
                    let mut i = Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg(fixed)))).expect("an instance");
                    let d = &unsafe { &*i.current }.design;
                    if d.pending {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    }
                    assert!(d.fir.is_some(), "{}", d.rendering);
                    i.activate();
                    return i;
                }
                panic!("the {kind} design, with its tables in memory");
            };
            let (mut a, mut b) = (mk(true), mk(false));
            assert_eq!(unsafe { &*a.current }.design.fir.as_ref().unwrap().transforms(), [points], "{kind}, calls of {n}");
            // Longer than any filter with its delays: the impulse has left both engines.
            let calls = 2400usize.div_ceil(n);
            let len = calls * n;
            let fft_len = len.next_power_of_two();
            let fwd = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(fft_len);
            let spectrum = |v: &[f64]| {
                let mut t = vec![0.0f64; fft_len];
                t[..v.len()].copy_from_slice(v);
                let mut s = fwd.make_output_vec();
                fwd.process(&mut t, &mut s).unwrap();
                s.iter().map(|c| c.norm_sqr()).collect::<Vec<f64>>()
            };
            let n_in = Sink::Master.n_in();
            let mut x = vec![vec![0.0f32; n]; n_in];
            let (mut ya, mut yb) = (vec![vec![0.0f32; n]; N_POS], vec![vec![0.0f32; n]; N_POS]);
            let (mut worst, mut at, mut paths) = (f64::NEG_INFINITY, (0, 0), 0);
            let mut worst_band = [f64::NEG_INFINITY; OCTAVES.len()];
            let mut worst_level = [0.0f64; OCTAVES.len()];
            for p in 0..N_POS {
                let (mut ra, mut rb) = (vec![Vec::with_capacity(len); N_POS], vec![Vec::with_capacity(len); N_POS]);
                for call in 0..calls {
                    x[p][0] = if call == 0 { 1.0 } else { 0.0 };
                    unsafe { call_into(&mut a, &x, &mut ya, n) };
                    unsafe { call_into(&mut b, &x, &mut yb, n) };
                    for o in 0..N_POS {
                        ra[o].extend(ya[o][..n].iter().map(|&v| f64::from(v)));
                        rb[o].extend(yb[o][..n].iter().map(|&v| f64::from(v)));
                    }
                }
                x[p][0] = 0.0;
                for o in 0..N_POS {
                    let all: f64 = rb[o].iter().map(|v| v * v).sum();
                    if all == 0.0 {
                        assert!(ra[o].iter().all(|&v| v == 0.0), "{kind}, calls of {n}: position {p} reaches output {o} only when cut");
                        continue;
                    }
                    paths += 1;
                    let e: Vec<f64> = ra[o].iter().zip(&rb[o]).map(|(p, q)| p - q).collect();
                    let err: f64 = e.iter().map(|v| v * v).sum();
                    let db = 10.0 * (err / all).log10();
                    if db > worst {
                        (worst, at) = (db, (p, o));
                    }
                    let (se, sy, sa) = (spectrum(&e), spectrum(&rb[o]), spectrum(&ra[o]));
                    for (k, c) in OCTAVES.iter().enumerate() {
                        let bins = (c / 2f64.sqrt() * fft_len as f64 / 48000.0).ceil() as usize..((c * 2f64.sqrt() * fft_len as f64 / 48000.0).ceil() as usize).min(se.len());
                        let (be, by, ba): (f64, f64, f64) = (se[bins.clone()].iter().sum(), sy[bins.clone()].iter().sum(), sa[bins].iter().sum());
                        if by > 0.0 {
                            worst_band[k] = worst_band[k].max(10.0 * (be / by).log10());
                            // (an octave that holds under a millionth of the path's energy is not a level to compare)
                            if by > 1e-6 * all && (10.0 * (ba / by).log10()).abs() > worst_level[k].abs() {
                                worst_level[k] = 10.0 * (ba / by).log10();
                            }
                        }
                    }
                }
            }
            let bands: Vec<String> = OCTAVES.iter().zip(&worst_band).map(|(c, d)| format!("{c:.0} Hz {d:.1}")).collect();
            let levels: Vec<String> = OCTAVES.iter().zip(&worst_level).map(|(c, d)| format!("{c:.0} Hz {d:+.2}")).collect();
            eprintln!("cut filters, {kind}, calls of {n} on {points} points: {paths} paths from a position to an output; the largest difference {worst:.1} dB of the path's energy (position {}, output {}); per octave, dB of that octave's energy: {}; the largest change of an octave's level, dB: {}", crate::positions::NAMES[at.0], at.1, bands.join(", "), levels.join(", "));
            assert!(paths > 0);
            if cut {
                assert!(worst > -120.0 && worst <= crate::hrtf::TAIL_DB, "{kind}, calls of {n}: {worst:.1} dB at position {}, output {}", crate::positions::NAMES[at.0], at.1);
                assert!(worst_level.iter().all(|d| d.abs() <= 0.25), "{kind}, calls of {n}: an octave's level moved by {worst_level:?} dB");
            } else {
                assert!(worst < -100.0, "{kind}, calls of {n}: not cut, and {worst:.1} dB from the whole filters");
            }
        }
    }

    /// The headphones' per-position filters under a listener who turns
    /// (`Config::listener_turns`, `Instance::set_listener`). Facing the
    /// stage they are `master`'s headphones, bit for bit. Turned a quarter
    /// to the left, the centre is heard where the right side's position is.
    /// A turn mid-stream leaves no step, and from the next call on plays
    /// what a listener turned from the start hears, bit for bit.
    #[test]
    fn the_headphones_filters_follow_the_listener() {
        const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
        if !std::path::Path::new(KEMAR).exists() {
            eprintln!("skipped: {KEMAR} missing");
            return;
        }
        // The tables in memory: an instance starts with what is there.
        crate::hrtf::set(KEMAR).unwrap();
        crate::hrtf::bank_with_source(KEMAR, 48000).unwrap();
        // (no headroom: it is the design's, for the positions as the stage has them, whatever the
        // listener's turn; one position's filters are compared with another's below)
        let cfg = |turns: bool, fixed: bool| {
            let mut c = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=headphones\n", &format!("[global]\nhrtf = {KEMAR}\ntest_no_headroom = true\n"));
            assert!(c.warnings.is_empty(), "{:?}", c.warnings);
            c.listener_turns = turns;
            if fixed {
                (c.fixed_quantum, c.min_quantum, c.clock_rate) = (true, 960, 48000);
            }
            c
        };
        // (An instance never waits for a table: while another test's thread holds a cache for
        // its own look-up, it starts on the stand-in. Then it is made again.)
        let mk = |turns: bool, fixed: bool| {
            for _ in 0..200 {
                let mut i = Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg(turns, fixed)))).expect("an instance");
                let d = &unsafe { &*i.current }.design;
                if d.pending {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                assert!(d.fir.is_some() && d.track.is_some() == turns, "the headphones design, at once");
                i.activate();
                return i;
            }
            panic!("the headphones design, with its tables in memory");
        };
        let n_in = Sink::Master.n_in();
        // Tones up to 9.7 kHz (the two kinds of filters differ above 16 kHz: `hrtf`'s bank test).
        let tones = |ch: usize, t: usize| [311.0f32, 1103.0, 2909.0, 6101.0, 9701.0].iter().enumerate().map(|(k, f)| (t as f32 * f * (1.0 + 0.07 * ch as f32) * std::f32::consts::TAU / 48000.0 + k as f32).sin() * 0.05).sum::<f32>();
        let fill = |x: &mut [Vec<f32>], chans: &[usize], at: usize, n: usize| {
            for c in x.iter_mut() {
                c[..n].fill(0.0);
            }
            for &c in chans {
                for t in 0..n {
                    x[c][t] = tones(c, at + t);
                }
            }
        };
        let quarter_left = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]; // the front lands on the right
        let n = 960;
        let mut x = vec![vec![0.0f32; n]; n_in];

        // Facing the stage: as `master`'s headphones, with a fixed call and without.
        for fixed in [true, false] {
            let (mut a, mut b) = (mk(false, fixed), mk(true, fixed));
            let (mut ya, mut yb) = (vec![vec![0.0f32; n]; N_POS], vec![vec![0.0f32; n]; N_POS]);
            let mut seed = 5;
            for call in 0..8 {
                for c in x.iter_mut().take(12) {
                    noise(&mut seed, &mut c[..n]);
                }
                if call == 4 {
                    b.set_listener(&FACING);
                }
                unsafe { call_into(&mut a, &x, &mut ya, n) };
                unsafe { call_into(&mut b, &x, &mut yb, n) };
                for o in 0..2 {
                    assert!(ya[o].iter().zip(&yb[o]).all(|(p, q)| p.to_bits() == q.to_bits()), "fixed {fixed} call {call} output {o}: facing the stage");
                }
            }
        }

        // A quarter to the left: the centre from the right side's direction.
        let (mut a, mut b) = (mk(false, true), mk(true, true));
        b.set_listener(&quarter_left);
        let (mut ya, mut yb) = (vec![vec![0.0f32; n]; N_POS], vec![vec![0.0f32; n]; N_POS]);
        let (mut err, mut all) = (0.0f64, 0.0f64);
        for call in 0..6 {
            fill(&mut x, &[5], call * n, n); // SR, 90 degrees to the right
            unsafe { call_into(&mut a, &x, &mut ya, n) };
            fill(&mut x, &[2], call * n, n); // FC
            // (the same tones: channel 5's, so the two outputs can be compared)
            for t in 0..n {
                x[2][t] = tones(5, call * n + t);
            }
            unsafe { call_into(&mut b, &x, &mut yb, n) };
            for o in 0..2 {
                err += ya[o].iter().zip(&yb[o]).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>();
                all += ya[o].iter().map(|p| (*p as f64).powi(2)).sum::<f64>();
            }
        }
        let db = 10.0 * (err / all).log10();
        assert!(all > 0.0 && db < -28.0, "the centre, a quarter turn: {db:.1} dB from the right side's filters");

        // A turn mid-stream.
        let turned = [[0.766, 0.643, 0.0], [-0.643, 0.766, 0.0], [0.0, 0.0, 1.0]];
        let (mut d, mut e) = (mk(true, true), mk(true, true));
        e.set_listener(&turned);
        let (mut yd, mut ye) = (vec![vec![0.0f32; n]; N_POS], vec![vec![0.0f32; n]; N_POS]);
        let mut last = [0.0f32; 2];
        let (mut own, mut at_turn) = (0.0f32, 0.0f32);
        for call in 0..9 {
            fill(&mut x, &[0, 2], call * n, n);
            if call == 4 {
                d.set_listener(&turned);
            }
            unsafe { call_into(&mut d, &x, &mut yd, n) };
            unsafe { call_into(&mut e, &x, &mut ye, n) };
            for o in 0..2 {
                // The largest step between samples: the signal's own, and around the turn.
                let mut step = (yd[o][0] - last[o]).abs();
                for t in 1..n {
                    step = step.max((yd[o][t] - yd[o][t - 1]).abs());
                }
                last[o] = yd[o][n - 1];
                match call {
                    2 | 3 | 7 | 8 => own = own.max(step),
                    4 | 5 => at_turn = at_turn.max(step),
                    _ => {}
                }
                if call >= 5 {
                    assert!(yd[o].iter().zip(&ye[o]).all(|(p, q)| p.to_bits() == q.to_bits()), "call {call} output {o}: as a listener turned from the start");
                } else if call >= 1 {
                    assert!(yd[o].iter().zip(&ye[o]).any(|(p, q)| p != q), "call {call}: the turn changes what is heard");
                }
            }
        }
        assert!(own > 0.0 && at_turn < 1.3 * own, "no step at the turn: {at_turn} against the signal's own {own}");

        // Calls of 4 ms: a turn's filters are made a call's share at a time (two of the four
        // here), so it is complete two calls later than in one of 20 ms, still without a step,
        // and then plays what a listener turned from the start hears.
        let n = 192;
        let short = |turns: bool| {
            let mut c = cfg(turns, false);
            (c.fixed_quantum, c.min_quantum, c.clock_rate) = (true, n as u32, 48000);
            for _ in 0..200 {
                let mut i = Instance::new(Sink::Master, 48000, Box::new(Fixed(c.clone()))).expect("an instance");
                if unsafe { &*i.current }.design.pending {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                }
                i.activate();
                return i;
            }
            panic!("the headphones design, with its tables in memory");
        };
        let (mut d, mut e) = (short(true), short(true));
        e.set_listener(&turned);
        let mut last = [0.0f32; 2];
        let (mut own, mut at_turn, mut same_from) = (0.0f32, 0.0f32, None);
        for call in 0..60 {
            fill(&mut x, &[0, 2], call * n, n);
            if call == 30 {
                d.set_listener(&turned);
            }
            unsafe { call_into(&mut d, &x, &mut yd, n) };
            unsafe { call_into(&mut e, &x, &mut ye, n) };
            let mut same = true;
            for o in 0..2 {
                let mut step = (yd[o][0] - last[o]).abs();
                for t in 1..n {
                    step = step.max((yd[o][t] - yd[o][t - 1]).abs());
                }
                last[o] = yd[o][n - 1];
                if (30..36).contains(&call) {
                    at_turn = at_turn.max(step);
                } else if call >= 20 {
                    own = own.max(step);
                }
                same &= yd[o][..n].iter().zip(&ye[o][..n]).all(|(p, q)| p.to_bits() == q.to_bits());
            }
            if call >= 30 && same && same_from.is_none() {
                same_from = Some(call);
            }
            assert!(call < 30 || same_from.is_none() || same, "call {call}: it stays what a listener turned from the start hears");
        }
        assert_eq!(same_from, Some(32), "four filters, two a call: complete in the turn's second call");
        assert!(own > 0.0 && at_turn < 1.3 * own, "no step at the turn in short calls: {at_turn} against the signal's own {own}");
    }

    /// A host with a fixed call of several blocks (`engine::call_block`: a
    /// mixer cycle of 3840 samples in blocks of 960): the call renders what
    /// its blocks rendered one call each render, bit for bit (the chunks are
    /// whole blocks, not CHUNK samples that cut every block in two).
    #[test]
    fn a_fixed_call_of_several_blocks_renders_them_whole() {
        let dir = std::env::temp_dir().join(format!("lsa-blocks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fir = dir.join("fir");
        let taps: Vec<String> = (0..700).map(|k| format!("{}", ((k * 37 % 101) as f32 / 101.0 - 0.5) * 0.99f32.powi(k / 3))).collect();
        std::fs::write(&fir, format!("0 0 {}\n1 1 {}\n2 0 {}\n", taps.join(" "), taps[..400].join(" "), taps[100..].join(" "))).unwrap();
        let mut cfg = Config::from_text(
            "[a]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR\ntype=speakers\n",
            &format!("[global]\nmode = passthrough\ntest_fir = {}\n", fir.display()),
        );
        assert!(cfg.warnings.is_empty(), "{:?}", cfg.warnings);
        (cfg.fixed_quantum, cfg.min_quantum, cfg.clock_rate) = (true, 3840, 48000);
        let mk = || Instance::new(Sink::Master, 48000, Box::new(Fixed(cfg.clone()))).expect("an instance");
        let (mut a, mut b) = (mk(), mk());
        assert_eq!(unsafe { &*a.current }.design.fir.as_ref().and_then(|f| f.call_block()), Some(960));
        a.activate();
        b.activate();
        let n_in = Sink::Master.n_in();
        let mut x = vec![vec![0.0f32; 3840]; n_in];
        let (mut ya, mut yb) = (vec![vec![0.0f32; 3840]; N_POS], vec![vec![0.0f32; 3840]; N_POS]);
        let mut seed = 3;
        for call in 0..5 {
            for c in x.iter_mut().take(6) {
                noise(&mut seed, &mut c[..]);
            }
            unsafe { call_into(&mut a, &x, &mut ya, 3840) };
            // The same samples, a block a call.
            for k in 0..4 {
                let part: Vec<Vec<f32>> = x.iter().map(|c| c[k * 960..(k + 1) * 960].to_vec()).collect();
                let mut out = vec![vec![0.0f32; 960]; N_POS];
                unsafe { call_into(&mut b, &part, &mut out, 960) };
                for o in 0..N_POS {
                    yb[o][k * 960..(k + 1) * 960].copy_from_slice(&out[o]);
                }
            }
            for o in 0..N_POS {
                assert!(ya[o].iter().zip(&yb[o]).all(|(p, q)| p.to_bits() == q.to_bits()), "call {call} output {o}");
            }
        }
        assert!(ya[0].iter().any(|&v| v != 0.0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn set(serial: u32) -> *mut RenderSet {
        let cfg = Config::from_text("[a]\nserial=1\ndevice=d\npositions=FL,FR\ntype=speakers\n", "[global]\nmode = passthrough\n");
        RenderSet::boxed(design::get(design::Kind::Master, &cfg, 48000, true).unwrap(), serial, N_POS)
    }

    #[test]
    fn no_set_is_lost_when_a_ready_design_fades_in_within_one_call() {
        let shared = Shared::new(design::Kind::Master, "master", 48000, 1);
        let (old_current, old_preparing, new) = (set(1), set(2), set(3));
        unsafe { (*old_preparing).ready = false };
        shared.pending.store(new, Ordering::Release);
        let (mut current, mut fading, mut preparing, mut retiring) = (old_current, ptr::null_mut(), old_preparing, ptr::null_mut());
        // One call of run(): the new design replaces the one being prepared, is
        // ready at once (no filters), and its crossfade ends in the same call.
        take_pending(&shared, &mut preparing, fading, &mut retiring);
        assert_eq!(preparing, new);
        fading = current;
        current = preparing;
        preparing = ptr::null_mut();
        retire(&shared, fading, &mut retiring);
        fading = ptr::null_mut();
        let held = [shared.retired.load(Ordering::Acquire), retiring, current, fading, preparing];
        for (name, p) in [("the set that was being prepared", old_preparing), ("the faded set", old_current), ("the new set", new)] {
            assert!(held.contains(&p), "{name} is lost");
        }
        // The worker frees the first; the waiting one then takes the slot, and
        // no new design is taken while a set waits.
        let third = set(4);
        shared.pending.store(third, Ordering::Release);
        unsafe { worker::free(shared.retired.swap(ptr::null_mut(), Ordering::AcqRel)) };
        assert!(take_pending(&shared, &mut preparing, fading, &mut retiring), "the worker is woken");
        assert_eq!((shared.retired.load(Ordering::Acquire), retiring, preparing), (old_current, ptr::null_mut(), ptr::null_mut()));
        assert_eq!(shared.pending.load(Ordering::Acquire), third, "no new design while the slot is full");
        unsafe {
            worker::free(shared.retired.swap(ptr::null_mut(), Ordering::AcqRel));
            worker::free(shared.pending.swap(ptr::null_mut(), Ordering::AcqRel));
            worker::free(current);
        }
    }
}
