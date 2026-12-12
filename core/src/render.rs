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
use crate::worker::{self, ConfigSource, RenderSet, Shared};
use crate::{eqk, objects, rotation, sh};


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
pub const CHUNK: usize = 1024;

/// Rows of a gain plan: the 35 outputs, then at most BUS_MAX bass bus rows.
pub const OUT_ROWS: usize = N_POS + design::BUS_MAX;

/// `master_objects`: distance between two channels of the encoded scene, one
/// cache line more than MAX_N, so a tile of every channel falls in a different
/// cache set when the gain kernel mixes them (at exactly MAX_N, a power of
/// two, 64 channels onto a 7.1 device measured 15.3 us instead of 8.4).
const SCENE_STRIDE: usize = engine::MAX_N + 16;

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

pub struct Instance {
    n_in: usize,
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
    /// sub-block: n_in x `fused::CLEAN_STRIDE` (`fused::input_pass`).
    clean: Vec<f32>,
    last_serial: f32,
    limiter: Limiter,
    /// The bass speakers' own limiter while a set has a bass stage.
    limiter_bass: Limiter,
    /// `master_objects`: the objects' state, the encoded scene (NCH x SCENE_STRIDE),
    /// and the latency the encoder adds (half the interpolator).
    objects: Option<Box<objects::Objects>>,
    scene: Vec<f32>,
    extra_latency: u32,
    /// `master_objects`: ACN channels the host adds into the encoded scene
    /// (`set_scene_add`; none on Linux), valid for the next `render`'s samples.
    scene_add: [*const f32; sh::NCH],
    scene_add_n: usize,
    /// `master_objects`: the rotation of the encoded scene, objects and
    /// added channels together, before it is rendered (`scene_turn_mut`;
    /// the identity on Linux: nothing).
    turn: Option<Box<rotation::Turn>>,
    /// Beds' headroom: on for `master` only (its inputs are independent
    /// channels; the scene's are not). Samples since each input last carried
    /// signal, the current gain, its target and per-sample step, and what the
    /// target was computed for (design, inputs carrying signal).
    headroom: bool,
    quiet: [u32; 64],
    hold: u32,
    glide: f32,
    hr: Headroom,
    hr_key: (usize, u64),
    drop: f32,
    /// The input pass's granule bits of the sub-block being rendered.
    bits: [Bits; 64],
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
    pub fn with_objects(sink: Sink, rate: u32, mut source: Box<dyn ConfigSource>, n_objects: usize) -> Option<Instance> {
        let kind = sink.design();
        let n_in = sink.n_in();
        let cfg = source.load();
        let rate_hz = rate.max(1);
        let objs = (sink == Sink::Objects)
            .then(|| Box::new(objects::Objects::with_count(n_objects, rate_hz as f64, cfg.object_max_distance, cfg.object_min_distance)));
        let extra_latency = objs.as_ref().map_or(0, |o| o.latency() as u32);
        let mut sh = Shared::new(kind, sink.label(), rate_hz, cfg.serial);
        sh.object_min_distance = std::sync::atomic::AtomicU64::new(worker::cfg_min_distance(&cfg));
        sh.extra_latency = extra_latency;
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
            hist: History::new(n_in),
            hist_on: false,
            clean: vec![0.0; n_in * fused::CLEAN_STRIDE],
            last_serial: cfg.serial as f32,
            limiter: Limiter::new(rate),
            limiter_bass: Limiter::new(rate),
            scene: if objs.is_some() { vec![0.0; sh::NCH * SCENE_STRIDE] } else { Vec::new() },
            scene_add: [ptr::null(); sh::NCH],
            scene_add_n: 0,
            turn: objs.is_some().then(|| Box::new(rotation::Turn::new())),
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
        // The engine's block size follows the caller's (chunks are at most CHUNK).
        let want_n = n.min(CHUNK);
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
        #[cfg(feature = "out-rows-12")]
        if n_live > fused::OUT_ROWS_MAX {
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
        // The precompiled variants for this call.
        let input = fused::input_fn(n_in, s.hist_on);
        let render_cur = set_fn(n_in, cur);
        let render_old = if s.fading.is_null() { None } else { Some(set_fn(n_in, unsafe { &*s.fading })) };
        let sd_old = !s.fading.is_null() && unsafe { &*s.fading }.design.sum_diff;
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
                let turned = unsafe { o.encode_turned(&ins_sub[..n_in], &sc[..sh::NCH], &plus[..s.scene_add_n], s.turn.as_deref(), sub) };
                if let Some(turn) = s.turn.as_deref().filter(|_| !turned) {
                    let chans = if o.busy() { sh::NCH } else { s.scene_add_n };
                    if chans > 0 {
                        let order = (0..=sh::ORDER).find(|l| (l + 1) * (l + 1) >= chans).unwrap_or(sh::ORDER);
                        rotation::rotate_scene_at(turn, order, &mut s.scene, SCENE_STRIDE, done, sub, n);
                    }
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
            // One pass over the inputs: granule bits, history, quiet counters.
            let active = {
                let mut p = InputPass {
                    ins: &mut ins_sub[..n_in],
                    n: sub,
                    hist: &mut s.hist,
                    bits: &mut s.bits,
                    quiet: &mut s.quiet,
                    clean: &mut s.clean,
                    replaced: 0,
                };
                let active = unsafe { input(&mut p) };
                if p.replaced > 0 {
                    s.shared.replaced.fetch_add(p.replaced, Ordering::Relaxed);
                }
                active
            };
            if s.headroom {
                // While a new set settles its bass stage, the old one plays alone.
                let playing = if !s.fading.is_null() && s.fade_pos < s.fade_lead { s.fading } else { s.current };
                let d = unsafe { &(*playing).design };
                update_headroom(s, playing as usize, d, n_in, &live[..n_live]);
            }
            let mut t = 0;
            while t < sub {
                let len = (sub - t).min(CHUNK);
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
                    ins: &ins_at[..n_in],
                    outs: &outs_at[..n_cur],
                    len,
                    after,
                    active,
                    bits: &s.bits,
                    g0: t / GRAN,
                    hist: &s.hist,
                    delayed: &mut s.delayed,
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
                    unsafe { render_old(&mut call, old) };
                    call.outs = &outs_at[..n_cur];
                    call.donor = lender(old);
                }
                unsafe { render_cur(&mut call, cur) };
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
            set.fir = set.design.fir.as_ref().map(engine::State::new);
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
        unsafe { ptr::write_bytes(c.outs[o as usize], 0, len) };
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
        unsafe { kernel::clear_dead(c.outs, &g.plan, len) };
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
        return;
    }
    let RenderSet { design, fir: state, feeds, feed_plan, feed_key, mix_scratch, .. } = set;
    let (Some(fir), Some(st)) = (design.fir.as_ref(), state.as_mut()) else { return };
    if FILT == FILT_DIRECT {
        let silence = Silence { bits: c.bits, g0: c.g0 };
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
        kernel::clear_dead(&fo[..nv], feed_plan, c.len);
        render(c.tile, feed_plan, c.ins, &fo[..nv], c.len);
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
    unsafe { st.render(fir, &fi[..nv], c.outs, c.len, &silence, &mixed, c.after, c.now, c.want_n, None) };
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
        kernel::clear_dead(c.outs, &set.plan, c.len);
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

/// `[n_in is NCH][DELAY][FILT]`: every variant, compiled ahead of time.
static RENDER_SET: [[[SetFn; 3]; 3]; 2] = [set_rows!({ N_POS }), set_rows!({ sh::NCH })];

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
fn needs_history(set: &RenderSet) -> bool {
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
