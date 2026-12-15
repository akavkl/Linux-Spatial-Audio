//! What a render call did and what each of its stages cost, for a host that measures (the
//! cargo feature `probe`; without it every call here is an empty inline function and nothing
//! of it is in the build).
//!
//! The renderer's cost is a function of its state: how many objects carry signal, how many of
//! them moved, how many scene channels and feeds are live, whether a design changes over. So a
//! measurement is a row a call: the state as counts (`count`), and per stage (`stage`) the
//! host's counters (`EVENTS` of them: cycles, instructions and two events of the host's choice,
//! such as cache refills; read by the function the host gives: `set_reader`). `mark(s)` gives stage `s` what the counters moved since the mark before it. A
//! host fits its model of the cost to those rows (the Android port's `bench/ssm.py`).
//!
//! One thread at a time renders with the probe (a bench's): its record is a static without a
//! lock. Not for a build that plays audio for a user: a mark is a system call a counter.

/// Stages of a render call, in the order they run.
pub mod stage {
    /// The host's own work before the instance's render (the port: its feed and hand-over).
    pub const HOST: usize = 0;
    /// Master Objects' encoder: the objects into the scene.
    pub const ENCODE: usize = 1;
    /// The scene turned as a whole (a host's turn that the encoder could not fold in).
    pub const TURN: usize = 2;
    /// The input pass: granule bits, the history, quiet counters.
    pub const INPUT: usize = 3;
    /// A set's gains: the inputs into the outputs and into the virtual speakers' feeds.
    pub const MATRIX: usize = 4;
    /// The filters' input side: windows and forward transforms.
    pub const FIR_IN: usize = 5;
    /// The filters' output side: spectral products, inverse transforms, overlap.
    pub const FIR_OUT: usize = 6;
    /// The output pass: sum and difference, bass, crossfade, headroom, limiter.
    pub const OUTPUT: usize = 7;
    /// The rest of the instance's render (its bookkeeping around the stages).
    pub const REST: usize = 8;
    /// The host's own work after the instance's render (the port: its rows into the output).
    pub const HOST_OUT: usize = 9;
}
pub const STAGES: usize = 10;
pub const STAGE_NAMES: [&str; STAGES] = ["host", "encode", "turn", "input", "matrix", "fir_in", "fir_out", "output", "rest", "host_out"];

/// The state of a render call, as counts over the call.
pub mod count {
    /// Tiles the encoder ran.
    pub const TILES: usize = 0;
    /// Object-tiles: an object looked at in a tile (scanned).
    pub const OBJ_SEEN: usize = 1;
    /// Object-tiles written into the object's delay line.
    pub const OBJ_RING: usize = 2;
    /// Object-tiles encoded (the object plays in the tile).
    pub const OBJ_LIVE: usize = 3;
    /// Object-tiles whose gains were computed anew (the harmonics evaluated).
    pub const OBJ_MOVED: usize = 4;
    /// Object-tiles whose turned gains were computed (a folded turn).
    pub const OBJ_TURNED: usize = 5;
    /// Tiles gathered from a host's pieces (a tile across two pieces), per plane.
    pub const GATHERED: usize = 6;
    /// A host's scheduled controls taken.
    pub const CONTROLS: usize = 7;
    /// Inputs that carry signal, summed over the call's sub-blocks.
    pub const INPUTS: usize = 8;
    /// Terms of the gain plans times tiles (products: a term is a tile of 64).
    pub const TERMS: usize = 9;
    /// Forward transforms.
    pub const FORWARD: usize = 10;
    /// Points of those transforms.
    pub const FORWARD_POINTS: usize = 11;
    /// Filter pairs multiplied into an output's spectrum (a pair is a block's bins).
    pub const PAIRS: usize = 12;
    /// Inverse transforms.
    pub const INVERSE: usize = 13;
    /// Sets rendered (two while a design changes over).
    pub const SETS: usize = 14;
    /// Samples copied into the filters' windows or shifted in them.
    pub const WINDOW_SAMPLES: usize = 15;
}
pub const COUNTS: usize = 16;
pub const COUNT_NAMES: [&str; COUNTS] =
    ["tiles", "obj_seen", "obj_ring", "obj_live", "obj_moved", "obj_turned", "gathered", "controls", "inputs", "terms", "forward", "forward_points", "pairs", "inverse", "sets", "window_samples"];

/// The host's counters a mark reads.
pub const EVENTS: usize = 4;

/// A render call's row: per stage the counters' increase, and the counts.
#[derive(Clone, Copy, Default)]
pub struct Record {
    pub cost: [[u64; EVENTS]; STAGES],
    pub count: [u32; COUNTS],
}

#[cfg(feature = "probe")]
mod on {
    use super::{Record, COUNTS, EVENTS, STAGES};
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct State {
        rec: Record,
        last: [u64; EVENTS],
    }
    struct Shared(UnsafeCell<State>);
    // One thread at a time renders with the probe (the module's contract).
    unsafe impl Sync for Shared {}
    static STATE: Shared = Shared(UnsafeCell::new(State { rec: Record { cost: [[0; EVENTS]; STAGES], count: [0; COUNTS] }, last: [0; EVENTS] }));
    static READER: AtomicUsize = AtomicUsize::new(0);

    fn read() -> [u64; EVENTS] {
        let f = READER.load(Relaxed);
        if f == 0 {
            return [0; EVENTS];
        }
        // SAFETY: only `set_reader` stores here.
        let f: fn() -> [u64; EVENTS] = unsafe { std::mem::transmute(f) };
        f()
    }

    /// The host's counters of the rendering thread (cycles, instructions, two more).
    pub fn set_reader(f: fn() -> [u64; EVENTS]) {
        READER.store(f as usize, Relaxed);
    }

    /// A call's row starts: nothing counted, the counters as they are now.
    pub fn begin() {
        let s = unsafe { &mut *STATE.0.get() };
        s.rec = Record::default();
        s.last = read();
    }

    #[inline]
    pub fn mark(stage: usize) {
        let s = unsafe { &mut *STATE.0.get() };
        let now = read();
        for e in 0..EVENTS {
            s.rec.cost[stage][e] += now[e].wrapping_sub(s.last[e]);
        }
        s.last = now;
    }

    #[inline]
    pub fn count(i: usize, n: usize) {
        let s = unsafe { &mut *STATE.0.get() };
        s.rec.count[i] = s.rec.count[i].wrapping_add(n as u32);
    }

    /// The row so far.
    pub fn take() -> Record {
        unsafe { (*STATE.0.get()).rec }
    }
}

#[cfg(feature = "probe")]
pub use on::{begin, count, mark, set_reader, take};

/// Gives stage `stage` what the host's counters moved since the mark before.
#[cfg(not(feature = "probe"))]
#[inline(always)]
pub fn mark(_stage: usize) {}

/// Adds `n` to count `i`.
#[cfg(not(feature = "probe"))]
#[inline(always)]
pub fn count(_i: usize, _n: usize) {}
