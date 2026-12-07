# Speaker Distance and Level (part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In speakers mode, compensate each real speaker's distance (delay and inverse-distance gain to the farthest speaker) and apply a per-speaker level trim, with each signal path delayed exactly once.

**Architecture:** Settings (`distances`, `levels`, device sections only) feed a per-design `Compensation` (delay and gain per output). Gains and crosstalk filters are scaled by it at design time. Filters get the delay as leading zeros; the convolution engine stores and multiplies only each filter's non-zero partitions, while its lanes still hold, and preparation still fills, every past window back to the oldest one read. Direct sound reads the input history once per input and distinct delay; with two or more distinct delays the delay groups' tiles are rendered in input-time order (each group skewed by its delay in whole tiles), so groups whose windows overlap share them in cache. A design with compensation delays crossfades in only once the history covers them.

**Tech Stack:** Rust (LADSPA plugin crate `matrix-plugin`, rustfft/realfft only), Python 3 (`bin/spatial-audio`, `tests/check_plugin.py`, `tests/check_cli.py`).

**Spec:** `docs/superpowers/specs/2026-12-06-speaker-distance-level-design.md` (read it first; it records every decision and both audits).

## Global Constraints

- Speakers mode only; pass-through and headphones designs unchanged.
- With no `distances` and no `levels` set (or all distances equal and all levels 0 dB), output must be bit-identical to today's build.
- `run()` makes zero allocator calls; buffers are allocated and prefaulted where sets are built (`RenderSet::boxed`, `State::new`), never in `run()`.
- Speed of sound: `crate::objects::SPEED_OF_SOUND` (343.0 m/s); do not define a second constant.
- Delay: `delay_i = round((d_max - d_i) / 343 × rate)` samples; gain: `(d_i / d_max) × 10^(level_i / 20)`; a speaker without a distance uses `d_i = d_max`.
- Distances: finite, at least 0.2 m (`MIN_DISTANCE_M`); levels: finite, 0 to -20 dB (`MIN_LEVEL_DB`). `inf` and `nan` parse as numbers in Rust and Python: reject them explicitly.
- Compensation covers only positions the device has (`cfg.positions`); a distance or level for any other position is ignored.
- Limits: direct sound `gain_delay + max delay + engine::MAX_N <= engine::RING`; filters `<= engine::MAX_TAPS` (already enforced by `Fir::new`).
- Settings keys only in `[device "<node.name>"]`; in `[global]` they are ignored with a warning.
- No commits, version bump, install or restart: at the end, ask the user (spec, "Calls I made").
- Precompiled-variant convention: how the direct sound is delayed (not at all, one delay, groups of delays) is a compile-time parameter of `render_set`.
- Both kernel builds (portable, `--features intrinsics`) pass every check.

## Review Focus

- Playback longer than the input history (32768 samples) with distances set: the delayed windows cross the ring's end; every output must stay exact through it. Pinned in Task 4 (`distance_check()`, the long run).
- Equal distances for every speaker (or only one speaker set): must render bit-identically to no setting; pinned in Task 2 (`equal_or_single_distance_changes_nothing`).
- A distance changed right after pass-through or a design without history (the history has just restarted): the delayed speakers must not drop out during or after the crossfade; pinned in Task 5 (`history_wait_check()`).
- A spread too large for the current rate (e.g. 30 m with virtual speakers at 192 kHz): the design errors, the previous design keeps playing and the command says so; pinned in Task 2 (`oversized_spread_is_an_error`), Task 6 (`plugin_errors`) and Task 7 (`limit_check()`).
- Hand-edited values: `inf`, `nan`, unreadable or out-of-range items in `settings.ini`. The plugin ignores them with a warning, the command drops them from the list it rewrites and says so; pinned in Task 1 (`non_finite_values_are_ignored_with_a_warning`) and Task 6 (`merge_items`).
- A device without the positions named (MONO or AUX-only, where the design falls back to FL/FR and PipeWire folds them; or a distance for a channel the device lacks): no compensation from them; pinned in Task 2 (`only_positions_the_device_has_count`).
- Distances set while the device is in headphones or pass-through mode, `levels` without `distances`, a device without an LFE channel: pinned in Task 2 (`compensation_only_in_speakers_mode`, `levels_alone_add_no_delay`, `folded_lfe_follows_its_speakers`).

---

### Task 1: Settings `distances` and `levels`

**Files:**
- Modify: `matrix-plugin/src/config.rs` (module docstring, `Config`, `Config::from_text`, tests)

**Interfaces:**
- Produces: `Config::distances: [Option<f64>; N_POS]` (metres), `Config::levels: [f64; N_POS]` (dB, default 0.0), `pub const MIN_DISTANCE_M: f64 = 0.2`, `pub const MIN_LEVEL_DB: f64 = -20.0`. Both fields are part of `design_key` automatically (it clones `Config`).

- [ ] **Step 1: Write the failing tests** in `config.rs` `mod tests`:

```rust
#[test]
fn distances_and_levels_from_the_device_section() {
    let s = "[device \"alsa_output.x\"]\ndistances = FL:2.4, FR:2.6, LFE:3.1\nlevels = SL:-3, FL:-1.5\n";
    let c = Config::from_text(ACTIVE, s);
    assert_eq!(c.distances[0], Some(2.4));
    assert_eq!(c.distances[1], Some(2.6));
    assert_eq!(c.distances[position_index("LFE").unwrap()], Some(3.1));
    assert_eq!(c.distances[position_index("FC").unwrap()], None);
    assert_eq!(c.levels[0], -1.5);
    assert_eq!(c.levels[position_index("SL").unwrap()], -3.0);
    assert_eq!(c.levels[1], 0.0);
    assert!(c.warnings.is_empty(), "{:?}", c.warnings);
}

#[test]
fn distances_and_levels_ignored_in_global() {
    let c = Config::from_text(ACTIVE, "[global]\ndistances = FL:2\nlevels = FL:-2\n");
    assert_eq!(c.distances[0], None);
    assert_eq!(c.levels[0], 0.0);
    assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
}

#[test]
fn out_of_range_items_are_ignored_with_a_warning() {
    let s = "[device \"alsa_output.x\"]\ndistances = FL:0.1, FR:x, FC:3\nlevels = FL:1, FR:-21, FC:-20\n";
    let c = Config::from_text(ACTIVE, s);
    assert_eq!((c.distances[0], c.distances[1], c.distances[2]), (None, None, Some(3.0)));
    assert_eq!((c.levels[0], c.levels[1], c.levels[2]), (0.0, 0.0, -20.0));
    assert_eq!(c.warnings.len(), 4, "{:?}", c.warnings);
}

#[test]
fn non_finite_values_are_ignored_with_a_warning() {
    // `inf`, `nan` and an overflowing number all parse as f64.
    let s = "[device \"alsa_output.x\"]\ndistances = FL:inf, FR:nan, FC:1e999, SL:2\nlevels = FL:nan, FR:-inf, FC:-3\n";
    let c = Config::from_text(ACTIVE, s);
    assert_eq!((c.distances[0], c.distances[1], c.distances[2]), (None, None, None));
    assert_eq!(c.distances[position_index("SL").unwrap()], Some(2.0));
    assert_eq!((c.levels[0], c.levels[1], c.levels[2]), (0.0, 0.0, -3.0));
    assert_eq!(c.warnings.len(), 5, "{:?}", c.warnings);
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd matrix-plugin && cargo test config::tests`
Expected: compile error (no field `distances`).

- [ ] **Step 3: Implement.** Add the fields and constants; defaults `[None; N_POS]` and `[0.0; N_POS]`. Parse in the existing two-pass loop with the same `NAME:VALUE` item syntax as `angles`: in pass 0 (`[global]`) push the warning `"distances: only in a device section"` / `"levels: only in a device section"` and ignore; in pass 1 set each item whose value is finite and in range, and for any other item (unknown name, unreadable, not finite, out of range) push a warning naming the item and leave the speaker unset / 0 dB. Add both keys to the module docstring's key list.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd matrix-plugin && cargo test config::tests`
Expected: all pass.

---

### Task 2: Compensation in speakers-mode designs, limits, status

**Files:**
- Modify: `matrix-plugin/src/design.rs` (`Design`, `compute`, `speakers_mode`, `headphones`, `stand_in`, new items, tests)
- Modify: `matrix-plugin/src/worker.rs` (`write_status`)

**Interfaces:**
- Consumes: `Config::distances`, `Config::levels`, `MIN_*` (Task 1).
- Produces:
  - `pub struct Compensation { pub delay: [u32; N_POS], pub gain: [f64; N_POS] }` with `pub fn none() -> Compensation` (delays 0, gains 1.0), `pub fn max_delay(&self) -> u32`, `pub fn is_none(&self) -> bool`.
  - `pub fn compensation(cfg: &Config, rate: u32) -> Compensation`: over the positions the device has (the bits of `cfg.positions`: its speakers and its LFE outputs); every other output keeps delay 0 and gain 1.0. A device without any known position (MONO, AUX only: `speakers()` then falls back to FL/FR, which PipeWire folds down) gets `Compensation::none()`.
  - `pub comp: Compensation` on `Design` (`Compensation::none()` for every non-speakers design and for speakers designs with nothing set).
  - `pub(crate) fn check_direct_limit(gain_delay: usize, comp: &Compensation) -> Result<(), String>`: `Err` unless `gain_delay + comp.max_delay() as usize + engine::MAX_N <= engine::RING`.
  - Status line `speaker_correction=<NAME>:<+ms with 2 decimals>ms:<dB with 1 decimal>dB,...` for outputs whose delay is non-zero or gain is not 1.0 (absent when none).

- [ ] **Step 1: Write the failing tests** in `design.rs` `mod tests`. They run in debug builds: the 7.1.4 layout with `target = 7.1.4` needs no virtual speakers, and a stereo speakers design without cached HRTF tables is the stand-in (both need no tables).

```rust
const ATMOS: &str = "FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR";

fn with(positions: &str, global: &str, device: &str) -> Config {
    Config::from_text(
        &format!("[spatial-audio-active]\ndevice=dev\npositions={positions}\ntype=speakers\n"),
        &format!("[global]\n{global}\n[device \"dev\"]\n{device}\n"),
    )
}

fn spk(device: &str) -> Config {
    with(ATMOS, "mode = speakers\ntarget = 7.1.4", device)
}

#[test]
fn compensation_follows_the_formula() {
    let c = spk("distances = FL:2, FR:3\nlevels = FR:-6");
    let k = compensation(&c, 48000);
    assert_eq!(k.delay[0], ((1.0 / 343.0) * 48000.0f64).round() as u32); // 140
    assert_eq!(k.delay[1], 0);
    assert!((k.gain[0] - 2.0 / 3.0).abs() < 1e-12);
    assert!((k.gain[1] - 10f64.powf(-6.0 / 20.0)).abs() < 1e-12);
    let fc = position_index("FC").unwrap();
    assert_eq!((k.delay[fc], k.gain[fc]), (0, 1.0)); // unset: as if at d_max
}

#[test]
fn only_positions_the_device_has_count() {
    // FLW is not in the layout: it neither sets d_max nor gets a correction.
    let a = compensation(&spk("distances = FLW:9, FL:2, FR:3\nlevels = FLW:-5"), 48000);
    let b = compensation(&spk("distances = FL:2, FR:3"), 48000);
    assert_eq!((a.delay, a.gain), (b.delay, b.gain));
    // No known position at all: the FL/FR pair the design falls back to gets none.
    let mono = with("MONO", "mode = speakers", "distances = FL:1, FR:3\nlevels = FL:-3");
    assert!(compensation(&mono, 48000).is_none());
    assert!(get(Kind::Master, &mono, 48000, false).unwrap().comp.is_none());
}

#[test]
fn equal_or_single_distance_changes_nothing() {
    for s in ["", "distances = FL:2.5, FR:2.5, FC:2.5", "distances = SL:1.7"] {
        let d = get(Kind::Master, &spk(s), 48000, false).unwrap();
        let base = get(Kind::Master, &spk(""), 48000, false).unwrap();
        assert!(d.comp.is_none(), "{s}");
        assert_eq!((&d.gains, d.latency, d.gain_delay), (&base.gains, base.latency, base.gain_delay), "{s}");
    }
}

#[test]
fn compensation_scales_rows_and_adds_latency() {
    let d = get(Kind::Decoder, &spk("distances = FL:2, FR:3"), 48000, false).unwrap();
    let base = get(Kind::Decoder, &spk(""), 48000, false).unwrap();
    let n = Kind::Decoder.n_in();
    for i in 0..n {
        assert_eq!(d.gains[i], (base.gains[i] as f64 * 2.0 / 3.0) as f32);
        assert_eq!(d.gains[n + i], base.gains[n + i]);
        // The beds' headroom sees the corrected outputs: FL's energy falls by (2/3)^2.
        assert!((d.energy[i] - base.energy[i] * 4.0 / 9.0).abs() <= 1e-5 * base.energy[i]);
        assert_eq!(d.energy[n + i], base.energy[n + i]);
    }
    assert_eq!(d.latency, base.latency + 140);
}

#[test]
fn compensation_only_in_speakers_mode() {
    for mode in ["passthrough", "headphones"] {
        let c = with("FL,FR", &format!("mode = {mode}"), "distances = FL:1, FR:3");
        let d = get(Kind::Master, &c, 48000, false).unwrap();
        assert!(d.comp.is_none(), "{mode}");
    }
}

#[test]
fn levels_alone_add_no_delay() {
    let d = get(Kind::Master, &spk("levels = FL:-3"), 48000, false).unwrap();
    assert_eq!((d.comp.max_delay(), d.gain_delay, d.latency), (0, 0, 0));
    assert!((d.comp.gain[0] - 10f64.powf(-3.0 / 20.0)).abs() < 1e-12);
}

#[test]
fn folded_lfe_follows_its_speakers() {
    // A device without LFE: LFE folds into FL/FR at -6 dB each; FL's row is scaled by FL's gain.
    let c = with("FL,FR,FC,SL,SR,RL,RR,TFL,TFR,TRL,TRR", "mode = speakers\ntarget = 7.1.4", "distances = FL:2, FR:3");
    let d = get(Kind::Master, &c, 48000, false).unwrap();
    let lfe = position_index("LFE").unwrap();
    assert_eq!(d.gains[lfe], (0.5f64 * 2.0 / 3.0) as f32);       // FL row
    assert_eq!(d.gains[N_POS + lfe], 0.5f32);                     // FR row
}

#[test]
fn oversized_spread_is_an_error() {
    let k = Compensation { delay: { let mut d = [0; N_POS]; d[0] = (engine::RING - engine::MAX_N) as u32; d }, gain: [1.0; N_POS] };
    assert!(check_direct_limit(0, &k).is_ok());
    assert!(check_direct_limit(1, &k).is_err());
}

#[test]
fn direct_sound_never_reads_past_the_history() {
    // Regression for the pre-existing overread: speakers mode with virtual speakers (stereo; the
    // stand-in without cached tables) at 88.2-192 kHz, latency_ms at its maximum.
    for rate in [88200u32, 96000, 176400, 192000] {
        let max_ms = (engine::RING - engine::MAX_N) as f64 * 1000.0 / rate as f64;
        let c = with("FL,FR", &format!("mode = speakers\nlatency_ms = {max_ms}"), "");
        match get(Kind::Master, &c, rate, false) {
            Ok(d) => assert!(d.gain_delay + d.comp.max_delay() as usize + engine::MAX_N <= engine::RING, "{rate}"),
            Err(_) => {}
        }
    }
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd matrix-plugin && cargo test design::tests`
Expected: compile errors (`compensation`, `Design::comp` undefined).

- [ ] **Step 3: Implement.**
  - `compensation`: `d_max` = largest distance set among the positions the device has; those without a distance use `d_max`; if none has a distance, delays stay 0 and only levels apply.
  - `speakers_mode` and its branches (no virtual speakers, `test_virtual_out` (real outputs only), stand-in, full): compute `comp`; scale each real output's row of `gains` by `comp.gain[o]` (rounded to f32 from the f64 product, as in the test) **before** `path_energy` in every branch; for the full design scale each `Pair`'s taps by `comp.gain[pair.output]`, **then** call `path_energy` (relative alignment of gain path and filters is unchanged by the delay, so energy is computed before the zeros), **then** prepend `comp.delay[pair.output]` zeros to each pair's taps, **then** `with_latency`. `best_block` keeps getting the unpadded filter length (`taps + d`, as today). `latency` adds `comp.max_delay()`. Call `check_direct_limit(gain_delay, &comp)?` in every branch (the stand-in too). If `comp.is_none()`, every branch produces exactly today's design.
  - `rendering` appends `"; distance compensation up to {ms:.2} ms"` when `max_delay() > 0`, `"; level trims"` when only gains differ.
  - `write_status`: the `speaker_correction=` line (format above).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cd matrix-plugin && cargo test design::tests && cargo test`
Expected: all pass (existing tests unchanged).

---

### Task 3: Engine stores and multiplies only non-zero partitions

**Files:**
- Modify: `matrix-plugin/src/engine.rs` (`Level`, `Fir::new`, `compute_pre`, `block_output`, `job_unit`, tests)

**Interfaces:**
- Produces (internal to `engine.rs`): per `Level`, per pair `p`: `first[p]` (first partition with a non-zero tap), `count[p]` (partitions from `first[p]` to the last non-zero one; 0 for an all-zero filter), `off[p]` (offset of its packed spectra in `hre` / `him`). `parts` = max over pairs of `first + count`, **at least 1** (it stays the basis of the lanes' ring length, `parts - 1`). Test-only `fn spectra_floats(&self) -> usize` on `Fir` (sum of `hre.len()` over levels).
- Behaviour:
  - Every multiply-add loop over older partitions (`compute_pre`, `job_unit`) runs `j in first[p].max(1)..first[p] + count[p]` with spectra at `off[p] + (j - first[p]) * bins`; the partition-0 term (`block_output`, `job_unit`) only when `first[p] == 0 && count[p] > 0`.
  - **Unchanged, on purpose:** `backfill`, `Lane::has`, `Lane::reset`, `push_cur`, `follow_small` and the slot asserts. A lane keeps the last `parts - 1` windows of every input and preparation fills all of them. A filter with leading zeros reads windows that are still younger than its first partition when the design takes over, so a slot skipped at preparation is missing a few blocks later (checked on today's engine by leaving such slots out: `lane slot missing at block start` in a debug build, an error of 1.18 against direct convolution in a release build). Preparation of a design with leading zeros therefore takes more calls (in proportion to zeros + filter length); the work per call stays within `PREP_RATE`.
  - Zero latency: block sizes start at the small lane's (the largest power of two `<= small_b`, clamped to `MIN_B..=top`), not at `MIN_B`: smaller ones were never used (`level_for` never returns below the small lane). `Fir::small` is then 0.

- [ ] **Step 1: Write the failing tests** in `engine.rs` `mod tests`, using the existing `setup`, `fir_of`, `Run`, `run`, `direct`, `check` helpers:

```rust
fn pad(pairs: &Pairs, out: usize, zeros: usize) -> Pairs {
    pairs.iter().map(|(i, o, h)| {
        let mut t = if *o == out { vec![0.0f32; zeros] } else { Vec::new() };
        t.extend_from_slice(h);
        (*i, *o, t)
    }).collect()
}

#[test]
fn leading_zero_filters_match_direct_convolution() {
    let calls: Vec<usize> = [1024, 1024, 512, 512, 1000, 37, 1, 2048, 2048, 64, 64, 64, 256, 256, 1024, 777, 1024, 1024, 1024].into();
    let total: usize = calls.iter().sum();
    let (pairs, x) = setup(5, 4, 3, 700, total);
    let pairs = pad(&pairs, 0, 1500);
    for (timing, start, prepare) in [(Timing::ZeroLatency, 0, false), (Timing::ZeroLatency, 4000, true), (Timing::Fixed(256), 0, false), (Timing::Fixed(256), 4000, true)] {
        let got = run(&pairs, timing, 1024, 128, &calls, &x, 3, start, prepare);
        let delay = if let Timing::Fixed(b) = timing { 2 * b } else { 0 };
        let want = direct(&pairs, &x, 3, total, delay);
        check(&got.y, &want, got.from.unwrap(), &format!("{timing:?} from {start}"));
    }
}

#[test]
fn padded_pairs_store_only_nonzero_partitions() {
    let (pairs, _) = setup(6, 3, 2, 700, 1);
    let padded = pad(&pairs, 0, 4096); // a multiple of every block size up to MAX_B
    assert_eq!(fir_of(&padded, Timing::ZeroLatency, 1024, 128).spectra_floats(), fir_of(&pairs, Timing::ZeroLatency, 1024, 128).spectra_floats());
    // No spectra for block sizes below the small lane's (32 and 64 here).
    assert!(fir_of(&pairs, Timing::ZeroLatency, 1024, 128).spectra_floats() < fir_of(&pairs, Timing::ZeroLatency, 1024, 32).spectra_floats());
}

#[test]
fn all_zero_filter_is_silent() {
    let calls = vec![128usize; 40];
    let total: usize = calls.iter().sum();
    let (_, x) = setup(3, 2, 1, 1, total);
    for pairs in [vec![(0usize, 0usize, vec![0.0f32; 300])], vec![(0, 0, vec![0.0; 300]), (1, 1, vec![0.5, 0.25])]] {
        for timing in [Timing::ZeroLatency, Timing::Fixed(64)] {
            let got = run(&pairs, timing, 1024, 128, &calls, &x, 2, 0, false);
            let delay = if let Timing::Fixed(b) = timing { 2 * b } else { 0 };
            check(&got.y, &direct(&pairs, &x, 2, total, delay), 0, "all-zero filter");
        }
    }
}

/// A filter with leading zeros reads older windows: preparation must fill every
/// slot back to them (exact from the takeover on, long after it), which takes
/// more calls but no more work in any one call.
#[test]
fn preparation_with_leading_zeros_is_bounded_per_call() {
    let calls = vec![128usize; 400];
    let total: usize = calls.iter().sum();
    let (_, x) = setup(7, 2, 1, 1, total); // input 1 carries signal throughout
    let pairs: Pairs = vec![(1, 0, vec![0.1; 600]), (1, 1, vec![0.1; 600])];
    let prep = |p: &Pairs| -> (usize, f32) {
        let r = run(p, Timing::ZeroLatency, 1024, 128, &calls, &x, 2, 6400, true);
        check(&r.y, &direct(p, &x, 2, total, 0), r.from.unwrap(), "prepared with leading zeros");
        // `work` has one (call length, that call's work) entry per call from 6400; the calls before `from` prepared.
        let n = (r.from.unwrap() - 6400) / 128;
        (n, r.work.iter().take(n).map(|(_, w)| *w).fold(0.0, f32::max))
    };
    let ((n_plain, max_plain), (n_padded, max_padded)) = (prep(&pairs), prep(&pad(&pairs, 1, 3000)));
    assert!(max_padded <= 1.05 * max_plain, "a preparation call's work: {max_padded} vs {max_plain}");
    assert!(n_padded > n_plain, "preparation calls: {n_padded} vs {n_plain}");
}
```

- [ ] **Step 2: Run them to verify they fail**

Run: `cd matrix-plugin && cargo test -- engine::tests::leading_zero engine::tests::padded engine::tests::all_zero engine::tests::preparation_with` (several filters go after `--`)
Expected: `spectra_floats` missing (compile error); after adding it over today's storage, `padded_pairs_store_only_nonzero_partitions` fails (the other three pass on today's engine and guard the change).

- [ ] **Step 3: Implement** the per-pair ranges in `Fir::new` (skip all-zero partitions at the front and back of each pair; pack the spectra; `parts.max(1)`), the block sizes from the small lane's, and switch the four multiply-add loops to the ranges.

- [ ] **Step 4: Run the engine tests, then all tests**

Run: `cd matrix-plugin && cargo test engine:: && RUSTFLAGS="-C target-cpu=native" cargo test --release engine::`
Expected: all pass, including the existing exactness, bounded-work and silence tests.

---

### Task 4: Direct sound read once per delay group

**Files:**
- Modify: `matrix-plugin/src/kernel.rs` (`Plan::rebuild_within`, test)
- Modify: `matrix-plugin/src/engine.rs` (`History::span`, `History::base`, test)
- Modify: `matrix-plugin/src/worker.rs` (`DelayGroup`, `RenderSet` fields, `RenderSet::boxed`, test)
- Modify: `matrix-plugin/src/lib.rs` (`render_set`, `RENDER_SET`, `set_fn`, history need)
- Test: `tests/check_plugin.py` (`distance_check()`)

**Interfaces:**
- Consumes: `Design::comp` (Task 2).
- Produces:
  - `Plan::rebuild_within(&mut self, gains: &[f32], n_in: usize, active_in: u64, wanted_out: u64)`: as `rebuild`, but `dead_out` lists only outputs in `wanted_out` without terms.
  - `History::span(&self, back: usize, len: usize) -> Option<usize>`: the ring index where the `len` samples ending `back` samples before now start, the same for every channel; `None` when they reach back before the valid samples (`back + len > filled`). The window may cross the ring's end (index + `len` > `RING`). `History::base(&self, c: usize) -> *const f32`: the start of channel `c`'s ring.
  - `pub struct DelayGroup { pub delay: usize, pub skew: usize, pub outs: u64, pub inputs: u64, pub plan: Plan, pub plan_key: Option<u64> }`: `delay` = `design.gain_delay + comp.delay[o]` of its outputs; `skew` = `(largest group delay - delay) / TILE`; `inputs`: inputs with a non-zero gain to `outs`; `plan` with capacity for `outs` only.
  - On `RenderSet`, from the distinct values of `design.gain_delay + comp.delay[o]` over the outputs in `design.live`:
    - `delay: usize`: that value when there is exactly one (0 when undelayed), else 0;
    - `max_delay: usize`: the largest;
    - `groups: Vec<DelayGroup>`: one per value, most delayed first, when there are two or more; else empty;
    - `idle_out: Vec<u8>`: the outputs not in `design.live`.
  - `render_set::<const N_IN: usize, const DELAY: u8, const FILT: u8>` with `DELAY_NONE = 0`, `DELAY_UNIFORM = 1` (today's `DELAYED = true`, reading at `c.after + set.delay`), `DELAY_GROUPED = 2`; `RENDER_SET: [[[SetFn; 3]; 3]; 2]`; `fn set_fn(n_in: usize, set: &RenderSet) -> SetFn` picks `DELAY_GROUPED` when `groups` is not empty, else `DELAY_UNIFORM` when `set.delay > 0`, else `DELAY_NONE`. A design whose compensation leaves every live output with one delay (all speakers equidistant and only the subwoofer nearer or farther on the scene's sinks) therefore runs today's code.
  - `fn needs_history(set: &RenderSet) -> bool { set.design.fir.is_some() || set.max_delay > 0 }`, used in the three `need_hist` lines of `run()`.
- `DELAY_GROUPED` body. Tiles are rendered in input-time order: in round `r` every group renders its tile `r - skew`, so all tiles of a round read the same band of at most two tiles of input history (shared in cache when the groups' windows overlap; when they don't, the order degenerates to group after group). The tile kernels (`c.tile`, `kernel::part`) are unchanged: they already take separate input and output offsets.

```text
n_t = ceil(len / TILE);  base[i] = c.hist.base(i);  row[i] = c.delayed + i * CHUNK
clear every idle_out for len samples
for g in groups:                                   # most delayed first
    back = c.after + g.delay
    act  = the inputs i of g.inputs with !c.hist.is_zero(i, back, len)
    if g.plan_key != Some(act): g.plan.rebuild_within(gains, N_IN, act, g.outs); g.plan_key = Some(act)
    kernel::clear_dead(c.outs, &g.plan, len)
    start[g] = NONE
    if act == 0: continue
    match c.hist.span(back, len):
        Some(s) -> start[g] = s                    # read in place, in the rounds below
        None    -> copy_window(i, back, row[i][..len]) for i in act     # reaches before the valid samples:
                   render(c.tile, &g.plan, row, c.outs, len)            # the whole chunk now, from the copies
for r in 0 .. n_t + groups.last().skew:            # rounds in which no group has a tile are skipped
    for g in groups while g.skew <= r:
        k = r - g.skew
        if start[g] == NONE or k >= n_t: continue
        tl  = min(TILE, len - k * TILE)
        idx = (start[g] + k * TILE) & (RING - 1)
        if idx + tl <= RING: (ins, io) = (base, idx)
        else:                                      # the one tile that crosses the ring's end
            copy_window(i, c.after + g.delay + len - k * TILE - tl, row[i][..tl]) for i in g's active inputs
            (ins, io) = (row, 0)
        if tl == TILE: (c.tile)(ins, io, c.outs, k * TILE, &g.plan)
        else:          kernel::part(ins, io, c.outs, k * TILE, &g.plan, tl)
```

- [ ] **Step 1: Write the failing tests.** In `kernel.rs`:

```rust
#[test]
fn rebuild_within_lists_dead_only_inside_wanted() {
    // gains 3 outputs x 2 inputs: output 0 has terms, outputs 1 and 2 none.
    let mut p = Plan::with_capacity(2, 3);
    p.rebuild_within(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 0b11, 0b011);
    assert_eq!(p.live_out, [0]);
    assert_eq!(p.dead_out, [1]);
}
```

In `engine.rs` `mod tests`:

```rust
#[test]
fn span_is_the_window_start_unless_it_reaches_stale_samples() {
    let mut h = History::new(1);
    h.restart();
    let x: Vec<f32> = (0..8192).map(|k| k as f32).collect();
    unsafe { h.push(&[x.as_ptr()], 1, 5000) };
    assert_eq!(h.span(0, 5001), None);
    let s = h.span(10, 64).unwrap();
    assert_eq!(unsafe { *h.base(0).add(s) }, x[5000 - 10 - 64]);
    // A full lap later the window ending 4956 samples back starts 20 before the ring's end.
    for _ in 0..4 {
        unsafe { h.push(&[x.as_ptr()], 1, 8192) };
    }
    assert_eq!(h.span(4956, 64), Some(RING - 20));
}
```

In `worker.rs` (new `mod tests`):

```rust
fn set(kind: Kind, device: &str) -> Box<RenderSet> {
    let cfg = Config::from_text(
        "[spatial-audio-active]\ndevice=dev\npositions=FL,FR,FC,LFE,SL,SR,RL,RR,TFL,TFR,TRL,TRR\ntype=speakers\n",
        &format!("[global]\nmode = speakers\ntarget = 7.1.4\n[device \"dev\"]\n{device}\n"),
    );
    let d = design::get(kind, &cfg, 48000, false).unwrap();
    unsafe { Box::from_raw(RenderSet::boxed(d, 1, kind.n_in())) }
}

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
```

In `tests/check_plugin.py`, `distance_check()` (called after the speakers-mode `compare` loop; extend `configure` with a `device=()` parameter that writes a `[device "check"]` section). For `master` and `master_decoder`, layout 7.1 with `test_virtual_out = 1`, distances `FL:1.5, FR:2.25, FC:3, SL:2, SR:2.75, RL:3, RR:2.5, LFE:3` (six distinct delays: 210, 105, 0, 140, 35, 0, 70, 0 samples) and `levels = RR:-4`:
  - Impulses: feed each input an impulse (as `impulse_response`, recording all 35 outputs; calls of 256 and of `[37, 1000, 1, 64]` samples) and assert that every output's response equals the gain measured without distances, times `(d_o / 3) × 10^(level_o / 20)`, at sample `round((3 - d_o) / 343 × 48000)` and zero elsewhere (tolerance 2e-7); the latency port says 210; with all distances equal, outputs are bit-identical to no setting.
  - The long run (through the ring's end): 36000 samples of independent noise (amplitude 0.1) on FL, FR, FC, SL (`master`) or ACN 0-3 (`master_decoder`) in calls cycling `[8192, 1000, 37, 1024, 256, 1]`. `master`: the FL, FR, FC and SL outputs equal `f32(f32(d_o / 3) × x_o[t - delay_o])` exactly for every `t >= delay_o`. `master_decoder`: every speaker output equals the sum over the four inputs of the gain measured in the impulse step times `x_i[t - delay_o]` within 2e-6.
  - `master_objects`: one still object; each output's response with the distances equals its response without them, `delay_o` samples later and scaled by the same factor (tolerance 2e-7).

- [ ] **Step 2: Run them to verify they fail**

Run: `cd matrix-plugin && cargo test -- kernel:: engine::tests::span worker::` (compile errors), then build (`RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=<scratch>/target-portable cargo build --release`) and `python3 -I tests/check_plugin.py <scratch>/target-portable/release/libmaster_ambisonics.so`
Expected: `distance_check` fails (responses undelayed).

- [ ] **Step 3: Implement** as in the Interfaces block.

- [ ] **Step 4: Run to verify they pass**

Run: `cd matrix-plugin && cargo test`, then rebuild both kernels (portable, and `--features intrinsics` into `<scratch>/target-intrinsics`) and run `check_plugin.py` on each.
Expected: all pass, including every existing check (bit-identity with nothing set).

---

### Task 5: History wait before a compensated design crossfades in

**Files:**
- Modify: `matrix-plugin/src/engine.rs` (`History::filled() -> usize`, public getter)
- Modify: `matrix-plugin/src/worker.rs` (`RenderSet::boxed`: `ready: fir.is_none() && max_delay == design.gain_delay`)
- Modify: `matrix-plugin/src/lib.rs` (`prepare_one`)
- Test: `tests/check_plugin.py` (`history_wait_check()`)

**Interfaces:**
- Consumes: `RenderSet::max_delay`, `needs_history` (Task 4).
- Produces: `prepare_one` sets `ready` only when the engine is ready **and**, if `set.max_delay > set.design.gain_delay` (a live output has a compensation delay), `hist.filled() >= after + len + set.max_delay`. Designs without compensation behave exactly as today.

- [ ] **Step 1: Write the failing test** `history_wait_check()` in `check_plugin.py`. `master`, layout 7.1.4 with `mode = speakers` and `target = 7.1.4` (no virtual speakers, so no history); noise (amplitude 0.1) on the FL input only, in 256-sample calls, recording input `x` and the FL output `y`. After 40 calls configure `distances = FL:1, FR:3` (FL: 280 samples late, gain `g = f32(1/3)`) and set the `Serial` port; `swapped_at` = the start of the call in which `Applied` first shows the new serial; go on for 2048 samples after it. Assert for every `t >= swapped_at`, with `w = min((t - swapped_at) / 960, 1)`:

```python
want = (1.0 - w) * x[t] + w * g * x[t - 280]
assert abs(y[t] - want) < 1e-5
```

(A zero-run test cannot see this: during the 20 ms crossfade the old design's FL signal hides a silent new one.)

- [ ] **Step 2: Run to verify it fails** (rebuild the portable `.so`, run `check_plugin.py`)
Expected: off by about `w × g × |x|` (1e-3 and more) over the first samples of the crossfade: the new design read history that did not exist yet.

- [ ] **Step 3: Implement** as in the Interfaces block.

- [ ] **Step 4: Run to verify it passes**: `cargo test`, then `check_plugin.py` on the portable build.
Expected: all pass.

---

### Task 6: `spatial-audio distance` and `spatial-audio level`

**Files:**
- Modify: `bin/spatial-audio` (usage docstring, `cmd_distance`, `cmd_level`, `parse_items`, `merge_items`, `device_items`, `plugin_errors`, `settle`, `cmd_status`, `main`)
- Create: `tests/check_cli.py`

**Interfaces:**
- Produces:
  - `parse_items(args: list[str], what: str, lo: float, hi: float) -> list[tuple[str, float]]`: `NAME:VALUE` items (names via `position_list`), exits with an error for an unreadable, non-finite or out-of-range value (`distance`: `lo = 0.2`, `hi = inf`; `level`: `lo = -20`, `hi = 0`).
  - `merge_items(old: str, new: list[tuple[str, float]], lo: float, hi: float) -> tuple[str, list[str]]`: keeps `old`'s valid items not named in `new`, sets the named ones, returns the comma list in position order (`POSITIONS`), values formatted `%g`, and the items of `old` it dropped because they are not valid (unknown name, unreadable, non-finite or out-of-range value), as written.
  - `device_items(device: str, key: str) -> str`: the value in the device's own section, `""` if it has none. Never the `[global]` value (`setting()` falls back to it; the plugin ignores these keys there).
  - `plugin_errors(statuses: list[tuple[str, dict]]) -> list[str]`: `"<label>: <error>"` for every status with an `error` key.
  - `settle()`: once the running plugins show the new serial, re-activates as today, then prints `plugin_errors(...)` of those plugins to stderr and exits with status 1 if there are any. This covers every command that applies a change (`mode`, `latency`, `hrtf`, `angles`, `virtual`, `target`, `distance`, `level`).
  - `cmd_distance(args)`, `cmd_level(args)`: `--global` refused (`sys.exit`, before anything is written); default device: the active one; no value: print `device_items(...)` (`standard` if empty); `standard`: write an empty value; otherwise write the list from `merge_items(device_items(...), parse_items(...), lo, hi)` and print one line per dropped item (`dropped unreadable item <item>`); then `apply_change()`.
  - `cmd_status` prints `  correction: <speaker_correction>` when the status file has it.

- [ ] **Step 1: Write the failing test** `tests/check_cli.py`. It sets `SPATIAL_AUDIO_SETTINGS`, `SPATIAL_AUDIO_CONFIG` and `XDG_RUNTIME_DIR` to files in a fresh temporary directory **before** loading `bin/spatial-audio` (loaded as `tests/check_recording.py` does, with `importlib.machinery.SourceFileLoader`), and touches no PipeWire. `expect_exit(f)` asserts that `f()` raises `SystemExit` with a non-zero code.

```python
DIST = (0.2, math.inf)
assert m.merge_items("FL:2, FR:3", [("SL", 1.8)], *DIST) == ("FL:2, FR:3, SL:1.8", [])
assert m.merge_items("FL:2, FR:3", [("FR", 2.5)], *DIST) == ("FL:2, FR:2.5", [])
assert m.merge_items("FL:x, bogus, FR:0.1, SL:2", [("FL", 2)], *DIST) == ("FL:2, SL:2", ["FL:x", "bogus", "FR:0.1"])
assert m.parse_items(["fl:2,FR:3.5"], "distance", *DIST) == [("FL", 2.0), ("FR", 3.5)]
for bad in (["FL:0.1"], ["FL:x"], ["FL"], ["FL:inf"], ["FL:nan"], ["XX:2"]):
    expect_exit(lambda: m.parse_items(bad, "distance", *DIST))
for bad in (["FL:1"], ["FL:-21"], ["FL:nan"]):
    expect_exit(lambda: m.parse_items(bad, "level", -20, 0))
expect_exit(lambda: m.cmd_distance(["FL:2", "--global"]))
expect_exit(lambda: m.cmd_level(["FL:-2", "--global"]))
assert not os.path.exists(m.SETTINGS)                      # refused before anything was written
with open(m.SETTINGS, "w") as f:
    f.write('[global]\ndistances = FC:9\n\n[device "dev"]\ndistances = FL:2\n')
assert m.device_items("dev", "distances") == "FL:2"
assert m.device_items("other", "distances") == ""        # not the [global] value
assert m.plugin_errors([("master", {"serial": "5", "error": "filter too long"}),
                        ("master_decoder", {"serial": "5"})]) == ["master: filter too long"]
print("cli: merge, parse, ranges, non-finite values, --global refused, device-only lists, plugin errors")
```

- [ ] **Step 2: Run to verify it fails**

Run: `python3 -I tests/check_cli.py`
Expected: `AttributeError: ... merge_items`.

- [ ] **Step 3: Implement** as in the Interfaces block; add both commands to `main`'s table and the usage text (which also says that a command exits with status 1 when a plugin rejects the change).

- [ ] **Step 4: Run to verify it passes**

Run: `python3 -I tests/check_cli.py`
Expected: prints the summary line.

---

### Task 7: Crosstalk path, limits, allocations and cost

**Files:**
- Modify: `tests/check_plugin.py` (`ctc_distance_check()`, `limit_check()`, `--bench` additions)
- Modify: `matrix-plugin/tests/no_alloc.rs` (`write_settings` variants, `exercise`)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Write the checks.**
  - `ctc_distance_check()` (inside `if os.path.exists(KEMAR)`): `master` on stereo, speakers mode (virtual speakers); impulse responses of FL, SL and TFL inputs without distances, then with `distances = FL:2, FR:3` and `levels = FR:-2`: FL output = the old FL output delayed `round(1 / 343 × 48000)` samples and scaled by 2/3; FR output = old FR × 10^(-2/20) undelayed (relative tolerance 1e-5); latency port = old + 140. Repeat for `master_decoder` with the ACN 0 input.
  - Swap check, in `ctc_distance_check()`: three `master` runs on stereo (speakers mode, virtual speakers) over the same 1.5 s of noise (amplitude 0.1) on FL and SL in 256-sample calls, one instance after the other: `old` with `distances = FL:2, FR:3` throughout; `new` with `FL:3, FR:2` throughout; `swap` starting as `old` and reconfigured to `new` after 0.5 s (`swapped_at` = the start of the call in which `Applied` shows the new serial). For FL and FR, with `w = min(max((t - swapped_at) / 960, 0), 1)`: `|swap[t] - ((1 - w) × old[t] + w × new[t])| < 2e-5` for every `t`. (This sees a dropout, a wrong delay and a late tail alike; a zero-run test sees none of them.)
  - `limit_check()`: `master` at 192 kHz on stereo, speakers mode, first a valid configuration, then distances `FL:0.2, FR:30` (with virtual speakers 29.8 m exceeds 28.7 m): the status file has `error=`, `Applied` keeps the previous serial and output continues (non-zero under noise).
  - `no_alloc.rs`: variants `8 =>` speakers without virtual speakers on any layout (`mode = speakers\nvirtual = none\n` plus `[device "test"]\ndistances = FL:1.5, FR:3, FC:2\nlevels = SL:-3\n`: the grouped gain path) and `9 if kemar =>` speakers with virtual speakers, `latency_ms = 3` and the same device section. In `exercise`: `write_settings(&dir, k % 10)` and the layout `LAYOUTS[(k + k / 10) % LAYOUTS.len()]` over the same `4 * LAYOUTS.len()` iterations (with 10 variants and 5 layouts, `k % 10` and `k % 5` would pair each variant with one layout only, variant 8 with MONO, where nothing is compensated).
  - `--bench`: (a) `master_decoder` and `master_objects` in speakers mode on 7.1 (`target = 7.1`, no virtual speakers) with 1, 2, 4 and 7 distinct delays, 64 busy inputs, at 48 kHz (1024-sample calls) and 192 kHz (128-sample calls); (b) calls from a serial bump to `Applied` at 192 kHz in 128-sample calls, stereo with virtual speakers, with and without distances.

- [ ] **Step 2: Run** (both kernels built as in Task 4)

Run: `cd matrix-plugin && RUSTFLAGS="-C target-cpu=native" cargo test --release`, then `python3 -I tests/check_plugin.py <so>` for each build, then `taskset -c 2 python3 -I tests/check_plugin.py <portable so> --bench` and the same with `taskset -c 12`.
Expected: all checks pass; record the benchmark numbers (P-core and E-core) for Task 8. For orientation, the audit's micro-benchmark of the gain kernel alone (64 inputs to 7 outputs, 7 distinct delays, P-core / E-core, µs per call): 48 kHz in 1024-sample calls 13.2 / 23.1 against 9.4 / 16.9 with one delay; 192 kHz in 128-sample calls 3.5 / 4.2 against 1.7 / 2.7. If a check fails, fix the owning task's code, not the check.

---

### Task 8: Documentation and full verification

**Files:**
- Modify: `CLAUDE.md` (new section "Speaker distance and level (2026-12-06)": what was built, the user's decisions from the spec, limits table, benchmark results; the pre-existing overread and its fix; the block sizes below the small lane no longer built; "How it runs" mentions `distances`/`levels`; "Applying a change", step 2, lists `python3 -I tests/check_cli.py`)
- Modify: `matrix-plugin/src/config.rs` docstring (done in Task 1; verify), `bin/spatial-audio` usage (Task 6; verify)

- [ ] **Step 1: Update `CLAUDE.md`** with the facts measured in Task 7 (no estimates).
- [ ] **Step 2: Run the full project checklist** ("Applying a change", step 2):

```bash
cd matrix-plugin && cargo test && RUSTFLAGS="-C target-cpu=native" cargo test --release
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=<scratch>/target-portable cargo build --release
RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=<scratch>/target-intrinsics cargo build --release --features intrinsics
cd .. && python3 -I tests/check_plugin.py <scratch>/target-portable/release/libmaster_ambisonics.so
python3 -I tests/check_plugin.py <scratch>/target-intrinsics/release/libmaster_ambisonics.so
python3 -I tests/check_cli.py
```

Expected: every command passes (`all checks passed` from both `check_plugin.py` runs).
- [ ] **Step 3: Report to the user** what changed, the benchmark results, and ask whether to commit, bump the version, and install (the restart cuts their audio).
