# GraphicEQ per chunk and same-channel edits Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the GraphicEQ once per chunk with its engine's block following PipeWire's call, and let an edit that keeps the GraphicEQ's channels take over the running filter's state, so it is heard from the next chunk.

**Architecture:** The output pass gets a runtime phase (before the EQ, after it) so the EQ step runs once per chunk between them; the GraphicEQ's `Fir` gets levels from max(PipeWire's smallest quantum, 64) to 1024 and lanes sized for the engine's longest filter, so every GraphicEQ filter of an instance shares one layout; the engine's zero-latency `State` learns to render a second filter of that layout from the same input transforms, and to switch to it; the instance uses that for same-channel edits, with a wait only when the state is younger than the new filter.

**Tech Stack:** Rust (the LADSPA plugin `matrix-plugin`), the project's partitioned convolution engine (`engine.rs`), Python checks (`tests/check_plugin.py`).

**Spec:** `docs/superpowers/specs/2026-12-11-graphiceq-per-chunk-design.md`

## Global Constraints

- Zero allocator calls in `run()` (`tests/no_alloc.rs`); allocation only on the worker, at instantiate, or in `activate`.
- No new output-pass variants: the phase is a runtime argument of the existing `OUT_PASS` table's functions.
- Nothing set: every output bit-identical to v3.0.4. A ParametricEQ: bit-identical to v3.0.4. A GraphicEQ: within rounding of v3.0.4 (residual below -120 dB).
- The GraphicEQ's engine: `Timing::ZeroLatency`, levels from `max(cfg.smallest_quantum(rate), TILE)` to `CHUNK` (1024), lanes for `engine::MAX_TAPS` (18432) taps; rendered once per chunk with `want_n` = the call's length capped at `CHUNK` (as `run()` passes the design filters).
- The EQ's place stays: after the crossfade, before the beds' headroom and the limiters; the ParametricEQ's kernels stay per tile.
- A same-channel edit: no preparation; both filters from one set of input transforms during the 20 ms crossfade; its fade waits `max(0, new longest FIR − state's age)`; a state that started with the instance's signal (instantiate, `start_over`) counts as old enough for any filter. Every other edit keeps v3.0.4's path.
- Version 3.0.5 in `matrix-plugin/Cargo.toml`, `control/Cargo.toml` and both `Cargo.lock`.
- Commits: local only, the repo-local author, no co-author trailer; CLAUDE.md updated in the same commit as the behaviour it describes.
- Live checks, tags and installs only after asking the user.

## Review Focus

1. Calls that change size while a takeover's two filters render (a quantum drop or rise mid-crossfade, calls not a multiple of 64): the shared state switches lanes for both; both outputs stay exact. Pinned in Task 2 (`one_state_renders_two_filters_as_two_states_would` with changing call sizes).
2. A second edit within a takeover's crossfade: the transition restarts from the playing filter to the newest, the second filter's per-block sums recomputed for the block in progress; exact. Pinned in Task 5 (`a_second_edit_within_the_crossfade_restarts_from_the_playing_filter`).
3. A pause (`activate` again) while a takeover runs: `start_over` drops the transition, the newest EQ plays from silence, and a takeover right after needs no wait. Pinned in Task 5 (`a_takeover_after_a_pause_needs_no_wait`).
4. The state handed from the old EQ to the new one at the end of the crossfade and the old one retired: nothing freed on the audio thread, nothing allocated. Pinned in Task 5 (`tests/no_alloc.rs`, the GraphicEQ variant edited in place).
5. A new state soon followed by a same-channel edit to a longer filter: the fade waits the rest of the new filter's length, exact. Pinned in Task 5 (`a_takeover_soon_after_a_channel_change_waits_the_rest`).

## File structure

- `matrix-plugin/src/engine.rs`: `Fir::new_lanes`, `Fir::same_layout`, `State::new_pair`, `State::render_pair`, `State::switch_to_second`; cfg(test) accessors.
- `matrix-plugin/src/fused.rs`: `OutPass` phases (`pre`, `post`), the EQ hook removed from `out_tile`.
- `matrix-plugin/src/eqk.rs`: `eq_chunk` (replaces `eq_step`), `Geq::chunk`, `Geq::chunk_pair`, `Geq::take_state`, `Geq::age`, the GraphicEQ's `Fir` layout in `build`, `takeover_wait`, `eq_done(wait, pos, fade_len)`.
- `matrix-plugin/src/lib.rs`: the chunk loop's two phases and EQ call, `eq_scratch` (N_POS × CHUNK), `eq_switch`'s takeover decision, the state's hand-over at the transition's end, the age at instantiate.
- `matrix-plugin/tests/eq.rs`, `matrix-plugin/tests/no_alloc.rs`, `tests/check_plugin.py` (bench rows), `CLAUDE.md`, `docs/notes.md`, the Cargo files.

---

### Task 1: The engine's lanes for a given filter length, and layout equality

**Files:**
- Modify: `matrix-plugin/src/engine.rs` (`Fir::new` at :150; the tests module's `fir_of` / `Run::new` / `run_bits` helpers)
- Test: `matrix-plugin/src/engine.rs` (tests module)

**Interfaces:**
- Produces: `pub fn new_lanes(pairs: Vec<Pair>, timing: Timing, b_max: usize, small_b: usize, lane_taps: usize) -> Result<Fir, String>` (every level's `parts` = `max(the filters' partitions, lane_taps.div_ceil(b))`; `new` = `new_lanes(.., 0)`); `pub fn same_layout(&self, other: &Fir) -> bool` (same timing, inputs, outputs, level block sizes and parts, small level); `#[cfg(test)] pub(crate) fn lane_parts(&self) -> Vec<usize>`.

- [ ] **Step 1: Write the failing tests** (tests module of engine.rs)

```rust
#[test]
fn lanes_for_a_longer_filter_leave_the_output_as_it_was() {
    // the module's 3 filters of ~700 taps; Fir::new against new_lanes(.., MAX_TAPS)
    let (a, b) = (fir_of(&pairs, Timing::ZeroLatency, 1024, 64), fir_lanes(&pairs, Timing::ZeroLatency, 1024, 64, MAX_TAPS));
    assert_eq!(a.spectra_floats(), b.spectra_floats(), "only the filters' own partitions are stored");
    assert!(b.blocks().iter().zip(b.lane_parts()).all(|(&bs, p)| p == MAX_TAPS.div_ceil(bs)));
    for calls in [&[1usize, 7, 64, 100][..], &[513, 1024, 3000, 64], &[1024; 8]] {
        // run_bits with lane_taps 0 and MAX_TAPS: every output sample bit-identical
    }
}

#[test]
fn same_layout_needs_the_channels_blocks_and_lanes() {
    // two new_lanes(.., MAX_TAPS) Firs, same channels, other taps (lengths 300 and 5000): true;
    // other channels: false; small_b 32 against 64: false; Fir::new of the two lengths: false (parts differ)
}
```

- [ ] **Step 2: Run them to see them fail**

Run: `cd matrix-plugin && cargo test --lib engine::tests::lanes_for engine::tests::same_layout`
Expected: compile errors (`new_lanes`, `same_layout`, `lane_parts` not found).

- [ ] **Step 3: Implement `Fir::new_lanes`, `Fir::same_layout`, `lane_parts`; add a `fir_lanes(pairs, timing, b_max, small_b, lane_taps)` test helper beside `fir_of`, and a `lane_taps` argument to `Run::new` / `run_bits` (0 = `Fir::new`)**

`parts` feeds `max_parts`, `fdl_stride` and the ring's slot arithmetic; the stored spectra (`first`, `count`, `off`) stay the filters' own.

- [ ] **Step 4: Run the engine tests**

Run: `cd matrix-plugin && cargo test --lib engine::`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add matrix-plugin/src/engine.rs
git commit -m "Engine: lanes sized for a given filter length (Fir::new_lanes) and layout equality (Fir::same_layout)"
```

### Task 2: One engine state, two filters

**Files:**
- Modify: `matrix-plugin/src/engine.rs` (`State`, `render_zl` :945, `compute_pre` :1267, `block_output` :1307)
- Test: `matrix-plugin/src/engine.rs` (tests module)

**Interfaces:**
- Consumes: `Fir::new_lanes`, `Fir::same_layout` (Task 1).
- Produces: `pub fn new_pair(fir: &Fir) -> State` (also holds a second filter's per-block sums); `pub unsafe fn render_pair<W: Windows + ?Sized>(&mut self, fir: &Fir, outs: &[*mut f32], fir2: &Fir, outs2: &[*mut f32], ins: &[*const f32], n: usize, silence: &Silence, hist: &W, after: usize, now: u64, want_n: usize)` (adds both filters' outputs from one set of window transforms; `fir2.same_layout(fir)`; the second filter's sums computed at each block start and, when the pair begins within a block, at once for that block); `pub fn switch_to_second(&mut self)` (the second filter's sums become the playing ones: `render` with `fir2` continues exactly); `#[cfg(test)] pub(crate) fn playing_b(&self) -> usize`.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn one_state_renders_two_filters_as_two_states_would() {
    // fa, fb: new_lanes(.., ZeroLatency, 1024, 64, MAX_TAPS), same channels, other taps (fb the longer).
    // Calls: [37, 64, 1024, 1024, 100, 1024, 256, 256, 1024, 2000(chunked 1024+976), 64, 1024, ...],
    // want_n = min(call, 1024); fa alone for the first 5 calls (so the pair starts within a block),
    // render_pair for the next 6 (the block size changes inside), switch_to_second, then fb alone.
    // A lone State of fa and a lone State of fb run on the same signal and calls.
    // assert: pair's fa outputs == lone fa outputs, sample for sample (to_bits equal);
    //         pair's fb outputs and, after the switch, its outputs == lone fb outputs (to_bits equal).
}
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd matrix-plugin && cargo test --lib engine::tests::one_state_renders_two_filters`
Expected: compile errors (`new_pair`, `render_pair`, `switch_to_second` not found).

- [ ] **Step 3: Implement `new_pair`, `render_pair`, `switch_to_second`, `playing_b`**

The second filter's sums live beside `pre_re`/`pre_im`/`pre_nz` (a second set, allocated only by `new_pair`); `render_pair` runs `render_zl`'s loop once, calling `compute_pre` and `block_output` for each filter with its own sums (e.g. by swapping the two sets around the second filter's calls); the window transforms, ring pushes, lane changes and the small lane's following stay shared. The tag of the block whose sums the second set holds is kept, so a pair started (or restarted with another `fir2`) within a block computes them first.

- [ ] **Step 4: Run the engine tests**

Run: `cd matrix-plugin && cargo test --lib engine::`
Expected: all pass. If the second filter's output differs from the lone state's only in the last bit, rule it in the ledger and assert within 1e-6 relative instead.

- [ ] **Step 5: Commit**

```bash
git add matrix-plugin/src/engine.rs
git commit -m "Engine: one zero-latency state renders two filters of one layout from one set of window transforms, and switches to the second"
```

### Task 3: The output pass in two phases, the EQ called once per chunk

**Files:**
- Modify: `matrix-plugin/src/fused.rs` (`OutPass` :298, `out_tile` :538), `matrix-plugin/src/eqk.rs` (`eq_step` → `eq_chunk`), `matrix-plugin/src/lib.rs` (the chunk loop :1080-1120)
- Test: `matrix-plugin/src/fused.rs` (tests module)

**Interfaces:**
- Produces: `OutPass { .., pre: bool, post: bool }` without the `eq` field (`pre`: sum/difference, bass stages, crossfade; `post`: headroom, limiters); `pub unsafe fn eq_chunk(e: &mut EqCall, outs: &[*mut f32], len: usize, want_n: usize) -> u64` in eqk.rs (in this task it runs v3.0.4's per-tile step over the chunk's tiles: output unchanged).

- [ ] **Step 1: Write the failing test** (fused.rs tests module, beside `output_pass_matches_reference_for_every_variant`)

```rust
#[test]
fn two_phases_equal_one_pass_for_every_variant() {
    // for n_out in [0, 1, 2, 8, 35], every sd/fade/sdo/hr combination of out_fn, chunk lengths 1000 and 1024,
    // limiters engaged (inputs above the threshold) and a headroom glide:
    // run one pass (pre = post = true) and, on a copy, pre only then post only;
    // assert: outputs, limiter and headroom state bit-identical.
}
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd matrix-plugin && cargo test --lib fused::tests::two_phases`
Expected: compile error (no field `pre` on `OutPass`).

- [ ] **Step 3: Implement the phases and `eq_chunk`; lib.rs: with an EQ (`eq_on`) the pass runs pre, then `eq_chunk`, then post; without one, one pass with both**

- [ ] **Step 4: Run the plugin's tests**

Run: `cd matrix-plugin && cargo test --lib && cargo test --test eq`
Expected: all pass (the EQ's output unchanged).

- [ ] **Step 5: Commit**

```bash
git add matrix-plugin/src/fused.rs matrix-plugin/src/eqk.rs matrix-plugin/src/lib.rs
git commit -m "Output pass in two phases around the EQ (a runtime argument, no new variants); the EQ step called once per chunk"
```

### Task 4: The GraphicEQ per chunk

**Files:**
- Modify: `matrix-plugin/src/eqk.rs` (`build` :338 GraphicEQ arm, `Geq` :256, `eq_chunk`), `matrix-plugin/src/lib.rs` (`eq_scratch` :385 to N_POS × CHUNK; `want_n` into the EQ call), `tests/check_plugin.py` (bench rows)
- Test: `matrix-plugin/src/eqk.rs` (tests module), `matrix-plugin/tests/eq.rs` (existing tests)

**Interfaces:**
- Consumes: `Fir::new_lanes` (Task 1), `eq_chunk` (Task 3).
- Produces: the GraphicEQ's `Fir` = `Fir::new_lanes(pairs, ZeroLatency, CHUNK, cfg.smallest_quantum(rate).max(TILE), engine::MAX_TAPS)`; `unsafe fn Geq::chunk(&mut self, outs: &[*mut f32], len: usize, want_n: usize) -> u64` (copies its channels' samples into `x` (n × CHUNK), pushes them into its history, clears the outputs, renders once, advances `now`); `eq_chunk` runs the ParametricEQ's kernels per tile and the GraphicEQ once per chunk, the edit's copy and crossfade per chunk.

- [ ] **Step 1: Write the failing test** (eqk.rs tests module)

```rust
#[test]
fn a_graphic_eq_follows_the_call() {
    // GraphicEQ on FL, FR (the AutoEQ-like curve); Config with min_quantum 32, clock_rate 48000.
    // blocks: 48000 -> [64, 128, 256, 512, 1024]; 44100 -> [64, .., 1024]; 192000 -> [128, 256, 512, 1024];
    // lane_parts all == MAX_TAPS / block.
    // 3 s of noise through Geq::chunk in calls of 1024: geq.st.playing_b() == 1024.
}
```

- [ ] **Step 2: Run it to see it fail**

Run: `cd matrix-plugin && cargo test --lib eqk::tests::a_graphic_eq_follows_the_call`
Expected: FAIL (blocks are [64]; or `chunk` not found).

- [ ] **Step 3: Implement the GraphicEQ's layout in `build`, `Geq::chunk`, the per-chunk `eq_chunk`, `eq_scratch` N_POS × CHUNK; add bench rows at calls of 64, 256 and 1024 (`bench_n`) to the per-speaker EQ rows of `check_plugin.py --bench`**

- [ ] **Step 4: Run the tests**

Run: `cd matrix-plugin && cargo test --lib && cargo test --test eq && RUSTFLAGS="-C target-cpu=native" cargo test --release --test eq --test no_alloc`
Expected: all pass (`exact_in_any_call_size` within 1e-6 at calls of 1, 63, 64, 1000, 8192; the GraphicEQ within 0.1 dB of its curve).

- [ ] **Step 5: Commit**

```bash
git add matrix-plugin/src/eqk.rs matrix-plugin/src/lib.rs tests/check_plugin.py
git commit -m "GraphicEQ per chunk: its engine's block follows the call (from max(smallest quantum, 64) to 1024), lanes for the longest filter"
```

### Task 5: Same-channel edits take over the running state

**Files:**
- Modify: `matrix-plugin/src/eqk.rs` (`Geq`, `EqCall`, `eq_chunk`, `eq_done`), `matrix-plugin/src/lib.rs` (`eq_switch` :1265, the transition's end :1115, instantiate :381, `start_over` :466), `matrix-plugin/tests/no_alloc.rs`
- Test: `matrix-plugin/tests/eq.rs`, `matrix-plugin/src/eqk.rs` (tests module)

**Interfaces:**
- Consumes: `State::new_pair`, `render_pair`, `switch_to_second` (Task 2); `Fir::same_layout` (Task 1); `Geq::chunk`, `eq_chunk` (Tasks 3, 4).
- Produces: `Geq::age: u64` (samples since it started mid-signal; `u64::MAX` when it started with the instance's signal: set at instantiate and by `EqRun::reset`; `build` starts at 0); the GraphicEQ's state built with `State::new_pair`; `pub fn takeover_wait(longest: usize, age: u64) -> usize` (`longest − age`, at least 0); `fn can_take_over(running: &EqRun, new: &EqRun) -> bool` (both a GraphicEQ only, the same channels, `same_layout`, the running one not pending); `unsafe fn Geq::chunk_pair(&mut self, fir2: &Fir, outs: &[*mut f32], outs2: &[*mut f32], len: usize, want_n: usize) -> u64`; `fn Geq::take_state(&mut self, from: &mut Geq)` (swaps state, history, `now`, `age` with `from`, then `switch_to_second`); `EqCall { .., takeover: bool, wait: usize }`; `pub fn eq_done(wait: usize, pos: usize, fade_len: usize) -> bool`; the instance's `eq_wait: usize`, `eq_takeover: bool`.

- [ ] **Step 1: Write the failing tests** (tests/eq.rs; a `play_edits(input, call, edits: &[(usize, u32, &dyn Fn())])` helper generalizing `play` to several switches, each waiting for its serial)

```rust
fn a_graphic_eq_edit_takes_over_at_once() {
    // curves A (graphic_line) and B (graphic_line with every gain + 2 dB) on FL and SL, calls of 512, edit at 12288;
    // old = render with A from the start, new = render with B from the start;
    // assert: out == blend(fade = 12288 + 512) within 1e-5 everywhere (blend as in an_eq_edit_crossfades_old_to_new),
    //         out == new within 1e-6 from 12288 + 512 + 960 on.
}
fn a_takeover_soon_after_a_channel_change_waits_the_rest() {
    // A on FL only; edit 1 at 12288: A on FL and SL (a new state, from silence); edit 2 at 12288 + 8192:
    // FL to W (the 21-point ±3 dB curve: about 15600 taps), SL A (the same channels).
    // fade2 found as in an_eq_edit_crossfades_old_to_new; start2 = edit 2's first chunk, age = start2 − start1;
    // assert: blend exact within 1e-5 against renders from the start (A on FL,SL; W on FL, A on SL);
    //         fade2 > start2; fade2 − start2 <= MAX_TAPS − age (it waited only the rest).
}
fn a_second_edit_within_the_crossfade_restarts_from_the_playing_filter() {
    // A on FL, SL; edit to B at 12288, to C at 12288 + 512 (within B's 960-sample fade);
    // assert: from the second edit's first chunk the output is the blend from A to C (exact within 1e-5); C alone 960 samples later.
}
fn a_takeover_after_a_pause_needs_no_wait() {
    // A on FL, SL; play 1 s; activate again (a pause: start_over); play 2048 samples; edit to W;
    // assert: the fade starts at the edit's first chunk (no wait), blend exact against fresh renders of the
    // post-pause input with A and with W.
}
```

and in eqk.rs tests: `takeover_wait(15643, 8192) == 7451`, `takeover_wait(2859, 9000) == 0`, `takeover_wait(1000, u64::MAX) == 0`.

- [ ] **Step 2: Run them to see them fail**

Run: `cd matrix-plugin && cargo test --test eq && cargo test --lib eqk::tests::takeover_wait`
Expected: FAIL: the fade starts after the new filter's length (v3.0.4's path); `takeover_wait` not found.

- [ ] **Step 3: Implement the takeover**

`eq_switch`: when `can_take_over(running, new)`: `eq_next = new`, `eq_takeover = true`, `eq_wait = takeover_wait(new.ready_after, running geq age)`; else `eq_wait = new.ready_after` as before. `eq_chunk` with `takeover`: the running Geq's `chunk_pair` (the old filter into the outputs, the new filter's `fir` into the copy), then the crossfade as before. At the transition's end with `takeover`: `new_geq.take_state(old_geq)` before the old EqRun goes to the trash (no allocation, nothing freed in `run()`). An abandoned takeover leaves the running state with the playing filter; a restarted one recomputes the second sums for the block in progress (Task 2). Instantiate sets the first EqRun's `age = u64::MAX`; `EqRun::reset` (`start_over`) too.

- [ ] **Step 4: Add the allocation case and run the gate's plugin tests**

`tests/no_alloc.rs`: the GraphicEQ variant (13) runs twice, its `all.txt` curve rewritten in between with the layout kept (a same-channel edit: the takeover) — patterns tracked both times.

Run: `cd matrix-plugin && cargo test && RUSTFLAGS="-C target-cpu=native" cargo test --release`
Expected: all pass, `no_alloc` 0 allocator calls.

- [ ] **Step 5: Commit**

```bash
git add matrix-plugin/src/eqk.rs matrix-plugin/src/lib.rs matrix-plugin/tests/eq.rs matrix-plugin/tests/no_alloc.rs
git commit -m "GraphicEQ edits that keep the channels take over the running state: heard from the next chunk, both filters from one set of input transforms during the crossfade, a wait only when the state is younger than the new filter"
```

### Task 6: Measured, documented, version 3.0.5

**Files:**
- Modify: `CLAUDE.md` (How it runs: the Per-speaker EQ bullet; Known issues: the Per-speaker EQ lines; Status), `docs/notes.md` (new section "GraphicEQ per chunk (v3, 2026-12-11)"), `matrix-plugin/Cargo.toml`, `control/Cargo.toml`, both `Cargo.lock`

- [ ] **Step 1: Measure** — `check_plugin.py --bench` of v3.0.4 (built from its tag) and this build, twice each, the EQ rows at calls of 64, 256 and 1024; the EQ's memory (8 channels, the AutoEQ-like and the longest curve, 48 and 192 kHz: one EqRun, and the worst case of three states); the `.so` sizes of both kernels and the clean build times.
- [ ] **Step 2: Write the notes section and the CLAUDE.md lines** (the GraphicEQ per chunk; the takeover and its wait; what still takes v3.0.4's path; the numbers; remove the two Known issues this resolves: the per-tile cost and the edit from silence for same-channel edits), version 3.0.5 in both Cargo.toml and both Cargo.lock.
- [ ] **Step 3: Run the version check**

Run: `grep -n '^version' matrix-plugin/Cargo.toml control/Cargo.toml && grep -A1 'name = "master-ambisonics"' matrix-plugin/Cargo.lock && grep -A1 'name = "spatial-audio"' control/Cargo.lock`
Expected: 3.0.5 in all four.

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md docs/notes.md matrix-plugin/Cargo.toml matrix-plugin/Cargo.lock control/Cargo.toml control/Cargo.lock
git commit -m "GraphicEQ per chunk and same-channel edits: measured, documented; version 3.0.5"
```

## After the tasks

The full gate (CLAUDE.md "Applying a change" step 2) on the final tree; the side-by-side against v3.0.4 built from its tag on the seeded schedule: nothing set and a ParametricEQ 0 differing samples, a GraphicEQ within -120 dB; then the final whole-branch review by a fresh reviewer.
