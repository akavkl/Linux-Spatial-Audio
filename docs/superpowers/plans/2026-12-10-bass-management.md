# Bass Management Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Small speakers high-passed at their crossover, their bass played by the subs (or, without one, the full-range speakers) with each bass speaker's own distance timing, in all three plugins, as the approved design says.

**Architecture:** Approach A. At design time each crossover group's bus gains (every input's coherent low-band gain onto the group's small speakers) become extra output rows of the existing gain path, one per (group, bass speaker), with that speaker's compensation delay and gain, so the render times them like any speaker. A per-tile stage in the output pass low-passes the rows into the bass speakers, high-passes the small speakers and allpasses the full-range ones (Linkwitz-Riley 4th order, SoA biquads by output); the bass speakers get their own limiter.

**Tech Stack:** Rust (matrix-plugin, control), Python (generate.py reference, tests/check_plugin.py).

**Spec:** docs/superpowers/specs/2026-12-10-bass-management-design.md

## Global Constraints

- Nothing set (no `crossover`): every output bit-identical to v3.0.1.
- Pass-through and speakers mode only; headphones mode never runs the stage.
- `crossover` per speaker in a device's own section, 40-250 Hz (clamped with a warning; unreadable or not finite: ignored with a warning; in `[global]` or on an LFE-type position: ignored with a warning); speakers mode with virtual speakers: at most 120 Hz (held there, noted in the status).
- Linkwitz-Riley 4th order (two 2nd-order Butterworth sections); the full-range allpass is the 2nd-order section with the same prewarping, so HP + LP equals it exactly.
- Bass speakers T: the device's LFE-type outputs, else its full-range speakers; each gets a bus at 1/|T| (coherent split).
- The bass speakers' own limiter, unlinked from the others; the bus counts in the Master's headroom through the low-pass's response energy.
- Mixed layouts: each full-range speaker gets the allpass of the group it shares most bus gain with.
- A filter state that is not finite is reset and counted in `nonfinite_replaced`.
- Zero allocations in `run()`; no per-sample branch; the 648 output-pass variants are not doubled (the stage is a per-tile call when present).
- At most 28 bus rows (`BUS_MAX`): beyond, the design is refused with an error.
- CLAUDE.md is updated in the same commit as the behaviour it describes; commits by the repo-local author, no co-author trailer.

## Review Focus

1. Every speaker small and no LFE output: the bass is dropped, the status says so, nothing panics (Task 3 test `all_small_no_sub_drops_the_bass`).
2. A crossover for a position the device lacks: ignored like `distances` (Task 1 test `crossovers_follow_the_rules_of_distances`).
3. Rates 44.1, 96 and 192 kHz: coefficients per rate, flat sum at each (Task 2 test `highpass_plus_lowpass_is_the_allpass` over rates).
4. Calls of 1 sample and partial tiles with the stage on (Task 4 test `the_stage_is_exact_in_any_call_size`).
5. A design change between a set with the stage and one without, mid-crossfade (Task 4 test `a_crossover_change_crossfades`).

---

### Task 1: The `crossover` setting

**Files:** Modify `matrix-plugin/src/config.rs` (Config field, parser, tests).

**Interfaces:** Produces `pub crossover: [Option<f64>; N_POS]` on `Config` and `pub const CROSSOVER_RANGE: (f64, f64) = (40.0, 250.0)`; included in the design cache key like `distances`.

- [ ] Write failing test `crossovers_follow_the_rules_of_distances`: `[device "alsa_output.x"] crossover = FL:80, FR:300, SL:x, LFE:80, AUX9:100` gives FL 80, FR 250 (clamped, a warning), SL none (warning), LFE none (warning: subs are not high-passed); `[global] crossover = FL:80` gives none and a warning; nothing set gives all none and no warning.
- [ ] Run `cargo test --lib -- config::tests::crossovers` in matrix-plugin: fails (no field).
- [ ] Implement in the device-section branch beside `distances` (same item parsing, `number()` with CROSSOVER_RANGE, `IS_LFE` refusal).
- [ ] Run the config tests: pass. Commit with CLAUDE.md's settings line extended.

### Task 2: The crossover filters

**Files:** Create `matrix-plugin/src/crossover.rs`; `lib.rs` declares the module.

**Interfaces:** Produces `pub type Biquad = [f32; 5]` (b0, b1, b2, a1, a2), `pub fn lr4_lowpass(fc: f64, rate: f64) -> [Biquad; 2]`, `pub fn lr4_highpass(fc: f64, rate: f64) -> [Biquad; 2]`, `pub fn lr4_allpass(fc: f64, rate: f64) -> Biquad`, `pub fn response(c: &[Biquad], f: f64, rate: f64) -> (f64, f64)` (complex), `pub fn lowpass_energy(fc: f64, rate: f64) -> f64` (sum of squares of the LR4 low-pass impulse response, 1 s long).

- [ ] Write failing tests: `highpass_plus_lowpass_is_the_allpass` (for rate in 44100, 48000, 96000, 192000 and fc in 40, 80, 120, 250: |H_hp + H_lp - H_ap| < 1e-6 at 200 log-spaced frequencies to 0.45 x rate; |H_ap| within 1e-6 of 1); `lowpass_passes_dc_and_highpass_blocks_it` (|H_lp(0)| = 1, |H_hp(0)| < 1e-9); `lowpass_energy_is_its_impulse_energy` (equals a direct sum over 48000 samples within 1e-6).
- [ ] Run: fail (no module).
- [ ] Implement with the bilinear transform prewarped at fc, Q = 1/sqrt(2) per section; the allpass (s^2 - sqrt(2) w s + w^2)/(s^2 + sqrt(2) w s + w^2) through the same transform; coefficients computed in f64, stored f32.
- [ ] Run: pass. Commit.

### Task 3: The bass plan in the design

**Files:** Modify `matrix-plugin/src/design.rs` (struct `Bass`, `bass_plan`, energies, the speakers-mode cap, rendering text); `worker.rs` status line.

**Interfaces:**
- Consumes Task 1's `crossover`, Task 2's filter functions.
- Produces `pub struct BusRow { pub group: usize, pub target: u8, pub delay: u32 }`, `pub struct Bass { pub groups: Vec<f64>, pub rows: Vec<BusRow>, pub bus_gains: Vec<f32> /* rows x n_in */, pub small: Vec<(u8, usize)>, pub full: Vec<(u8, usize)>, pub targets: Vec<u8>, pub lp: Vec<[Biquad; 2]>, pub hp: Vec<[Biquad; 2]>, pub ap: Vec<Biquad>, pub dropped: bool }` and `pub bass: Option<Bass>` on `Design` (None when no live output has a crossover, or in headphones mode); `pub const BUS_MAX: usize = 28`.
- Bus gain b[g][i] = sum over small speakers s of group g of input i's low-band gain to s: the direct gain row (pass-through beds and scene) plus, in speakers mode, each virtual feed's gain times its pair's low-band pan gain (`ctc::pan`, made `pub(crate)`); each row's gains are b[g][i] x comp.gain[target] / |T|; its delay comp.delay[target] (+ the design's gain_delay).
- Energies: `energy[target][i] += sum over the target's rows of row gain^2 x lowpass_energy(fc, rate)`; small speakers' energies unchanged.
- Status: `bass=FL,FR,SL,SR -> LFE (80 Hz)` / `-> FL,FR (no sub)` / `dropped (no speaker plays it)`, plus "crossover held to 120 Hz with virtual speakers" when the cap applied.

- [ ] Write failing tests: `no_crossover_means_no_bass_plan` (any layout, mode); `small_mains_send_their_bass_to_the_sub` (7.1 pass-through, FL..SR at 80 Hz: one group, one row to LFE, bus gain of input FL = 1 x 1/1, of FC = 1, of LFE input = 0; small = the 7 mains; full = none); `bass_without_a_sub_goes_to_the_full_range_speakers` (5.1 without LFE output: SL/SR small, FL/FR/FC full: rows to FL, FR, FC at 1/3); `all_small_no_sub_drops_the_bass` (stereo FL/FR small: dropped, no rows, HP still applies); `rows_carry_the_bass_speakers_timing` (distances differ: each row's delay equals its target's comp delay); `virtual_speakers_cap_the_crossover` (speakers mode stereo with virtual speakers, FL:200: groups == [120.0] and the note); `the_scene_follows_the_same_routing` (decoder 7.1 pass-through: bus gains equal the sum of the decoder rows of the small speakers); `too_many_bus_rows_are_refused`; `lfe_without_a_sub_goes_to_the_full_range_speakers` (5.1 without LFE output, FL/FR/FC full range: the LFE input's gains go to FL, FR, FC at lfe_gain / 3 each, not FL/FR at -6 dB); `full_range_speakers_get_the_allpass_of_their_group` (FL full, SL small at 80: FL in `full` with group 0).
- [ ] Run: fail.
- [ ] Implement `bass_plan(cfg, rate, gains, n_in, comp, virt) -> Result<Option<Bass>, String>` called by each design builder after its gains and compensation exist.
- [ ] Run: pass; all design tests pass. Commit.

### Task 4: The stage at run time

**Files:** Modify `matrix-plugin/src/worker.rs` (RenderSet: bus rows in the gain plan, SoA filter state), `lib.rs` (BUS_MAX scratch rows prefaulted, the stage call per tile before the crossfade for each set), `fused.rs` (`pub unsafe fn bass_tile(set: &mut BassState, rows: &[*mut f32], outs: &[*mut f32], t: usize, tl: usize)`).

**Interfaces:**
- Consumes Task 3's `Bass`.
- Produces `pub struct BassState { /* SoA: lp_z [rows][2 sections][2], hp_z [small][2][2], ap_z [full][2] */ }` built in `RenderSet::boxed` (allocation on the worker only) and the instance's `bus: Vec<f32>` (BUS_MAX x CHUNK, prefaulted).
- The bus rows render through the existing gain path as outputs N_POS.. with their delays (the live mask's bits 35..62; `OUT_ROWS = N_POS + BUS_MAX`); they never enter the output pass's live list.

- [ ] Write failing tests (lib.rs `mod bass_tests`, through `instantiate` in an integration test file `matrix-plugin/tests/bass.rs`, process-wide settings): `a_small_speaker_and_its_sub_sum_flat` (7.1 pass-through, FL:80, an impulse on FL: FL + LFE outputs summed equal the allpass of an impulse within 1e-5, FL alone has no DC); `the_bass_arrives_with_the_subs_timing` (distances FL:2, LFE:3: the LFE output's bus part lags FL's high part by the compensation difference); `the_stage_is_exact_in_any_call_size` (calls of 1, 63, 64, 1000, 8192 give identical output); `a_crossover_change_crossfades` (FL:80 -> FL:120 mid-signal equals the crossfade of the two designs' outputs); `a_shared_source_stays_flat_in_mixed_layouts` (FL full range, SL small at 80 Hz, a source panned between them: the sum of FL, SL and LFE equals the allpass of the source within 1e-5); `nothing_set_is_bit_identical` (no crossover: outputs equal a build without the stage path, sample for sample, via the same calls with the stage absent).
- [ ] Add a crossover variant to `tests/no_alloc.rs` (FL..SR at 80 Hz on 7.1, distances set): zero allocations.
- [ ] Run: fail.
- [ ] Implement; run all plugin tests, debug and release-native: pass. Commit.

### Task 5: The bass speakers' own limiter

**Files:** `fused.rs` (the output pass's limiter covers the first `n_lim` live outputs; the bass speakers sit last in the live list), `lib.rs` (a second `Limiter` for them, run per tile after the headroom).

- [ ] Write failing test `a_bass_overload_turns_only_the_bass_down` (tests/bass.rs: 7.1 with mains small, full-scale bass on 5 inputs: the LFE output's peak stays at the threshold; FL..SR outputs equal their high-passed inputs, no gain reduction).
- [ ] Run: fail. Implement. Run all plugin tests: pass. Commit.

### Task 6: Non-finite filter state

**Files:** `fused.rs` `bass_tile`.

- [ ] Write failing test `a_non_finite_filter_state_is_reset_and_counted` (unit: a BassState with an inf in an LP state, one tile: the outputs finite, the state reset, the returned count 1, added to `replaced`).
- [ ] Run: fail. Implement: after each tile, one check over the tile's state values (not per sample). Run: pass. Commit.

### Task 7: Reference and check

**Files:** `generate.py` (`bass_bus(device_positions, angles, crossovers, distances, levels, kind)` reference for pass-through beds and scene), `tests/check_plugin.py` (`bass_check`: per input a DC probe; after settling, each bass speaker's DC output equals the reference bus gain, small speakers 0, full-range speakers their gains; 7.1, 5.1 without LFE, stereo all small; all three labels).

- [ ] Write the check against the reference first: it fails on a plugin built before Task 3 (verify on a scratch build of v3.0.1 if needed) and passes now, on both kernels.
- [ ] Commit.

### Task 8: Command and GUI

**Files:** `control/src/cli.rs` (`spatial-audio crossover [NAME:HZ,... | standard] [--device NAME]`, merged and cleared like `distance`, usage text), `control/src/gui/speakers_tab.rs` and `model.rs` (a crossover column, per-position edits as distances), `control/tests/cli.rs`.

- [ ] Write failing tests: `crossover_merges_like_distance`, `crossover_standard_clears_the_list`, `crossover_out_of_range_is_refused_with_status_1` (the command refuses outside 40-250 like the GUI), the GUI model test `crossover_edits_are_held_per_position`.
- [ ] Run: fail. Implement. Run the control gate: pass. Commit.

### Task 9: Cost, documents, live

- [ ] `check_plugin.py --bench` before (v3.0.1 build) and after, at 48 and 192 kHz, with and without crossovers; the `.so` size and clean build time; record in docs/notes.md.
- [ ] CLAUDE.md: "How it runs" (the stage), "Decisions" (approach A, the subs' limiter, the allpass), Status (item 8 done); docs/notes.md section "Bass management (v3, 2026-12-10)".
- [ ] Full gate (CLAUDE.md "Applying a change" step 2). Commit; version 3.0.2 and tag `v3.0.2`.
- [ ] Live (only after the user's go-ahead for the install): the X4's 7.1 with FL..SR at 80 Hz, check_recording.py bit-exact for the three sinks; settings restored byte for byte.
