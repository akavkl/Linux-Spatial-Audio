# Per-speaker EQ Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Per-channel GraphicEQ or ParametricEQ curves (EqualizerAPO/AutoEQ text, one type active per device, or one curve on all channels), played exactly once per plugin after the crossfade, compiled by a kernelizer into specialized fused kernels.

**Architecture:** One shared EQ module (parser, RBJ formulas, GraphicEQ interpolation, response) compiled into the plugin, the command and the GUI. On the worker the kernelizer turns a device's curves into an `EqRun`: ParametricEQ chains packed into 8-lane SoA blocks run by precompiled kernels specialized by section count, and a GraphicEQ minimum-phase FIR run by the project's convolution engine with its own input history. The instance runs the EQ in the output pass after the crossfade, keeps it across designs while its key is unchanged, and crossfades old to new on an EQ edit.

**Tech Stack:** Rust (matrix-plugin, control: egui/eframe, rfd), Python (tests/check_plugin.py, tests/check_recording.py).

**Spec:** docs/superpowers/specs/2026-12-10-per-speaker-eq-design.md

## Global Constraints

- Nothing set (no `eq` in the device's section, or no curve files): every output bit-identical to v3.0.3.
- `eq = graphic | parametric | off` and `eq_all = on | off` only in a device's section (in `[global]`: ignored with a warning); curves under `eq/<device>/graphic|parametric/<POS|all>.txt` beside `settings.ini`, kept as written.
- Formats: EqualizerAPO / AutoEQ; non-curve lines ignored with a warning each; `Preamp:` read, not applied; `OFF` and `ON None` skipped; at most 32 filters per curve; a filter with Fc at or above rate / 2 dropped at that rate with a warning.
- Filter formulas: RBJ Audio EQ Cookbook (with EqualizerAPO's names, AutoEQ's conventions); no EqualizerAPO code read.
- GraphicEQ: linear in dB over log frequency between points, held beyond them; minimum-phase FIR within the engine's MAX_TAPS (18432); deviation from the curve measured, warned above 0.1 dB.
- EQ once per plugin instance: after the crossfade between designs, before the beds' headroom and the limiters; counts nothing in the headroom; kept across designs with an unchanged key; an EQ edit crossfades 20 ms from old to new once the new one is ready (GraphicEQ prepared from the EQ's history; ParametricEQ settled).
- Every mode, headphones per ear (FL left, FR right, after the sum/difference decoding); all three plugins.
- Zero allocations in `run()`; the 648 output-pass variants are not multiplied (the EQ is a per-tile call when present); precompiled kernel variants specialized by section count (1..=32).
- CLAUDE.md updated in the same commit as the behaviour it describes; commits by the repo-local author, no co-author trailer; version 3.0.4.

## Review Focus

1. A curve file pasted into the wrong type's slot (a GraphicEQ line under parametric): nothing playable, the channel plays flat, a warning; the command refuses it with status 1.
2. Rates 44.1, 96 and 192 kHz: biquads per rate; a filter above rate / 2 dropped at that rate only; GraphicEQ deviation reported at 192 kHz.
3. A design change while EQ plays (distance, mode): no wait, no transient, the EQ state kept.
4. Calls of 1 sample and partial tiles with the EQ on: exact against calls of 1024.
5. Headphones mode with different curves per ear: left and right not swapped.

---

### Task 1: The shared EQ module

**Files:** Create `matrix-plugin/src/eq.rs` (`mod eq;` in lib.rs); `control/src/lib.rs` (`#[path = "../../matrix-plugin/src/eq.rs"] pub mod eq;`).

**Interfaces (produces):**
- `pub enum Kind { Graphic, Parametric }`, `pub enum Type { Pk, Lp, Hp, Bp, No, Ap, Ls, Hs, Lsc, Hsc, Ls6, Ls12, Hs6, Hs12, Lpq, Hpq }`
- `pub struct Filter { pub ty: Type, pub fc: f64, pub gain_db: f64, pub q: Option<f64>, pub bw_oct: Option<f64>, pub slope_db: Option<f64> }`
- `pub struct Curve { pub kind: Kind, pub points: Vec<(f64, f64)>, pub filters: Vec<Filter>, pub warnings: Vec<String> }`; `impl Curve { pub fn is_empty(&self) -> bool }`
- `pub fn parse(kind: Kind, text: &str) -> Curve`
- `pub fn biquad(f: &Filter, rate: f64) -> Option<[f64; 5]>` (`[b0, b1, b2, a1, a2]`, a0 = 1; None at or above rate / 2)
- `pub fn graphic_db(points: &[(f64, f64)], f: f64) -> f64`
- `pub fn response_db(c: &Curve, f: f64, rate: f64) -> f64`
- `pub const MAX_FILTERS: usize = 32;`

- [ ] Failing tests (`eq::tests`): `parses_autoeq_graphic_eq` (AutoEQ's one-line file: 127 points, sorted, no warnings); `parses_autoeq_parametric_eq` (Preamp, LSC/PK/HSC lines: 10 filters, Preamp not applied, one note); `parses_rew_export` (REW header lines and `Filter 12: ON None`: the PK filters read, the header lines warned as ignored); `ignored_lines_are_warned` (a typo line, a filter with Q 0, a non-finite gain: each one warning, the rest read); `at_most_32_filters`; `peaking_reaches_its_gain_at_fc` (PK at 44.1/48/96/192 kHz: |H(fc)| = gain within 1e-9 dB); `shelves_reach_their_gain_and_unity` (LS/HS/LSC/HSC/LS6/LS12/HS6/HS12: DC and Nyquist-side levels); `pass_filters_are_3db_at_fc` (LP/HP Q 0.7071); `notch_allpass_bandpass` (NO zero at fc, AP flat, BP unity at fc); `above_nyquist_is_none`; `graphic_interpolates_in_log_frequency` (midpoint of 100 Hz -> 400 Hz at 200 Hz; held below and above).
- [ ] Run: fail. Implement (cookbook formulas; BW Oct -> Q by the cookbook's relation; defaults: Q 0.7071 where omitted, the shelves' slope 1 (S) where omitted, `LSC x dB` slope). Run: pass (`cargo test --lib -q -- eq::`; control `cargo test --lib -q`). Commit.

### Task 2: Settings and the curve files

**Files:** `matrix-plugin/src/config.rs` (fields, parser, `eq_dir`, `load`, `stamps`), `matrix-plugin/src/worker.rs` (the poll's stamps).

**Interfaces:**
- Config gains `pub eq: Option<eq::Kind>`, `pub eq_all: bool`, `pub eq_text: Vec<(u8, String)>` (position, or `ALL = 255`, and the file's text, for the active type, read by `load`).
- `pub fn eq_dir(device: &str) -> PathBuf` (beside `settings_path()`, `/` escaped as `%2F`), `pub fn eq_file(device: &str, kind: eq::Kind, pos: Option<usize>) -> PathBuf`.
- `pub fn stamps() -> Stamps` (the two files' mtimes plus the latest mtime under the active device's `eq/` directory).

- [ ] Failing tests: `eq_keys_follow_the_rules_of_distances` (device section only, `[global]` warned, bad values warned); `load_reads_the_active_types_files` (temp dir: per-position files and `all.txt`, the active type only, lossy UTF-8); `stamps_see_an_eq_file_change`; `device_names_with_a_slash_are_escaped`.
- [ ] Run: fail. Implement. Run: pass. Commit.

### Task 3: The kernelizer, ParametricEQ

**Files:** Create `matrix-plugin/src/eqk.rs` (the kernelizer and the kernels).

**Interfaces:**
- `pub struct PeqBlock` (`n`, `ch: [u8; 8]`, `s`, coefficients `[[f64; 8]; 5]` per section, state `[[f64; 8]; 2]` per section, `f: PeqFn`); `pub type PeqFn = unsafe fn(&mut PeqBlock, &[*mut f32], usize, usize) -> u64`.
- `static PEQ_TILE: [PeqFn; 33]` (index = section count, kernels `peq_tile::<S>`: gather, both-ways-unrolled section loop with one multiply-add per recursive path, NaN reset counted, scatter; silent lanes at rest skipped as `bass_tile` does).
- `pub fn kernelize_peq(chains: &[(u8, Vec<[f64; 5]>)]) -> Vec<PeqBlock>` (8 lanes per block, the block's section count its longest chain's, identity sections padding the rest).

- [ ] Failing tests: `every_section_count_matches_the_scalar_chain` (S = 1..=32, random stable coefficients, 8 lanes, against a per-channel f64 direct-form reference, within 1e-12 relative); `identity_padding_is_exact` (a 3-section chain in an S = 7 block: bit-identical to S = 3); `kernel_table_holds_every_count`.
- [ ] Run: fail. Implement. Run: pass. Commit.

### Task 4: The kernelizer, GraphicEQ

**Files:** `matrix-plugin/src/eqk.rs`.

**Interfaces:**
- `pub fn graphic_fir(points: &[(f64, f64)], rate: f64) -> (Vec<f32>, f64)` (minimum-phase FIR by the real cepstrum on a power-of-two grid, length within MAX_TAPS chosen from the lowest point and the rate; the largest deviation in dB from the curve between max(20 Hz, lowest point) and min(20 kHz, 0.45 x rate)).

- [ ] Failing tests: `an_autoeq_curve_is_met_within_0_1_db_at_48k`; `the_filter_is_minimum_phase` (energy front-loaded: 99 % in the first 10 % of the taps; impulse response starts at sample 0); `a_narrow_25_hz_feature_at_192k_reports_its_deviation` (deviation > 0.1 dB returned, length = MAX_TAPS); `flat_curve_is_a_unit_impulse` (within 1e-9).
- [ ] Run: fail. Implement. Run: pass. Commit.

### Task 5: The EQ at run time

**Files:** `matrix-plugin/src/eqk.rs` (`EqRun`: key, PEQ blocks, GraphicEQ `engine::Fir` + `engine::State` + `engine::History` of its inputs, settle / readiness), `worker.rs` (built with each set: `RenderSet::eq: Option<Box<EqRun>>`), `lib.rs` (the instance's running EQ, the transition, the per-tile call), `fused.rs` (OutPass: `eq: Option<EqCall>` between FADE and HR).

**Interfaces:**
- `pub struct EqRun { pub key: u64, ... }`, `pub fn build(cfg: &Config, rate: u32, n_out: ...) -> Option<Box<EqRun>>`, `pub unsafe fn eq_tile(run: &mut EqRun, outs: &[*mut f32], t: usize, tl: usize) -> u64` (in place on the device's channels; returns resets).
- Instance: `eq: *mut EqRun` (running), `eq_next: *mut EqRun` (becoming ready), `eq_fade_pos`. On a set switch: same key -> the set's EqRun swapped with the running one (the set frees the unused copy); a new key -> `eq_next`.

- [ ] Failing tests (`tests/eq.rs`, one #[test] with named cases, process-wide settings as tests/bass.rs): `a_parametric_curve_per_channel_plays` (impulse on FL and SL, different curves: each output's impulse response equals the reference chain within 1e-6); `the_all_channels_toggle_plays_one_curve_everywhere`; `headphones_ears_get_their_own_curve` (KEMAR in release only, as no_alloc); `a_graphic_curve_plays_within_0_1_db`; `the_eq_adds_no_latency`; `a_design_change_keeps_the_eq` (distances changed mid-signal: no wait, output = the EQ run offline on the crossfaded signal); `an_eq_edit_crossfades_old_to_new` (old alone until ready, then 20 ms: equal to the blend of both EQs on the same signal as if the new one had always run); `exact_in_any_call_size` (1, 63, 64, 1000, 8192); `nothing_set_is_as_before`; `no_alloc.rs` variants with each EQ type and an edit.
- [ ] Run: fail. Implement. Run all plugin tests, debug and release-native: pass. Commit.

### Task 6: GraphicEQ caching and the stand-in

**Files:** `eqk.rs`, `cache.rs` (a third kind: GraphicEQ FIRs, keyed by the curve text's XXH64, the rate and the build hash), `worker.rs` (prebuild for allowed rates; a set whose GraphicEQ is not built plays without it, the worker publishes it when built).

- [ ] Failing tests: `a_graphic_fir_round_trips_through_the_disk_cache`; `a_new_instance_has_a_cached_graphic_eq_from_its_first_sample`; `without_the_fir_the_channel_plays_flat_then_fades_it_in` (the status says it is being built).
- [ ] Run: fail. Implement. Run: pass. Commit.

### Task 7: Status and the check scripts

**Files:** `worker.rs` (`eq=` status line and warnings), `tests/check_recording.py` (predict through the plugin with `eq=`), `tests/check_plugin.py` (`eq_check`: ParametricEQ impulse responses against Python's own cookbook evaluation, GraphicEQ magnitude against the interpolated curve, per channel and all channels, all three plugins, both kernels).

- [ ] Write `eq_check` first; see it fail on the v3.0.3 build (no EQ), pass now on both kernels; the private-session recording check with a curve (scratch harness) PASS on the three sinks. Commit.

### Task 8: The command

**Files:** `control/src/cli.rs` (`eq`, `eq-curve`, usage, status line), `control/src/ini.rs` or a new `control/src/eqfiles.rs` (atomic curve writes under the settings directory's lock), `control/tests/cli.rs`.

- [ ] Failing tests: `eq_sets_the_type_and_the_toggle`; `eq_curve_writes_reads_and_removes` (text, `--file`, `-` from stdin, `standard`); `a_curve_with_nothing_playable_is_refused_with_status_1`; `ignored_lines_are_printed`; `status_shows_the_eq_line`.
- [ ] Run: fail. Implement. Run the control gate: pass. Commit.

### Task 9: The GUI's EQ tab

**Files:** `control/src/gui/app.rs` (Tab::Eq), create `control/src/gui/eq_tab.rs`, `control/src/gui/model.rs` (held curves per channel and type, the type and toggle, Apply / Discard).

- [ ] Failing tests: `eq_edits_are_held_per_channel_and_applied` (model: a pasted curve held, written at Apply, the type and toggle set); `an_imported_file_is_held_as_its_text`; `the_plot_is_the_curve_that_plays` (the tab's plotted points equal `eq::response_db`); an egui test typing into a curve's text box.
- [ ] Run: fail. Implement. Run the control gate: pass. Commit.

### Task 10: Cost, documents, release, live

- [ ] `--bench` with EQ (ParametricEQ 10 filters on 7.1, GraphicEQ on 7.1 and on headphones; 48 and 192 kHz) against v3.0.3; `.so` size and clean build time; docs/notes.md section "Per-speaker EQ (v3, 2026-12-11)".
- [ ] CLAUDE.md: "How it runs", "Decisions", Status (item 9), Known issues.
- [ ] Full gate; the side-by-side with v3.0.3 (nothing set); version 3.0.4; final whole-branch review and its fix pass; tag `v3.0.4`.
- [ ] Live only after the user's go-ahead: the X4 and the MOMENTUM 4 with a curve each, `check_recording.py` bit-exact; settings and curve files restored.
