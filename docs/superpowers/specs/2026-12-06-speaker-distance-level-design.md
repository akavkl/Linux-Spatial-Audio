# Speaker distance and level (speakers mode): design (part 1 of 2)

Date: 2026-12-06. Status: approved by the user, implemented on `v2` (plan
`docs/superpowers/plans/2026-12-06-speaker-distance-level.md`) and released as v2.2.0 (2026-12-07).

## Why

Speakers mode assumes every speaker of the device is the same distance from the listener and
equally loud. Real setups rarely are. When one speaker is closer, its sound arrives first and
louder, which:

- pulls panned channels (a channel the device lacks, VBAP between real speakers) towards it: about
  34 cm is 1 ms, already enough for the nearer speaker to win the precedence effect;
- breaks crosstalk cancellation, which needs both speakers of a pair to reach the ears with the
  timing and level its model predicts; virtual speakers then move or blur.

Manual speaker placement (`angles`, direction only today) gets a distance and a level per speaker,
so speakers mode can compensate. The user: "speaker mode requires this".

## What the user decided (2026-12-06)

- Speakers mode only. Pass-through and headphones unchanged (pass-through keeps zero latency).
- Per device, per speaker: a distance (m) and a level (dB).
- Distance corrects timing **and** loudness; the level is a manual trim on top.
- Loudness is evened out by turning closer speakers **down**; the farthest stays as it is.
- Levels may only lower a speaker (0 dB or less).
- The compensation delay is reported to PipeWire (`latency` port), so video stays in sync;
  changing a distance through the command re-activates the Master (a short gap), as `mode` and
  `latency` do now.
- Two separate commands, `spatial-audio distance` and `spatial-audio level`; `angles` unchanged.
- The delay is compensation only, not a far-sound-source effect.
- The compensation delay and speakers mode's existing delay (the crosstalk filters' 1 ms
  modelling delay, which the direct paths are delayed to match, plus `latency_ms`) are combined:
  each path is delayed once, in one pass ("combine these 2 delays and do them in 1 pass"). The
  implementation is data oriented so that it runs efficiently (user's words). This supersedes the
  per-speaker output buffer (approach A) the user first chose.
- Settable per device only: no `[global]` value and no `--global` for these two settings.
- The command updates the speakers it names and keeps the others; `standard` clears the list.
- Distances from 0.2 m up to what the delay can hold at the graph's rate (see "Limits"); levels
  from 0 to -20 dB.
- Two projects, in this order: part 1 (this document), the compensation; then part 2, a
  distance-aware HRTF model for speakers mode (multi-distance SOFA sets, interpolation between
  measured distances and extrapolation beyond them, crosstalk filters at each speaker's real
  distance), designed separately.
- After the second audit (2026-12-06):
  - Every command that applies a change (`mode`, `latency`, `hrtf`, `angles`, `virtual`, `target`,
    `distance`, `level`) prints the error of a plugin that rejected the new design and exits with
    status 1.
  - When `distance` / `level` rewrite a device's list and it holds an item the command cannot
    read, the item is dropped and the command says so.
  - The engine no longer builds filter spectra for block sizes below the small lane's (found in
    the existing code, never used); fixed in the same engine task.
  - The spec is corrected together with the plan.
- After the review of the implementation (2026-12-07):
  - A new plugin instance (there is one every time playback resumes) whose speaker distances or
    levels are rejected has no previous design to keep: it renders the device's own design without
    them, and its status keeps the error until the setting is fixed, also when the status is
    rewritten. Any other rejected setting keeps the built-in stereo fallback, with the error kept
    in the status too.
  - When no plugin is running, a command that changes a setting prints that the plugins check it
    when playback starts.

## Audit (2026-12-06)

The user asked for an audit of this plan and a fact check of its maths; the user approved
applying every fix. Checked and correct: the delay (d_max - d_i) / c, 1 ms = 0.343 m and
2.915 ms per metre, the gain d_i / d_max (20 log10(2/3) = -3.52 dB for 2 m vs 3 m), the precedence
claim (a 0.6-1 ms lead pulls a broadband image fully to the earlier speaker), 559.8 samples per
metre at 192 kHz, that compensation makes a crosstalk pair look equidistant to the plant (delay and
gain cancel the extra travel exactly, far field), and that the latency to report is the largest
compensation delay (everything now arrives that much later than the nearest speaker did). Fixed
below: the delay limits (filters bind first), the direct-sound reads of inputs that feed several
speakers, preparation work and memory of zero-padded filters, a dropout after a history restart,
both kernels with a compile-time switch, and wording (rounding between speakers, bit identity of
skipped partitions, "nothing louder"). Also found, pre-existing: at 88.2 kHz and above,
`MAX_GAIN_EXTRA` (64) is smaller than the modelling delay (88-192 samples), so with `latency_ms`
within about 0.7 ms of its maximum and an 8192-sample call, speakers mode's direct sound reads past
the history and the oldest samples of that call play as silence. The full-path limit below fixes
it.

## Second audit (2026-12-06)

The user asked for an audit of the implementation plan against the source code, for correctness
and a data-oriented design that runs efficiently. Found and fixed, here and in the plan:

- **Preparation filled too few lane slots (wrong output).** This document said preparation and a
  rising lane fill only the slots the non-zero partitions read. A filter with leading zeros reads
  windows that are still younger than its first partition when the design takes over, so those
  slots are needed a few blocks later. Checked on today's engine by leaving them out: `lane slot
  missing at block start` in a debug build, an error of 1.18 against direct convolution in a
  release build. Preparation fills every slot back to the oldest one read; it lands later in
  proportion to zeros + filter length, at the same work per call. The plan's test that bounded
  preparation at 2.05x could not pass and is replaced.
- **Order of the delay groups (speed).** Rendering group after group reads the history once per
  group from the outer caches. Measured on the gain kernel alone (64 inputs to 7 outputs, 7
  distinct delays, 1.5 m spread; P-core / E-core, µs per call): 48 kHz in 1024-sample calls 25.4 /
  37.2 group after group, 18.1 / 25.1 tile by tile, 13.2 / 23.1 in input-time order (one delay:
  9.4 / 16.9); 192 kHz in 128-sample calls 3.5 / 4.3, 4.2 / 4.6 and 3.5 / 4.2 (one delay 1.7 /
  2.7); 192 kHz in 1024-sample calls 25.6 / 33.5, 33.8 / 37.3 and 13.3 / 22.7 (one delay 12.6 /
  21.3). Input-time order is never slower and is adopted.
- **Which designs take the grouped path.** By the distinct delays among the outputs that carry
  signal, not by whether any compensation delay exists: one shared delay (all speakers
  equidistant, only the subwoofer nearer or farther, on the scene's sinks) runs today's code.
- **Tests that could not fail.** The history-wait check looked for a run of zeros, but during the
  20 ms crossfade the old design's signal hides a silent new one (and a 280-sample delay is
  shorter than the 960-sample crossfade); the swap check likewise. Both now compare every sample
  with the expected mix.
- **Values that are numbers but not usable.** `inf` and `nan` parse as numbers in Rust and
  Python; `FL:inf` would have produced NaN gains. Rejected in the plugin and the command.
- **The command merged a `[global]` value into the device's list** (its `setting()` falls back to
  `[global]`, where the plugin ignores these keys). The device's own section only.
- **Devices without the named positions.** For a MONO or AUX-only device the designs fall back to
  an FL/FR pair that PipeWire folds down; delaying one of the two would comb-filter the fold.
  Compensation covers only positions the device has, as "Settings" already said.
- **An all-zero filter** would have given a lane ring of length -1; at least one partition.
- **Test coverage.** With ten settings variants and five layouts, `tests/no_alloc.rs` would have
  paired the new gain-only variant with the MONO layout only. Wording: the distance check has six
  distinct delays, not four; the direct-sound column of the limits table includes the modelling
  delay.
- Checked and unchanged: the limits (direct sound and filters), the energy order (scale, then
  `path_energy`, then zeros), the latency reported, the history-wait condition, leading zeros as
  the way to delay filters (at most one more partition per delayed filter in steady playback).

## Goals

- In speakers mode, every real speaker of the device (LFE outputs included) reaches the listener
  as if it stood at the farthest speaker's distance: same arrival time, same level, then the
  user's level trim.
- The same compensation in all three sinks (Master, Master Ambisonics, Master Objects), so they
  stay in step with each other.
- Settable per device, by command or by editing `settings.ini`, like the other settings.

## Non-goals

- Not a distance effect. The delay does not make anything sound farther away and is unrelated to
  Master Objects' `Distance` (level, air absorption, travel time, Doppler).
- No change in pass-through or headphones mode.
- No microphone or automatic calibration; no measurement of the room.
- No boost: every compensation gain and level is 1 or less, so no speaker's own signal gets
  louder. One exception, by design: on the Master, when the beds' headroom gain is active,
  turning down the speaker that set it lets it rise, so an uncut speaker can end up slightly
  louder than today; the headroom still keeps it from clipping.
- No model of the listener's position.
- Part 2's work: no near-field or multi-distance HRTFs and no distances for virtual speakers here.
  In part 1 the crosstalk model keeps using the HRTF set's single (farthest) distance for every
  speaker; the compensation makes the speakers equidistant in time and level.

## Anti-goals (failure even if it "works")

- Any change to output when no distance and no level is set: speakers mode must stay
  bit-identical to today.
- Allocations, locks or I/O in `run()`.
- New overruns at 192 kHz in the smallest quantum (128), or a measurable cost when no speaker is
  delayed.
- A gap or click on the delayed speakers when a design with different delays crossfades in.
- A second delay stage: every path is delayed exactly once.

## Physics notes (facts; the user's decisions stand)

- The inverse-distance gain is exact for the direct sound of a small speaker, which is what
  imaging and crosstalk cancellation depend on. In a room the total steady level falls more
  slowly beyond the critical distance (about 0.9 m for 60 m³, RT60 0.5 s, Q 2), so the correction
  turns closer speakers down a little more than their steady loudness needs; the level trim can
  correct that.
- Subwoofer: room modes dominate its level at low frequencies, so the inverse-distance gain models
  it poorly (AV receivers set it by measurement). Its delay correction is sound.
- Whole-sample delays: each speaker's delay is within half a sample of exact (3.6 mm at 48 kHz,
  0.9 mm at 192 kHz); two speakers can differ by up to one sample (7.1 mm at 48 kHz).

## Constraints from the project

- `run()` makes zero allocator calls (`tests/no_alloc.rs`); large buffers are allocated and
  prefaulted where sets are built (`RenderSet::boxed`), never in `run()`.
- Designs are built per graph rate by the worker; `run()` swaps them with a 20 ms crossfade after
  preparing the new one (`preparing` → `ready` → `fading`). See CLAUDE.md, "Audit and fix: overruns
  at 192 kHz".
- Precompiled fused kernels (CLAUDE.md, "Fused kernels"): stage flags are compile-time variants.
  The user's decision of 2026-12-06 applies here: per-output delays are a compile-time flag, so
  designs without compensation run exactly today's code.
- Two gain kernels, portable and AVX2/FMA (`--intrinsics`): both run the grouped path (their tile
  functions need no change) and both pass every check.
- PipeWire reads the `latency` port only at activation; `spatial-audio`'s `settle()` already
  re-activates when `latency_samples` differs from `reported_latency`.
- Speed of sound 343 m/s, as Master Objects uses.

## Approaches

- **Combined, at the input (chosen).** Each path gets its whole delay in the place it is already
  delayed today. Direct sound (1:1 channels, panning onto real speakers, LFE) is read from the
  input history, late by the modelling delay + `latency_ms` + that speaker's compensation, in place:
  once per input and distinct delay (an input feeding speakers with different delays, as every
  Ambisonics and Objects input does, is read once per delay group). Crosstalk filters carry the
  compensation as leading zeros next to their built-in modelling delay; the engine stores and
  multiplies only their non-zero partitions, so in steady playback the zeros cost no arithmetic
  (at most one more partition per delayed filter, where the delay is not a whole number of
  blocks). Preparing a new design fills every past-spectrum slot back to the oldest one read, so
  it takes longer in proportion to zeros + filter length (1.7x at 192 kHz for a 3 m spread, 7.7x
  at the 28.7 m limit), at the same work per call. No extra pass; a new design prepares from the
  input history as today, so crossfades need no pre-roll (but see the history wait below).
- **Combined, at the output (not chosen).** One buffer per delayed speaker; direct sound written
  into it modelling delay + compensation ahead, filter output compensation ahead; one read-out pass
  per delayed speaker. Needs a pre-roll before each crossfade (more work at 192 kHz during swaps).
- **A. Per-speaker output buffer after each design's processing (first chosen, superseded).** Direct
  sound would be delayed twice (history read, then the buffer).
- **Delay in PipeWire's graph (ruled out).** The filter-chain graph is fixed at install
  (`generate.py`); it cannot follow per-device distances that change at runtime.

## Design

### Settings

- `settings.ini` keys, only in `[device "<node.name>"]` sections, same item syntax as `angles`:
  - `distances = FL:2.4, FR:2.6, LFE:3.1` (metres, at least 0.2);
  - `levels = FL:-1.5, SL:-3` (dB, from 0 to -20).
- In `[global]` either key is ignored, with a warning in the status file.
- `Config` gains `distances: [Option<f64>; N_POS]` and `levels: [f64; N_POS]` (default 0 dB); both
  are part of the design key (`design_key`). An unreadable item or a value that is not finite or
  out of range is ignored (the speaker keeps no distance / 0 dB) and goes to `warnings`, as
  `angles` does (`inf` and `nan` parse as numbers and are rejected explicitly).
- If a path's delay does not fit (see "Limits"), the design fails with an error in the status
  file, as an oversized `latency_ms` does today. The limits are checked before anything is
  allocated for the delay (an absurd distance is refused, not reserved). A running plugin keeps
  its previous design; a new instance renders the device's design without the distances and
  levels; either way the status keeps the error until the setting is fixed.
- A speaker with no distance set behaves as today: no delay and no distance attenuation (as if it
  stood at the farthest distance). Setting a distance for only one speaker therefore changes
  nothing; compensation is relative.
- Distances and levels for channels the device does not have are ignored (virtual speakers get
  distances only in part 2, if at all): they neither set d_max nor get a correction. A device
  without any known position (MONO, AUX only), for which the designs fall back to an FL/FR pair
  that PipeWire folds down, gets no compensation.

### Command

- `spatial-audio distance [NAME:M,...|standard] [--device NAME]`
- `spatial-audio level [NAME:DB,...|standard] [--device NAME]`
- `--global` is refused. Default target: the device the Master plays into now.
- With values: the named speakers are set, the others in the device's list are kept. Without a
  value: show the device's list. `standard`: clear the device's list. The list is the one in the
  device's own section, never a `[global]` value.
- Values that are unreadable, not finite or out of range (distance below 0.2 m, level above 0 or
  below -20 dB) are refused with an error, nothing written.
- An item already in the device's list that the command cannot read (a hand edit; the same rule
  as for new values) is dropped from the list it rewrites, and the command says which.
- Both call `apply_change()`, which waits for the running plugins and re-activates the Master if
  their latency changed (the existing `settle()`). `settle()` then prints the error of any running
  plugin that rejected the new design (a spread too large for the rate, for example) and the
  command exits with status 1; this holds for every command that applies a change. When no
  plugin is running, nothing has checked the value yet and the command says so.
- Usage text and the module docstring of `config.rs` list both.

### The compensation

For the positions i the device has (speakers and LFE outputs) with a distance set, d_max = the
largest distance set among them:

- delay_i = round((d_max - d_i) / 343 × rate) samples (whole samples: within 3.6 mm per speaker
  and 7.1 mm between two speakers at 48 kHz);
- gain_i = (d_i / d_max) × 10^(level_i / 20); a speaker without a distance uses d_i = d_max.

Applied only when the design is a speakers-mode design (`speakers_mode`, all its branches: virtual
speakers, panning only, the cold-start stand-in, and the `test_virtual_out` hook for real outputs).

### Limits

Two limits, checked when the design is built, on the whole path delay (this replaces the
`MAX_GAIN_EXTRA` margin for speakers mode and fixes the pre-existing overread):

- Direct sound: modelling delay + `latency_ms` + delay_i + `MAX_N` <= `engine::RING` (the history
  read of an 8192-sample call must stay inside the ring).
- Filters: `latency_ms` padding + delay_i + crosstalk filter length <= `engine::MAX_TAPS`
  (18432 samples).

With no `latency_ms`, the largest spread between nearest and farthest speaker:

| Rate | Direct-sound limit (with the modelling delay) | With virtual speakers (filters bind) |
|---|---|---|
| 44.1 kHz | 190.8 m | 139.1 m |
| 48 kHz | 175.3 m | 127.4 m |
| 192 kHz | 43.6 m | 28.7 m |

`latency_ms` uses part of the same room. Without virtual speakers there is no modelling delay and
the direct-sound limit is slightly larger (191.1 m, 175.6 m, 43.9 m).

### Where it goes in the renderer

- `design::speakers_mode` scales each real output's row of `gains` and every filter (`Pair`) whose
  output is that speaker by gain_i, before `path_energy`, so the beds' headroom sees the corrected
  outputs. `Design` gains `comp` (`Compensation`: per output its delay in samples, zero for
  undelayed outputs, and its gain) and adds the largest delay to `latency`.
- Direct sound: the delayed gain path reads input i for output o at `gain_delay + comp.delay[o]`
  from the history, in place. The outputs that carry signal are grouped by that delay. How the
  direct sound is delayed is a compile-time parameter of the set render (`render_set`): not at
  all, one delay (today's delayed path, also taken when the compensation leaves every such output
  with the same delay), or groups (two or more distinct delays). Designs without compensation
  take today's variants unchanged. A design whose only delay is the compensation (speakers mode
  without virtual speakers) keeps the history on; with no compensation it stays undelayed, as
  today.
- Groups are rendered in input-time order: each group has its own gain plan (its outputs, its
  active inputs) and a skew, its delay's distance to the largest one in whole tiles; in round r
  every group renders its tile r - skew. All tiles of a round then read the same band of at most
  two tiles of history (32 KB for 64 inputs), so groups whose windows overlap share them in
  cache, and groups whose windows don't overlap come out one after the other. The tile kernels
  (portable and AVX2) are unchanged: they already take separate input and output offsets. A
  window is read in place from one ring start per channel plus one offset per group; the one tile
  per lap that crosses the ring's end is copied (64 samples per input); a group whose window
  reaches back before the valid samples (an instance's first calls) is rendered from a zero-filled
  copy. The Master's 1:1 channels (one output per input) read once, as today.
- Cost of the grouping is measured, not assumed: the second audit's kernel measurements above,
  and a benchmark of `master_decoder` and `master_objects` in speakers mode on 7.1 with 1, 2, 4
  and 7 distinct delays at 48 and 192 kHz, on a P-core and an E-core, against today's single
  delay. What remains is inherent to delaying at the input: where the groups' windows don't
  overlap (192 kHz in 128-sample calls) each group reads its own stretch of history.
- Filters: each `Pair` gets `comp.delay[output]` leading zeros, merged with the padding `latency_ms`
  already adds (`with_latency`). Per block size (`Level`), the engine stores for each pair only
  its non-zero partitions (first index and count) instead of padding every pair to the longest, so
  filter-spectrum memory stays what it is today (without this: 1.7x at 192 kHz for a 3 m spread,
  3.35x for 10 m, about 7.7x, some 16 MB per design, at the 28.7 m limit). Multiply-adds and the
  `b_max` cost model use only those partitions (at most one more per delayed filter than today).
  Skipping a partition is identical in value to multiplying it (adding 0 x W; only the sign of an
  exact zero, or input holding infinities or NaN, could differ). An all-zero filter keeps one
  (empty) partition. Block sizes below the small lane's are no longer built: they were never used.
- Past-spectrum lanes keep enough slots for the longest filter (memory, allocated and prefaulted
  where they are today), and preparation and a rising lane fill all of them, as today: a filter
  with leading zeros reads windows that are still younger than its first partition when the design
  takes over, so every slot from the newest back to the oldest one read is needed (second audit).
  A new design therefore needs (zeros + filter length) / filter length times today's window
  transforms and lands that much later: 1.7x at 192 kHz for a 3 m spread, 7.7x (about 77 ms) at
  the 28.7 m limit. The work per call is bounded by `PREP_RATE` as today, so no new overruns.
- History wait: a set with compensation delays among its live outputs becomes ready
  (`prepare_one`) only once the history has been filled (`History::filled`) for at least its
  longest direct-sound delay plus the call. Otherwise, after a history restart (coming from a
  design without history: pass-through, or speakers mode with neither virtual speakers nor
  compensation, e.g. a hand edit), its delayed speakers would play silence for their delay while
  the others already play. The wait costs no work; the old design keeps playing meanwhile. Sets
  without compensation behave as today, whatever their delay (`latency_ms`, the modelling delay).
- Crossfades: otherwise unchanged. A new design's direct sound reads the history; its filters
  prepare their slots from the history, as today.

### Latency

The design's `latency` includes the largest compensation delay, so the `latency` port, the status
file's `latency_samples` and the command's re-activation work unchanged. Hand edits of
`settings.ini` take effect within a second; PipeWire reads the new latency at the next activation
(existing behaviour for `latency_ms`).

### Status

The status file and `spatial-audio status` show, per real speaker with a correction, its delay
(ms) and gain (dB), e.g. `speaker_correction=FL:+0.58ms:-0.7dB,...`.

### Tests (every one passes before anything is installed)

- Config: parsing, `[global]` vs device sections, warnings for bad items, positive levels and
  values that are not finite.
- Design: delays and gains from the formula; no distance and no level gives a design identical
  to today's (gains, filters, latency); only positions the device has count; the headroom's
  energies follow the corrected gains.
- Plugin level, all three plugins in speakers mode, with and without virtual speakers: an impulse
  on each output arrives delay_i later and gain_i lower than without the correction; output with
  nothing set is bit-identical to the current build; a run longer than the history ring stays
  exact (windows crossing the ring's end).
- A design swap between different delays mid-signal: every sample equals the crossfade of a run
  with the old settings and a run with the new ones (a dropout, a wrong delay or a late tail all
  show); the same against the expected mix for a swap right after a history restart (the history
  wait). A search for runs of zeros is not enough: the old design's signal hides a silent new one
  during the crossfade.
- Rejected settings: a running plugin keeps its design and the error stays in its status through
  rewrites; a new instance plays the device's design without the distances; another rejected
  setting plays the stereo fallback with its error; an absurd distance reserves no memory.
- Limits: a design at each limit builds; one sample beyond fails with the error; the speakers-mode
  direct sound never reads past the ring at 88.2-192 kHz with `latency_ms` at its maximum and
  8192-sample calls (regression test for the pre-existing overread).
- Engine memory: filter spectra of zero-padded pairs take the same memory as unpadded ones; none
  for block sizes below the small lane's.
- Engine: exact against direct convolution with leading-zero filters (zero partitions skipped),
  through block-size changes, preparation and the fixed-latency pipeline, long after a prepared
  design took over; an all-zero filter; preparation with leading zeros costs no more in any call;
  the delay-grouped gain path exact against a reference, in both gain kernels.
- `tests/no_alloc.rs` with delays set (the gain-only variant without virtual speakers on any
  layout, each variant on two layouts); `tests/startup.rs` unchanged.
- The command (`tests/check_cli.py`, no PipeWire): merging, ranges, values that are not finite,
  dropped items, `--global` refused, the device's own list only, plugin errors.
- `check_plugin.py` on both kernels, plus a distance/level case whose expected values are
  computed in `check_plugin.py` (`generate.py` unchanged).
- Cost: the existing benchmarks (`check_plugin.py --bench`, the engine's `bench_192k` and per-call
  cost test) before and after, with and without distances set; no slower when nothing is set;
  the delay-group benchmark above; preparation time of a new design with and without delays.

### Docs and install

- CLAUDE.md updated in the same commit (what was built, decisions, measurements).
- Install and live check only after asking the user (the restart cuts audio). Live: set distances
  on the current device, `check_recording.py` against the offline plugin with the same settings,
  `pw-top` cost.

## Calls I made (for the user to check)

- Settings key names `distances` / `levels` and the `NAME:VALUE` item syntax, mirroring `angles`.
- `standard` clears a setting, as with `angles`.
- Whole-sample delays (within 3.6 mm per speaker, 7.1 mm between two speakers, at 48 kHz).
- A speaker without a distance is treated as standing at the farthest distance (no change).
- Distances and levels for channels the device lacks are ignored.
- The engine stores and multiplies only non-zero filter partitions (needed so the compensation
  zeros cost nothing in steady playback and no extra memory).
- Direct sound grouped by delay, and its cost benchmarked (audit fix).
- The history wait before a delayed design's crossfade (audit fix).
- Per-output delays as a compile-time parameter of the set render, in both kernel builds (audit
  fix).
- Expected values for the distance/level test computed in `check_plugin.py`, not `generate.py`.
- Cost measured with the existing benchmarks, not a rebuilt copy of the audit's offline harness.
- Committing, a version bump and a live install are asked for at the end, not assumed.
- The status line format.
- From the second audit:
  - Delay groups rendered in input-time order (measured; never slower than group after group).
  - The grouped path only for two or more distinct delays among the outputs that carry signal;
    one shared delay takes today's delayed path.
  - A tile that crosses the ring's end is copied (64 samples per input); a group whose window
    reaches back before the valid samples is rendered from a zero-filled copy; silence is checked
    per group and input with `is_zero` at the group's delay.
  - An item already in a device's list counts as unreadable by the same rule as a new value
    (unknown name, not a number, not finite, out of range).
  - A plugin's error makes the command exit with status 1 after the usual re-activation.
  - `tests/no_alloc.rs`: the gain-only compensation variant sets `virtual = none`, and the layout
    index is `(k + k / 10) % 5`.

## Left to the builder

- Test names and harness details.
