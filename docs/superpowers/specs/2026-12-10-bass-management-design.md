# Bass management (v3 item 8): design

Status: for the user's approval, 2026-12-10. Approach A, the subs' own limiter and the full-range allpass chosen by the user.

## Intent

The user, 2026-12-10: bass management "has to account for various speaker configurations that can happen, full range speakers, subs, etc". Speakers that cannot play deep bass get it filtered off, and that bass is played by speakers that can: the subwoofers, or, without one, the full-range speakers. Today there is no crossover anywhere: every speaker plays full range, a sub on an LFE output gets only the Master's LFE-type channels, and Master Ambisonics and Master Objects never reach a sub.

## What it must cover

| Configuration | Behaviour |
|---|---|
| Every speaker full range, no sub | Nothing changes: output bit-identical to v3.0.1 (nothing set means nothing runs). |
| Full-range speakers and one or more subs | LFE to the subs as today. The full-range speakers keep their bass. |
| Small speakers and one or more subs | Each small speaker high-passed at its crossover; its bass to the subs, split between them, timed and levelled to each sub's distance. |
| Small speakers and full-range speakers, no sub | The small speakers' bass, and LFE, to the full-range speakers, split between them, timed to each. |
| Every speaker small, no sub | High-passed; their bass has nowhere to go and is dropped (the status says so). LFE as today (FL/FR at -6 dB each, then high-passed). |
| Any of the above, Master Ambisonics and Master Objects | Their bass follows the same routing (today the scene never feeds a sub). |

Subs are the device's LFE-type outputs (LFE, LFE2, LLFE, RLFE): the device says which channels it has. A speaker is small when the device's own settings section gives it a crossover frequency; without one it is full range.

## Goals, non-goals, anti-goals

- Goals: the table above in pass-through and speakers mode, in all three plugins (they mix in PipeWire, so each manages its own bass); speaker distances and levels (v2.2.0) stay right for the redirected bass; changes crossfade like any design change; zero allocations in `run()`; data-oriented (CLAUDE.md "Decisions").
- Non-goals: headphones mode (no speakers to protect, no subs); room EQ (item 10, which will reuse the per-output stage); measuring the speakers (item 9); choosing crossover frequencies automatically.
- Anti-goals: added latency when no sub stands farther than the speakers it serves; a per-sample branch or a second copy of the 648 output-pass variants per flag; any change to output when nothing is set.

## Approach A (the user's choice)

Considered:
- A, a bass bus built from the inputs (chosen): each input's bass that lands on small speakers is collected by gains into a bus; the bus is low-passed once per crossover frequency and played by the bass speakers with their own distance compensation. Small speakers are high-passed per output. Timing is right because the bus is rendered like any other output (input-side delay groups). It needs every path's low band to be gains: true in pass-through (VBAP, AllRAD) and in speakers mode (the crosstalk filters pan their low band, below about 170 Hz, by amplitude: `ctc.rs`), not in headphones mode, which is out of scope anyway.
- B, a crossover on each small speaker's output, its low band summed into the subs: the bass would carry the small speaker's distance delay instead of the sub's (a sub farther than the speakers would need extra latency on everything) and every small output needs a filter pair.
- C, the crossover folded into the design's filters: longer filters, and gain-only paths into the same speaker would comb against filtered ones.

## How it works

1. Settings. `crossover = FL:80, FR:80, SL:100, SR:100` in a device's own section (Hz per speaker, like `distances`; ignored in `[global]` with a warning, as `distances` is). Range 40-250 Hz: outside, clamped with a warning (v3's validation rule); unreadable or not finite, ignored with a warning. A crossover on an LFE-type position is ignored with a warning (subs are not high-passed).
2. Design time (`design.rs`), per plugin design (beds, scene; pass-through and speakers mode):
   - The small speakers S, the bass speakers T (the subs if the device has any, else the full-range speakers), grouped by crossover frequency f (Cavern's groups; most layouts have one).
   - For each group and each input i: the bus gain b_i = the sum over small speakers s in the group of input i's low-band gain to s (the direct gain path, plus for speakers mode the virtual speaker feeds times the crosstalk filters' low-band pan gains). The sum is coherent (amplitude): below the crossover every speaker's bass adds in phase at the listener.
   - Each bass speaker t gets the bus at 1/|T| (coherent split: the speakers' bass adds back to the bus's level), with t's own distance delay and level (`Compensation`).
   - LFE-type inputs: as today when the device has subs; without subs, to the full-range speakers like the bus (no longer only FL/FR) when any exists.
   - The headroom energies (`energy[o][i]`) include the bus paths into the bass speakers and the small speakers' high-passed share (the high-pass removes energy; counting it as unchanged is the conservative choice).
3. Run time:
   - The bus is rendered as an extra output of the design's gain path, with the bass speakers' delay groups (it is "another speaker" to the render). It must never reach PipeWire: the 35 outputs go to the playback stream, whose channel mixing can fold a position the device lacks into its real channels, so the bus lives in scratch rows, not in an output slot.
   - A per-output stage in the output pass, per 64-sample tile while it is in L1: the bus low-passed (Linkwitz-Riley 4th order, two cascaded 2nd-order Butterworth sections) and added into the bass speakers; the small speakers high-passed (LR4 at their f). LR4 high and low sum to flat magnitude when aligned, which the bus's own delay groups ensure. SoA biquad state and coefficients by output (vectorised across outputs), designed per rate on the worker.
   - One flag selects the stage: the stage runs only for designs with a crossover, chosen per tile by table lookup, not per sample. To keep the 648 output-pass variants from doubling, the stage is a separate tile function the output pass calls between its existing steps when the design has one (one indirect call per tile), or a const flag if measurement shows the call costs more than the variants' code size; measured either way (`--bench`, `.so` size, build time).
   - A changed crossover is a new design: both sets render through the 20 ms crossfade, each with its own stage state.
4. Status and tools: `bass=FL,FR,SL,SR -> LFE (80 Hz, 100 Hz)` (or `-> FL,FR` without a sub, or `dropped` when nothing can play it) in the status; `spatial-audio crossover [NAME:HZ,... | standard] [--device NAME]` like `distance`; a crossover column in the GUI's Speakers table; check_plugin.py and the session test learn the key.

## Constraints and tests

- Nothing set: every output bit-identical to v3.0.1 (the build before and after side by side, as v2.2.0 did).
- High-pass plus low-passed bus: flat magnitude (allpass) for a speaker with its sub at the same distance, and with distances that differ (the bus arrives with the bass speaker's timing).
- A Python reference for the bus gains in generate.py, compared by check_plugin.py, as for the beds and the scene.
- `tests/no_alloc.rs` with crossovers; a crossfade between designs with and without a crossover; partial tiles; 192 kHz.
- Live: the X4's 7.1 with FL..SR small at 80 Hz and the LFE sub, check_recording.py bit-exact for all three sinks.
- Cost: `--bench` before and after at 48 and 192 kHz, a per-stage profile, the `.so` size and build time.

## Calls made in this design (the user can change them)

- The key `crossover`, Hz per speaker in a device's own section; range 40-250 Hz in pass-through. In speakers mode with virtual speakers at most 120 Hz (clamped with a warning): approach A needs the crosstalk filters' band below the crossover to be a pure pan, and `ctc.rs` pans only below about 168 Hz (fully cancelling from 238 Hz); at 250 Hz the sum would not be flat and the virtual speakers would lose their effect around the crossover.
- Linkwitz-Riley 4th order; several subs share the bus at 1/|T| each (coherent: aligned, they add back to the bus's level).
- The stage resets a filter state that is not finite and counts it in `nonfinite_replaced` (a finite but absurd input can overflow to inf; in a recursive filter it would stay, and PipeWire plays NaN as -1.0 full scale). The user's NaN/inf guard decisions: zero only the bad values, count them.
- Groups by crossover frequency (one bus per frequency); most layouts have one.

## The user's decisions (2026-12-10)

- Approach A (above).
- The subs' level: the bass speakers get their own limiter, unlinked from the other speakers: an overload compresses only their bass, and no other speaker is turned down (as "volume should match for all types of input"). The sub stays calibrated at the same level as the other speakers (no 10 dB convention). The bus counts in the Master's headroom through its low-pass response (as `path_energy` counts filters), so there is no steady dip. (Changed after the final review, user, 2026-12-10: counted, the bus still made every speaker dip by 0.08-0.5 dB whenever the LFE channel played along, so the bus counts nothing in the headroom; an overload of the sub's bass is its own limiter's.)
- Without a sub (after the final review, user, 2026-12-10): every speaker shares one limiter, the full-range speakers carrying the bus included, so an overload turns all of them down together and the image stays put; the subs' own limiter applies where the device has subs.
- Mixed layouts: the full-range speakers get the allpass that matches the crossover (the LR4 high-pass plus low-pass), so a sound shared by a small and a full-range speaker stays flat at the crossover. Exact for one crossover group; with several groups each full-range speaker gets the allpass of the group whose small speakers it shares most of its sources with (close, not exact). This is a second per-output filter in the same stage.

## Left to the builder

The exact SoA layout, how the bus rows sit beside the gain plan, the tile function's signature, and the check scripts' new cases, within the constraints above.
