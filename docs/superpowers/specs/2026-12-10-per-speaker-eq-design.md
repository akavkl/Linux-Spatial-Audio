# Per-speaker EQ (v3 item 9): design

Status: approved with the audit's fixes (user, 2026-12-11: "audit the plan and fix any issue you find then implement it").

## Intent

The user dropped mic calibration and room EQ (2026-12-10) for EQ curves made elsewhere (AutoEQ, REW and the like) and brought here: "per-speaker GraphicEQ and ParametricEQ (only 1 active per-device) via importing, copy-paste or writing. Also add a toggle to use 1 GraphicEQ/PEQ for all speakers." Each channel of a device (a speaker, the sub, or in headphones mode an ear) gets its own curve, or with the toggle one curve plays on all of them; a device uses either GraphicEQ or ParametricEQ, never both at once.

## What it must cover

- Both curve types, in the text formats EqualizerAPO and AutoEQ write (the user's choice), per channel of a device or one for all channels.
- Every mode: pass-through, speakers (with or without virtual speakers) and headphones, per ear (the user's choice, 2026-12-10; this reopens the 2026-12-05 decision against headphone EQ).
- All three sinks (Master, Master Ambisonics, Master Objects): they mix in PipeWire, so each applies the same EQ to its own outputs.
- Getting a curve in: importing a file, pasting text, writing text, in the GUI and the `spatial-audio` command.

## Goals, non-goals, anti-goals

- Goals: the curve that is imported is what plays (exact; for GraphicEQ the user's "custom Rust implementation like how it has been done for HRTF"); no added latency; other settings switch as fast as today; nothing set leaves every output bit-identical to v3.0.3; zero allocations in `run()`; data-oriented as the project's rule asks, run by specialized fused kernels (the kernelizer, below).
- Non-goals: measuring (no microphone, no target curves), EqualizerAPO's other directives (`Channel:`, `Include:`, `Device:`, `Delay:`, `Copy:`, convolution files), any automatic gain compensation.
- Anti-goals: a curve that sounds different from the same file in EqualizerAPO; EQ that changes a speaker's timing against the others (it must not move the image or break the crossover's sum).

## Approaches

- GraphicEQ (an arbitrary curve, e.g. AutoEQ's 127 points):
  - A. An exact minimum-phase filter per channel, designed on the worker and convolved at zero latency (chosen; the user: "custom Rust implementation like how it has been done for HRTF": designed in the project's own Rust code with rustfft/realfft only, run by the project's own partitioned convolution, cached like the HRTF filters).
  - B. The curve fitted by up to about 20 peaking filters: cheapest, but within about 0.5 dB only.
  - C. Both curve types as convolution: one path, but ParametricEQ would lose its exact, cheap biquad form.
- ParametricEQ: each filter a biquad (one sensible way: exact, no latency).
- How the EQ runs (the user's idea, 2026-12-10: a "kernelizer, that kernelises the GEQ/PEQ as fused kernel"):
  - precompiled variants specialized by section count, chosen by the kernelizer (chosen, like the existing fused kernels: a game's shader permutations);
  - machine code generated at design time from the text (would need a code emitter, executable memory and code per CPU feature; maybe 10-20 % faster).
- Where the EQ runs (the builder check: low, narrow filters take seconds to settle):
  - once per plugin instance on the final output, after the crossfade between designs, kept across designs while the curves are unchanged (chosen, 2026-12-11);
  - per design, waiting for the EQ to settle at every settings change (up to seconds), or with that wait capped.

## How it works

1. Settings and storage (calls marked in "Calls").
   - In a device's own section of `settings.ini`: `eq = graphic | parametric` (no key or `off`: no EQ) and `eq_all = on | off` (the toggle; default off). Like `distances`, only in a device's section; in `[global]` ignored with a warning.
   - The curves are text files, kept as pasted, under `eq/<device node.name>/` beside `settings.ini` (`~/.config/spatial-audio/eq/...`; a `/` in the name escaped): `graphic/<POS>.txt` and `parametric/<POS>.txt` per channel (`FL.txt`, `LFE.txt`, ...), and `graphic/all.txt` and `parametric/all.txt` for the toggle. Both types can be stored; only the active type plays. With `eq_all = on` only `all.txt` of the active type plays, on every channel of the device, the sub included.
   - The plugin's worker reads them (never the audio thread); the 1 s file poll also watches the active device's EQ files, and the command and the GUI write them atomically under the settings directory's lock (as `ini::update`) and poke after writing, as for settings.
   - One EQ module (the formats' parser, the filter formulas, the GraphicEQ interpolation, the response of a curve) is compiled into the plugin, the command and the GUI, as `config.rs` is, so the GUI's plot is what plays.
2. Formats (EqualizerAPO / AutoEQ, the user's choice).
   - GraphicEQ: one line `GraphicEQ: f1 g1; f2 g2; ...` (Hz, dB), points sorted by frequency. Between points the gain is linear in dB over log frequency; below the first and above the last it holds the end value (EqualizerAPO's documented behaviour). Points at or above half the rate still shape the curve below it.
   - ParametricEQ: `Filter[ n]: ON <type> Fc <f> Hz [Gain <g> dB] [Q <q> | BW Oct <bw>]` lines, every filter type and parameter EqualizerAPO's configuration reference documents (PK, LP, HP, BP, LS, HS, NO, AP, LSC, HSC, LS 6dB, LS 12dB, HS 6dB, HS 12dB, LPQ, HPQ, `LSC x dB`, `HSC x dB`). `OFF` filters and `ON None` are skipped. A `Preamp:` line is read and not applied (the user chose "as written": no preamp at all).
   - Lines that are not curve lines are ignored, as EqualizerAPO's documentation says it does ("all lines not conforming to this format are silently ignored"; so REW's header lines just work), but not silently here: each ignored line is shown as a warning (the plugin's status, the command, the GUI). A number that cannot be read or is not finite, or a Q or bandwidth at or below 0, makes that filter or point an ignored line too. A filter whose Fc is at or above half the rate is dropped at that rate, with a warning in the status. The command and the GUI check what does not depend on the rate.
3. The kernelizer (worker, per curve set and rate): compiles a device's EQ text into what the audio thread runs.
   - ParametricEQ: each filter's biquad from the RBJ Audio EQ Cookbook (public), with EqualizerAPO's documented type names and AutoEQ's (MIT licence) conventions for the types it writes, in f64; at most 32 filters per curve. Channels are packed into blocks of 8 lanes (SoA, one vector per coefficient and state), a block's section count being its longest chain's, shorter chains padded with identity sections (exact: they pass the signal unchanged); each block runs the precompiled fused kernel specialized to its section count (1 to 32 sections, loops unrolled), chosen by table lookup; the coefficients are data.
   - GraphicEQ: the interpolated magnitude on a fine grid, then a minimum-phase FIR by the real-cepstrum method, all in the project's Rust code, run by the project's partitioned convolution engine (as the HRTF filters are) with its zero-latency timing; its length within the engine's limit of 18432 taps (384 ms at 48 kHz, 192 ms at 96 kHz, 96 ms at 192 kHz; the audit: a longer limit would mean rewriting the engine's input ring), long enough for the curve where that fits. The worker measures the FIR's deviation from the curve over the band and reports it: a warning when it exceeds 0.1 dB (at 192 kHz, narrow features below about 40 Hz).
   - Cached like the HRTF filters: in memory per process, on disk per curve contents and rate, and prebuilt for PipeWire's allowed rates; a channel whose GraphicEQ is not built yet plays without it and fades it in once built (as headphones play a stand-in while HRTF tables build).
4. Run time.
   - Once per plugin instance, on the final output: after each design's render and bass management's stage, after the crossfade between designs, before the beds' headroom and the limiters (so the limiters catch the EQ's boosts; EQ counts nothing in the headroom: "as written", the user's choice). A sub's EQ thus also shapes the bass it was sent, and a small speaker's EQ applies to its high-passed signal. In headphones mode the two outputs are the ears (FL left, FR right), after the sum/difference decoding.
   - Kept across designs while the device's curves and the rate are unchanged: a design change (mode, angles, distances, crossover, ...) switches as fast as today; during its 20 ms crossfade the EQ filters the blend (a smooth transition, not the exact blend of two separately EQ'd designs).
   - How it reaches the instance: the worker builds the EQ with each design it publishes, keyed by the device's curves (their contents) and the rate; when a new design's EQ has the running EQ's key, the instance keeps the running EQ and its state (handed between the two sets: no allocation in `run()`).
   - An EQ edit: the old EQ keeps playing while the new one becomes ready on the same signal, then a 20 ms crossfade from the old EQ to the new. A GraphicEQ is prepared from the EQ's own input history (the final output's last samples), exactly as the engine prepares a design's filters, so it is ready within a few calls; a ParametricEQ starts from silence and is ready once its chain has settled (its decay, as bass management's settle-in measures it).
5. Command and GUI.
   - Command (calls): `spatial-audio eq [off | graphic | parametric] [--all on|off] [--device NAME]` shows or sets the active type and the toggle; `spatial-audio eq-curve (NAME | all) [--graphic | --parametric] (--file PATH | - | TEXT... | standard) [--device NAME]` shows or sets one curve of a type (default: the active type), `-` reading standard input (a paste), `standard` removing it. Ignored lines are printed as warnings; a curve with nothing playable in it is refused with status 1.
   - GUI: an EQ tab for a device scope: the type (off, GraphicEQ, ParametricEQ), the toggle, and per channel (or "all") a text box where a curve is pasted or written, an Import button (a file picker), a plot of the curve that will play (magnitude in dB over log frequency) and its warnings; held until Apply, merged into the files as they are then, like the other edits.
   - Status: `eq=graphic FL,FR,LFE` / `eq=parametric (all)` and the warnings, also in `spatial-audio status`.

## Constraints and tests

- Nothing set: every output bit-identical to v3.0.3 (the two builds side by side, as for bass management).
- ParametricEQ: each type's response against the cookbook formula computed independently (magnitude and phase at test frequencies, 44.1, 48, 96 and 192 kHz), with REW's and AutoEQ's own example files.
- GraphicEQ: the played magnitude within 0.1 dB of the interpolated curve from 20 Hz (or the lowest point) to 20 kHz (or 0.45 x rate), at every rate; minimum phase (the impulse starts at sample 0: no added latency).
- Per channel and all-channels; each mode, the ears in headphones mode; all three sinks; with bass management (a sub's EQ on its bus).
- Transitions: a design change with the EQ unchanged keeps the EQ's state (no wait; output = the EQ run on the crossfaded signal); an EQ edit equals, after its settle-in, the crossfade of the old and the new EQ on the same signal as if the new one had always run; a new instance with a cached GraphicEQ has it from the first sample.
- Parsing: AutoEQ's GraphicEQ.txt and ParametricEQ.txt, REW's export (header, `ON None`), ignored lines warned about.
- `tests/no_alloc.rs` with EQ; cost measured (`--bench`, the variants' `.so` size, build time).
- Live: the X4 and the MOMENTUM 4 (headphones mode; it must be connected) with a curve, `check_recording.py` bit-exact; `check_recording.py` predicts through the plugin when the status has an `eq=` line (the bed router knows no EQ, as with `bass=`).
- Version 3.0.4.

## Calls made in this design (the user can change them)

- Storage: `eq` and `eq_all` in the device's section; the curves as text files under `~/.config/spatial-audio/eq/<device>/`, kept as pasted, both types kept.
- With the toggle, one curve on every channel of the device, the sub included.
- Lines that are not curve lines are ignored as EqualizerAPO does, each shown as a warning; a filter at or above half the rate is dropped at that rate.
- Filter formulas: the RBJ Audio EQ Cookbook with EqualizerAPO's documented names and AutoEQ's conventions; not measured against EqualizerAPO itself (no Windows here).
- At most 32 ParametricEQ filters per curve; GraphicEQ's filter within the engine's 18432 taps, its deviation from the curve measured and warned about above 0.1 dB (the audit replaced the earlier "own length limit": the engine's input ring sets it).
- EQ counts nothing in the headroom; it applies after bass management, on each channel's whole output.
- The command's names (`eq`, `eq-curve`), the GUI's EQ tab, the status line.

## The user's decisions

- (2026-12-10) Per-speaker GraphicEQ and ParametricEQ in place of mic calibration and room EQ; one type active per device; importing, copy-paste or writing; a toggle for one curve on all speakers.
- (2026-12-10) Formats: EqualizerAPO / AutoEQ text.
- (2026-12-10) Headphones mode: yes, per ear.
- (2026-12-10) Writing: text, in the same format as the files, with a plot of the curve.
- (2026-12-10) Boosts: as written, no preamp (a file's `Preamp:` is not applied); the limiter catches overloads.
- (2026-12-10) GraphicEQ: exact, "custom Rust implementation like how it has been done for HRTF".
- (2026-12-10) The kernelizer: the EQ text compiled on the worker into specialized fused kernels, as precompiled variants (no runtime code generation).
- (2026-12-11) The EQ runs once per plugin instance after the crossfade, kept across designs while the curves are unchanged.

## Left to the builder

The SoA layout of the sections, where the convolution gets its input history and block sizes, the FIR length rule and the cepstrum's grid, the disk cache's keys and invalidation, the plot's drawing, the command's parsing details and messages, the check scripts' cases, and each ParametricEQ type's exact formula and defaults from the cookbook, EqualizerAPO's documentation and AutoEQ's conventions (none of EqualizerAPO's code), within the constraints above.
