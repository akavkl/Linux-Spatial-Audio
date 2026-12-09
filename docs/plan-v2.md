# Plan: runtime HRTF rendering for any layout in the PipeWire Master (v2)

Project: `/mnt/CachyOS-data/Projects/Linux Spatial Audio` (git, `main`, v1.0.1). Read `CLAUDE.md` there first, and follow its "Applying a change" steps for every live install.

## Context

The Master holds audio as a 7th-order Ambisonics scene and pans it (AllRAD) to one of 4 speaker
layouts precomputed by `generate.py`, chosen by the device's channel count. It has no HRTF.

The user wants spatial rendering like DTS Sound Unbound, for any output layout: headphones,
soundbars, full surround. It must be HRTF-based where needed, high fidelity, cheap at runtime,
data-oriented, and allocation-free in the audio thread. Sources can be fixed (channel beds) or
dynamic (moving objects). Head tracking is out of scope for now.

## Decisions (user's unless marked "my call")

**Output modes (per device, as in DTS)**
- **Headphones:** the whole scene is rendered through HRTFs.
- **Speakers:** real speakers play what they cover; directions of 7.1.4 the layout can't cover
  (rules under Speaker virtualisation) become HRTF virtual speakers with crosstalk cancellation.
- **Pass-through:** no HRTF, for a receiver or soundbar that renders by itself. The user's
  Sound Blaster X4 feeds such a receiver; it reports `port.type: speaker`, so it needs a one-time
  override.
- **Choosing the mode:** automatic with override.
  - Auto: an ALSA route of type headphones/headset, or a bluez form factor headphone/headset/
    hands-free/handset, means headphones; anything else, including an unknown form factor, means
    speakers (my call). Check the FiiO BTR17's reported form factor when it's connected; it may
    need an override.
  - Overrides: per device, with the `spatial-audio` command or by editing the settings file;
    remembered; applied within about a second.

**Layouts**
- Any set of PipeWire channel positions (the 35 names). The decoder is computed at runtime in Rust
  for the device's actual channels.
- A device with only MONO or AUX channels gets FL/FR, which PipeWire's channel mixer folds.
- Angles default to the standard direction of each label; per-device overrides (e.g. a soundbar's
  real geometry).

**Channel beds (normal app audio)**
- Beds no longer pass through the internal scene; routing is precomputed per position (gains or
  filters).
- Speakers and pass-through modes:
  - a channel the device has (same label) goes **1:1** to that speaker, channel for channel, as in
    DTS Virtual:X;
  - a channel the device lacks is panned point-source style (VBAP) between the nearest real
    speakers, plus virtual speakers in speakers mode (my call: VBAP, the panner that matches
    channel-for-channel playback);
  - angle overrides don't change the 1:1 match, which goes by label.
- The Ambisonics scene (objects, Master Ambisonics) keeps AllRAD.
- On headphones, each channel gets the HRTF interpolated at its exact direction.
- LFE-type channels (LFE, LFE2, LLFE, RLFE) skip the scene:
  - to the device's LFE output if it has one;
  - otherwise to the front pair at -6 dB each;
  - diotic on headphones.
- This fixes v1, where content from below-front reaches the subwoofer full-band.

**Objects (dynamic sources)**
- A new "Master Objects" sink. Each object is 1 mono channel, so 64 objects per sink (PipeWire's
  channel limit); more sinks give more. There is no 16 cap: that is DD+ JOC's limit.
- Per-object controls, modelled on Dolby OAMD and Windows `SetPosition`:
  - position X, Y, Z in metres, listener-relative (Windows convention: x right, y up, z back;
    converted to the internal azimuth-positive-left convention);
  - Gain;
  - Ramp (ms);
  - Distance switch (off = direction only, far-field; on = distance effects);
  - Commit counter.
- Updates are applied at the next block start and ramped per tile, so timing is block-rate, as on
  Windows.
- Tearing guard: the app sends Commit last in the same Props message; the plugin reads Commit
  first, then the values. Valid because x86-64 stores become visible in order; documented as an
  assumption.
- Objects go through the distance stage, then are encoded into the 64-channel scene, then rendered
  like Master Ambisonics.
- On headphones, objects use the scene's HRTF filters, not per-object HRTFs (my call: cheaper and
  smooth for moving sources at the same 7th-order quality).
- Master Objects' output is routed to the Master's device by the script, like Master Ambisonics.

**Acoustics**
- Default: an infinite open room, meaning free field, far-field, no reflections.
- With an object's Distance switch on, the physics of ray-traced audio minus materials apply (no
  surfaces, so direct path only):
  - level gain = min(1, r_min / r), with r_min default 1 m (Steam Audio's inverse-distance model);
  - 3-band air absorption, with coefficients from ISO 9613-1 at 20 °C / 50 % RH (my call);
  - travel delay of r/c, with sample-wise fractional-delay interpolation, giving Doppler. Turning
    the switch on or off glides the delay instead of jumping.
- No occlusion, transmission or reflections. Apps that ray-trace their own rooms can send
  Ambisonics to Master Ambisonics.

**HRTF data**
- A SOFA file is loaded at runtime with libmysofa through hand-written FFI:
  `mysofa_load` → `mysofa_check` → `mysofa_tocartesian` → `mysofa_free` (checked in
  `/usr/include/mysofa.h`).
  - The data stays at its native rate. It is not resampled with `mysofa_resample`, but converted
    into the rate-independent form described under Psychoacoustics.
  - Not `mysofa_open`, whose normalisation and interpolation don't suit this use.
  - Default file: `/usr/share/libmysofa/default.sofa` (MIT KEMAR).
- Lookup tables where they pay (the user's suggestion):
  - the headphone SH filters (64 × 2 ears; plain least squares below about 4 kHz, MagLS above,
    with diffuse-field EQ), built once per SOFA file and rate;
  - a rate-independent table of the measured directions (perceptually smoothed magnitude in Hz,
    onset/ITD in seconds, triangulation), giving interpolated HRTFs at any angle and any rate;
  - an in-process cache, plus a disk cache in `~/.cache/spatial-audio/`.
- A dense precomputed angle grid is rejected: more memory and less accurate than interpolating the
  measured grid.
- Facts about the set (from the planning agent; re-check in M3): 710 directions; nothing below
  -40° elevation (so least squares is regularised); exactly left/right symmetric (halves the
  decoder's headphone cost).

**FFT**
- rustfft + realfft. RustFFT selects AVX+FMA at runtime.
- In `run()`, only `process_with_scratch` with preallocated scratch, so no allocations. Before each
  inverse, zero the DC and Nyquist imaginary parts. A returned `InputValues` error is ignored,
  never unwrapped.
- Plans and spectra are built off the audio thread.
- This ends the plugin's no-crates rule. The first build needs internet to fetch the crates;
  `Cargo.lock` pins them.

**Latency**
- Configurable; default zero added latency.
- Exception: about 1 ms only in speakers mode with virtual speakers, where the
  crosstalk-cancellation filters need a modelling delay.
- The plugin reports its latency through the LADSPA output port `latency`. filter-graph reads it
  only when the plugin is activated, so after a latency change the script re-activates the node
  (one short gap).

**Psychoacoustics: every sample rate**

The goal: the same perceived result at 44.1, 48, 88.2, 96, 176.4 and 192 kHz.
- **Rate-independent HRTF model:**
  - Each measured direction is stored as magnitude on a frequency axis in Hz, smoothed in
    perceptual bands (ERB / 1/3 octave), plus an onset delay (ITD) in seconds.
  - Filters for the graph rate are synthesised from that as minimum phase plus delay, the standard
    perceptually equivalent HRTF model. There is no time-domain resampling, so the 44.1 and 48 kHz
    families are treated identically.
- **Sub-sample delays:**
  - ITDs, crosstalk modelling delays and HRTF onsets are applied as exact phase ramps in the
    frequency domain.
  - Reason: one sample at 44.1 kHz is 22.7 µs, above the ~10 µs ITD just-noticeable difference, so
    integer-sample delays would shift images audibly.
- **Above the HRTF set's band** (KEMAR ends at 22.05 kHz) at 88.2–192 kHz: magnitude is extended
  flat at its diffuse-field-equalised level with a smooth taper, and ITD is kept. Content beyond
  the set passes neutrally: not muffled, no imaging. It is inaudible either way.
- **Every parameter in physical units,** converted per rate when a design is built:
  - ramps and the 20 ms crossfade;
  - the 1 ms crosstalk delay and its 200 Hz / 8 kHz band edges;
  - the MagLS crossover (~4 kHz);
  - air absorption (Hz, with IIR coefficients designed per rate by bilinear transform with
    prewarping);
  - delay-line size (max distance × rate);
  - the latency setting (ms);
  - partition sizes (from each filter's length at that rate).
- **Doppler interpolator:** quality target defined in the audible band (error ≤ -90 dB below
  20 kHz at every rate); the interpolator is picked per rate if needed.
- **Loudness:** normalisation defined in dB, independent of rate, so switching rate or mode keeps
  the perceived level.

**Psychoacoustics: every bit depth**

- **Internal processing:** f32. Apps' and devices' formats (S16/S24/S32/F32) are converted by
  PipeWire. Internal error budget: ≤ -120 dB relative (below 20-bit), verified by tests, so
  inaudible.
- **Clipping:** PipeWire hard-clips to full scale when converting to an integer device format
  (`SPA_CLAMPF` in `fmt-ops.h`). HRTF peaks, crosstalk boosts (up to +10 dB) and summed channels
  can exceed full scale.
- **Headroom (user): a zero-latency soft limiter** at every plugin's outputs, in every mode.
  - No lookahead, so no added latency: instant attack on the current sample's peak, smooth release
    (about 50–100 ms, in ms per rate).
  - **One gain linked across all outputs,** so limiting never shifts the spatial image.
  - The gain is exactly 1.0 below the threshold (about -0.5 dBFS, leaving a margin for
    inter-sample peaks). Content under the threshold stays bit-exact, including 1:1 pass-through.
  - Data-oriented fast path: first the block's peak across live outputs; if it is under the
    threshold and the gain is already 1.0, the limiter does nothing for that block.
- **Dither:** PipeWire 1.6.12 offers `none`, `rectangular`, `triangular`, `triangular-hf`,
  `wannamaker3` and `shaped5` (Lipshitz noise-shaped). All the user's device outputs are at `none`
  today. Truncation distortion is audible on quiet fades at 16 bit and not at 24 bit or more.
- **Dither (user): noise-shaped (`shaped5`) on 16-bit devices only.**
  - When the Master plays into a device whose negotiated format is 16-bit (read from the device
    node's `Format` param), the script sets that device node's `dither.method` to `shaped5`.
  - 24/32-bit devices are left alone.
  - The previous value is remembered and restored when the Master moves to another device.

**Not changed**
- Rust LADSPA plugin, installed atomically to `~/.local/lib/ladspa/`.
- `flags = [ nofail ]`.
- Git rules from `CLAUDE.md`.
- Versioning: the Cargo version matches the tag.

## Architecture

### Plugin kinds and renderer

One `.so`, three kinds, one shared renderer:

| kind | pass-through | speakers + virtual | headphones |
|---|---|---|---|
| `master` (35 beds) | 1:1 for matched channels, VBAP over real speakers for the rest | 1:1 + VBAP over real + virtual speakers; crosstalk-cancellation filters on virtual feeds | one HRTF filter pair per active position |
| `master_decoder` (64 ACN) | gains | gains + crosstalk filters on virtual feeds | SH filters (parity trick: L = A+B, R = A-B) |
| `master_objects` (64 objects) | distance stage → encoder → scene → as decoder | same | same |

- **Gain path:** the existing `Plan` kernel (`matrix-plugin/src/kernel.rs`: 64-sample tiles,
  silence skipping).
- **Filter path:** frequency-domain MIMO convolution, added to the gain path's outputs.
- **Outputs:** 35 `Out <pos>` ports. Only the device's positions are computed; the rest are zeroed
  once.

### Threading and real-time safety

- **Instances are short-lived.** PipeWire re-instantiates on every suspend/resume and rate change
  (agent finding from PipeWire 1.6.0 source; verify on 1.6.12 in M0). So designs live in an
  in-process cache, and `instantiate` reuses them.
- **Worker thread per instance:**
  - spawned in `instantiate`, joined in `cleanup`;
  - builds designs: SOFA tables, MagLS, AllRAD, crosstalk filters, partition spectra, FFT plans;
  - its body runs under `catch_unwind`, with `panic = "unwind"`;
  - wakes every second to poll the settings file's mtime.
- **Swap protocol:**
  - The worker publishes a new set through `AtomicPtr`.
  - `run()` takes it, primes its convolution history from a time-domain history ring, and
    crossfades about 20 ms.
  - The old set is handed back through `retired`, and only the worker frees it.
  - FTZ/DAZ is set for the duration of `run()`.
- **Cold first build** of a new SOFA file and rate: start on panning only, then crossfade in the
  HRTF set.

### Settings and the control plane

- **WirePlumber script → plugin (device facts only).** The script writes
  `State("spatial-audio-active")` (a keyfile in `~/.local/state/wireplumber/`):
  - the device name;
  - its channel positions;
  - its auto-detected type (headphones/speakers);
  - a serial.

  It then bumps the `Serial` control on every plugin node. The Lua sandbox has no file I/O, so this
  is its only channel.
- **User settings → plugin.** `~/.config/spatial-audio/settings.ini` is plain INI:
  - a `[global]` section and `[device "<node.name>"]` sections;
  - keys `mode`, `angles`, `virtual`, `latency_ms`, `hrtf`, `lfe_gain_db` (`target` removed in v2.3.0: there is no target layout, user, 2026-12-07); added later: `object_max_distance` and `object_min_distance` (M6), `distances` and `levels` (v2.2.0, device sections only) (note, 2026-12-10).

  The plugin's worker reads it, parsing it by hand without crates, and merges it with the device
  facts. The `spatial-audio` CLI (pure Python, installed to `~/.local/bin`) writes the file
  atomically, then pokes metadata (`pw-metadata -n spatial-audio`; since v2.3.0 the command is Rust
  and reaches PipeWire through libpipewire, without `pw-metadata`: note, 2026-12-10). The script turns that poke
  into a Serial bump, so the change applies at once. Hand edits apply within about a second through
  the mtime poll.
- **CLI subcommands:** `status`, `mode`, `angles`, `virtual`, `latency`, `hrtf`,
  `object` (added later: `distance` and `level`, v2.2.0; note, 2026-12-10).
- **Status:** `$XDG_RUNTIME_DIR/spatial-audio/<label>.status`, plus `Applied` and `latency` output
  ports.
- **Tests:** `SPATIAL_AUDIO_CONFIG` and `SPATIAL_AUDIO_SETTINGS` override the paths.
- **Install:** `generate.py` installs the new script and its WirePlumber component as
  `spatial-audio` and removes the v1 `master-ambisonics.lua` and its config, so only one script
  runs.

### Convolution engine

- **Partitioning:** uniformly partitioned overlap-save with block B following PipeWire's block
  size, which gives zero added latency.
  - Spectra are precomputed for every power-of-two B up to the cost-model optimum (one partition at
    48 kHz for the ~530-tap trimmed HRIRs).
  - On a block-size change, the frequency-domain delay line is rebuilt from the history ring, with
    hysteresis.
  - Odd n uses partial-block processing.
- **Data layout (SoA):** re/im planes `[pair][partition][bin]`; delay line `[input][slot][bin]`
  with a mask of nonzero slots; silent inputs skip their transforms.
- **Latency option:** with latency D > 0, processing uses fixed blocks with matching delays on all
  paths, so the output is delayed by exactly D.

### Speaker virtualisation

- **Which directions become virtual:** the Master's positions not covered by the real speakers (there is no target layout, user, 2026-12-07; until v2.3.0 the 7.1.4 positions). Rules:
  - horizontal: a gap of more than 120° between real speakers;
  - elevated: no real elevated speaker within 60°;
  - a per-device `virtual=` list overrides these rules.
- **Panning:** both panners use one hull of real + virtual + imaginary speakers. Imaginary speakers
  are generalised (poles, horizontal gaps) and redistributed to hull neighbours.
  - The scene (objects, Master Ambisonics) uses AllRAD over that hull.
  - Unmatched beds use VBAP over the same hull.
  - Virtual-speaker feeds from both are summed before the crosstalk filters.
- **Crosstalk filters:** `w = Cᴴ(CCᴴ+βI)⁻¹ d e^{-jωτ}`, with τ ≈ 1 ms and β = 0.05·tr(CᴴC)/2.
  - Blended to panning below 200 Hz and above 8 kHz; boost capped at +10 dB.
- **Pair for each virtual speaker:**
  - the front symmetric pair for |az| ≤ 90°;
  - otherwise the rearmost symmetric pair;
  - with only one pair (stereo or soundbar), that pair is used for every virtual speaker;
  - with no symmetric pair at all, the virtual speaker becomes an imaginary one and is
    redistributed, and the status file reports it.

### Objects

- **Data:** SoA per object: position (current and target), gain, ramp, commit, distance switch,
  distance state, a delay-line ring and air-absorption filter state.
  - The ring is sized for a configurable maximum distance: 100 m ≈ 14k samples at 48 kHz, or about
    14 MB for 64 objects at 192 kHz.
- **Per tile:**
  1. Interpolate the delay sample by sample (4-point Hermite or a better interpolator chosen by
     measurement).
  2. Apply gain and 3-band air absorption.
  3. Compute the target SH gains by recurrence and ramp them (2 FMAs per object per channel per
     sample).
- All buffers are sized at `instantiate`.

## Milestones

Each milestone ends testable. **Commits, tags and live installs/restarts happen only after asking
the user.** `CLAUDE.md` is updated with every change.

- **M0 Groundwork:**
  - verify the agent's PipeWire findings on 1.6.12 source (instance lifetime, unsynchronised Props
    writes, `latency` port read only at activation) and the WirePlumber sandbox (no `io`); record
    them in `CLAUDE.md`;
  - split modules (engine, worker, design, allrad, hrtf, ctc, objects, config, cache, mysofa);
  - add rlib for `cargo test`; counting-allocator test harness;
  - record the benchmark baseline; update the decisions in `CLAUDE.md`.
- **M1a Runtime layouts (pass-through):**
  - worker, swap and crossfade; config and Serial/Applied ports; settings-file reader;
  - runtime AllRAD (scene) and VBAP (unmatched beds) in Rust; 35 outputs; 1:1 matched beds; LFE
    routing;
  - the linked soft limiter at the outputs.
  - Checked against a generalised Python `allrad()` and a Python bed router (1:1 + VBAP) in
    `generate.py`, which stay the test references.
- **M1b Live:**
  - Lua v2, moved to a repo template, with device detection, State and Serial; `shaped5` dither on
    16-bit devices, with restore;
  - `spatial-audio` CLI (`mode`, `status`);
  - a 35-channel playback stream, whose cost is measured first;
  - removal of the v1 script.
  - Live check. Tag v2.0.0 if the user agrees.
- **M2 Convolution engine and latency option:** checked against direct convolution across block
  sizes and odd n; zero-latency impulse test; benchmarks across block sizes.
- **M3 HRTF tables:** libmysofa FFI; measured-grid tables; MagLS + diffuse-field EQ; in-process
  cache; cold-build timing.
- **M4 Headphones mode:** for `master` and `master_decoder`; live check on the laptop jack or the
  FiiO BTR17.
- **M5 Virtual speakers + crosstalk cancellation:** CLI `angles`, `virtual`, `target`; crosstalk
  sanity test (speaker outputs × KEMAR at ±30° ≈ HRTF at the virtual direction, in band).
- **M6 Master Objects:** ramped encoder; distance level, air absorption, delay + Doppler; routing;
  zipper, allocation, torn-update and Doppler-pitch tests; 64-object benchmark.
- **M7 Disk cache:** prebuild the other allowed rates; status file; hit/miss/corruption tests.
- **M8 (optional):** hand-written AVX2 complex multiply-accumulate under `--intrinsics`;
  `stream.dont-remix` if M1b shows it pays.

## Critical files

- `matrix-plugin/src/lib.rs`: kinds, ports, `instantiate`/`activate`/`run`/`cleanup`, swap; new
  modules beside it.
- `matrix-plugin/src/kernel.rs`: `Plan` reused; add the SoA complex multiply-accumulate and the
  ramped encoder.
- `matrix-plugin/src/ffi.rs`: `activate`; output control ports (`latency`, `Applied`).
- `matrix-plugin/Cargo.toml`: add rustfft, realfft; link `mysofa`; `crate-type` adds `rlib`;
  `panic = "unwind"`.
- `generate.py`: `positions.rs` replaces the decoder tables; generalised `allrad()` and bed-router
  (1:1 + VBAP) references; three modules with `Serial` controls and 35 outputs; installs the Lua template and the CLI; removes the
  v1 script.
- New: `wireplumber/spatial-audio.lua` (template), `bin/spatial-audio` (CLI).
- `tests/check_plugin.py`, `tests/check_recording.py`: extended per mode.
- `CLAUDE.md`: decisions, facts, baselines, open items.

## Verification

- **`cargo test`:**
  - SH addition theorem; hull covers the sphere;
  - overlap-save vs direct convolution across random block-size sequences (32↔8192, odd n,
    silence);
  - MagLS properties; interpolation exact at measured points; crosstalk C·w ≈ d in band;
  - ramp continuity; delay-line Doppler pitch matches the analytic value;
  - **zero allocations in `run()`** under block-size changes, swaps, crossfades and config storms
    (counting global allocator);
  - swap stress test; settings-file parser.
- **`tests/check_plugin.py` (C ABI, pure Python references):**
  - pass-through: matched bed channels bit-exact 1:1 below the limiter threshold; unmatched channels vs the Python VBAP
    reference; the scene (`master_decoder`) vs Python AllRAD, for random layouts and overrides (to
    2e-5, with exact zeros);
  - headphones: symmetry, LFE diotic, zero-latency impulse, block-size independence, spot bins vs
    Python MagLS;
  - `latency` port equals the measured delay;
  - crossfade continuity;
  - `--bench` over mode × stream × block size, pinned to a P-core.
- **Live (`tests/check_recording.py`, manual links):** record the Master input and the device
  monitor, run the same input offline through the installed `.so` with the same settings and block
  size, compare (≤ -100 dB). `pw-top` vs the v1 baseline (~44 µs per 1024-sample block at 48 kHz on
  stereo).
- **Every sample rate:** `cargo test` and `check_plugin.py` run at 44.1, 48, 88.2, 96, 176.4 and
  192 kHz. Checks:
  - the same magnitude response in Hz (within 0.1 dB in the audible band);
  - the same ITD in µs (within 2 µs);
  - the same latency in ms;
  - neutral pass-through above the HRTF band;
  - Doppler error ≤ -90 dB below 20 kHz.
- **Every bit depth:**
  - f32 internal error ≤ -120 dB.
  - Limiter:
    - bit-exact below the threshold;
    - no output sample above the threshold with all channels at full scale and maximum crosstalk
      boost;
    - an identical gain on every output (image preserved);
    - release time in ms equal at every rate;
    - zero added latency.
  - Live checks on S16 (Bluetooth), S24 (Sound Blaster) and S32 (built-in) outputs.
  - `dither.method` reads `shaped5` on a 16-bit device while the Master uses it, and is restored
    afterwards.
- **Device switching:** built-in speakers ↔ Sound Blaster ↔ headphones. Ask the user before
  changing their default output.

## Notes for the builder

- Unmeasured risk: 35-channel output streams may cost more in PipeWire than the plugin itself.
  Measure in M1b.
- Rates above 48 kHz cost 2-4×; KEMAR has nothing above 22.05 kHz.
- No Linux app produces objects today; the objects sink is infrastructure, tested with the CLI and
  synthetic signals.
