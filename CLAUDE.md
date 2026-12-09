# Linux Spatial Audio

Position-based PipeWire "Master" for this machine: apps play into 35 named positions and the Master renders them for whatever device it plays into; apps that send 7th-order Ambisonics use "Master Ambisonics", and apps that place mono objects use "Master Objects". The docstring of `generate.py` is the source of truth for what it builds and installs; its constants name every file it writes.

Keep this file current: update it in the same commit as any change it describes, and delete lines that go stale.

## Status

- Installed now: v2.3.0, built from its tag, on 2026-12-07 (the plugin, the Rust `spatial-audio` command, `spatial-audio-gui` and its menu entry); checked live on the X4.
- v2 is done: `docs/plan-v2.md` is its approved plan (milestones M0-M8, all done), released as v2.0.0-v2.3.0 (tags on `v2`). Speaker distance part 2 (a distance-aware HRTF model for speakers mode; spec `docs/superpowers/specs/2026-12-06-speaker-distance-level-design.md`) is not designed yet.
- In progress on branch `v3` (from `v2` at acee18e, 2026-12-10): the improvements the user picked from the audit against Cavern (VoidXH/Cavern), in this order: clean-room notes on Cavern (`docs/clean-room-cavern.md`, done), this file slimmed (done), stale text (done), the flaky `ctc_distance_check`, settings validation, a NaN/inf guard, tests for the WirePlumber script / `generate.py`'s install / the generated config, the pending live checks; then bass management, mic calibration (delay, level, polarity), room EQ (pink noise, a target curve per device); then upmixing (opt-in), object size and roll-off, near-field headphones. Features and the NaN guard get a spec and plan in `docs/superpowers/` first, with the user's decisions asked, not assumed. Each item is committed locally on `v3` as soon as all its tests pass, without asking (user, 2026-12-10); tags, live installs and restarts still happen only after asking the user.
- Decided for the items so far (user, 2026-12-10): settings validation refuses unreadable and non-finite values with a warning and keeps the default; out-of-range values are clamped, with a warning; `lfe_gain_db` accepts -40 to +20 dB; elevations -90 to 90.
- Rollback to v1: `git checkout v1.0.1 && python3 generate.py`, then restart the three services.
- History: `docs/notes.md` holds what this file used to carry about the v1/v2 work: the decisions and facts of milestones M1a-M8, baselines, live checks, the volume-dip fix, the 192 kHz audit, the fused kernels, speaker distance and level (v2.2.0), the GUI and Rust command (v2.3.0). Many of the user's per-subsystem decisions are there: read the subsystem's part before changing it.

## How it runs (v2, installed)

- `generate.py` writes `matrix-plugin/src/positions.rs`, builds the Rust LADSPA plugin, installs it to `~/.local/lib/ladspa/master-ambisonics.so`, writes `~/.config/pipewire/pipewire.conf.d/60-spatial-audio.conf` and `~/.config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf`, installs `wireplumber/spatial-audio.lua` to `~/.local/share/wireplumber/scripts/`, builds `control/` (release, `-C target-cpu=native`) and installs its `spatial-audio` command and `spatial-audio-gui` to `~/.local/bin/` with the GUI's menu entry `~/.local/share/applications/spatial-audio.desktop` (nothing at runtime is Python), and removes v1's files. The installed files are build outputs: change the project and rerun it.
- Three filter-chain sinks, one plugin node each, 35 outputs each (`Out <pos>`; only the device's channels carry signal):
  - `master_position` ("Master", the user's default sink): plugin `master` (node `master`). Channels the device has go 1:1, others are panned (VBAP), LFE-type channels follow the LFE rules.
  - `master_ambisonics` ("Master Ambisonics"): plugin `master_decoder` (node `dec`), 64 ACN channels, AllRAD over the device's speakers. An ordinary sink, outside the Master's chain.
  - `master_objects` ("Master Objects"): plugin `master_objects` (node `obj`), 64 mono objects encoded into the 7th-order scene, rendered with the scene's designs (M6). Routed like Master Ambisonics.
- `spatial-audio.lua` follows the links of `master_position.output` to the device. It writes the device's facts (name, channel positions, headphones/speakers) and PipeWire's `clock.allowed-rates`, `clock.min-quantum` and `clock.rate` (`allowed_rates`, `min_quantum`, `clock_rate`; it follows their changes) to `~/.local/state/wireplumber/spatial-audio-active` with a new serial, sets `master:Serial` / `dec:Serial` / `obj:Serial`, points `master_ambisonics.output` and `master_objects.output` at the device (`target.object`), and sets `dither.method = shaped5` on a 16-bit device (restored when the Master moves on). A change to the `spatial-audio` metadata (the command's poke) bumps the serial.
- The plugin reads that file plus `~/.config/spatial-audio/settings.ini` (`mode`, `angles`, `lfe_gain_db`, ...; `[global]` and `[device "<node.name>"]`; `distances` and `levels`, speakers mode's per-speaker distance compensation and level trim, only in a device's own section). Its worker rebuilds when `Serial` changes or either file's mtime changes (checked every second); `run()` crossfades 20 ms. Per sub-block `run()` makes one fused input pass, then per chunk of at most 1024 samples each set's precompiled render variant and one fused output pass (`src/fused.rs`; `docs/notes.md`, "Fused kernels"). Status: `$XDG_RUNTIME_DIR/spatial-audio/<plugin>.status`, or `spatial-audio status`.
- Plugin instances exist only while audio flows: a suspended Master has none, and the next one reads the current files.

## Applying a change

1. Edit `generate.py` or `matrix-plugin/`.
2. In `matrix-plugin/`, run `cargo test` and `RUSTFLAGS="-C target-cpu=native" cargo test --release` (includes `tests/no_alloc.rs`: `run()` must make zero allocator calls, and `tests/startup.rs`). In `control/`, run `cargo test` and `cargo test --release` (the `spatial-audio` command and the GUI's library, no PipeWire) and `cargo build --release --no-default-features --bin spatial-audio` (the command builds without the GUI's crates). Build both kernels into a scratch target dir (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, and `cargo build --release --features intrinsics`) and run `python3 -I tests/check_plugin.py <built .so>` on each. Every check passes before anything is installed.
3. Ask the user before applying: the restart cuts their audio.
4. Copy the live files (PipeWire config, Lua script, installed `.so`) somewhere safe, run `python3 generate.py` (`--intrinsics` for the AVX2 kernel), then `systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service`.
5. Verify live: no errors in `journalctl --user -u pipewire -u wireplumber`; `pw-link -l` shows the three `.output` nodes linked to the device; `spatial-audio status` shows the device and the plugins at the current serial (plugins only exist while audio flows); cost with `pw-top -b`; `python3 -I tests/check_recording.py` while something plays into the Master. Test signals for live checks go at -90 dBFS per channel (user, 2026-12-05): they come out of the user's speakers, and -30 dBFS (the level of the older checks in `docs/notes.md`) was too loud. The checks compare digital samples on monitor ports (no microphone), so the level doesn't matter to them: at -90 dBFS `check_recording.py` is still bit-exact and its swapped control still shows +1.9 dB. After a code change the HRTF disk cache misses (its key includes the code): the first instance renders the panning stand-in while it rebuilds the tables, so a recording check during that differs; check on an instance started after it (let the Master suspend, then play again).

## Decisions (the user's; they stand until the user changes them)

- Plugin in Rust, LADSPA interface declared by hand. Crates: only rustfft + realfft for v2's FFTs (the user chose "most efficient, zero allocations"); everything else hand-written.
- Two kernels: the default is the portable one, auto-vectorized for this CPU (`-C target-cpu=native`); `--intrinsics` builds hand-written AVX2/FMA with a runtime CPU check.
- The plugin is installed on the system drive because `/mnt/CachyOS-data` mounts with `nofail` and PipeWire loads the plugin at login.
- Both modules carry `flags = [ nofail ]`: if the plugin fails to load, PipeWire starts without the Master.
- Master and Master Ambisonics are separate sinks; the Master's sound does not pass through Master Ambisonics.
- Master Ambisonics' output may go into the Master briefly at login or on a device change, until the script retargets it. Accepted.
- Gains with |g| ≤ 1e-12 are stored as zero (rounding noise that leaves f32 output unchanged).
- Fused kernels (2026-12-06): precompiled variants, like a game's shader permutations, for the input and output side, with compile-time variants for stage flags and channel counts (accepting the larger `.so` and longer build); reordering allowed (last-bit differences acceptable).
- Git: commits authored by Swarnim Sushobhit Lakra <swarnim68@gmail.com> (repo-local config), no co-author trailer, local only (no remote). Release tags are `vX.Y.Z`, matching the version in `matrix-plugin/Cargo.toml`.
- Scope (2026-12-10): "any codec things are not within the scope of this project": no E-AC-3/JOC, TrueHD, ADM BWF, Dolby Atmos Master Format or other codec and file-format work.
- Data-oriented design for every change (2026-12-10): "Ensure data oriented design so that it runs efficiently". As the approved 2026-12-10 plan applies it: real-time work joins the existing fused passes as compile-time variants where it can, with SoA state, work only on live data, coefficients precomputed on the worker, zero allocations in `run()`, and measured cost (including the `.so` size and build time a new variant adds).
- Cavern is used clean-room only (the approved 2026-12-10 plan): its licence carries over to any project that includes any part of its code, so nothing is written from its sources; work from `docs/clean-room-cavern.md` and public literature, and use none of its data.

## PipeWire 1.6.12 / WirePlumber 0.5.19 facts the design rests on

- The filter-graph builtins have no matrix node (`mixer` takes 8 inputs) and audioconvert takes no custom mix matrix. Built from builtins, the Master was 369 nodes and ~240 µs per block.
- filter-graph passes no config to LADSPA plugins, so the matrices are compiled in.
- Smart filters with the same target form one serial chain. A non-smart filter's output stream gets that chain inserted in front of its target. A stream with a defined target (property or `default` metadata) skips smart filters that have no `filter.smart.target` (`/usr/share/wireplumber/scripts/lib/filter-utils.lua`, `linking/get-filter-from-target.lua`).
- The default sink is `master_position` itself, so the Master's device is the node its output links to.
- A recorder aimed at the default device (`pw-record --target <device>` with `stream.capture.sink`) gets the Master inserted in front of it and records the Master's input. To measure a device's output, create the recorder with `node.autoconnect = false` and link it to the device's `monitor_*` ports with `pw-link`, as `tests/check_recording.py` does.
- A `context.modules` entry that fails to load stops PipeWire unless it has `nofail`.
- `generate.py` replaces the installed `.so` by atomic rename; the running PipeWire keeps its mapped copy until restart.
- Block lengths vary (min-quantum 32, quantum-limit 8192); the plugin handles partial tiles.
- Plugin instances are short-lived: `impl_deactivate` cleans up every instance on suspend (Format cleared) and on rate change, and `impl_activate` creates new ones (`filter-graph.c`). A pause only calls `deactivate` then `activate` on the same instance (`impl_reset`). Anything expensive must be cached outside the instance.
- Props write control ports directly from the main thread with no lock (`port_set_control_value`), while `run()` may be reading them on the data thread.
- A LADSPA output control port named `latency` is added to the graph's latency (`plugin_ladspa.c:134`), but only read in `impl_activate`: a change is reported after the next activation.
- The WirePlumber Lua sandbox (`sandbox.lua` inside `libwireplumber-module-lua-scripting.so`) exposes `table string math package utf8 debug coroutine` and only `os.clock/difftime/time/date/getenv`: no `io`, so scripts can't read or write files. `State(name)` keyfiles in `~/.local/state/wireplumber/` are the way to persist.
- In WirePlumber Lua, an object kept only in a `local` that no callback references is garbage-collected after the script loads: `ImplMetadata` must be held in a global (as WirePlumber's own `metadata.lua` does), or the metadata object disappears.
- `State(name):save(table)` writes `~/.local/state/wireplumber/<name>` synchronously as a keyfile (`[name]` then `key=value`); checked with `wpexec`. `wpexec <script.lua>` runs a script as a separate client: useful for dry runs against the live graph.
- Headphone detection data on this machine: the MOMENTUM 4 (USB, Sonova) reports no `device.form-factor` and its active route's `port.type` is `spdif` (profile "Digital Stereo (IEC958)", S16LE), so auto-detection calls it speakers and it needs `spatial-audio mode headphones`. The Sound Blaster X4's route reports `port.type: speaker`. Device format (`Format` param) exists only while a device runs.
- When PipeWire converts float to an integer device format it hard-clips (`SPA_CLAMPF` in `audioconvert/fmt-ops.h`). NaN becomes -1.0 (full scale): `SPA_CLAMPF` is `fminf(fmaxf(v, low), high)` (`spa/utils/defs.h`), and the SSE2/AVX2 paths use `_mm_min_ps(_mm_max_ps(r, min), max)`, which also return `min` for NaN (checked 2026-12-10). Its dither methods: `none rectangular triangular triangular-hf wannamaker3 shaped5`; all device outputs here had `none` on 2026-12-05.
- PipeWire's own per-stream upmix (`channelmix.upmix-method`: `none`, `simple`, `psd`) is off here: streams show `upmix-method none`, `fc-cutoff 0`, `lfe-cutoff 0` (`pw-dump`, 2026-12-10), and with those `channelmix-ops.c` (lines 249-263) produces no FC, LFE or rear channels, so a stereo app reaches the Master as FL/FR only.
- filter-graph allocates a plugin's control ports dynamically (`calloc(desc->n_control, ...)`) and builds Props with dynamic pod builders: no fixed limit on the number of controls (checked 2026-12-10).

## Known issues

- Each plugin limits only its own outputs: if Master, Master Ambisonics and Master Objects all play loud into one device, their sum can still exceed full scale in PipeWire's mix.
- Nothing on the audio path checks for NaN or infinity (audit 2026-12-10; the v3 NaN/inf guard item): a NaN sample or NaN object Props value passes the limiter and reaches integer devices as full scale; in an object's air-absorption shelves it persists while the object plays.
- Settings accept unreadable and non-finite values without a warning: `lfe_gain_db` (inf/nan accepted), `angles` (inf/nan accepted), `latency_ms` and the object distances (unreadable -> default) (audit 2026-12-10; the v3 settings-validation item).
- `check_plugin.py`'s `ctc_distance_check` failed 2 times in 6 full runs on 2026-12-07, only while other work loaded the CPU; cause not found (the v3 flaky-test item).
- At 192 kHz in 128-sample quanta a switch between two filter designs whose inputs differ (speakers <-> headphones) renders both for the 20 ms crossfade and reached 90-110% of the period on a few cycles offline; cycles around PipeWire's own reconfiguration can go over live (`docs/notes.md`, "Audit and fix: overruns at 192 kHz").
- The in-memory caches key a SOFA file by path and mtime, and the design cache by settings: replacing a SOFA file in place takes effect at the next PipeWire restart.
- Not checked live: Master Ambisonics and Master Objects with speaker distances, a device with more than two speakers using distances, 192 kHz (the v3 live-checks item).
- Expected, not a fault: test sounds with more channels than the device has engage the beds' headroom (7.1 on stereo: -6.44 dB, from the first sample).
- The GUI's start prints an xkbcommon warning about a missing Compose file for the `en_IN.ISO8859-1` locale: the system's locale, harmless.

## Open items

- Layout switching was tested live on 2026-12-04 (v1.0.1). With the built-in stereo output (`alsa_output.pci-0000_80_1f.3.analog-stereo`, volume 150%) as the default, the Master and Master Ambisonics moved to it and switched to stereo. `tests/check_recording.py` matched the stereo mix (FL = 0.8450·L + 0.1594·R) to -136 dB. Switching back to `master_position` returned both to 7.1 on the Sound Blaster. Changing the default output interrupts the user's listening; ask first.
- Feeding Master Ambisonics from mpv was tested live on 2026-12-04 with a 4-channel AmbiX-style WAV (independent noise per channel) on the Sound Blaster 7.1:
  - `mpv --audio-device=pipewire/master_ambisonics --audio-channels=na-na-na-na <file>` (one `na` per channel) works. mpv's PipeWire output labels the channels AUX0–AUX3, each reached the matching sink input bit-exact, and the output matched the 7.1 decoder to -146 dB.
  - Without `--audio-channels`, it fails. mpv reads an unlabelled 4-channel file as 4.0 speakers, PipeWire mixes that down to stereo, and the two channels land on AUX0/AUX1, scrambling the scene.
- Untested live: Ambisonics above 1st order through mpv (more `na` channels), the brief misrouting at login.
- After the 2026-12-04 21:36 restart, the built-in card shows as `...HiFi__Speaker__sink` plus HDMI sinks instead of `...analog-stereo`; the Master works the same.
- Brave opens a 2-channel stream although the PulseAudio default is 7.1 (`~/.config/pipewire/pipewire-pulse.conf.d/60-default-7.1.conf`, added for a Cider surround attempt). Not investigated.
