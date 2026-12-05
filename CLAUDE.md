# Linux Spatial Audio

Position-based PipeWire "Master" for this machine: apps play into 35 named positions and the Master renders them for whatever device it plays into; apps that send 7th-order Ambisonics use "Master Ambisonics". The docstring of `generate.py` is the source of truth for what it builds and installs; its constants name every file it writes.

Keep this file current: update it in the same commit as any change it describes, and delete lines that go stale.

## v2 in progress: runtime HRTF for any layout

`docs/plan-v2.md` is the approved plan and the source of truth for v2: DTS-style headphones / speakers with virtual speakers / pass-through per device, any layout, HRTF from SOFA at runtime, objects with distance and Doppler, psychoacoustics across rates and bit depths. Its milestones are M0–M8. From M4 on, each milestone is committed locally on `v2` as soon as all its tests pass, without asking (user, 2026-12-05); tags, live installs and restarts still happen only after asking the user.

- Done: M0 (facts verified on 1.6.12, notes, crate testable from Rust, zero-allocation test harness); M1a (worker + lock-free swap + 20 ms crossfade, config files + `Serial`/`Applied`/`latency` ports, runtime AllRAD + VBAP for any layout, 35 outputs, 1:1 beds, LFE routing, linked soft limiter); M1b (WirePlumber script v2, `spatial-audio` command with `status` and `mode`, PipeWire config for the v2 ports). M1b was installed live on 2026-12-05 from branch `v2`.
- Done: M2 (convolution engine `engine.rs`, input history, latency option; not installed: no mode uses filters before M4).
- Done: M3 (libmysofa FFI `mysofa.rs`, rate-independent HRTF model and headphone SH filters `hrtf.rs`, data-oriented `Mesh` in `geometry.rs` used by the speaker hull too; not wired into any design yet).
- Done: M4 (headphones mode for `master` and `master_decoder`, cold-start stand-in, latency re-activation through the command and the script). Installed live on 2026-12-05; the MOMENTUM 4 has `mode = headphones` in its settings section (it reports `port.type spdif`, so auto says speakers).
- Done: M5 (speakers mode: virtual speakers by crosstalk cancellation, `virt.rs`, `ctc.rs`; CLI `angles`, `virtual`, `target`). Installed live on 2026-12-05 and checked on the X4 and the laptop speakers.
- Next: M6 (Master Objects).
- Every mode still renders as panning (pass-through) until M4 (headphones) and M5 (virtual speakers). Rollback to v1: `git checkout v1.0.1 && python3 generate.py`, then restart the three services.

Decisions made while building M1a (beyond the plan's wording):
- Imaginary speakers: one at each pole unless a real speaker is within 20°; horizontal gaps wider than 120° get evenly spaced ones (`ceil(gap/120) - 1`). A horizontal one hands its share only to real hull neighbours within 15° of the horizon (if any; poles to all), and every pan is renormalised to unit power. Without this, panned beds came out up to +2.9 dB loud and a back source leaked into height speakers.
- Silent outputs are cleared every block, not once per buffer: PipeWire's output buffers rotate and nothing guarantees they keep earlier zeros (a "clear once" cache failed the C-ABI check).
- The limiter tracks attenuation (1 - gain) and decays it multiplicatively; adding small release steps to a gain near 1.0 stalls in f32 just below unity, so audio after limiting would never be bit-exact again.
- Known limit: each plugin limits its own outputs; if Master, Master Ambisonics (and later Master Objects) all play loud into one device, their sum can still exceed full scale in PipeWire's mix.
- Speed (P-core, 1024 samples, 48 kHz): `master` on 7.1: stereo stream 3.2 µs, 7.1 stream 3.4 µs, all 35 positions 13.7 µs; `master_decoder` 7.1 with 64 channels 8.5 µs.

Decisions and facts from M2:
- Engine: uniformly partitioned overlap-save, many inputs to many outputs. Its state is only spectra of past input, so it is re-primed from the instance's input history (`History`, 32768 samples per input) at design swaps and block-size changes. Zero latency: the current window is transformed every call; B = largest power of two <= the call length (32..`b_max` from a cost model), switched after two calls of the new size at a block boundary.
- The history is kept only while the current or fading design has filters (user's decision, 2026-12-05): always keeping it cost up to 7 µs per 1024 samples with 64 busy channels (8 MB per decoder instance, larger than a P-core's L2), even in pass-through. A filter design swapped in after a gain-only one therefore starts from silence: its first filter-length of output (about 11 ms for HRIRs) lacks the tails of earlier input, inside the 20 ms crossfade. `History::restart` makes samples from before the pause read as silence. Filter-to-filter swaps and block-size changes stay exact.
- `latency_ms` only applies to designs with filters (user's decision, 2026-12-05): pass-through stays at zero latency whatever the setting. D >= 32 samples: fixed blocks of the largest power of two <= D (output one block late) plus D - B leading zeros in the taps; D < 32: zero-latency blocks plus D zeros. The gain path then reads its inputs D samples late from the history, and the `latency` port reports D.
- `run()` works in chunks of at most 1024 samples (calls over 8192 are split first); the history is pushed once per sub-block before rendering, and the gain path reuses that sub-block's silence mask (a superset of each chunk's, still exact).
- Still open for M4: after a `latency_ms` change, filter-graph reads the `latency` port only at activation, so the script must re-activate the node (planned, not built: no mode uses filters yet).
- Hidden setting for tests: `test_fir = <file>` (lines `input output tap0 tap1 ...`) runs arbitrary filters through the engine on top of the gains.
- Bug found by the tests: the accumulator started from a stale older-partitions sum after switching to a block size with a single partition (regression test `growing_block_size_after_a_multi_partition_one`).
- Gain-path speed after M2 (P-core, 1024 samples): `master` on 7.1: stereo stream 3.3 µs, 7.1 stream 3.5 µs, all 35 positions 14.5 µs; `master_decoder` 7.1 with 64 channels 9.2 µs (v2.0.0 built and measured the same day: 3.3 / 3.4 / 12.9-14.2 / 8.3-8.9).
- Engine speed (P-core, per 1024 samples, every input busy, 530-tap filters to FL and FR): `master` 35 x 2 filters 80 µs at blocks of 1024, 274 µs at 64; `master_decoder` 64 x 2 filters 143 µs at 1024, 481 µs at 64. With `latency_ms = 10` the cost is flat across block sizes (113-129 / 204-242 µs). Silent inputs skip their FFTs.

Decisions and facts from M3:
- No brute-force searches anywhere (user, 2026-12-05). `geometry::Mesh`: convex hull of directions by an incremental algorithm with conflict lists in a fixed xorshift-shuffled order (expected O(n log n)), face adjacency, unit edge-plane normals, faces per vertex (CSR); a direction's face is found by walking from a hint face. Used by the speaker hull (VBAP, imaginary-speaker neighbours) and the HRTF mesh. `generate.py` has the same algorithm step for step (`shuffle`, `sphere_hull`, `flip_degenerate`, `group_directions`, `Mesh`), so both pick the same triangles.
- Four points on one circle (user, 2026-12-05): the quad's diagonal joining two real points wins over one touching an imaginary point; then the shorter; then the one whose midpoint is nearer the horizon; a full tie keeps the hull's choice. Two speakers at the same direction (user): one hull point, gain shared equal-power (g/sqrt k). Versus v2.0.0 this changes only unusual layouts (6 of 40 random ones; none of stereo, 5.1, 7.1, 7.1.4).
- HRTF model (`hrtf.rs`), all in physical units:
  - SOFA through libmysofa (`load` → `check` → `tocartesian` → copy → `free`), largest radius only, left ear first (receiver with larger y). KEMAR facts verified: 710 directions, 14 rings from -40 to 90 degrees, 1.4 m, 44.1 kHz, 512 taps, exactly mirror-symmetric.
  - Magnitude: psychoacoustic smoothing as REW's (user, 2026-12-05, instead of ERB): 1/3 octave below 100 Hz, 1/6 above 1 kHz, linear in log frequency between, cubic mean of the magnitude; stored on a 1/48-octave axis from 20 Hz; prefix sums make each point O(1).
  - Below 2 x fs/N (172 Hz for KEMAR) the magnitude is held flat (user): the IRs don't resolve lower; left in, the noise made filters ring 180 ms and rates differ by 1 dB.
  - Onset: cross-correlation peak with the IR's minimum-phase version, 1/16 sample plus a parabola, full band (low-passed variants tested: no better). Relative to the set's earliest onset.
  - Fill poles where no measurement is within 10 degrees (KEMAR: the bottom), each the mean of its hull neighbours. Solid angle per point from the mesh; diffuse-field EQ with those weights.
  - Synthesis at any rate: minimum phase by folded cepstrum (FFT spanning at least 0.17 s and 32768 points), delay as a phase ramp. Magnitude fades to 0 dB from 0.9 x band top (19.85 kHz for KEMAR) and every rate rolls off to -60 dB over its top 10% below Nyquist (user: per rate's Nyquist; needed for compact filters). No resampling (user, 2026-12-05).
  - Every filter carries a 5-sample margin before its earliest onset (user: as low as possible; 5 is the least that leaves no error: 1 sample 0.22 dB, 4 samples 0.056 dB, 5+ the 0.040 dB floor). M4 must delay the gain paths (LFE) by the same.
  - Length: where the energy left falls below -40 dB, positive time only: 10.4 ms for KEMAR (461 taps at 44.1 kHz, 501 at 48, 2003 at 192). Chosen for the 192 kHz budget (user: HDMI and DACs reach 192 kHz): -50 dB would be 44 ms and -60 dB 73 ms, which overrun it. Cost: 0.26 dB worst deviation from the model (400 Hz, one direction), identical at every rate.
  - Results: every rate within 0.024 dB of 48 kHz (25 Hz - 19.8 kHz), ITD within 1.34 us of the model; interpolation exact at measured points.
- Headphone SH filters (64 x 2, ACN/SN3D): fit points = mesh points + a Fibonacci fill grid at the set's median spacing inside the unmeasured cap (292 for KEMAR; with one fill pole the fit blew up 8-20 dB there). Time alignment above an octave around 4 kHz by blending the group delay (not the phase, which overshot to negative group delay); least squares (lambda 1e-4 of the mean diagonal); MagLS from 4 kHz to the band top, alternated with cutting the filters to their length (60 passes; phase from the cut filters), least squares held below 4 kHz and the exact omni-only solution above the band top; diffuse-field correction of the cut filters, twice; mirror-symmetric sets made exactly symmetric. KEMAR at 48 kHz: below 1.5 kHz -16.4 dB error with full ITD, 4-16 kHz mean magnitude error 1.58 dB (least squares alone 5.12), diffuse response within 0.44 dB. Cold build: analysis 0.65 s, SH filters 1.6-1.8 s at any rate (P-core).
- 192 kHz budget (engine, all inputs busy, per call): 10 ms filters cost 11.7% (scene, 64 x 2) + 6.0% (beds, 35 x 2) of a 128-sample quantum, PipeWire's smallest at 192 kHz (it scales min/max/default quanta with the rate: 32 at 48 kHz is 128 at 192 kHz).
- DTS Sound Unbound was studied clean-room (`docs/clean-room-dts.md`: techniques only, no code or data). Its fixed-48-kHz resampling is excluded; its reverb room and headphone EQ are not adopted (user, 2026-12-05).

Decisions and facts from M4:
- Headphones, beds: every non-LFE bed channel gets the HRTF pair of its direction `cfg.angles[i]` (the standard direction unless the headphone device's section overrides it: then it places that virtual speaker; my call). LFE-type channels go to both ears at -6 dB (the existing "front pair at -6 dB" rule), delayed by the filters' 5-sample margin.
- Headphones, scene: the 64 x 2 SH filters; a mirror-symmetric set (KEMAR) runs 64 filters: channels even in azimuth into A (FL), odd into B (FR), then FL, FR = A + B, A - B (`Design::sum_diff`).
- A 2-channel device is rendered by its type, never by its channel count: headphones (route/form factor or override) binaural; anything else speakers (FL/FR at their angles, plus virtual speakers in M5).
- Latency: the filters' 5-sample margin is reported on the `latency` port (plus `latency_ms` if set); the gain path is delayed to match.
- Cold start: `instantiate` never builds HRTF tables (it runs on PipeWire's main thread). If they aren't cached it renders a stand-in (panning to the front pair, gain path delayed to the final latency, so the latency PipeWire reads is right from the start) and the worker builds the HRTF design at once and crossfades to it.
- Re-activation: the status file has `latency_samples` (the current design) and `reported_latency` (what PipeWire last read at activation). `spatial-audio mode|latency|hrtf` wait until the plugins whose sink is running (`pw-dump` state; a suspended sink has no instance and an old status file) applied the change; if the two differ, the command sets `spatial-audio.reactivate` in the "spatial-audio" metadata and the script suspends `master_position` and `master_ambisonics` (`node:send_command ("Suspend")`, as WirePlumber's own suspend-node.lua does); new instances on resume report the new latency. Verified live 2026-12-05 while playing: `latency 10` gave 485 samples read by PipeWire, `latency 0` back to 5. Automatic device switches don't go through the command: the latency is re-read at the next suspend or rate change (the margin is 5 samples; it matters only with `latency_ms` set).
- Output controls (`Applied`, `latency`) are not visible in the node's Props (only `master:Serial` is), so the script cannot read them.
- Headphones cost (P-core, every input busy, KEMAR 10.4 ms filters): 48 kHz `master` 14 µs per 64-sample call (1.0%), `master_decoder` 19 µs (1.4%); 192 kHz at its smallest quantum (128) 38 µs (5.8%) and 48 µs (7.1%); per 1024 samples at 48 kHz 72 and 128 µs.

Decisions and facts from M5:
- Speakers mode renders by device type, not channel count: a 2-channel speaker device (desk speakers, laptop, soundbar) is FL/FR at their angles (+-30 unless overridden) playing what they cover, plus virtual speakers.
- Virtual speakers (`virt.rs`, same procedure as `generate.py`'s `virtual_speakers`): the `target` layout's positions (default 7.1.4; names 5.1, 7.1, 5.1.2, 5.1.4, 7.1.2, 7.1.4, 9.1.6, or a list) minus LFE and the device's (and fallback) speakers. `virtual = auto`: horizontal targets (|el| <= 15) in a gap wider than 120 between the device's ring speakers (|el| < 60); elevated ones with no real speaker elevated to the same side within 60. `none` or an explicit list override. Pairs: symmetric real pairs (azimuth +-0.5, same elevation), ear-level ones preferred if any (my call); one pair renders all; else the frontmost for |az| <= 90 and the rearmost beyond; no pair: the target becomes an imaginary speaker (status says so). Results: stereo -> SL,SR,RL,RR + 4 heights on FL/FR; 5.1 (SL/SR) -> RL,RR, TRL,TRR on SL/SR, TFL,TFR on FL/FR; 7.1 -> heights (front on FL/FR, rear on RL/RR); 7.1.4 -> none.
- Panning: one hull over real + virtual speakers (+ dropped targets as imaginary): beds 1:1 to real or virtual same-label speakers, VBAP otherwise; the scene AllRAD. A virtual speaker's gains form its feed.
- Rendering in two stages (efficiency): inputs -> V feeds by the gain kernel (own `Plan`), the engine runs on the feeds only, two filters per feed onto its pair. Priming a new set mixes the feeds from the input history on demand (`engine::Mixed`, silent inputs skipped). The scene on desk stereo: 8 FFTs and 16 filters instead of 64 and 128.
- Crosstalk filters (`ctc.rs`, the plan's formula): w = C^H (C C^H + beta I)^-1 d e^{-j w tau}, beta = 0.05 tr(C^H C) / 2, tau = 1 ms (whole samples: 48 at 48 kHz); C and d from the M3 model at the graph rate (speaker and virtual directions from `cfg.angles`); tangent-law panning onto the pair, tau late, below 200 Hz and above 8 kHz with half-octave sin^2 crossfades (my call); each filter capped at +10 dB (both scaled together); length HRTF + 2 tau (597 taps at 48 kHz). Direct paths (1:1, VBAP to real, LFE) are delayed by tau, and the `latency` port reports tau (+ `latency_ms`). No virtual speaker needed: plain panning, latency 0.
- Sanity (plan): the filters through the plant reproduce the virtual direction's HRTFs within -22 to -25 dB (400 Hz - 4 kHz) for 90, +-110 and a 30-degree height on +-30 speakers.
- Hidden test setting `test_virtual_out = 1`: virtual feeds play as gains on spare outputs (the k-th position the device lacks), so `check_plugin.py` compares every gain with `generate.py` in speakers mode (max error 3.5e-8 on 13 layouts). `check_plugin.py`'s `configure` now defaults to pass-through.
- Cost (P-core, every input busy, desk stereo, 8 virtual speakers): 48 kHz `master` 6 µs per 64-sample call (0.4%), `master_decoder` 8 µs (0.6%); 192 kHz at 128 samples 14 µs (2.0%) and 17 µs (2.6%).
- Plugin-level HRTF tests (`headphone_tests.rs`) and the HRTF variants of `no_alloc.rs` run only in release builds: unoptimised, the tables take minutes.

## How it runs (v2, installed)

- `generate.py` writes `matrix-plugin/src/positions.rs`, builds the Rust LADSPA plugin, installs it to `~/.local/lib/ladspa/master-ambisonics.so`, writes `~/.config/pipewire/pipewire.conf.d/60-spatial-audio.conf` and `~/.config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf`, installs `wireplumber/spatial-audio.lua` to `~/.local/share/wireplumber/scripts/` and `bin/spatial-audio` to `~/.local/bin/`, and removes v1's files. The installed files are build outputs: change the project and rerun it.
- Two filter-chain sinks, one plugin node each, 35 outputs each (`Out <pos>`; only the device's channels carry signal):
  - `master_position` ("Master", the user's default sink): plugin `master` (node `master`). Channels the device has go 1:1, others are panned (VBAP), LFE-type channels follow the LFE rules.
  - `master_ambisonics` ("Master Ambisonics"): plugin `master_decoder` (node `dec`), 64 ACN channels, AllRAD over the device's speakers. An ordinary sink, outside the Master's chain.
- `spatial-audio.lua` follows the links of `master_position.output` to the device. It writes the device's facts (name, channel positions, headphones/speakers) to `~/.local/state/wireplumber/spatial-audio-active` with a new serial, sets `master:Serial` / `dec:Serial`, points `master_ambisonics.output` at the device (`target.object`), and sets `dither.method = shaped5` on a 16-bit device (restored when the Master moves on). A change to the `spatial-audio` metadata (the command's poke) bumps the serial.
- The plugin reads that file plus `~/.config/spatial-audio/settings.ini` (`mode`, `angles`, `lfe_gain_db`, ...; `[global]` and `[device "<node.name>"]`). Its worker rebuilds when `Serial` changes or either file's mtime changes (checked every second); `run()` crossfades 20 ms. Status: `$XDG_RUNTIME_DIR/spatial-audio/<plugin>.status`, or `spatial-audio status`.
- Plugin instances exist only while audio flows: a suspended Master has none, and the next one reads the current files.

## Applying a change

1. Edit `generate.py` or `matrix-plugin/`.
2. In `matrix-plugin/`, run `cargo test` and `RUSTFLAGS="-C target-cpu=native" cargo test --release` (includes `tests/no_alloc.rs`: `run()` must make zero allocator calls). Build both kernels into a scratch target dir (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, and `cargo build --release --features intrinsics`) and run `python3 -I tests/check_plugin.py <built .so>` on each. Every check passes before anything is installed.
3. Ask the user before applying: the restart cuts their audio.
4. Copy the live files (PipeWire config, Lua script, installed `.so`) somewhere safe, run `python3 generate.py` (`--intrinsics` for the AVX2 kernel), then `systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service`.
5. Verify live: no errors in `journalctl --user -u pipewire -u wireplumber`; `pw-link -l` shows both `.output` nodes linked to the device; `spatial-audio status` shows the device and both plugins at the current serial (plugins only exist while audio flows); cost with `pw-top -b`; `python3 -I tests/check_recording.py` while something plays into the Master.

## Decisions (the user's; they stand until the user changes them)

- Plugin in Rust, LADSPA interface declared by hand. Crates: only rustfft + realfft for v2's FFTs (the user chose "most efficient, zero allocations"); everything else hand-written.
- Two kernels: the default is the portable one, auto-vectorized for this CPU (`-C target-cpu=native`); `--intrinsics` builds hand-written AVX2/FMA with a runtime CPU check.
- The plugin is installed on the system drive because `/mnt/CachyOS-data` mounts with `nofail` and PipeWire loads the plugin at login.
- Both modules carry `flags = [ nofail ]`: if the plugin fails to load, PipeWire starts without the Master.
- Master and Master Ambisonics are separate sinks; the Master's sound does not pass through Master Ambisonics.
- Master Ambisonics' output may go into the Master briefly at login or on a device change, until the script retargets it. Accepted.
- Gains with |g| ≤ 1e-12 are stored as zero (rounding noise that leaves f32 output unchanged).
- Git: commits authored by Swarnim Sushobhit Lakra <swarnim68@gmail.com> (repo-local config), no co-author trailer, local only (no remote). Release tags are `vX.Y.Z`, matching the version in `matrix-plugin/Cargo.toml`.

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
- When PipeWire converts float to an integer device format it hard-clips (`SPA_CLAMPF` in `audioconvert/fmt-ops.h`). Its dither methods: `none rectangular triangular triangular-hf wannamaker3 shaped5`; all device outputs here had `none` on 2026-12-05.

## Baseline (v1.0.0: quantum 1024 at 48 kHz, Brave stereo, Sound Blaster X4 7.1)

- Live (`pw-top` busy): `master_position` 28 µs + `master_position.output` 16 µs ≈ 44 µs; Master Ambisonics idle. Earlier versions: built-in mixers ~240 µs, separate encoder and decoder plugins ~93 µs.
- Kernel on a P-core (`taskset -c 2 python3 -I tests/check_plugin.py --bench`): `master` on the 7.1 layout takes 6.3 µs for a stereo stream, 11.9 µs for a 7.1 stream, 46 µs with all 35 positions; on the stereo layout 4.0 µs for a stereo stream; `master_decoder` 7.1 with 64 channels 16.7 µs.
- The kernel is ~6 µs of the ~44 µs live; the rest is PipeWire's per-channel stream handling around the 35-channel sink.

## Baseline v2 (M1b live, 2026-12-05: quantum 1024 at 48 kHz, Cider 8-channel stream, MOMENTUM 4 stereo, S16LE)

- Live (`pw-top` busy): `master_position` 33.5 µs + `master_position.output` 18.0 µs ≈ 52 µs; v1 on the same stream: 38.6 + 17.4 ≈ 56 µs. The 35-channel output stream costs about what v1's 8-channel one did.
- `tests/check_recording.py`: device output identical to the prediction (residual -inf dB: Cider's audio was on FL/FR only, which pass 1:1); the left/right-swap control showed -4 dB.

## Live check M4 (2026-12-05: MOMENTUM 4, S16LE, 48 kHz, headphones mode)

- Input: 25 s of independent noise at -30 dBFS on the 8 channels of 7.1 (`pw-play` into the Master). `tests/check_recording.py`, which in headphones mode predicts by running the recorded input through the installed plugin offline: FL and FR residual -inf dB (bit-exact); the left/right-swapped control +2.3 dB.
- `pw-top` (device quantum 2048): `master_position` 57 µs, `master_position.output` 156 µs per quantum, B/Q 0.00, no errors.

## Live check M5 (2026-12-05: speakers mode, 48 kHz, no angle overrides)

- Sound Blaster X4 (7.1, into the receiver; the MOMENTUM 4 was unplugged, so the Master played there by default): virtual TFL/TFR on FL/FR, TRL/TRR on RL/RR, latency 48 samples read by PipeWire. 7.1 noise and 7.1.4 noise (12 channels, -30 dBFS each; the heights raise FL/FR/RL/RR to about -27 dBFS): all 8 channels bit-exact against the offline render (`check_recording.py`, which now predicts through the installed plugin in speakers mode too); swapped control +3.0 dB (FC, LFE unchanged by a swap). `pw-top`: `master_position` 36 µs, `.output` 52 µs per quantum.
- Laptop speakers (`...HiFi__Speaker__sink`, reached with a temporary `target.object` on `master_position.output`, removed afterwards; the default output was not changed): virtual SL, SR, RL, RR and 4 heights on FL/FR; 7.1.4 noise bit-exact; swapped control +2.3 dB.
- `master_ambisonics.output` keeps a `target.object` set by the script (it follows the Master's device): expected.

## Fix: volume dips (2026-12-05)

- Symptom (user): the volume randomly dipped. Cider sends 7.1 (8 channels); spatial tracks fill the surrounds. On a device with fewer speakers (the X4 on its stereo profile, speakers mode) the fold-down (FL + 0.707 FC + 0.5 LFE + 4 virtual surrounds through crosstalk filters onto FL/FR) raised peaks ~6 dB (offline: 7.1 noise at -20 dBFS per channel peaked at -0.1 dBFS), and the linked limiter pulled all sound down for ~80 ms each time. Stereo tracks never triggered it; a 60 s live watch showed the renderer itself exact (output = input, 48 samples late).
- Fix (user's choice: headroom by active channels): every design carries `energy[o][i]`, the energy of input i's whole response at output o (gain path plus filters, added in time). For the beds (`master` only: the scene's channels are encodings of the same sources, not independent), one gain for all outputs = 1 / sqrt(max over outputs of the sum over inputs that carried signal in the last 2 s), never above 1, gliding over 0.5 s; exactly 1.0 when nothing folds (stereo on stereo, any 1:1 layout stays bit-exact). The limiter stays as the last resort. Status: `headroom_db`. 7.1 on stereo pass-through: -5.74 dB (power sum 3.75); speakers mode: peaks -2.4 dBFS, limiter never engages.
- Installed live 2026-12-05: X4 stereo profile, speakers mode, 7.1 noise: `headroom_db=-6.44`, output bit-exact against the offline plugin (`check_recording.py` compares from 2.6 s when it predicts through the plugin: the offline instance's hold and glide start from silence); back to 0.00 dB 3 s after the noise stopped.
- Hidden test setting `test_no_headroom = 1` (`check_plugin.py`'s `configure` sets it by default; `headroom_check` and the user's settings don't): gain matrices measured one input at a time would otherwise see all recently fed inputs as playing.

## Open items

- Layout switching was tested live on 2026-12-04 (v1.0.1). With the built-in stereo output (`alsa_output.pci-0000_80_1f.3.analog-stereo`, volume 150%) as the default, the Master and Master Ambisonics moved to it and switched to stereo. `tests/check_recording.py` matched the stereo mix (FL = 0.8450·L + 0.1594·R) to -136 dB. Switching back to `master_position` returned both to 7.1 on the Sound Blaster. Changing the default output interrupts the user's listening; ask first.
- Feeding Master Ambisonics from mpv was tested live on 2026-12-04 with a 4-channel AmbiX-style WAV (independent noise per channel) on the Sound Blaster 7.1:
  - `mpv --audio-device=pipewire/master_ambisonics --audio-channels=na-na-na-na <file>` (one `na` per channel) works. mpv's PipeWire output labels the channels AUX0–AUX3, each reached the matching sink input bit-exact, and the output matched the 7.1 decoder to -146 dB.
  - Without `--audio-channels`, it fails. mpv reads an unlabelled 4-channel file as 4.0 speakers, PipeWire mixes that down to stereo, and the two channels land on AUX0/AUX1, scrambling the scene.
- Untested live: Ambisonics above 1st order through mpv (more `na` channels), the brief misrouting at login.
- After the 2026-12-04 21:36 restart, the built-in card shows as `...HiFi__Speaker__sink` plus HDMI sinks instead of `...analog-stereo`; the Master works the same.
- Brave opens a 2-channel stream although the PulseAudio default is 7.1 (`~/.config/pipewire/pipewire-pulse.conf.d/60-default-7.1.conf`, added for a Cider surround attempt). Not investigated.
