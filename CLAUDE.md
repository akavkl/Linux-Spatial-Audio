# Linux Spatial Audio

Position-based PipeWire "Master" for this machine: apps play into 35 named positions, which are encoded into 7th-order Ambisonics and decoded (AllRAD) to the speakers of the output device. The docstring of `generate.py` is the source of truth for the signal flow; its constants name every file it writes.

Keep this file current: update it in the same commit as any change it describes, and delete lines that go stale.

## How it runs

- `generate.py` computes the matrices, writes `matrix-plugin/src/coeffs.rs`, builds the Rust LADSPA plugin, installs it to `~/.local/lib/ladspa/master-ambisonics.so`, and writes the PipeWire config and the WirePlumber script. Those live files are build outputs: change `generate.py` and rerun it.
- Two filter-chain sinks, one plugin node each:
  - `master_position` ("Master", the user's default sink): plugin `master`, 35 positions → speakers. The 64-channel Ambisonics bus exists only as one L1-resident tile inside the plugin.
  - `master_ambisonics` ("Master Ambisonics"): plugin `master_decoder`, 64 ACN channels → speakers, for apps that send Ambisonics. An ordinary sink, outside the Master's chain.
- `master-ambisonics.lua` follows the links of `master_position.output` to the device, sets `Layout` (0 = 7.1, 1 = 5.1, 2 = 5.1-side, 3 = stereo) on both plugins from that device's channels, and points `master_ambisonics.output` at the device through `target.object` in the `default` metadata.

## Applying a change

1. Edit `generate.py` or `matrix-plugin/`.
2. Build both kernels into a scratch target dir (`RUSTFLAGS="-C target-cpu=native" cargo build --release`, and `cargo build --release --features intrinsics`) and run `python3 -I tests/check_plugin.py <built .so>` on each. Every check passes before anything is installed.
3. Ask the user before applying: the restart cuts their audio.
4. Copy the live files (PipeWire config, Lua script, installed `.so`) somewhere safe, run `python3 generate.py` (`--intrinsics` for the AVX2 kernel), then `systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service`.
5. Verify live: no errors in `journalctl --user -u pipewire -u wireplumber`; `pw-link -l` shows both `.output` nodes linked to the device; both `Layout` controls match the device (`pw-dump`); cost with `pw-top -b`; `python3 -I tests/check_recording.py` while something plays into the Master.

## Decisions (the user's; they stand until the user changes them)

- Plugin in Rust, LADSPA interface declared by hand, no crates.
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

## Baseline (v1.0.0: quantum 1024 at 48 kHz, Brave stereo, Sound Blaster X4 7.1)

- Live (`pw-top` busy): `master_position` 28 µs + `master_position.output` 16 µs ≈ 44 µs; Master Ambisonics idle. Earlier versions: built-in mixers ~240 µs, separate encoder and decoder plugins ~93 µs.
- Kernel on a P-core (`taskset -c 2 python3 -I tests/check_plugin.py --bench`): `master` on the 7.1 layout takes 6.3 µs for a stereo stream, 11.9 µs for a 7.1 stream, 46 µs with all 35 positions; on the stereo layout 4.0 µs for a stereo stream; `master_decoder` 7.1 with 64 channels 16.7 µs.
- The kernel is ~6 µs of the ~44 µs live; the rest is PipeWire's per-channel stream handling around the 35-channel sink.

## Open items

- Layout switching was tested live on 2026-12-04 (v1.0.1). With the built-in stereo output (`alsa_output.pci-0000_80_1f.3.analog-stereo`, volume 150%) as the default, the Master and Master Ambisonics moved to it and switched to stereo. `tests/check_recording.py` matched the stereo mix (FL = 0.8450·L + 0.1594·R) to -136 dB. Switching back to `master_position` returned both to 7.1 on the Sound Blaster. Changing the default output interrupts the user's listening; ask first.
- Untested live: an app playing Ambisonics into Master Ambisonics, the brief misrouting at login.
- Brave opens a 2-channel stream although the PulseAudio default is 7.1 (`~/.config/pipewire/pipewire-pulse.conf.d/60-default-7.1.conf`, added for a Cider surround attempt). Not investigated.
