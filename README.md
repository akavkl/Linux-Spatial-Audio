# Linux Spatial Audio

A spatial audio "Master" for PipeWire. Apps play into **Master**, a sink with 35 named channel positions (PipeWire's own: FL, FR, FC, LFE, SL, SR, RL, RR and the wide, height, top and bottom positions), and the Master renders them for whatever device it plays into: headphones, speakers or pass-through, for any layout. Two more sinks play into the same device:

- **Master Ambisonics**: a 7th-order Ambisonics scene (64 channels, ACN/SN3D), decoded for the device.
- **Master Objects**: 64 mono objects, each placed in 3D, with optional distance effects (level, air absorption, travel time and Doppler).

When the Master's device changes (another output, or another profile of the same one), the rendering follows its layout and sample rate by itself.

What it does:

- **Modes**: headphones (binaural, through an HRTF set in a SOFA file), speakers (directions the speakers can't cover become virtual speakers, with crosstalk cancellation) and pass-through (channels the device has play 1:1, the rest are panned across its speakers). `auto` picks headphones or speakers from what the device reports.
- **Speaker setup**: where each speaker really is, its distance from the listener (delay and level compensation) and a level trim.
- **Bass management**: a crossover per small speaker; their bass goes to the subwoofer, or to the full-range speakers when there is none.
- **Per-speaker EQ**: a GraphicEQ or ParametricEQ per channel (or one for all), in EqualizerAPO / AutoEQ text.
- **A command and a GUI** for every setting; changes apply while audio plays, with a 20 ms crossfade.
- **Real-time safe**: the renderers make no allocations and take no page faults on the audio thread; designs are built on a worker thread and cached.

Version 3.0.9.

## Requirements

- Linux with PipeWire and WirePlumber 0.5, running as systemd user services (`pipewire`, `pipewire-pulse`, `wireplumber`). Developed on PipeWire 1.6.
- libmysofa, with its default HRTF set at `/usr/share/libmysofa/default.sofa` (another SOFA file can be chosen).
- Rust 1.96 or newer with cargo (the GUI's crates need it) and Python 3 (standard library only).
- For the command and the GUI: PipeWire's development headers, pkg-config and libclang (the `pipewire` crate generates its bindings with bindgen); for the GUI, a Vulkan or OpenGL driver.

The build is tuned for the CPU it is built on (`-C target-cpu=native`): build it on the machine that will use it.

## Install

```sh
git clone https://github.com/akavkl/Linux-Spatial-Audio.git
cd Linux-Spatial-Audio
python3 generate.py
```

`generate.py` builds everything, installs into your home directory only (no root; the files are listed under [Uninstall](#uninstall)) and restarts PipeWire, pipewire-pulse and WirePlumber so that the plugin and the sinks load; the restart cuts the sound for a moment. `python3 generate.py --intrinsics` installs the hand-written AVX2/FMA renderer instead of the portable one (checked at run time, with the portable one as fallback).

It finds out by itself which kind of install it is. Over an earlier one (any installed file, or `~/.config/spatial-audio/`) it is a dirty install: your configuration is kept. With nothing there it is a clean one. `python3 generate.py --clean` forces a clean install: once everything is built and installed, it deletes `~/.config/spatial-audio/` (settings, EQ curves, the GUI's preferences; **no copy is kept**) before the restart. This project's own PipeWire, WirePlumber and systemd files are written new by every install; your other PipeWire and WirePlumber configuration is never touched.

It works in stages: `check` (the maths' self-test), `plugin` (builds the plugin), `control` (builds the command and the GUI), `install`, `restart`. `--from STAGE` starts at one, `--only STAGE` runs one alone: `python3 generate.py --from install` installs what was built last and restarts, `python3 generate.py --only restart` just restarts. `--clean` needs the `install` stage and `--intrinsics` the `plugin` stage.

Then make **Master (position based)** your default output, in your desktop's sound settings or with `wpctl set-default <id>` (the id `wpctl status` lists for `master_position`).

To update: `git pull`, then the same steps again.

## Use

Apps that play into the Master need nothing special: each channel lands on its position (a stereo app's on FL and FR, a 7.1 app's on the 7.1 positions).

```sh
spatial-audio status                     # the device, its layout and each renderer's state
spatial-audio mode headphones            # auto | headphones | speakers | passthrough
spatial-audio angles FL:25,FR:-25        # where the speakers are, degrees (azimuth positive to the left)
spatial-audio distance FL:2.4,FR:2.6     # speakers mode: each speaker's distance, metres
spatial-audio crossover FL:80,FR:80      # bass management: small speakers' crossovers, Hz
spatial-audio eq graphic                 # per-speaker EQ: off | graphic | parametric
spatial-audio eq-curve all --file GraphicEQ.txt   # a curve for every channel
spatial-audio-gui                        # the same settings in a window ("Linux Spatial Audio" in the menu)
```

`spatial-audio --help` lists every command and setting. Settings are kept in `~/.config/spatial-audio/settings.ini`, a `[global]` section and `[device "<node.name>"]` sections that override it; hand edits apply within about a second.

A device that doesn't report itself as headphones (some USB headsets don't) counts as speakers under `auto`: set `spatial-audio mode headphones` for it.

**Master Ambisonics** takes its channels as AUX0-AUX63. With mpv, give one `na` per channel (here a 1st-order file):

```sh
mpv --audio-device=pipewire/master_ambisonics --audio-channels=na-na-na-na scene.wav
```

Without `--audio-channels`, mpv reads 4 unlabelled channels as 4.0 speakers and PipeWire mixes them down to stereo, which scrambles the scene.

**Master Objects** takes up to 64 mono channels (AUX0 is object 1). Place each object with `spatial-audio object N X Y Z`, in metres from the listener (x right, y up, z back), with `--gain`, `--ramp MS` (how long the move takes) and `--distance on|off`.

## How it works

- `generate.py` writes the PipeWire config: three filter-chain sinks (`master_position`, `master_ambisonics`, `master_objects`), each running one node of the Rust LADSPA plugin `master-ambisonics.so` with 35 outputs named after PipeWire's positions. Only the device's own channels carry signal.
- The WirePlumber script `spatial-audio.lua` follows the Master's output to the device and writes what the plugins need (the device's name, its channels, headphones or speakers, PipeWire's clock settings) to `~/.local/state/wireplumber/spatial-audio-active` with a new serial. It points Master Ambisonics and Master Objects at the same device and sets shaped dither on 16-bit devices.
- Each plugin's worker thread reads that file and `settings.ini` and builds a new design: on speakers, VBAP for the Master's positions and an AllRAD decoder for the Ambisonics scene (Master Objects are encoded into a 7th-order scene first), with crosstalk-cancellation filters for virtual speakers; on headphones, HRTF filters (MagLS for the scene); and the EQ's filters. The audio thread crossfades to the new design. HRTF and EQ filters are cached in `~/.cache/spatial-audio/`.
- Folding more channels into fewer speakers can go over full scale: the Master turns its outputs down to make room, and each sink's limiter catches what is left.
- The command and the GUI write `settings.ini` and poke the script's metadata, so a change applies at once.
- `generate.py` also installs a systemd drop-in that keeps PipeWire's user service out of swap (the plugins run inside the daemon), and holds the reference maths (spherical harmonics, the speaker hull, VBAP, AllRAD) the plugin is tested against.

## Known limitations

- Each sink limits only its own output: Master, Master Ambisonics and Master Objects all playing loud into one device can add up past full scale in PipeWire's mix.
- At login or on a device change, Master Ambisonics' output can play into the Master for a moment, until the script points it at the device.
- Replacing a SOFA file in place takes effect at the next PipeWire restart.
- After a WirePlumber restart, a 16-bit device left on shaped dither is not put back to its previous dither.
- At 192 kHz with small buffers (128 samples), a switch between headphones and speakers designs can overrun a few cycles while both render during the crossfade.
- The plugin's code is mapped when PipeWire loads it, but the kernel can drop those pages under memory pressure; only locking memory would prevent that, which needs root.
- Checked live only at 48 and 192 kHz, on stereo and 7.1 devices.
- Codecs and file formats (Dolby Atmos, E-AC-3 JOC, TrueHD, ADM BWF) are outside this project.

## Uninstall

```sh
rm ~/.local/lib/ladspa/master-ambisonics.so \
   ~/.config/pipewire/pipewire.conf.d/60-spatial-audio.conf \
   ~/.config/wireplumber/wireplumber.conf.d/60-spatial-audio.conf \
   ~/.local/share/wireplumber/scripts/spatial-audio.lua \
   ~/.config/systemd/user/pipewire.service.d/60-spatial-audio.conf \
   ~/.local/bin/spatial-audio ~/.local/bin/spatial-audio-gui \
   ~/.local/share/applications/spatial-audio.desktop
systemctl --user daemon-reload
systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service
```

Once the Master is gone, WirePlumber picks another default output. Your settings and the caches stay until you remove them too: `~/.config/spatial-audio/` (settings, EQ curves, the GUI's preferences), `~/.cache/spatial-audio/` and `~/.local/state/wireplumber/spatial-audio-active`.

## Development

| Path | What it is |
| --- | --- |
| `generate.py` | Builds and installs everything; the reference maths. Its docstring is the source of truth for what it builds and installs. `--check` runs the maths' self-test, `--build` builds without installing, `--from` and `--only` choose its stages, `--clean` resets the configuration (see [Install](#install)). |
| `core/` | The renderer (`lsa-core`, Rust; its only dependency is realfft, which brings rustfft): everything but the LADSPA, PipeWire and WirePlumber glue, used by the plugin and by the Android port. |
| `matrix-plugin/` | The LADSPA plugin: the descriptors and ports, the WirePlumber script's state file, settings.ini and the status file around `core/`'s renderer. |
| `control/` | The `spatial-audio` command and `spatial-audio-gui` (eframe on wgpu). |
| `wireplumber/spatial-audio.lua` | The WirePlumber script. |
| `tests/check_plugin.py` | Checks a built plugin offline against `generate.py`'s maths. |
| `tests/check_recording.py` | Live check: records the device's output while something plays into one sink and compares it with the installed plugin's own output, offline. |
| `docs/` | `notes.md` (decisions, measurements, live checks), `plan-v2.md`, `superpowers/specs/` and `superpowers/plans/` (each feature's design and plan), clean-room notes. |
| `CLAUDE.md` | The project's current state: how it runs, decisions, known issues. |

Every check below passes before anything is installed:

```sh
cd core
cargo test
RUSTFLAGS="-C target-cpu=native" cargo test --release

cd ../matrix-plugin
cargo test
RUSTFLAGS="-C target-cpu=native" cargo test --release   # includes run()'s zero-allocation test

cd ../control
cargo test
cargo test --release
cargo build --release --no-default-features --bin spatial-audio   # the command without the GUI's crates
```

Then build both renderers into a scratch target directory (`RUSTFLAGS="-C target-cpu=native" cargo build --release` and `cargo build --release --features intrinsics` in `matrix-plugin/`) and, from the repository's root, for each built `.so` (its absolute path):

```sh
python3 -I tests/check_plugin.py <built .so>
(cd control && SPATIAL_AUDIO_TEST_PLUGIN=<built .so> cargo test --release --test private_pipewire)
```

The last one runs `generate.py`'s install into a temporary home, then a private PipeWire and WirePlumber (null sinks, no hardware) with the config and the script it installed. The dirty and clean installs and the stages are tested in the same file, with stand-ins for the built files; the `systemctl` these tests see is a stand-in, so your own PipeWire is never restarted.

After installing, `python3 -I tests/check_recording.py [--sink master|ambisonics|objects]` checks a sink live while something plays into it and nothing into the other two; it passes when every speaker's output matches the prediction to below -100 dB. Use quiet test signals: they play through your speakers.
