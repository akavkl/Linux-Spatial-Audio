# GUI and Rust command for Linux Spatial Audio (v2.3.0)

Approved by the user on 2026-12-07 (plan mode; the plan file is the source of this spec).

## Intent

Configuring the Master today means the Python command `spatial-audio`, or editing `~/.config/spatial-audio/settings.ini` by hand. The user wants a native Rust GUI with GPU rendering that configures everything:
- the overrides;
- switching between headphones and speakers;
- calibrating a speaker layout by dragging the speakers in 3D, with typed values for fine tuning.

Nothing that runs (as opposed to building) may be Python: the command is rewritten in Rust and shares its logic with the GUI. The design is data-oriented and efficient: no polling, nothing runs while idle.

## Deployed build at the start (checked 2026-12-07)

The deployed build is v2.2.0:
- the installed `.so` is byte-identical to `matrix-plugin/target/release` (sha256 83e1cdc4…);
- the installed command and Lua script equal the tag;
- HEAD = v2.2.0 + one notes commit.

Live: the X4 on its stereo profile, speakers mode chosen by auto, serial 58. All three plugins render virtual SL/SR/RL/RR + 4 heights on FL/FR.

## The user's decisions

- **Toolkit:** egui/eframe with the wgpu renderer.
- **Override** covers all of:
  - the mode override (auto / headphones / speakers / passthrough);
  - `[global]` vs per-device sections, including devices that aren't connected;
  - speaker angle overrides.
- **Every setting is in the GUI:** mode, angles, distances, levels, virtual, latency, HRTF, LFE gain, object min/max distance, Master Objects, live status. The hidden `test_*` settings are not shown.
- **3D view:** only the device's real speakers, for calibration.
  - It is drawn by projecting on the CPU and painting with egui's painter, which egui-wgpu rasterises on the GPU.
  - Speakers move freely in 3D, and exact values can be typed.
- **Speakers tab** (3D view + table): it calibrates a connected device's real speakers. It isn't shown for `[global]` or for devices that aren't connected.
- **Left/right pairs:** dragging stays free. A warning appears when a pair stops mirroring within 0.5° (`virt.rs` `PAIR_TOL`): the virtual speakers rendered on that pair move to another pair or become imaginary.
- **Apply button:** every edit (drags, typed values) is held until Apply; Discard drops the held edits.
- **No Python at runtime:**
  - `spatial-audio` becomes a Rust program with the same commands, flags, help text, messages and exit codes.
  - Python for building is fine: `generate.py` stays, and so do the plugin test scripts. `tests/check_cli.py` goes with the command it tests and becomes Rust tests.
- **Data-oriented, efficient.** PipeWire is reached through the `pipewire` crate (pipewire-rs), and files are watched with the `inotify` crate.
- **GPU:** selectable among all the adapters found. The default is the GPU that drives the display; when several drive displays, the iGPU first, then the dGPU (user, 2026-12-07: "dGPU is the one driving the display here so dGPU has to render it"). Without display information, the ranking: integrated, discrete, virtual / other, CPU, the first that can present. On this laptop the screen (eDP-1) is driven by the NVIDIA card, so the GUI renders there.
- **Programs:** one crate with a shared library and two programs, `spatial-audio` (no GUI) and `spatial-audio-gui`.
- **Install:** `generate.py` builds and installs both, plus a `.desktop` menu entry.
- **Version:** the plugin and the new crate both go to 2.3.0, tagged `v2.3.0` after asking. Accepted: the version bump changes the plugin's build hash, so the plugin is reinstalled (output bit-identical), PipeWire is restarted, and the HRTF tables are rebuilt once.
- **Commits:** each milestone is committed locally on `v2` when its tests pass. Installs, live checks and tags only after asking. Commits use the repo-local author and no co-author trailer.

## Approaches considered

- **Toolkit.** The options were egui/eframe + wgpu, iced + wgpu, Slint, and gtk4-rs + libadwaita. The user chose egui: a custom-drawn speaker view is short in immediate mode, its `DragValue` fields can be dragged or typed, and it repaints only on input.
- **Where the logic lives.** The options were:
  - the GUI calls the Python command;
  - the GUI reimplements the logic, and Python stays;
  - one Rust library behind both a Rust command and the GUI.
  
  The user chose to get rid of Python at runtime, which leaves the last one.
- **3D drawing.** The options were a real wgpu 3D pass (depth buffer, shaded models) or projected 2D drawing. The user chose projected drawing.
- **When edits act.** The options were live during the drag, on release, or an Apply button. Live during the drag would re-activate the Master (a gap in the sound) at every distance step. The user chose the Apply button.

## Design

### Crate `control/`

The crate sits beside `matrix-plugin/` and is not in a Cargo workspace with it. It has its own `Cargo.lock` and target directory, so the plugin's build and its HRTF-cache build hash stay untouched until the release bump. Package `spatial-audio`, edition 2024, version 2.3.0.

Dependencies:
- `pipewire` and `inotify`, for both programs;
- `eframe` (wgpu) and `rfd`, behind a default feature `gui` that `spatial-audio-gui` requires (`required-features`). `cargo build --no-default-features --bin spatial-audio` therefore proves the command doesn't need any GUI crate.

#### Shared with the plugin, without copies

- `matrix-plugin/src/positions.rs` and `config.rs` are included with `#[path]`, at the root of `control/src/lib.rs` (`config.rs` uses `crate::positions`). Effective values therefore come from the plugin's own parser: `Config::from_text`, `MIN_DISTANCE_M`, `MIN_LEVEL_DB`, warnings.
- For a device other than the active one, the active-file text is synthesised from PipeWire's `node.name`, `audio.position` and a `type`. The `type` comes from a Rust port of the Lua script's `device_type`: the node's or card's `device.form-factor` (headphone form factors), then the card's output Route `port.type` (`headphones` / `headset`) for `card.profile.device`, else speakers. Without it, auto mode would read headphones as speakers.
- `virt.rs`'s `LAYOUTS` and `PAIR_TOL` can't be included (`virt.rs` depends on `design`). They are copied, and a test reads `virt.rs` and compares them.

#### Modules

- `fmt`: Python's `%g` (6 significant digits, trailing zeros stripped, an exponent below 1e-4 or from 1e6) and Python's `repr` of a string. The command writes values with `%g` into settings.ini and quotes inputs with `%r` in its messages; byte-identical files and output depend on these two.
- `ini`: ports of `read_settings`, `setting`, `device_items` and `write_setting`. `write_setting` keeps every other line, writes `key = value`, and replaces the file through a temp file + rename.
  - New: removing a key, and applying several edits in one atomic write.
  - The file is re-read at the moment of writing, and only the edited keys change. A hand edit or a command run while the GUI is open is kept unless it touched the same key.
- `lists`: `position_list`, `item_value`, `parse_items`, `merge_items`, with the Python messages.
- `state`: the paths (`SPATIAL_AUDIO_SETTINGS`, `SPATIAL_AUDIO_CONFIG`, `XDG_RUNTIME_DIR` or `/tmp`, as the command reads them), the active facts, and the three plugin status files as a fixed array. Their values stay text: `status` prints them verbatim and the settle rules compare them as text, as Python does; only the serial is parsed.
- `apply`: one settle state machine, the rules of the Python `settle()`:
  - the running plugins are taken once at the start; if PipeWire can't be asked, all three count;
  - wait until every status file present shows the new active serial;
  - re-activate if any has `reported_latency` and `latency_samples` ≠ `reported_latency`;
  - report plugin errors (exit status 1 in the command);
  - "nothing is playing" when no plugin runs;
  - a 15 s timeout;
  - when the poke can't reach the script: the note, and no wait.
  
  In the GUI, a new Apply replaces one still waiting.
- `watch`: inotify on the directories of settings.ini and of the active file, and on `$XDG_RUNTIME_DIR/spatial-audio/`, for `IN_MOVED_TO | IN_CLOSE_WRITE`. All three writers replace files by rename. A directory that doesn't exist yet is watched through its parent until it appears.
- `pw`: one PipeWire event loop.
  - It keeps: the sinks (name, description, `audio.position`, state, device, `card.profile.device`); the three Master sinks' states; Device objects (form factor, Route params); the `spatial-audio` metadata; the `master_objects` node with its Props.
  - It sets the metadata keys `spatial-audio.changed` / `spatial-audio.reactivate` (subject 0) as `pw-metadata` does.
  - It sends object values as one Props message, a params Struct of (String `obj:<Control> <n>`, Float value) pairs, with Float as `pw-cli` sends numbers like `1.0` (`spa/utils/json-pod.h`).
  - The inotify file descriptor is an IO source on the same loop, and timeouts are loop timers, so file and graph events arrive in one place, without polling.
  - The GUI runs the loop on one background thread: commands go in through a `pipewire::channel`, a snapshot with a generation counter comes out, plus a wake callback (`request_repaint`). The command runs the same code in the foreground.
  - A lost connection (the core's error event) marks the graph disconnected and is retried every 2 s. Each poke from the GUI is acknowledged, so the GUI can show the "isn't reachable" note as the command does.
- `cli`: every command of the Python one: status, mode, latency, hrtf, angles, virtual, distance, level, object. `target` was removed with the target layout itself (user, 2026-12-07: "there should be no target layout"): speakers mode's virtual speakers come from the Master's own positions.
- `gui`: the eframe app, app id `spatial-audio`.

### GUI

- **Top bar:**
  - a scope picker: Global, the connected sinks (by description, with the Master's current device marked), and devices that exist only in settings sections;
  - Apply and Discard;
  - a result line: waiting / applied / re-activated the Master (short gap) / plugin error, with the running plugin keeping its previous design / nothing is playing, checked when playback starts / not confirmed within 15 s / dropped unreadable items.
- **Settings panel (scope):**
  - mode, shown with the effective mode (e.g. "auto → speakers (detected)");
  - virtual (auto / none / positions);
  - latency ms;
  - HRTF path + Browse (the file must exist);
  - LFE gain dB;
  - object max distance (applies to the next plugin instance) and min distance.
  
  For a device, each value shows "overrides global" or "from global"; reset removes the key.
- **Speakers tab** (connected device): the 3D view and a table of the real speakers (name, azimuth, elevation, distance m, level dB), as `DragValue` fields.
  - **Angle inheritance follows the plugin.** Standard, then the `[global]` items, then the device items, per position. Resetting a speaker's angle removes its device item. Resetting a distance removes it ("not set"); resetting a level removes it (0 dB). Each list also has "reset all".
  - **Pair warning, in speakers mode.** A pair that mirrors in the device's applied settings (left az > 0.5°, |wrap180(az_L + az_R)| ≤ 0.5°, |el_L − el_R| ≤ 0.5°, among the non-LFE speakers) and no longer mirrors in the held edits is named in a warning. The Status tab shows the exact result after Apply.
  - **Projection:** orbit camera (right-drag to rotate, wheel to zoom, double-click to reset), floor rings every 1 m, a listener head at the origin facing front, axis labels. Azimuth is positive to the left. Markers are depth-sorted.
  - **Free drag:** on the plane through the speaker that faces the camera. The new point gives (az wrapped to −180…180, el, r ≥ 0.2 m).
  - **Data:** structs of arrays over the 35 positions, `[f64; 35]` for az, el, distance and level (f64 as in `config.rs`), with bitmasks for present / device angle item / distance set / level set / dirty. The view's projection, depth sort and picking use fixed arrays.
- **Objects tab:**
  - 64 rows (X, Y, Z m, gain, ramp ms, distance on/off), read from the node's Props and refreshed on change.
  - Apply sends one Props message: each changed object's seven controls, Commit (+1) last.
  - Object values aren't saved across a PipeWire restart (as today), and the tab says so.
- **Status tab:** what `spatial-audio status` prints, updated live.
- **GPU (Preferences):**
  - The adapters found are listed (name, type, backend). The choice is stored in `~/.config/spatial-audio/gui.ini` by vendor id, device id and backend, and applies at the next start.
  - Default: the ranking, taking the first adapter that supports the window's surface. A saved adapter that is gone or can't present falls back to the ranking.
  - If none can present, the GUI exits with a message naming the adapters it tried.
- **Repaints:** only on input and on wakes from the event loop.

### Calls approved with the plan

1. The crate is `control/`, outside any workspace; the GUI crates are behind the `gui` feature.
2. Plugin source is shared by `#[path]`; `LAYOUTS` and `PAIR_TOL` are copied, with a test that keeps them equal to the plugin's.
3. "Reset" removes the key (for angles, the position's item) from the device section. This is new: the command has no such action.
4. A speaker without a distance is drawn at the farthest distance set (as the plugin counts it), or at 2 m when none is set, with a hollow marker. Only speakers that are moved or typed get a distance written.
5. Apply writes all of the scope's held keys in one atomic write, followed by one poke and one wait. Switching scope with held edits asks Apply / Discard / Cancel.
6. For a connected device, the Speakers tab is there in every mode, with a note on which values act in that mode (distances and levels only in speakers mode).
7. LFE channels are shown and draggable: their distance and level count, their direction doesn't.
8. Ranges are only the existing ones:
   - angles −180…360 / −90…90 (the command's);
   - distance ≥ 0.2 m, level 0…−20 dB, latency 0…400 ms;
   - object max distance 0…1000 m and min distance 0.01…100 m (the plugin's clamps);
   - LFE gain, object gain and ramp: any finite number.
   
   `DragValue` keeps numbers within them. Text fields are checked (an HRTF file that exists, known position names), and a bad one is marked and blocks Apply. The distance spread the plugin can delay depends on the rate (175.6 m at 48 kHz without virtual speakers, 127.4 m with them). It is not pre-checked: a rejection shows as the plugin's error after Apply.
9. The HRTF Browse button uses `rfd` with its XDG-portal backend (KDE's file dialog).
10. Menu entry `~/.local/share/applications/spatial-audio.desktop`: Name "Linux Spatial Audio", icon `audio-speakers`, Categories `AudioVideo;Audio;Settings;`, `StartupWMClass=spatial-audio`.
11. `tests/check_cli.py` becomes Rust tests that cover every assertion in it.
12. `tests/check_recording.py` gets its own small settings reader instead of importing the command, and that reader follows the plugin. Today it reads `angles` with the command's `setting()`, which takes the device's list *or* the `[global]` one, while the plugin combines them per position. They differ only when both sections have angles, which isn't the case on this machine now.

## Goals, non-goals, anti-goals

- **Goals:**
  - the GUI above;
  - a Rust command whose output, exit codes and file writes equal the Python one's;
  - a release, 2.3.0.
- **Non-goals:**
  - changes to the plugin's processing;
  - showing virtual or imaginary speakers in the 3D view;
  - calibration for `[global]` or for devices that aren't connected;
  - saving object values;
  - a real 3D render pass.
- **Anti-goals:**
  - audio gaps while dragging;
  - the GUI or the command changing what the plugin renders (beyond the settings written);
  - any Python process at runtime;
  - a GUI that uses CPU while idle.

## Verification

- `cd control && cargo test && cargo test --release`. `cargo build --release` and `cargo build --release --no-default-features --bin spatial-audio`.
- **Differential run** against the Python command while it is still in the tree. The same invocations run on scratch copies of the live files (`PIPEWIRE_REMOTE` pointed at no socket), and stdout, stderr, exit codes and settings.ini bytes are compared.
- **Until the release**, `git diff --stat matrix-plugin` is empty. At the release:
  - the plugin's full check list;
  - the 2.2.0 and 2.3.0 builds side by side in a scratch ctypes harness, with 0 differing samples.
- **Live, after asking** (the first instance after the restart rebuilds the HRTF tables, so recording checks run on a later instance):
  - `spatial-audio status` before and after the swap: only the serial and the latency/headroom values may differ, and those are checked against the status files.
  - `spatial-audio distance FL:2,FR:3` with -90 dBFS noise playing: re-activation, the `speaker_correction` line, `check_recording.py` bit-exact. Then settings.ini is restored byte for byte.
  - GUI:
    - drag + typed value + Apply, with the same checks;
    - the error path (an absurd distance shows the plugin's error, and the previous design keeps playing);
    - the GPU list (Intel and NVIDIA; the default is Intel, so the GUI isn't in `nvidia-smi`'s list, and choosing NVIDIA and restarting the GUI puts it there);
    - about 0 % CPU while idle (`pidstat -p <pid> 1 10`).
