# Core crate (`lsa-core`): design

Date: 2026-12-12. Status: decisions made by the user (2026-12-12, the Android port's approved plan,
Phase A); implementation plan in `docs/superpowers/plans/2026-12-12-core-crate.md`.

## Why

The renderer is to run on Android as well, inside AudioFlinger on a GrapheneOS phone (project
`/mnt/User_data/Android_spatial_audio`). The Android side must use the same code as the Linux
plugin, from where it lives: no copy, no second implementation. Today everything sits in one
crate, `matrix-plugin` (`master-ambisonics`), whose modules are private and whose renderer is
tangled with the LADSPA, PipeWire and WirePlumber glue:

- `engine` reaches `config` through `fused` (`fused.rs:35`, `design::Bass`) and `design`
  (`design.rs:22`);
- `run()` (`lib.rs`) mixes the rendering with port handling;
- `worker` reads the WirePlumber state file and writes the status file itself;
- `config` mixes the settings model with the WirePlumber state file and its paths.

## What the user decided (2026-12-12)

- **Everything except the PipeWire, WirePlumber and LADSPA glue is core.** It moves into a
  new crate, `core/` (package `lsa-core`, lib `lsa_core`), used by path by the plugin and by
  the Android project.
- **The Linux plugin's output stays bit-identical**, and every check in CLAUDE.md "Applying a
  change" still passes.
- **Additions the Android host needs** go in the core (A4 below). Each one leaves Linux's
  output unchanged.
- **Android variant cap** (the precompiled-variant decision, CLAUDE.md "Decisions", fused
  kernels): a feature `out-rows-12` compiles the output-pass rows 0-12 only, with a
  runtime-count fallback above. Linux builds all rows as today.
- **Crates:** still only rustfft and realfft. Data-oriented design and zero allocations in the
  render path, as for every change.

## Design

### Layout

- `core/` is a sibling of `matrix-plugin/` and `control/`, with its own `Cargo.lock`. It is
  **not** a Cargo workspace: a workspace would move `target/` (generate.py's `BUILT_SO`), force
  the release profile to a workspace root and merge the lockfiles.
- As a path dependency, the core is built with the consumer's profile (LTO, one codegen unit,
  `panic = "unwind"`), so the plugin's build is unchanged.
- `core/Cargo.toml`: edition 2024, the plugin's version, `realfft = "3.5"`.
- Features:
  - `mysofa` (default): the libmysofa link. On Android the link attribute is off and the host
    links a static libmysofa.
  - `objects`: Master Objects' encoder.
  - `scene`: the 64-input scene rows and designs.
  - As built on 2026-12-14 (the plan has the detail): all three are in `default`; `mysofa` gates the
    HRTF sets and with them every module that renders, and holds `objects`; `objects` alone is the
    encoder and what it rests on (no libmysofa, no FFT crate); `scene` depends on `mysofa`.
  - `intrinsics`: the AVX2 kernel.
  - `test-api`: the test-only helpers the plugin's own tests call.
  - `out-rows-12`: the Android variant cap.
- `matrix-plugin/Cargo.toml`:
  - `lsa-core = { path = "../core" }`, plus a dev-dependency with `test-api`;
  - `intrinsics = ["lsa-core/intrinsics"]`;
  - realfft is no longer a direct dependency: every FFT user moved to the core.

### What moves (git mv, so history follows)

- **To `core/src/`:**
  - `positions`, `hash`, `sh`, `geometry`, `limiter`, `crossover`, `eq`
  - `virt`, `ctc`, `mysofa`, `hrtf`, `cache`
  - `engine`, `kernel`, `fused`, `eqk`, `design`, `objects`
- **`config.rs` moves, keeping its name** (control/ includes it by `#[path]`, so the name
  saves every caller an edit):
  - The settings model and its parsing go to the core: `Config`, `Mode`, the `number`
    validation, `from_text`, `load_from` and the curve paths given explicit paths
    (`eq_dir_in`, `eq_file_in`, `stamps_in`).
  - The env- and HOME-based paths (`active_path`, `settings_path`), `stamps_for` and `load()`
    stay in the plugin, as `matrix-plugin/src/wp_state.rs`.
  - `DeviceFacts` and `Config::from_facts` (for a host without a state file) come with the A4
    additions.
- **`lib.rs` splits:**
  - `core/src/render.rs` gets the instance without ports. That covers the state, `start_over`,
    `render_groups` / `render_set` / `render_gains` and the variant tables, `prepare_one`,
    `update_headroom`, `take_pending` / `retire`, the EQ switch, `DenormalGuard`, and the
    constants (`CHUNK`, `OUT_ROWS`, the fade length…).
  - Its entry point is `Instance::render(ins: &[*const f32], outs: &[*mut f32], n, controls)`,
    the body of today's `run()` minus the port reads and writes.
  - The plugin keeps the LADSPA descriptors, instantiate/connect/activate/cleanup, the port
    reads and writes around `render`, and `ffi.rs`.
- **`worker.rs` moves to the core, generic over a configuration source:**
  ```rust
  pub trait ConfigSource: Send + 'static {
      /// The configuration to build now, if it changed (`requested`: the serial the
      /// audio thread asked for; 0 when none).
      fn poll(&mut self, requested: u32) -> Option<Config>;
      fn status(&mut self, text: &str);
  }
  ```
  - The plugin's implementation is today's serial and stamps logic (`worker.rs:428-441`)
    plus the status file (`worker.rs:520-580`; `status_text()` itself moves to core).
- **`objects.rs`:**
  - `commit_values(k, commit, [x, y, z, gain, ramp, distance])` is the logic of
    `read_controls:550-603`, including the non-finite rules, for a host that hands values over
    itself (the Android port), with `last_commit`, `count_replaced` and `commits_done`.
  - `read_controls` stays in the core, as a reader of control slots on top of
    `commit_values`: the objects' own tests drive it, and its x86 store-order assumption is
    stated in its doc. The plugin calls it between `begin` and `render`, where `run()` read its
    ports.
- **`SPEED_OF_SOUND`** moves to `geometry.rs` (design uses it; objects may be compiled out).
- **The plugin's `lib.rs`** uses `use lsa_core::{cache, design, engine, eq, eqk, fused,
  geometry, hash, hrtf, kernel, limiter, objects, positions, render, settings, sh, …};`, so every
  `crate::…` path in the plugin's remaining files still resolves.

### A4: additions for Android (no change on Linux)

- `cache::set_dir(Option<PathBuf>) -> bool`: a `OnceLock`, consulted before
  `SPATIAL_AUDIO_CACHE`. The test rule becomes `cfg!(any(test, feature = "test-api"))`, which
  keeps "no disk cache under test" for the plugin's tests.
- `State::reset()`: returns a convolution state to what `State::new` gives, without allocating.
  It is tested bit-identical to a fresh state.
- **aarch64:**
  - `DenormalGuard` sets and restores FPCR.FZ (bit 24); the x86 path is unchanged.
  - The FMA cfg (`kernel.rs:114`, `fused.rs:418`) becomes `any(target_feature = "fma",
    target_arch = "aarch64")`. x86 builds are unchanged.
- `map_code` and `prefault` become `pub`. `map_code` runs on Android too, with the runtime
  page size.
- **Runtime object count:** `Objects::new(max_objects, …)`. The plugin passes 64, so its rings
  are as today.
- **History ring:** `History<R>` already is generic. The instance takes `R` from its host; the
  plugin keeps 32768.
- **Bed source mask:** an optional mask of the bed inputs that carry signal, so a host with few
  live positions skips the rest early. The plugin passes all, so it is unchanged.
- **`rotation.rs`:** the real-SH rotation matrix for orders 0-7 (Ivanic–Ruedenberg with the 1998
  errata, ACN/SN3D, no Condon–Shortley phase), for head-rotating an Ambisonics input. It is
  block-diagonal: 680 coefficients in one flat array with per-band offsets. It is built in f64
  into a caller's buffer, without allocating. Linux doesn't use it yet.
- Added while building the Android port (2026-12-12), none used by the plugin:
  - `Instance::with_objects(sink, rate, source, n_objects)`: `new` with Master Objects' object
    count (`Objects::with_count`; `new` keeps 64).
  - `Instance::restart()`: `activate`'s start over without allocating (the audio thread at a
    standby), tested to render what `activate` renders.
  - `Instance::set_scene_add(chans)`: ACN channels added into Master Objects' encoded scene before
    it is rendered, so a host's objects and its Ambisonics share one scene design (the Android
    port's head-tracked bed and Ambisonics). They play the encoder's latency early.
- Added for the Android port's efficiency on the phone's Cortex-A55 (the user, 2026-12-12: "make
  the core function efficient enough so that it even runs on single core of A55 at 192 kHz.
  Ensure data oriented designing"; `docs/notes.md`, "Cortex-A55 efficiency"). The plugin's
  output stays bit-identical: what follows is behind a host's setting, behind
  `cfg(target_arch = "aarch64")`, or gives the same values:
  - `Config::fixed_quantum` / `DeviceFacts::fixed_quantum` (never set from the state file):
    the host calls with `smallest_quantum` samples every time. `engine::Fir::new_for` then
    builds one block size, `engine::call_block`: the call, or the call halved down to `MAX_B`,
    when that is a power of two or three times one (else the powers of two, as without it). A
    call of whole blocks reads each block's window from the input history
    (`Fir::whole_calls`, `Windows::DIRECT`): the same samples the windows held.
  - `engine::cmac` on aarch64: fused multiply-adds, 16 bins a step in an order for an in-order
    core.
  - `objects`: `settled` (an object that has not moved since its gains were computed costs no
    direction gains: every target, the same values); on aarch64 `ShFast::eval_scaled`
    (direction gains from sines and cosines, rolled up the degrees in registers) and the tile
    kernel `neon` (objects' samples in registers, gains four at a time by element);
    `Objects::encode_plus` (channels added as the scene is written: `set_scene_add`'s).
  - `rotation::matrix`: the recurrence's constant factors in a static table (the same values).
  - `rotation::Turn`, `rotate_scene` / `rotate_scene_at` and `Instance::scene_turn_mut` (the
    user, 2026-12-12: "Rotate the scene"): Master Objects' encoded scene, objects and added
    channels summed, turned from the matrix at a call's start to the one at its end. The
    identity until a host sets it (the plugin never does: nothing runs). `Objects::busy`.
    A turn at rest (`Turn::still`) is folded into the objects' gains instead when nothing is
    added in and no object is in motion (`Objects::encode_turned`, `Turn::apply`): the scene
    is written turned and not rotated.
  - `fft.rs` (the user, 2026-12-12: "Hand-written, aarch64 only"): the engine's forward
    transform on aarch64, for blocks that are a power of two or three times one; realfft and
    rustfft stay for the inverse, the filters' spectra and every other target.

### A6: cache keys ("a cache file is never read by code other than the code that wrote it")

- `core/build.rs` is today's `build.rs` (git mv). It hashes the core's sources, `Cargo.toml`
  and `Cargo.lock` into `SPATIAL_AUDIO_BUILD_HASH`. Every module that writes a cache file
  (`hrtf`, `cache`, `eqk`, `eq`) is in the core, so the core's hash covers all the code that
  writes one: the plugin needs no build script and `geq_key` is unchanged.
- A path dependency is built with the consumer's lockfile. A test in each consumer checks that
  every package in `core/Cargo.lock` is in the consumer's lockfile with the same version and
  checksum.

### Paths that name moved files

| File | Change |
|---|---|
| `generate.py:55` | `POSITIONS_RS` → `core/src/positions.rs`; a `CORE` constant; docstring |
| `control/src/lib.rs` | `#[path]` includes point into `core/src/` |
| `control/tests/private_pipewire.rs:588` | the positions path |
| README, CLAUDE.md, `.gitignore` | updated (`/core/target/`) |

## Not changed

- What any of the three plugins renders, for any configuration, rate or call size: bit-identical,
  `.so` exports and NEEDED libraries the same.
- The settings file, the status file, the command, the GUI, the WirePlumber script, the
  installed files.
- The variant tables Linux builds; the AVX2 kernel.

## Tests

- **Bit-identity.** A ctypes driver outside the repo runs the baseline `.so` files (built
  before any edit, both kernels) and the new ones over the same inputs:
  - all three plugins;
  - pass-through, speakers 7.1 with distances and crossovers, headphones (KEMAR);
  - 44.1, 48 and 192 kHz; `latency_ms` 0 and 20; EQ off, graphic and parametric;
  - call lengths 1, 31, 32, 480, 1023, 1024, 1500, 8192 and 9000;
  - noise, impulses, silence, NaN/inf;
  - configuration changes mid-stream at the same call index.
  
  `cmp` of the raw outputs: no difference. Exports (`nm -D --defined-only`) and NEEDED
  (`readelf -d`) the same.
- **Core unit tests** move with their files. New ones:
  - `State::reset` bit-identity;
  - the rotation matrix: M(R)·sh(d) = sh(R·d) to 1e-12, orthogonality,
    M(R₁R₂) = M(R₁)M(R₂), and a quadrature reference on `sphere_grid(14)`;
  - `cache::set_dir`;
  - `commit()`'s non-finite rules;
  - the lockfile test.
- **The CLAUDE.md gate,** unchanged in content, plus `cd core && cargo test &&
  RUSTFLAGS="-C target-cpu=native" cargo test --release`.
