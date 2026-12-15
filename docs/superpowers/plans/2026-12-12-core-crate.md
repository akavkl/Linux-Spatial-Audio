# Core crate (`lsa-core`) Implementation Plan

> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** everything but the PipeWire, WirePlumber and LADSPA glue lives in `core/` (package
`lsa-core`), used by path by the LADSPA plugin and by the Android port. The plugin's output
stays bit-identical.

**Architecture:** the modules move unchanged (git mv). `lib.rs`'s renderer becomes
`core/src/render.rs`:
- `Instance::new` / `activate` / `begin` / `render` and Drop are the old
  instantiate/activate/`run()`/cleanup without ports.
- `run()`'s body is split at the point where it read Master Objects' control ports: `begin`
  before it, `render` after.

The worker reads its configuration through a host's `worker::ConfigSource` (stamps, load,
status). The plugin keeps the LADSPA descriptors and ports (`lib.rs`, `ffi.rs`) and the
host paths and status file (`wp_state.rs`).

**Tech Stack:** Rust (`core/`, `matrix-plugin/`, `control/`), Python C-ABI checks
(`tests/check_plugin.py`) and a throwaway bit-identity driver outside the repo.

**Spec:** `docs/superpowers/specs/2026-12-12-core-crate-design.md`

## Global Constraints

- **Bit-identical:** every output of the three plugins, for every configuration, rate and call
  size, against `.so` files built from the commit before the split. The `.so` exports are the same.
- **Unchanged:** the settings file, status file, command, GUI, WirePlumber script and installed
  files.
- **Rules:** zero allocator calls in `run()` (`tests/no_alloc.rs`); crates: only rustfft and
  realfft.
- **Git:** no commit before the user says so (the Android plan's approval). Author from the repo
  config, no co-author trailer.

## Task 1: the move (no behaviour change)

- [x] `core/Cargo.toml` (lsa-core 3.0.7, realfft 3.5; features `intrinsics`, `test-api`).
  `core/Cargo.lock` is the plugin's lock with the root renamed, the same versions.
- [x] git mv into `core/src/`:
  - `positions`, `hash`, `sh`, `geometry`, `limiter`, `crossover`, `eq`, `virt`, `ctc`
  - `mysofa`, `hrtf`, `cache`, `engine`, `kernel`, `fused`, `eqk`, `design`, `objects`
  - `config`, `worker`
  
  `build.rs` moves to `core/build.rs`.
- [x] `core/src/render.rs` is generated from the committed `lib.rs`. Its unchanged ranges are
  copied verbatim, each checked against an anchor line: `start_over`, `DenormalGuard`, the render
  variants, `update_headroom`, `take_pending` / `retire`, the EQ switch and the hand-off test.
- [x] Visibility:
  - `engine::map_code` and `prefault` become `pub`;
  - `hrtf::headphone_sh` becomes `#[cfg(any(test, feature = "test-api"))]`;
  - `cache::dir`'s test rule follows `test-api`.
- [x] `config.rs`: the env/HOME paths, `stamps_for` and `load()` move to the plugin's
  `wp_state.rs`.
- [x] `worker.rs`: `ConfigSource`; `write_status` becomes `status_text` (the plugin writes the
  file).
- [x] `objects.rs`: `commit_values`, `last_commit`, `count_replaced` and `commits_done` under
  `read_controls`.
- [x] Plugin:
  - `lib.rs`: the descriptors, `Handle { inst, n_in, ports }`, and
    instantiate/connect/activate/run/cleanup around `render::Instance`.
  - `wp_state.rs`.
  - `Cargo.toml`: lsa-core, a `test-api` dev-dependency, `intrinsics` forwarded.
- [x] Paths:
  - generate.py: `CORE`, `POSITIONS_RS`, the docstring;
  - control's `#[path]` includes and `layouts.rs`' `include_str!`;
  - `private_pipewire.rs`, `.gitignore`, the README, CLAUDE.md.
- [x] Gate: bit-identity (Task 3), then CLAUDE.md "Applying a change" step 2, with core's tests
  added. Done 2026-12-12: both kernels identical to the baseline (9 runs x 108 calls each, every
  hash distinct), exports and `NEEDED` the same, every gate step exit 0 (core 172 passed and 4
  ignored in debug, 174 and 4 in release; the plugin's 11 and 11; control's; `check_plugin.py`
  on both kernels; the private PipeWire session on both).

## Task 2: the additions for Android (spec A4; no change on Linux)

- [x] `cache::set_dir(Option<PathBuf>)` (a OnceLock before `SPATIAL_AUDIO_CACHE`), with a test.
- [x] `engine::State::reset()` without allocation, with a test that it is bit-identical to
  `State::new`.
- [x] `DenormalGuard` for aarch64 (FPCR.FZ, bit 24; the FPCR writes are compiler barriers for
  memory accesses).
- [x] The FMA cfg `any(target_feature = "fma", target_arch = "aarch64")` (`kernel.rs`, `fused.rs`).
- [x] `map_code` on Android with the runtime page size.
- [x] `mysofa`'s link `cfg_attr(not(target_os = "android"), …)`.
- [x] `Objects::with_count` (a runtime object count; `new` = 64, as today).
- [x] `config::DeviceFacts` and `Config::from_facts` (`from_text` on top, the same results).
- [x] `rotation.rs`: the real-SH rotation, orders 0-7, into a caller's buffer, with tests:
  - M(R)·sh(d) = sh(R·d) to 1e-12 for 100 rotations × 100 directions;
  - orthogonality;
  - M(R₁R₂) = M(R₁)·M(R₂);
  - a quadrature reference on `sphere_grid(14)`.
- [x] The `out-rows-12` feature: output-pass rows 0-12 only, with a runtime-count fallback
  above.
- [x] The lockfile test in each consumer.
- [x] `Instance::with_objects` (Master Objects with a runtime object count), `Instance::restart`
  (`activate`'s start over without allocating, for the audio thread: a test that it renders what
  `activate` renders), `Instance::set_scene_add` (ACN channels added into Master Objects' encoded
  scene, so the Android port's bed objects and its head-tracked Ambisonics share one design; never
  set on Linux).
- [x] The cargo features `mysofa`, `objects` and `scene` (spec A2; 2026-12-14, for the OpenJOC fork's
  scene mode, the Android plan's phase D), all three in `default`, so the plugin and the Android port
  build what they built:
  - `objects`: Master Objects' encoder alone, with what it rests on (`block`, `kernel`, `sh`,
    `rotation`, `geometry`, `positions`): no libmysofa and no FFT crate (`realfft` is optional, the
    renderer's). A host takes it with `default-features = false, features = ["objects"]`.
  - `mysofa`: the HRTF sets through libmysofa and everything that renders with them (every other
    module; `lib.rs` gates them). It holds the encoder (`mysofa = ["objects", "dep:realfft"]`).
  - `scene`: the 64-input scene. Without it the scene's rows of the input pass and of the set render
    are not compiled (`fused::INPUT_PASS`, `render::RENDER_SET`), and its designs and instances are
    refused (`design::get`, `Instance::for_host`); the Master renders as ever.
  - New `core/src/block.rs`: what the encoder took of the engine and the fused passes (`MAX_N`,
    `prefault`, `Scan`, `scan`, `sanitize`), moved there and named by `engine` and `fused` as their
    own (`pub use`), so no other path changed.
  - Checked: `cargo check` with the default features, `--no-default-features --features objects`,
    `--features mysofa` and none; `cargo test --release --no-default-features --features objects`
    (48 pass); `design::tests::the_scene_is_refused_without_its_feature` (built without `scene`).
    Gate and bit-identity on it (2026-12-14): both kernels bit for bit v3.0.7's, the exports the same,
    every step passed (core's tests 208 in debug, 210 in release, 207 with `out-rows-12`; the plugin's
    12; the command's 183; `check_plugin.py` and the PipeWire session test with each kernel).
- [ ] Not built yet (spec A2/A4): the History ring length from the host
  (measured on the Android port: the input history is 4.6 MB of a Master and 8.4 MB of a scene
  instance, of +8 to +38 MB per mixer thread); the bed source mask (not measured on its own: a plain
  Master's whole call, 35 inputs with 8 live, measured 3 us per 4 ms call on the host).
- [x] Gate: bit-identity again, then the CLAUDE.md gate. Final run 2026-12-12 (everything above):
  both kernels identical to the pre-split baseline, exports and `NEEDED` the same, core's tests
  with `out-rows-12` 180 passed and 4 ignored, every gate step exit 0. First run 2026-12-12 (everything above
  but `DenormalGuard`): both kernels identical to the pre-split baseline, exports and `NEEDED` the
  same, every gate step exit 0; core's tests with `out-rows-12` failed 3 output-pass tests that
  called the table for 13-34 live outputs, which that feature does not compile (render pads them
  to 35): they now cover the rows each build compiles. To run again after `DenormalGuard`.

## Task 4: efficiency on the Android port's Cortex-A55 (no change on Linux)

The user, 2026-12-12: "make the core function efficient enough so that it even runs on single
core of A55 at 192 kHz. Ensure data oriented designing". Measurements, findings and what is
left: `docs/notes.md`, "Cortex-A55 efficiency".

- [x] `Config::fixed_quantum` / `DeviceFacts::fixed_quantum`; `engine::Fir::new_for`,
  `call_block` (one block, the host's call, when it is a power of two or three times one),
  `Fir::whole_calls` (windows read from the input history); tests: the block rule, exact
  against direct convolution, value for value against the windows kept up.
- [x] `engine::cmac` on aarch64 (16 bins a step, loads first, fused, prefetched).
- [x] `objects`: `settled` (every target; the test counts SH rows), `ShFast::eval_scaled`
  (tested against `eval`), the aarch64 tile kernel and `encode_plus` (a whole tile against the
  double-precision sum of the rows and gains).
- [x] `rotation`: the factor table; `Turn`, `rotate_scene_at` (the user: "Rotate the scene");
  `Instance::scene_turn_mut`, `Objects::busy`.
- [x] `fft.rs` (the user: "Hand-written, aarch64 only"): the engine's forward transform on
  aarch64, tested against realfft at every size.
- [x] A turn at rest folded into the gains (the user: "Build the two remaining gains too"):
  `Turn::still` / `apply` / `serial`, `Objects::encode_turned`; tested against the unturned
  scene rotated (whole and partial tiles; not folded with channels added, a moving turn or an
  object in motion). Hand-ordered coefficient loads: built in scratch, measured, not kept
  (`docs/notes.md`).
- [x] On the phone (cross-built, `--features out-rows-12`): `fft::`, `engine::`, `objects::`,
  `rotation::`, `kernel::`, `fused::`, `render::`: 81 passed, 3 ignored.
- [x] Gate: bit-identity against the pre-split baseline, then the CLAUDE.md gate. Final run
  2026-12-12 (everything above): both kernels identical to the pre-split baseline (9 runs x 108
  calls each), the exports the same, core's tests 190 passed and 4 ignored (192 in release, 189
  with `out-rows-12`), every gate step exit 0. A first run before `fft.rs` and the scene's turn
  gave the same. Again after the turn at rest was folded into the gains (2026-12-12): both
  kernels identical, the exports the same, core's tests 192 passed and 4 ignored (194 in
  release, 191 with `out-rows-12`), every gate step exit 0; on the phone 83 passed.

## Task 3: bit-identity driver (outside the repo)

A ctypes driver loads one `.so` per process (private config, cache and status dirs). For each
of `master`, `master_decoder` and `master_objects` at 44.1, 48 and 192 kHz it runs:

- **Configurations:**
  - pass-through;
  - speakers 7.1 with distances, levels, crossovers and `latency_ms = 20`;
  - headphones (KEMAR);
  - stereo speakers with a GraphicEQ on all channels;
  - 7.1 pass-through with a ParametricEQ and a crossover;
  - headphones with `lfe_gain_db = 6`.
- **How each configuration is taken:** only once the worker's status has stayed the same for
  1.5 s, so the hand-off lands on the same call in both builds.
- **Call lengths:** 1, 31, 32, 480, 1023, 1024, 1500, 8192 and 9000.
- **Inputs:**
  - silence, noise, impulses and sines;
  - NaN, +inf and -inf now and then;
  - Master Objects: four moving objects, one with a NaN gain now and then, with Distance switched.
- **A pause:** `activate` again, mid-sequence.

The driver records a SHA-256 per call of every output plus Applied and latency; the old and new
records must be equal. Both kernels are checked (native and `--features intrinsics`).
