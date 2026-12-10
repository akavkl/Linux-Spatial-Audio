# NaN/inf guard: design

Date: 2026-12-10. Item 5 of the v3 audit plan (CLAUDE.md, "Status"). Status: decisions made by
the user; implementation plan in `docs/superpowers/plans/2026-12-10-nan-guard.md`.

## Why

Nothing on the audio path checks for values that are not finite (the audit of 2026-12-10):

- A NaN passes the limiter: in `Limiter::tile_gains` (`limiter.rs`) a NaN peak fails both
  comparisons. An infinite peak gives the gain 0, and inf x 0 is NaN.
- PipeWire writes NaN to integer devices as full scale -1.0: `SPA_CLAMPF` is
  `fminf(fmaxf(v, low), high)`, and the SSE2/AVX2 conversions use
  `_mm_min_ps(_mm_max_ps(r, min), max)`, which also give `min` for NaN.
- Sources: any app's float samples into any of the three sinks, and any app's Props on Master
  Objects (`X`, `Y`, `Z` and `Gain` are read unchecked in `Objects::read_controls`).
- How long a NaN lasts: in the input history and the engine, until the history ring is passed
  (32768 samples); in the objects' delay rings, until each ring is passed; in an object's
  air-absorption shelves (`shelf_z`), for as long as the object keeps playing.

## What the user decided (2026-12-10)

- **Placement:** input side. Bad values are caught as they enter, before any state sees them,
  so the output is finite and exact right after.
- **A non-finite sample becomes 0.** Only that sample; the rest of the input plays.
- **Master Objects Props:** in a Commit, each of `X`, `Y`, `Z` and `Gain` that is not finite
  keeps the object's previous value; the finite ones apply.
- **Reporting:** a count in the status file of the samples and values replaced since the
  instance started; `spatial-audio status` (and the GUI's Status tab, which shows the same
  text) shows it.
- **Data-oriented design** (the user's rule for every change): the checks join the passes that
  already read the data; no new pass; no allocations in `run()`; the cost is measured.

## Design

### Detection: in the input scans (`src/fused.rs`)

A sample is non-finite exactly when its exponent bits are all ones, that is when
`bits & 0x7fff_ffff >= 0x7f80_0000`. The scans already OR the samples' bits for the granule
bits, but an OR cannot reveal that: two finite values can OR into an all-ones exponent. So the
scans also keep a per-lane maximum of `bits & 0x7fff_ffff`, one integer max per lane next to
the OR, on the same loaded vectors.

- **With a history** (`scan_channel`, `History::push_scan`): the scan comes before the copy
  into the ring. When it finds a non-finite sample, `push_scan` writes nothing (not the ring,
  not `zero_run`) and reports it. The caller then sanitises the input and pushes the clean
  copy, so the ring, the granule bits and the zero runs are those of the clean input.
- **Without a history** (`busy_at_all`): today it stops at the first busy tile. It now reads
  every busy input whole, because a non-finite sample may come after the first busy tile.
  Silent inputs are read whole already. This is the main added cost, and it is measured.

### Sanitising: the rare path (`input_pass`)

An input whose scan reported a non-finite sample is copied for this sub-block into the
instance's `clean` buffer, with the non-finite samples set to 0, and the number replaced is
counted. The input's pointer is then redirected to that copy (`InputPass::ins` becomes
`&mut [*const f32]`), so everything after the input pass reads the clean copy for this
sub-block: the history, the gain path and the engine. The host's input buffers are never
written (they are the host's, and its monitor ports read them).

- `clean`: one slot per input, `engine::MAX_N` samples each, `CLEAN_STRIDE` = MAX_N + 16
  floats apart (power-of-two spacing would alias cache sets; see `STRIDE`, `SCENE_STRIDE`).
  Prefaulted where it is allocated, as the other large buffers are. Memory per instance: Master
  35 x 8208 floats (1.1 MB); Master Ambisonics and Master Objects 64 x 8208 floats (2.1 MB).
- Master Objects' input pass reads its own encoded scene. That scene is clean once the objects
  are, unless a finite but huge gain overflows to inf; the same guard then catches it.

### Objects (`src/objects.rs`)

- **Props:** `read_controls` reads a changed Commit's values. Each of `X`, `Y`, `Z` and `Gain`
  that is not finite takes the object's previous committed value (`self.to[k]`). Each one
  replaced is counted.
- **Audio:** each object's tile scan (today `src.iter().any(|&x| x != 0.0)`, which stops at
  the first non-zero sample) becomes a full scan of the 64-sample tile, an OR and a max of the
  bits, while the tile is in L1. On a non-finite sample, the tile's copy into the object's delay
  ring sets those samples to 0, and they are counted. Nothing downstream (the delayed read, the
  shelves, the encoder) ever sees them.

### The count

- `Shared.replaced: AtomicU64`. `run()` adds a sub-block's count with one `fetch_add`
  (`Relaxed`), on the rare path only.
- The worker rewrites the status when the count changed. It checks this on its regular wake (at
  most a second), as it does for the headroom.
- Status line `nonfinite_replaced=<n>`, written only when n > 0.
- `spatial-audio status` and the GUI's Status tab print
  `  replaced:  <n> non-finite samples or values (NaN, inf)`, only when the line is present, so
  every report is unchanged while nothing has been replaced.

### Not changed

- **The output pass,** including the limiter: no backstop, per the user's choice.
- **Finite values:** they pass as today. A finite but absurd sample (for example 1e38) can still
  overflow to inf in a sum. Catching it would need a magnitude bound, which has not been
  decided.
- **The `Ramp` and `Distance` controls:** a non-finite `Ramp` already becomes 0 ms (`NaN`) or
  an endless ramp (`inf`), and `Distance` NaN reads as off. Neither produces NaN; they are left
  as they are.
- **Variant counts:** unchanged. The checks live inside the existing input-pass variants and
  add no const parameter.

## Tests

- **`fused.rs`:**
  - the input-pass cases against the reference, with NaN, +inf, -inf and NaN with a payload
    injected at random positions. Expected: the reference computed on the sanitised input
    (granule bits, the active mask, the quiet counters, the history, the redirected input's
    data), plus the count;
  - every input variant;
  - the scans against a by-definition reference.
- **`engine.rs`:** `push_scan` with a non-finite sample writes nothing and reports it.
- **`objects.rs`:**
  - non-finite samples in an object's input: the scene is identical to a run with zeros in their
    place;
  - a Commit with a NaN `X` and a finite `Y`: X keeps its previous value and Y applies;
  - counts.
- **`tests/check_plugin.py` (`nonfinite_check`, both kernels):**
  - each plugin in pass-through, speakers with virtual speakers, and headphones;
  - noise with NaN, +inf and -inf on some inputs (and on one object), against the same noise
    with zeros there: every output bit-identical and finite;
  - the status count equals the number injected;
  - NaN Props on an object equal a run that committed the previous value.
- **`tests/no_alloc.rs`:** the exercise injects non-finite samples and Props, so the rare path
  runs; still zero allocator calls.
- **Cost, before and after:** `bench_input_pass` (P-core 2), the objects benchmark, and
  `check_plugin.py --bench`, taking the heap-layout caveat in `docs/notes.md` into account.
