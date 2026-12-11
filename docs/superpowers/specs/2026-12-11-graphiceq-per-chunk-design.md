# The GraphicEQ per chunk, and edits that take over the running filter (v3.0.5)

The two questions v3.0.4's final review left to the user (`docs/notes.md`, "Per-speaker EQ (v3, 2026-12-11)"; CLAUDE.md, Known issues), and the user's answer (2026-12-11): "design as per data oriented design so that it run efficiently".

## Today (v3.0.4)

- The output pass works per 64-sample tile, and the EQ is one of its steps: after the crossfade, before the beds' headroom and the limiters (`fused::out_tile` calls `eqk::eq_step`). The GraphicEQ's engine is built with one block size, 64 (`Fir::new(.., ZeroLatency, TILE, TILE)`), and renders each tile. So whatever PipeWire's call, its blocks are 64 samples. Per block it transforms each channel's window and multiplies every partition (288 for the longest filter at 48 kHz): the filter's spectra and the past input spectra are streamed through the cache 16 times per 1024 samples.
- An edit (a new curve) builds a new EQ that starts from silence. It runs beside the old one, on a copy of the signal, until it is exact (after its length: 60 ms for an AutoEQ-like curve at 48 kHz, up to 384 ms), then a 20 ms crossfade. Both EQs render all the while. The EQ spec had asked for it to be "prepared from the EQ's own input history ... ready within a few calls".

## Measured

A scratch probe on the engine alone (this machine, `-C target-cpu=native`, 8 channels, steady state, us per 1024 samples; the period of 1024 samples is 21,333 us at 48 kHz and 5,333 us at 192 kHz). "Per chunk": the block follows the call, from the smallest block given up to 1024. "Two-part": a zero-latency head over the first 2 Bt taps plus the rest in blocks of Bt with the engine's fixed timing (its output 2 Bt late, where that part starts), the best Bt of 256, 512 and 1024; it matched the single filter to -134 to -138 dB (rounding). Today's per-tile cost does not depend on the call: its column for 256 repeats the 1024 one.

48 kHz, calls of:

| | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|
| AutoEQ-like curve (2859 taps), today (tiles of 64) | 149 | 129 | 131 | 129 | 129 |
| per chunk, smallest block 32 (PipeWire's) | 317 | 145 | 83 | 57 | 49 |
| per chunk, smallest block 64 | 151 | 130 | 80 | 55 | 43 |
| two-part | 118 | 85 | 84 | 74 | 67 |
| Longest curve (15643 taps), today | 628 | 595 | 594 | 596 | 596 |
| per chunk, smallest block 32 | 1592 | 611 | 273 | 145 | 90 |
| per chunk, smallest block 64 | 614 | 591 | 274 | 137 | 73 |
| two-part | 168 | 136 | 110 | 92 | 85 |

192 kHz (per chunk: smallest block 128, PipeWire's smallest quantum there): the AutoEQ-like curve (11489 taps) today 446, per chunk 220 at calls of 64, 119 at 256, 62 at 1024; the longest (18432 taps) today 730, per chunk 339, 174, 73. At calls of 1024 that is, as a share of the period: 48 kHz 0.6 % -> 0.2 % and 2.8 % -> 0.34 %; 192 kHz 8.4 % -> 1.2 % and 13.7 % -> 1.4 %.

Memory per EQ (8 channels; filters, state and history; per chunk measured with the smallest block 32): the AutoEQ-like curve 1.8 -> 3.1 MB at 48 kHz, 4.1 -> 6.7 MB at 192 kHz; the longest 5.2 -> 10.7 MB and 5.9 -> 9.7 MB. An instance can hold up to three GraphicEQ states at once: the one that plays, the spare copy its current set keeps (a known issue of v3.0.4), and an incoming one during an edit that changes the channels; the plan measures the worst case.

An edit prepared beside the running EQ with the engine's existing preparation from a "donor" (as a new design is prepared beside the playing one), calls of 1024, 8 channels: ready after 1 to 2 calls, but it then plays on the smallest block until its larger block is refilled from the input history at the engine's bounded rate: 5 calls for the AutoEQ-like curve at 48 kHz (both EQs together 155 us per call against 41 for the EQ alone), 16 for the longest (1047 against 61), 13 and 18 at 192 kHz (194 against 53, 313 against 65).

## Design

### 1. The EQ per chunk

- When an EQ plays (or an EQ transition runs), a chunk's output pass runs in two phases: the steps before the EQ (the sum/difference decoding, bass management's stage, the crossfade) over all its tiles; the EQ over the whole chunk; then the steps after it (the beds' headroom, the limiters) over all its tiles. Without an EQ the pass runs as today, in one phase. The phase is a runtime argument of the existing compiled variants: no new variants. Between the phases the chunk (at most 1024 samples of each live output) stays in L1/L2.
- The GraphicEQ's engine renders the whole chunk in one call. Its block size follows PipeWire's call as the HRTF filters' does (the call's length capped at 1024, the chunk's largest: `want_n`, so a call of 1500 renders both its chunks on the 1024 block), from max(PipeWire's smallest quantum at the rate, 64) to 1024. The smallest block is 64, not PipeWire's 32 at 48 kHz: with 64, calls of 32 and 64 cost what they cost today; with 32 the engine keeps a 32-sample lane current beside the playing one (measured above: 2.1 to 2.5 times today's at calls of 32).
- The ParametricEQ runs in the same per-chunk step, its kernels still per tile inside it: the same arithmetic, so its output is bit-identical to v3.0.4's.
- A transition's copy of the signal (the new EQ's input) holds a chunk: N_POS x CHUNK floats per instance (143 KB, allocated and prefaulted at instantiate, in place of today's N_POS x TILE).

### 2. Edits that keep the channels: the new filter takes over the running state

- A GraphicEQ's filter state (each channel's input history and the spectra of its past input windows) depends only on the signal, not on the filter. Every GraphicEQ filter of an instance is built with one layout: the block sizes above, and lanes of past spectra sized for the engine's longest filter (18,432 taps) whatever the curve's length. So any GraphicEQ filter with the same channels can run on any such state. The work per block does not grow with the lanes: only the filter's own partitions are multiplied, and one window spectrum is stored per block as today; the larger lanes cost memory, and a larger block's refill from the history when PipeWire's quantum grows takes longer (for the 1024 block, about 14 calls at the engine's bounded rate, on the smaller block meanwhile; at an instance's start the past is silent and the refill is quick).
- An edit whose GraphicEQ has the same channels and block sizes as the playing one (curves changed or imported again; also a device change or the toggle when they leave the channels as they were; the common case): no preparation. From the next chunk the state renders both filters from one set of input transforms, the old filter into the output and the new one into the copy, and the 20 ms crossfade starts at once; then the new filter continues on the state alone, and the old filter goes to the worker to be freed. The only extra work is during the crossfade: the second filter's multiply-adds and inverse transforms.
- The state counts the samples it has run since it started mid-signal (an EQ that came in mid-signal started from silence, and its stored past before that is silence). A new filter longer than that count would read silence where the signal was, so its crossfade waits the difference (its length minus the state's age) while both filters render. A state that started with the instance's signal (at instantiate, or after a pause, which starts the signal over) has a truly silent past: it is old enough for any filter. This happens only when an edit follows one that started a new state within the new filter's length (at most 384 ms at 48 kHz), and the wait is always shorter than today's.
- A second edit within the crossfade restarts the transition from the filter that plays to the newest one (as today; the output can step, as today).
- Every other edit keeps today's path: the channels change (a curve added or removed, the toggle or a device change that changes them), the type is switched, or the block sizes differ (PipeWire's smallest quantum changed since the playing EQ was built: its key does not include the quantum, so it keeps playing as it was, and the next curve edit takes this path), or a GraphicEQ that was being built arrives. The new EQ starts from silence on the copy and is crossfaded in once exact. Preparing new channels from the input history would not be faster: the engine's bounded preparation takes about as long as the filter's own length. (The rate never changes within an instance: PipeWire makes new instances for a new rate.)

### 3. What does not change

The EQ's place (after the crossfade, before the headroom and the limiters), the user's EQ decisions, the formats, the kernelizer's filters (the same FIRs), the caches, the status lines, the command and the GUI, and a ParametricEQ edit (its new chain starts from silence and is crossfaded in once settled).

## Approaches considered

For the GraphicEQ's block size:
1. Per chunk, the engine's block following the chunk, the smallest block 64 (chosen): 3 to 10 times less at calls of 1024, as today at calls of 32 and 64.
2. The two-part filter: up to 4.3 times less than per chunk at calls of 32 to 128 for the longest curve (1.5 times for an AutoEQ-like one at 64), but 1.2 to 1.6 times more at calls of 1024, the quanta this system runs (1024 on the X4, 2048 on the MOMENTUM 4); it doubles the EQ's engines and its edit path. Not chosen; an option for low-latency setups later.
3. Per call (blocks up to 2048, the EQ after all chunks of a call): at most about 25 % less than per chunk for the longest curves at calls of 2048 and more (the engine's block-size cost model), and the EQ and the steps after it move out of the chunk loop. Not chosen.
4. Today's per tile.

For edits:
1. The new filter takes over the running state (chosen): heard from the next chunk, extra work only during the crossfade.
2. Prepared beside the running one with the engine's donor preparation: ready after 1 to 2 calls, then 5 to 18 calls on the smallest block at 3.7 to 17 times the EQ's cost (measured above), unless the engine also copied the larger block from the donor; copies instead of sharing.
3. Prepared from the input history alone: about as long as the filter's length (as starting from silence), with more work.
4. Today's: from silence, both EQs rendering for the filter's length.

## Constraints and tests

- Nothing set: every output bit-identical to v3.0.4 (the two builds side by side on the seeded schedule, as for v3.0.4).
- A ParametricEQ: bit-identical to v3.0.4, in calls of 1 to 8192.
- A GraphicEQ: v3.0.4's output within rounding (the same filters in other block sizes; residual below -120 dB), in calls of 1 to 8192; exact across call sizes to the FFT's rounding, as before; `check_plugin.py`'s `eq_check` (within 0.1 dB of the curve) unchanged.
- An edit that keeps the channels: from the edit's first sample, the output equals the crossfade of the old and the new filter, each run on the same signal as if it had always run (within rounding), the new one alone after 20 ms, in calls of 1 to 8192; no settle-in. The same edit soon after one that started a new state: the crossfade waits only the rest of the new filter's length, and the output is as above from then on. Each other kind of edit as v3.0.4's tests.
- `tests/no_alloc.rs` with an edit on the same channels; `check_plugin.py --bench` before and after with calls of 64, 256 and 1024; the EQ's memory; the `.so` size and build time.
- Live (asked first): `check_recording.py` bit-exact with a GraphicEQ.
- Version 3.0.5.

## Calls made in this design (the user can change them)

- Per chunk with the engine's adaptive block, not the two-part filter or per call (measured above).
- The GraphicEQ's smallest block 64 (32 measured 2.1 to 2.5 times today's at calls of 32).
- Every GraphicEQ's lanes sized for the longest filter: more memory per EQ (an estimate: up to about 3 MB per instance for 8 short curves; measured in the plan) for edits without preparation.
- Edits that keep the channels and block sizes take over the state (whatever caused the edit); every other edit as today.
- A takeover by a filter longer than the state's age waits the difference before its crossfade (exact; the case after a recent channel change).
- A second edit within the crossfade restarts from the playing filter, as today.
- The ParametricEQ runs in the per-chunk step with its per-tile kernels.
- Version 3.0.5.

## The user's decisions

- (2026-12-11) For both open questions (running the GraphicEQ per chunk, and how an edit's new filter starts): "design as per data oriented design so that it run efficiently".
- The earlier EQ decisions stand (CLAUDE.md, Decisions).

## Left to the builder

How the output pass's phase is passed and checked; the engine's API for one state rendering two filters (where the second filter's per-block sums are kept, and switching filters within a block); how the state moves from the old EQ to the new one at the end of the crossfade (no allocation in `run()`); test names and harness details.
