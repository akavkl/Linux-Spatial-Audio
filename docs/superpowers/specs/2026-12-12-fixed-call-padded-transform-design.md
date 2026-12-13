# A fixed call of any length is one block: the transform padded to a fast length

For the Android port (`/mnt/User_data/Android_spatial_audio`): a phone's mixer thread calls with the same length every time (`Config::fixed_quantum`), and that length is the HAL's, not a power of two. The user's decision (2026-12-12), asked how the 960-frame cycle should be handled: "The goal is data oriented design so that it works efficiently. So according to this make the best choice."

## Today

- A host with a fixed call gets one block size, the call, when twice the call is a length rustfft runs in radix 4 from a small butterfly: a power of two or three times one (`engine::call_block`, `Fir::new_for`). A call is then a whole number of blocks: every input is transformed once per call and nothing is transformed again mid-block.
- Any other call falls back to the power-of-two block sizes (the largest block not above the call): a call of 960 renders on blocks of 512, so every input is transformed twice per call (at the block boundary inside the call, and the block in progress at the call's end), the per-block sums are computed again mid-call, and the windows are shifted mid-call.
- The phone's cycles: 960 frames at 48 kHz (the primary and deep-buffer outputs of the Pixel 7 Pro), 896 on its raw output; 882 at 44.1 kHz elsewhere. None is a power of two or three times one.

## Measured

The phone (Pixel 7 Pro, one Cortex-A55, which the bench's load holds near 2.1 GHz; `lsa-bench`, 7.1.4 bed, median of 3000 cycles):

| | 960-frame cycle | 1024-frame cycle |
|---|---|---|
| the speaker (transaural), per cycle | 550 us | 356 us |
| per sample | 0.573 us | 0.348 us |
| headphones, per-position filters, per cycle | 596 us | 447 us |

A 960-frame cycle costs 1.65 times a 1024-frame one per sample. The profile at 960 against 1024: the forward transform 141 us against 91 us, `compute_pre` 48 us against none, `memmove` 41 us against 17 us.

A transform of 1920 points (twice 960) is no way out: rustfft runs it at 15.5 ns a sample on the A55 against 10.0 at 1024 (measured earlier, `call_block`'s note), and the port's own transform (`fft::Plan`, 6.6 ns a sample at 2048 points: 13.5 us) covers powers of two and three times one only.

## Design

Overlap-save needs the transform to be at least 2B - 1 points for blocks of B, not exactly 2B. The window stays the 2B newest samples; the transform is the next fast length at or above 2B, the samples followed by zeros.

- A level has its block `b` and its transform length `n`: the smallest power of two or three times one that is at least 2b (`engine::transform_len`). For every block size that exists today n = 2b: nothing changes for them, value for value (the same plans, the same bins, the same scale).
- For another block (only a fixed call's): the window's 2b samples go into the transform's first 2b points and the remaining n - 2b are zeros; the filters' partitions are still b taps each, zero-padded to n; spectra have n/2 + 1 bins; the scale is 1/n. The output of the block is still samples [b, 2b) of the inverse transform: for those, sample m reads window samples m - k for k below b, all inside the window, so nothing wraps (the zeros only ever fall where the circular sum would have read the window's start).
- `call_block` gives a block for every fixed call: the call in the fewest whole blocks of at most `CALL_MAX_B` (1024), when one is at least `MIN_B`. A call of 960 is one block of 960 on a 2048-point transform; 896 and 882 likewise; 1920 is two blocks of 960 and 3840 four. (First written as the call halved down to `MAX_B`, 2048: a block of 1920 on 4096 points. Measured then, us a sample on the A55 with 22 filters of 2004 taps at 192 kHz: 0.67 in blocks of 512, 0.58 at 768, 0.51 at 1024, but 0.88 at 1536, 1.03 at 1920 and 0.87 at 2048: past 2048 points a block's working set leaves the first-level cache.)
- `render` cuts a call into chunks of whole blocks for such a filter set (`Fir::call_block`), not into `CHUNK` samples: a call of 3840 in blocks of 960 cut at 1024 rendered every block in two parts, each with a transform of every input (18 % of a 20 ms cycle at 192 kHz where 12 % are spent with whole blocks).
- The lanes, the current spectra and the per-output sums are sized by bins (n/2 + 1) instead of b + 1; the windows stay 2b samples per input.
- The cost: a 2048-point transform for 1920 samples of window (6.7 % more points than the ideal), once per input per call, with the port's own forward transform on aarch64. Expected for a 960-frame cycle: the 1024-frame cycle's time per call (about 356 us where 550 us are spent today). Measured after the change: 350 us at 960 frames (349 at 1024, 347 at 896, 355 at 882).
- Latency does not change (zero added latency, as today), nor does any output on Linux: PipeWire hosts never set `fixed_quantum`, and every block size they use has n = 2b.

## Since 2026-12-13: the window is the transform's samples, and the transform fits the filters

The design above kept the window at the 2B newest samples with zeros after them. Two things
that follow from the same arithmetic were built on 2026-12-13 (measured on the phone's
Cortex-A55, a 7.1.4 bed on headphones, 501-tap filters at 48 kHz; the Android port's
`docs/handoff.md`):

- **The window is the n newest samples** (no zeros), and the block's output is the last b of
  the inverse transform. Sample m there reads window samples m - k for every tap k of a
  partition, so a partition of up to n - b + 1 taps never wraps (`engine::last_taps`). A
  filter's last partition holds that many where n is not 2b; every partition before it holds b
  (partition j reads the window that ended j blocks ago, so it starts at tap j b). For n = 2b
  nothing changes: partitions of b, the same windows, the same values. A 10 ms cycle at 48 kHz
  (blocks of 480 on 1024 points) holds 545 taps in one partition: the 501-tap headphone
  filters are one partition where they were two, the second with 21 taps and a lane of past
  spectra summed per block for it. 252 us per cycle became 198.
- **A fixed call's transform is as short as its filters allow** (`engine::fitted_len`): when
  every filter fits one partition on a fast length below `transform_len(b)`, that length is
  the transform: the smallest power of two or three times one of at least b + taps - 1. A 20
  ms cycle at 48 kHz (blocks of 960) runs its 501-tap filters on 1536 points instead of 2048:
  407 us per cycle became 311. Such a transform is shorter than 2b, so it has no partition
  before the last and its window reaches less than two blocks back.
- A window's `nz` has a bit per block it reaches into (two, or three where n is above 2b).
- Two filter sets share spectra (a design prepared beside another, `State::render_pair`) only
  with the same transform length: `Fir::same_layout` and the donor checks compare it.
- A replaceable set (`Fir::new_for_replaceable`) takes its transform from the pairs' lengths,
  an ordinary one from each filter's last non-zero tap: on a transform that is not 2b the two
  can differ in the last bits where a filter ends in zeros.
- Tests: `engine::a_padded_transform_holds_a_longer_last_partition` (the partitions and the
  transform of every case, exact against the direct convolution with whole calls, with the
  windows kept up, with other call lengths, silent stretches and filters that start late),
  `a_fixed_call_is_one_block_and_exact` and `filters_replaced_while_they_play` with the new
  cases.
- The source of the sizing rule: `docs/clean-room-libspatialaudio.md`.

## Approaches considered

1. The padded transform (chosen): no added latency, no new transform code, one transform per input per call, a few per cent of padding.
2. A FIFO to 1024-sample blocks: the same CPU, but 20 ms more latency on everything filtered (head tracking would lag by it).
3. A transform of 1920 points written for the A55 (radix 3 and 5 passes): no padding at all, but new transform code to write, tune and verify, for at most the 6.7 % the padding costs.
4. Today's power-of-two blocks under a call that is not one.

## Tests

- `call_block` for the new lengths; `transform_len` for every block size (2b for powers of two and three times one, the next such length otherwise).
- `a_fixed_call_is_one_block_and_exact` with calls of 960, 896, 882, 441, 1920, 3840 and 2048 against the direct convolution, with calls of other lengths in between and silent stretches, as for the existing sizes; `render::a_fixed_call_of_several_blocks_renders_them_whole` (a call of four blocks against four calls of one, bit for bit).
- The Linux gate and the bit-identity check against v3.0.7 (nothing a PipeWire host runs changes).
