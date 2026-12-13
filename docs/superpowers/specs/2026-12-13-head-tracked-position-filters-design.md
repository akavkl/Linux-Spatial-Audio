# Head tracking on the headphones' per-position filters

For the Android port (`/mnt/User_data/Android_spatial_audio`). The user's decision (2026-12-12), asked whether the bed on headphones should use per-position filters when the head is not tracked: "Use per-position filters as you said that linux spatial audio does for headphones, but also refactor head-tracking so that it works with per-position filters."

## Today

- Linux's headphones (`master`, mode headphones): one filter pair per bed position (`hrtf::filters_at`: minimum phase of the set's magnitude at the position's direction, delayed by its onset), run by the convolution engine; the LFE on the front pair through the gain path. Nothing moves: the listener faces the stage.
- The Android port needs the stage to stay in the room while the head turns. It plays every bed through `master_objects` instead: each position an object, encoded into the 64-channel scene, the scene turned by the head pose (`rotation::Turn`), then decoded with the 128 SH filters. 64 inputs are transformed per cycle whatever the bed has.

## Measured

The phone (Pixel 7 Pro, one Cortex-A55, which the bench's load holds near 2.1 GHz; `lsa-bench`, 7.1.4 bed, 960-frame cycle, median of 3000 cycles): the scene 3010 us a cycle with the head tracked and 2876 us with it still; the per-position filters (the port's bed sent to `master` as an experiment, no tracking) 596 us, before the padded transform that brought the speaker's filters from 550 us to 350 us.

Per filter replaced, on that core (measured after the change, by call stacks): 67 thousand cycles, 28 for the taps (3 x 501 multiply-adds for the three measurements around a direction, 16 x 501 for the delay, and the bank's rows read from memory) and 39 for one transform of 2048 points stored into the filter's place. A 7.1.4 bed has 22 filters.

## Design

The filters follow the head; the signal path stays `master`'s.

### 1. Filters that can be replaced while they play (`engine`)

- `Fir::new_for_replaceable`: as `new_for`, but every pair stores all the partitions a filter of its length can have, from the first tap on, and no pair shares another's spectra. A state built for it renders any filter of that length (`same_layout`).
- `Fir::copy`: the same layout with its own spectra (allocates: the worker thread). `Fir::set_pair(p, taps, scratch)`: transforms the taps' partitions into pair p's place. `Fir::copy_pair(from, p)`: takes pair p's spectra from a filter set of the same layout. Both real-time safe (no allocation, no lock).
- Two such copies render through `State::render_pair`, which exists for EQ edits: one set of input transforms, the old filters into one output, the new into another. The caller crossfades the two over the chunk, then `switch_to_second`.

### 2. The filter for a direction, on the audio thread (`hrtf`)

- `hrtf::Bank` (per SOFA file and rate): for every point of the set's mesh and each ear, the minimum-phase filter of that point's magnitude with no onset (`Synth::filter` with onset 0, the margin's delay only), `taps_at` samples, f32. MIT KEMAR at 48 kHz: 712 points x 2 ears. Built once (the minimum-phase synthesis is the slow part: 32768-point transforms), kept in memory and in the disk cache (`<key>-<rate>.bank`), like the SH filters.
- `Bank::filter`: the three points around a direction (`Mesh::locate` from the last face found), their filters summed by the barycentric weights, the onsets by the same weights; the sum delayed by the onset (whole samples by position, the fraction by a 16-sample windowed sinc, kept for 64 fractions of a sample: four and eight Lagrange points lost 3 dB and more of the top octave half-way between two samples) and faded out at the end as `Synth` does. No allocation.
- Against `filters_at` (the minimum phase of the interpolated magnitude): the same onset and the same points, but the three minimum-phase filters are summed in time instead of their magnitudes in dB. Up to 16 kHz the two agree within 1.6 % (level and delay together) and 0.02 dB at a measured point, and within 11 % and 0.6 dB between points (MIT KEMAR, 48 kHz); above, `filters_at`'s filters are flat to their roll-off at Nyquist and the delay's kernel is not.

### 3. A design that follows the listener (`design`, `worker`, `render`)

- `Config::listener_turns` (set by a host, never read from the settings): the headphones design for `master` is built with `new_for_replaceable` from the same filters as today and carries `Design::track`: the set, the bank, each pair's direction.
- A render set of such a design holds two copies of the filter set and a pair state (`RenderSet::follow`, `worker::Follow`).
- `Instance::set_listener(rotation)` (real-time safe): the rotation that takes stage directions into the head's frame (x front, y left, z up), the identity until set. Each `render` call: if a pair whose input carries signal plays a filter made for another rotation, those pairs are written into the other copy for the listener's rotation (the position's direction turned by it), every other pair is copied as it plays, both copies render that call's first chunk and are crossfaded, and the other copy plays on. For the identity the design's own filters are copied back: a head at the reference is exactly `master`'s headphones. A set that has not been heard yet takes its filters straight into the playing copy.
- Bounded work per call (`FOLLOW_SPREAD_S`): a filter costs the same to make whatever the call's length, so a call makes the share of the waiting pairs that a turn's filters within 20 ms need (all of them in a call of 20 ms, two at least), and the pairs take turns. Without the bound a 7.1.4 bed's 22 filters overran a 4 ms cycle at 192 kHz on the A55 (p99 86 %, the largest cycle 108 %); with it p99 is 36 %.
- Nothing else changes: the gain path (the LFE), the limiter, the latency, the crossfade between designs (a new set starts at the current rotation without a fade of its own). The headroom stays the design's, worked out for the positions as the stage has them, whatever the listener's turn: it does not pump as the head moves, and what a turn adds at one ear is the limiter's (the scene path had no headroom at all).

### 4. The port

- `lsa-af`: the spatial bed on headphones is `master` with `listener_turns`; the head pose goes to `set_listener`, when it is a quarter of a degree from the rotation the filters were made for (a head tracker's poses never stand still); the port's own LFE path for headphones goes (the design has it). Ambisonics tracks on headphones keep the scene (`master_objects` with no object fed), which only exists while one plays.
- `lsa-tables` writes the bank for the image beside the set and the SH filters.

## Cost expected (the A55 above, 7.1.4, 960 frames)

Head still: the speaker path's order, about 350 to 400 us (12 input transforms, 22 filter products, 2 inverse transforms). While it turns: plus 22 filters written (about 260 us) and the second set's products and inverse transforms (about 200 us). Against 2876 and 3010 us today.

Measured after the change: 403 us with tracking off, 413 us with the head tracked and at rest, and about 1390 us in a cycle in which the head has turned (22 filters written: 700 us; both sets rendered: 250 us): the filters cost more than expected, see "Measured".

## Approaches considered

1. Filters replaced per call from a minimum-phase bank, both sets rendered and crossfaded while the head turns (chosen).
2. The bank as spectra, the three points mixed per bin with a phase ramp for the onset: no transform per filter, but 12 MB of spectra per rate and block size read at the A55's 8 bytes a cycle, single-partition filters only. Slower there than the transform.
3. The minimum phase of the interpolated magnitude per filter per call (exactly `filters_at`): 32768-point transforms per filter, far beyond a cycle.
4. A new static design per pose through the worker: tens of milliseconds behind the head and a crossfade of whole designs per pose.
5. The scene (today).

## Tests

- `engine`: a replaceable filter set renders what the ordinary one renders; `set_pair` then renders the new filter exactly (against the direct convolution); a pair render with a crossfade is the crossfade of the two filters' outputs.
- `hrtf`: `Bank::filter` at a mesh point is that point's minimum-phase filter delayed by its onset (against `Synth` with the onset); between points its magnitude stays within the neighbours'; the bank round-trips through the disk cache.
- `render`: with the identity the tracked design's output equals `master`'s headphones bit for bit; a turn by 90 degrees to the left puts the front position's signal where the right position's filters put it (the ears' levels and delay); a turn mid-stream has no step larger than the signal's own.
- The Linux gate and the bit-identity check against v3.0.7 (no PipeWire host sets `listener_turns`).
