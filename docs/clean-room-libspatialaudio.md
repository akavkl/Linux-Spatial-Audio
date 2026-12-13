# Clean-room notes: libspatialaudio's techniques

Source: videolan/libspatialaudio (https://github.com/videolan/libspatialaudio), commit
`d149ed9744fd399b835c6f2920511f8cbcfce5ea` (library version 0.4.1), read on 2026-12-13 for the
Android port's efficiency work (the user: "Check this project how it is solving the costier
things of what android/linux spatial audio is costing on the phone and if it is better then
refactor those parts into our project as clean room implementation"). Its licence is LGPL v2.1
or later (a commercial licence is offered beside it); this project's is CC BY-NC-SA 4.0, so none
of its code can be taken over.

How it was read: one reader went through the source and wrote a description in its own words,
with no code in it. What was built here was written from that description and from the
arithmetic below, by someone who has not seen the source. This file is that description, cut to
what matters for this project. It holds no libspatialaudio code, tables or data; numbers that are
facts about it (filter lengths, transform sizes, orders) are kept.

## What it is

A C++ library with two ways to headphones:

- **A renderer** for channel beds, objects and one Ambisonics stream (order 3 at most). Beds
  and objects are panned by gains onto 24 virtual speakers, those are encoded into Ambisonics
  with fixed gains, the summed scene is rotated for the head's pose, and each Ambisonics channel
  is convolved with one filter made in advance: the HRIRs of 8 or 20 fixed directions folded
  with a decoder matrix. A bed channel is never rendered with the HRIR of its own direction.
- **A speaker binauralizer**: one HRIR pair per speaker at the speaker's direction, no head
  tracking.

Its convolution is frequency-domain overlap-add, one transform per block, no partitions; KISS
FFT, scalar, no SIMD.

## As built, it is not cheaper than this project

Per block, for a 7.1.4 bed, against this project's 11 forward transforms, 22 products and 2
inverse transforms:

| | forward | products | inverse |
|---|---|---|---|
| its renderer, order 3, one ear's filters for both | 16 + 24 | 16 + 24 | 16 + 24 |
| its speaker binauralizer, 11 speakers | 22 | 22 | 22 |

- The 24 are a decorrelator it runs on every virtual speaker in every block.
- Every channel is transformed back on its own and the results are added in time, where one sum
  of spectra per ear would do.
- With both ears' filters every input is transformed once per ear.

## Its methods that lower the work, and what this project did with each

1. **The transform is sized by the block plus the filter, not by twice the block.** Its
   transform is the smallest power of two that holds block + taps - 1 samples.
   - Taken, 2026-12-13, in overlap-save form: `engine::last_taps` (a block's last partition
     holds up to n - b + 1 taps: the block's output reads no further back in an n-sample
     window) and `engine::fitted_len` (for a host's fixed call, the smallest fast length of at
     least b + taps - 1 points when that is shorter than twice the block).
   - With this project's lengths (powers of two and three times one): 501 taps in blocks of
     480 are one partition on 1024 points; in blocks of 960 they run on 1536 points, not 2048.
2. **A mirror-symmetric head: one ear's filters serve both.** It keeps the left ear's filter per
   Ambisonics channel and takes the right ear as the same sum with the channels that are odd in
   left-right subtracted. Half the convolutions; a set that is not symmetric gets a mirrored
   left ear.
   - This project's scene already did this (`design`'s A + B, A - B for a symmetric set).
   - Taken for the bed's per-position filters, 2026-12-13, without the Ambisonics step: two
     positions at opposite azimuths are rendered as half the ears' sum from the positions' sum
     and half the ears' difference from their difference (`Config::mirror_pairs`,
     `design::mirrored`, `engine::coupled`). Only for a set the SOFA analysis found symmetric,
     and only while no listener turns.
3. **Head tracking by turning the scene, with filters that never change.** A new pose is three
   small matrices and their product; per sample the scene's channels go through that matrix,
   its entries ramped over 50 ms. No filter is made again and nothing is rendered twice.
   - This project has it for Ambisonics input (`rotation.rs`, order 7). For the bed the user
     chose filters per position that follow the head (2026-12-12), after the bed inside a
     7th-order scene cost twenty times the stock spatializer. A bed in a 3rd-order scene would
     be 16 transforms and 16 products whatever the head does, against 11 and 22 at rest and
     about three times that while the head moves, at the price below. Not taken: the user's
     decision stands until they change it.
4. **Short filters.** Its built-in MIT KEMAR set is 128 taps at 44.1 kHz and 140 at 48 kHz
   (256 and 279 at 88.2 and 96 kHz), nearest measured direction, no interpolation.
   - Not taken. This project's filters hold every direction's tail to -40 dB (501 taps at
     48 kHz); what a shorter one would lose and save is measured in the Android port's
     hand-off, for the user to decide.
5. **An IIR crossover in place of a FIR one, the decoder folded into the filters, entries near
   zero skipped.** Nothing here for this project: its decoders are already folded into its
   filters and its gain plans keep only the non-zero terms.

## What its savings give up (its own documentation)

- Order 1 to 3 reproduces the sound field up to about 674, 1270 and 1867 Hz; above that only
  the energy's direction is kept. At order 3 on its 20 directions the direction is off by up
  to 6.5 degrees.
- One ear's filters for both ears: an asymmetric head is not rendered.
- No room, no crosstalk cancellation, no near-field correction.
