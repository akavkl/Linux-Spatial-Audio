# Clean-room notes: Cavern's techniques

Source: VoidXH/Cavern (https://github.com/VoidXH/Cavern), branch `master` as last pushed on
2026-12-08, read over HTTPS on 2026-12-10 for the audit of that day. Cavern's licence is not
open source. It forbids selling, and
public use needs attribution, a link and the author's permission. Its terms also carry over to
any project that includes "any part of the original version".

This file therefore describes techniques only, in our own words. It holds no Cavern code, no
tables, no filter or HRIR data, and none of its tuned constants. Values that are ordinary
engineering practice are kept, such as an LR4 crossover or LFE's +10 dB in-band convention.
Nothing in this project may be written from Cavern's sources: implementation works from this
description and from public literature.

## What Cavern is

- A C# object-based renderer: a listener, sources and a speaker layout.
- The QuickEQ measurement and room-correction toolkit.
- A codec pack.
- Unity integration.

Its upmixers turn channels into extra moving sources that the normal renderer pans.

## Techniques (within this project's scope)

### 1. Upmixing

None of the three methods extracts ambience or decorrelates.

- **Matrix:**
  - a missing centre is made from the sum of the front pair;
  - missing sides from the difference of the pair (an anti-phase pair), or from front and rear
    where those exist;
  - rears are derived from the sides.
- **Band-wise pair panning ("disassembler"):**
  - The speakers of each height layer, sorted by azimuth, form a ring of neighbouring pairs.
  - Each pair's two signals are split into log-spaced bands by IIR cascades.
  - Every block, each band gets a position along the pair's edge from the ratio of the two
    channels' RMS levels. The position saturates for large level differences and is smoothed
    over time.
  - The band's mono sum is emitted as a source at that position.
  - There is no lookahead: the latency is the render block.
- **Height effect:**
  - Each channel is split into lows and highs at a few hundred hertz.
  - The highs become a separate source whose height follows a detector: a fast high-passed
    envelope against a slower low-passed one, smoothed, so bright or transient sound rises.
  - It depends on level, so it is an effect rather than an extraction.

### 2. Object size, roll-off, directional panning

- **Size:** the source's main gain is scaled down as size grows, and the rest bleeds evenly into
  every non-LFE speaker, keeping power constant. With directional panning, size pulls every
  speaker's weight towards the largest.
- **Directional panner:**
  - each speaker's weight is a high power of (pi - its angle to the source);
  - only the few best speakers are kept;
  - weights are normalised to unit power.
- **Roll-off modes:**
  - logarithmic, 1 / (1 + ln d) beyond the reference distance (its default);
  - linear to a range;
  - inverse distance;
  - none.

  Sources beyond a range are skipped.

### 3. Bass management and crossovers

- **Routing:**
  - Each channel has a crossover frequency and an "is a sub" flag. Channels with the same
    frequency form a group.
  - A group's sum is low-passed and sent to every sub at sqrt(1 / number of subs), at -10 dB to
    match LFE's +10 dB in-band convention. The group's mains are high-passed.
- **Crossover types:**
  - cascaded identical Butterworth biquads (two sections per side behave as LR4, which sums
    flat);
  - other section Q values (Linkwitz-Riley, Bessel);
  - FIR variants: a minimum-phase brick wall, or a biquad's magnitude realised as a
    minimum-phase FIR.
- **Choosing the frequency:** simulate the sub-plus-main sum at candidate frequencies over a range
  and keep the strongest.

### 4. Measurement (QuickEQ)

- **Signal:**
  - an exponential sine sweep across the audible band, of power-of-two length, padded with
    silence;
  - played to one channel at a time at a moderate level;
  - optionally all channels at once, with a warm-up slot for microphones that click when opened;
  - subwoofers analysed only up to a low limit.
- **Impulse response:**
  - the recording's spectrum divided by the sweep's;
  - optionally pushed down outside the sweep's band;
  - optional notches at the mains frequency and its harmonics.
- **Delay:** the peak sample, the peak of the Hilbert envelope, or the slope of the unwrapped
  phase. The precise variant windows the response around the envelope peak (Tukey) and fits the
  phase slope there, which gives sub-sample precision.
- **Polarity:** after simulating the filters, compare the RMS of a channel summed with a
  reference channel against the RMS of their difference, and flip the channel if the difference
  is louder. The naive variant takes the sign of the impulse peak.
- **Levels:** a voltage average over a midrange band for mains, over a low band for subs.
- **Several positions:** each measurement is resampled to a log-frequency grid, the microphone's
  calibration is subtracted, and positions are averaged as linear gain or as power.
- **Per response:** an SNR estimate (peak over RMS), a decay-time estimate and an
  "impulse-likeness" score.

### 5. Target curves and EQ generation

- **Target curves:**
  - flat;
  - the cinema X-curve (treble roll-off);
  - a room curve with an adjustable bass rise below a knee and a treble tilt, as a ramp or a
    shelf;
  - bass-heavy variants;
  - an automatic bass rise from the measured average;
  - a curve equal to the smoothed average of all channels, which removes differences between
    channels but keeps the system's own tone.
- **Correction:**
  - target minus measurement;
  - fractional-octave smoothing, in dB, linear or complex, with a width that may change with
    frequency;
  - a frequency-range limit;
  - separate caps on boost and cut;
  - a valley rule: a dip that would need more than a set boost is not corrected at all;
  - an optional subsonic roll-off.
- **Realisation:**
  - a minimum-phase FIR from the log-magnitude (cepstral folding, tapered), or a linear-phase
    FIR;
  - or a greedy PEQ fit: place a peaking filter at the largest remaining deviation, search its Q,
    repeat up to a band budget, and reject filters with poles at the unit circle.

### 6. Near-field distance on headphones

- Ear responses indexed by the angle from the ear axis and by distance (from close to the head
  up to about two metres).
- The nearest few are blended with square-root weights and applied by convolution.
- A per-ear inverse-square level difference comes from the ears' offset from the head's centre.
- Cavern's tables are its own data and are not used here.

## Out of scope (user, 2026-12-10: "any codec things are not within the scope of this project")

- E-AC-3 with JOC;
- TrueHD;
- the ADM BWF and Dolby Atmos Master Format readers;
- the Limitless Audio Format;
- CavernPipe (a render server over a named pipe);
- the room-coordinate "balance" panner, which serves such content.

## Seen, not adopted

- **The HRIR set:** a fixed 16-speaker set at 48 kHz, an integer ITD from a formula, and bass
  below about 120 Hz kept out of the HRIR. That drops the low-frequency ITD this project models.
- **The headphone centre "wall echo":** a reflection, against the free-field decision.
- **The normaliser:** it drops the gain for a whole block and recovers linearly. The project's
  linked soft limiter is finer.
- **Seat adaptation:** a listener offset fed by seat occupancy from elsewhere.
- **Spleeter stems and the AI scaffolding.**
- **EQ export formats.**

## What it means for this project

The item numbers refer to the 2026-12-10 plan. Every form below is a proposal that the item's
design confirms with the user.

| Cavern technique | This project | Data-oriented form here (proposed) |
|---|---|---|
| Matrix and band-wise pair upmix, height effect | Item 11, opt-in. PipeWire's per-stream `psd` upmix is the zero-code option. The plugin sees each position's mix of all apps, not streams. | An input-side variant deriving extra internal channels with their own gain-plan rows; SoA filter banks; band powers and pan gains per tile, with ramps |
| Source size, roll-off modes | Item 12 | A per-order SH gain vector computed per Commit and applied in the encoder's per-object phase; roll-off resolved per object per tile |
| Bass management | Item 8 | One per-output stage behind one flag; SoA biquads vectorised across outputs; the subs fed from an L1 tile; redirected bass re-timed for speaker distances |
| Sweep/noise measurement, delay, polarity, levels, averaging | Item 9 | The capture callback only copies into a preallocated ring; analysis batched on a worker with reused FFT plans |
| Target curves and EQ generation | Item 10 (pink noise, a target curve per device) | Biquad sections in item 8's per-output stage, exact for every path into a speaker |
| Near-field blend by angle and distance | Item 13 | Tables precomputed on the worker; a bounded list of near objects, filters updated per tile |
| Directional panner | Already VBAP / AllRAD | No change |
