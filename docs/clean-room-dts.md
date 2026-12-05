# Clean-room notes: how DTS Sound Unbound keeps rendering cheap

Source: `DtsHrtfEnc.dll` (x64) from DTS Sound Unbound 2026.1104.650.0, read with Ghidra
(2026-12-05). This file describes techniques only. It contains no DTS code, tables, filter data
or constants, and nothing in this project may be written from the decompiled output itself:
implementation works from this description. The encrypted presets (`Data/SAD/*.SPAC.crypt`) were
not opened.

## What the engine is

- One DLL holds two Windows spatial-sound encoders: headphones and speakers. Both drive one core
  renderer configured by a "render type".
- Its inputs are Windows bed channels (the 17 static object types, with StereoLeft/StereoRight
  handled apart as a stereo bypass) and up to 128 dynamic objects with positions.
- The filters (HRTFs, virtualisation) arrive as data blobs: a runtime settings blob and a device
  profile blob. They are computed offline per device profile, not built at run time.

## Techniques

1. **One internal sample rate.** If the device runs at another rate, the input is resampled to the
   internal rate and each ear's output back, so the filters exist for one rate only and the cost is
   the same at 192 kHz as at 48 kHz.
2. **One internal block size.** A power of two no larger than 512, at most the host's frame
   (256 for Windows' 480-sample frames). A ring buffer re-blocks the host's frames, and the
   renderer reports the resulting fixed latency.
3. **Objects become channels.** Each object's position (x, y, z) becomes azimuth, elevation and
   distance, then a vector of panning gains over a fixed set of virtual channels, blended between
   a near and a far gain set by distance. Only the virtual channels are convolved, so HRTF cost
   does not grow with the number of objects.
4. **Convolution, many channels to two ears.** Uniformly partitioned in the frequency domain:
   - one forward real FFT per channel per block, shared by both ears;
   - real FFTs specialised per power-of-two size, on split-complex data (separate real and
     imaginary arrays), with SIMD kernels chosen through function pointers;
   - per channel and ear, a ring of output accumulators: each block, the new input spectrum is
     multiplied by every partition and added into the accumulator of the block it belongs to
     ("scatter"), and the head accumulator is complete. A channel without data only advances its
     ring, which costs no multiplies;
   - one inverse FFT per ear per block, for the sum of all channels.
5. **Room by a small FDN, not convolution.** Each channel also feeds the left and right ear
   through scalar send gains. That sum goes through biquad EQ and a feedback-delay-network
   reverberator (a handful of delay lines, a fixed orthogonal mixing matrix, all-pass diffusion,
   a short tapped early part), and is added to the convolved output. This is what the "Spacious"
   presets are.
6. **Headphone EQ at the output.** Per ear: an optional partitioned FIR, then a biquad chain.
7. **Real-time hygiene.** Flush-to-zero and denormals-are-zero while processing; buffers padded to
   16 samples for SIMD; reinitialisation on a worker thread. While reinitialising, DTS drops audio
   instead of crossfading.

## What it means for this project

| DTS technique | This project |
|---|---|
| 1. Fixed internal rate + resampling | **Not allowed** (user, 2026-12-05: no resampling, to preserve the data). The project renders natively at the device rate and has to meet the 192 kHz budget directly. |
| 2. Fixed block with latency | Already available as `latency_ms` (fixed blocks). Default stays zero latency (user's decision). |
| 3. Objects panned onto a fixed channel set | Already planned (M6): objects are encoded into the 64-channel scene, so cost does not grow with objects. |
| 4. Shared forward FFT, split-complex spectra, SIMD FFTs | Already in `engine.rs` (FFT per input, not per pair; SoA spectra; realfft/rustfft with AVX). The scatter ring would cost memory per (channel, ear) instead of per channel, and zero-latency partial blocks need the gather form, so it is not adopted. Silent inputs already skip their work through masks. |
| 5. FDN room | Not adopted (user, 2026-12-05). Default stays free field, infinite room. |
| 6. Headphone EQ | Not adopted (user, 2026-12-05). |
| 7. FTZ/DAZ, aligned buffers, worker rebuilds | Already done; the project crossfades instead of dropping audio. |
| Filters computed offline per device | The project computes them at run time for any layout (user requirement), cached in memory (M3) and on disk (M7). |
