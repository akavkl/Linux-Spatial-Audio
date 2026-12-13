# Plan: the Android port's efficiency changes in lsa-core (2026-12-12 and 13)

Three changes for the Android port (`/mnt/User_data/Android_spatial_audio`, `docs/handoff.md`, "Efficiency work"), after the first measurement against stock on the phone. Specs: `specs/2026-12-12-fixed-call-padded-transform-design.md`, `specs/2026-12-13-head-tracked-position-filters-design.md`; the host hints have no spec of their own (below).

## 1. A host that knows its buffers

- [x] `render::Instance::set_live_inputs(mask)`: inputs outside the mask are not read (`fused::InputPass::live`, `engine::History::push_silence`: the same history, zero run, granule bits and quiet counters as an input of zeros). All ones until set; not for Master Objects' inputs.
- [x] `render::Instance::set_outputs_read(mask)`: an output outside the mask that no design drives is not cleared (`render::SetCall::clear`, `kernel::clear_dead`). All ones until set.
- [x] Tests: `fused::an_input_outside_the_live_mask_is_silence_unread`, `render::the_hosts_hints_change_nothing_it_reads`.
- [x] Gate and bit-identity against v3.0.7 (2026-12-12: both kernels identical, every step passed).

## 2. A fixed call of any length is one block

- [x] `engine::transform_len`, `Level::n` and `bins()`, `Lane::bins`, `State::km`; `call_block` for any call from `MIN_B`.
- [x] Tests: `the_block_of_a_fixed_call`, `the_transform_of_a_block`, `a_fixed_call_is_one_block_and_exact` with 960, 896, 882, 441, 1920, 3840, 2048 and 100.
- [x] Measured on the phone: a 960-frame cycle costs what a 1024-frame one does (350 us against 550 us before).
- [x] The block of a long call, from measurements (us a sample on the A55, 22 filters of 2004 taps at 192 kHz: 0.67 in blocks of 512, 0.58 at 768, 0.51 at 1024, 0.88 at 1536, 1.03 at 1920, 0.87 at 2048): `CALL_MAX_B` = 1024, the call in the fewest whole blocks of at most that (`call_block`), and `render`'s chunks whole blocks for such a filter set (`Fir::call_block`; test `render::a_fixed_call_of_several_blocks_renders_them_whole`). A 3840-frame cycle at 192 kHz: 12.2 % of an A55 where 24.2 % were (7.1.4 on headphones).

## 3. The headphones' per-position filters follow the listener

- [x] `engine`: `Fir::new_for_replaceable`, `copy`, `set_pair`, `copy_pair`, `pairs`, `pair`, `window`, `Replace`; `State::reset` keeps a pair state a pair state. Test: `filters_replaced_while_they_play`.
- [x] `hrtf::Bank` (`build`, `from_parts`, `filter`), `bank_with_source`, `bank_if_cached`, `HrtfSet::weights_unit`; `cache::load_bank`, `save_bank`, `has_bank` (`<key>-<rate>.bank`). Test: `the_bank_makes_the_filter_of_any_direction`.
- [x] `Config::listener_turns`, `design::Track`, `Design::track`; `worker::Follow`, `RenderSet::follow`, `RenderSet::new_state`; `render::Instance::set_listener`, `render_follow`. Test: `render::the_headphones_filters_follow_the_listener`.
- [x] A turn's filters within 20 ms, a call's share at a time (`FOLLOW_SPREAD_S`): all of a bed's at once overran a 4 ms cycle at 192 kHz (p99 86 %, largest 108 % of it, 7.1.4, one A55; with the bound p99 36 %).
- [x] `render::HOLD_S` public (the port's engine-free pass-through uses the headroom's own hold time).
- [x] The port: `lsa-af` (`Role::sink`, `config_for`, `thread.rs`), `lsa-tables`, the bench; its tests.
- [x] Gate and bit-identity against v3.0.7 for 2 and 3 (no PipeWire host sets `fixed_quantum` or `listener_turns`): 2026-12-13, both kernels identical, the exports the same, every step passed but the debug run of core's tests, in which `hrtf::a_poisoned_cache_lock_still_serves_cached_sets` failed once (a try-lock on the set cache while other tests' threads use it). That test and `render::the_headphones_filters_follow_the_listener` now retry such a look-up; core's tests were run again after it (debug 199, release 201, `out-rows-12` 198 passed). On the phone: 89 of core's tests pass (the aarch64 paths).
- [ ] Open (measured before part 4): a cycle in which the head has turned costs 1390 us on the phone's A55 at 48 kHz with 20 ms cycles (two thirds of it writing the 22 filters of a 7.1.4 bed: 67 thousand cycles each, about four times that at 192 kHz). Candidates not tried: the delay's kernel in one pass over the taps, the first transform pass over the taps' zeros skipped, both sets' products from one read of the input spectra (and only for the pairs that changed).
- [ ] Open: a 26-position bed together with a 7th-order Ambisonics track, head moving, at 192 kHz takes 126 % of an A55 (4 ms cycles; 115 % on average at 20 ms) where the scene with the bed in it took 74 %: the bed's filters now come on top of the scene's.

## 4. The transform's whole length is the window, and it fits the filters (2026-12-13)

Spec: `specs/2026-12-12-fixed-call-padded-transform-design.md`, "Since 2026-12-13". The sizing rule is libspatialaudio's (`docs/clean-room-libspatialaudio.md`), in overlap-save form.

- [x] `engine::last_taps`, `last_part`, `Level::tail`, `old()`, `blocks()`: windows of n samples (`shift_window`, `activate`, `backfill`, `render_zl`, the small lane's, the fixed-latency job's), the output from the inverse transform's last b samples, a filter's last partition up to n - b + 1 taps where n is not 2b (`Fir::build`, `set_pair`).
- [x] `engine::fitted_len`, `fast_len`: a fixed call's one block on the smallest fast length of at least b + taps - 1 points when that is below `transform_len(b)`; `Fir::same_layout` and the donor checks compare the transform length.
- [x] Tests: `engine::a_padded_transform_holds_a_longer_last_partition`, new cases in `a_fixed_call_is_one_block_and_exact` and `filters_replaced_while_they_play`.
- [x] Measured on the phone's A55 (7.1.4 on headphones, 48 kHz, the port's bench, us per cycle): 480 frames 252 -> 196 (head tracked and moving: 792 -> 562), 960 frames 400 -> 310. The speaker's 597-tap filters are unchanged at both (545 taps fit one partition at 480, 577 the shorter transform at 960).

## 5. Mirrored positions folded (2026-12-13)

libspatialaudio's use of a mirror-symmetric head (`docs/clean-room-libspatialaudio.md`), for the bed's per-position filters.

- [x] `engine::coupled`, `uncouple`, `Fir::pair_in2` / `pair_neg`, `cmac2` (portable and aarch64), `pair_mac`: a pair's filter on the sum or the difference of two channels, from the two channels' own transforms (a silent one costs nothing; no window, lane or transform changes). Test: `engine::coupled_inputs_run_on_the_sum_and_the_difference`.
- [x] `Config::mirror_pairs`, `design::mirrored`: `master`'s headphones design with two positions at opposite azimuths as (x + y)(n + r)/2 on A and (x - y)(n - r)/2 on B, a position in the median plane on A alone, `Design::sum_diff`; the energies from the positions' own filters. Only for a symmetric set and not with `listener_turns`. Test: `render::mirrored_positions_are_folded_into_sums_and_differences` (within -100 dB of the positions' own filters; the same energies).
- [x] The port: `config_for` sets it for the headphones' bed while head tracking is off; a change of the head-tracking mode is a new design (`Control::set_head_tracking_mode` counts it).
- [x] Measured on the phone's A55 (7.1.4 on headphones, head not tracked, us per cycle): 480 frames 196 -> 186, 960 frames 310 -> 291.
- [x] Gate and bit-identity against v3.0.7 for 4 and 5 (2026-12-13, on the final sources; no PipeWire host sets `fixed_quantum` or `mirror_pairs`): both kernels identical, the exports the same, every gate step passed (core's tests: 202 in debug, 204 in release, 201 with `out-rows-12`). On the phone: 92 of core's tests pass (`fft:: engine:: objects:: rotation:: kernel:: fused:: render::`, the aarch64 `cmac2` among them).
- [ ] Open: the same for the speaker's crosstalk filters (they mirror each other to -120 dB): its design filters feeds and its gain path writes FL and FR, so A and B need the gain rows folded too.
- [ ] Open: the two questions put to the user on 2026-12-13 (the port's `docs/handoff.md`, "Questions waiting for the user"): the speaker's filters 20 taps shorter, the headphones' filters at 289 taps for 10 ms cycles.
