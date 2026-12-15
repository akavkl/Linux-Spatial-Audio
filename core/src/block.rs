//! What every part that takes a call's samples shares, with nothing else of
//! the renderer behind it: the longest call, a buffer's pages touched before
//! the audio thread uses it, and the scan of a run of samples. Master
//! Objects' encoder (`objects`) takes only these of the engine and the fused
//! passes, so a host that builds the encoder alone (the cargo feature
//! `objects` without `mysofa`: the OpenJOC fork's scene mode) builds this and
//! not the renderer. The engine and the fused passes name them as their own
//! (`engine::MAX_N`, `engine::prefault`, `fused::scan`, `fused::sanitize`).

/// Longest call `render` / `History::push` take (PipeWire's quantum-limit);
/// callers split longer blocks.
pub const MAX_N: usize = 8192;

/// |x| as bits at or above this is not finite: the exponent is all ones (inf,
/// NaN). The order of |x| bits is that of |x|, with inf and NaN above every
/// finite value, so one maximum answers both questions a scan asks: not 0
/// (signal), and at least this (not finite).
pub(crate) const NON_FINITE: u32 = 0x7f80_0000;

/// What a scan found: a sample that is not +-0, a sample that is not finite.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Scan {
    pub busy: bool,
    pub non_finite: bool,
}

impl Scan {
    #[inline(always)]
    fn of(max_abs_bits: u32) -> Scan {
        Scan { busy: max_abs_bits != 0, non_finite: max_abs_bits >= NON_FINITE }
    }
}

/// The largest |x| as bits over `x` (0 when every sample is +-0).
#[inline(always)]
pub(crate) fn max_abs_bits(x: &[f32]) -> u32 {
    x.iter().fold(0u32, |m, v| m.max(v.to_bits() & 0x7fff_ffff))
}

/// Whether any sample of `x` carries signal and whether any is not finite:
/// the whole slice (a non-finite sample may follow the first busy one).
#[inline(always)]
pub fn scan(x: &[f32]) -> Scan {
    Scan::of(max_abs_bits(x))
}

/// Copies `x` into `out[..x.len()]` with every sample that is not finite set
/// to 0; returns how many were.
pub fn sanitize(x: &[f32], out: &mut [f32]) -> u64 {
    let mut count = 0;
    for (o, &v) in out.iter_mut().zip(x) {
        let bad = v.to_bits() & 0x7fff_ffff >= NON_FINITE;
        *o = if bad { 0.0 } else { v };
        count += bad as u64;
    }
    count
}

/// Touches every page of `v` (writing each back), so its first use in `run()`
/// takes no page faults: fresh allocations are mapped lazily, and with
/// transparent huge pages a first touch zeroes 2 MB at once. For buffers the
/// audio thread uses, right after they are allocated (never in `run()`).
/// Every page the buffer's bytes span, by address: a buffer that starts
/// within a page (large allocations start 16 bytes in) and is a whole number
/// of pages long ends on one more page.
pub fn prefault<T: Copy>(v: &mut [T]) {
    const PAGE: usize = 4096;
    let size = std::mem::size_of::<T>();
    if v.is_empty() || size == 0 {
        return;
    }
    let base = v.as_ptr() as usize;
    let end = base + v.len() * size;
    let mut page = base & !(PAGE - 1);
    while page < end {
        // The element holding this page's first byte within the buffer.
        let k = (page.max(base) - base) / size;
        unsafe { std::ptr::write_volatile(&mut v[k], std::ptr::read_volatile(&v[k])) };
        page += PAGE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scan_finds_signal_and_samples_that_are_not_finite() {
        assert_eq!(scan(&[f32::MAX, -f32::MAX, f32::from_bits(0x7f7f_ffff)]), Scan { busy: true, non_finite: false });
        assert_eq!(scan(&[-0.0; 40]), Scan { busy: false, non_finite: false });
        assert_eq!(scan(&[0.0, 0.0, f32::INFINITY]), Scan { busy: true, non_finite: true });
        assert_eq!(scan(&[0.0, f32::NAN, 0.0]), Scan { busy: true, non_finite: true });
    }

    #[test]
    fn sanitize_zeroes_what_is_not_finite_and_counts_it() {
        let x = [0.5, f32::NAN, -0.25, f32::NEG_INFINITY, 0.0];
        let mut out = [9.0f32; 5];
        assert_eq!(sanitize(&x, &mut out), 2);
        assert_eq!(out, [0.5, 0.0, -0.25, 0.0, 0.0]);
    }

    #[test]
    fn prefault_leaves_a_buffer_as_it_was() {
        let mut v: Vec<f32> = (0..3000).map(|i| i as f32).collect();
        prefault(&mut v);
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as f32));
        prefault::<f32>(&mut []);
    }
}
