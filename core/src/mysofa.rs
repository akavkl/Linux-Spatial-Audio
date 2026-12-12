//! libmysofa through hand-written FFI (checked against /usr/include/mysofa.h,
//! libmysofa 1.3.3): `mysofa_load` → `mysofa_check` → `mysofa_tocartesian` →
//! copy out → `mysofa_free`. Not `mysofa_open`: its normalisation, resampling
//! and lookup don't suit the rate-independent model in `hrtf.rs`.
//! Design-time only (worker thread).

use std::ffi::{CString, c_char, c_float, c_int, c_uint, c_void};

#[repr(C)]
struct Array {
    values: *mut c_float,
    elements: c_uint,
    attributes: *mut c_void,
}

#[repr(C)]
struct Hrtf {
    i: c_uint,
    c: c_uint,
    r: c_uint,
    e: c_uint,
    n: c_uint,
    m: c_uint,
    listener_position: Array,
    receiver_position: Array,
    source_position: Array,
    emitter_position: Array,
    listener_up: Array,
    listener_view: Array,
    data_ir: Array,
    data_sampling_rate: Array,
    data_delay: Array,
    attributes: *mut c_void,
    variables: *mut c_void,
}

// On Android the host links a static libmysofa (built with Soong or the NDK).
#[cfg_attr(not(target_os = "android"), link(name = "mysofa"))]
unsafe extern "C" {
    fn mysofa_load(filename: *const c_char, err: *mut c_int) -> *mut Hrtf;
    fn mysofa_check(hrtf: *mut Hrtf) -> c_int;
    fn mysofa_tocartesian(hrtf: *mut Hrtf);
    fn mysofa_free(hrtf: *mut Hrtf);
}

fn error_name(code: c_int) -> String {
    let name = match code {
        -1 => "internal error",
        10000 => "invalid format",
        10001 => "unsupported format",
        10002 => "out of memory",
        10003 => "read error",
        10004 => "invalid attributes",
        10005 => "invalid dimensions",
        10006 => "invalid dimension list",
        10007 => "invalid coordinate type",
        10008 => "only emitters with ECI supported",
        10009 => "only delays with IR or MR supported",
        10010 => "only one sampling rate supported",
        10011 => "only receivers with RCI supported",
        10012 => "only cartesian receivers supported",
        10013 => "invalid receiver positions",
        10014 => "only sources with MC supported",
        _ => "unknown error",
    };
    format!("{name} ({code})")
}

/// One SOFA file's far-field measurements, both ears.
pub struct Sofa {
    pub rate: f64,
    /// Taps per impulse response.
    pub n: usize,
    /// Source directions (azimuth positive to the left, elevation up; degrees).
    pub dirs: Vec<(f64, f64)>,
    /// `[direction][ear (0 left, 1 right)][n]`.
    pub ir: Vec<f32>,
    /// Extra delay per `[direction][ear]` in samples (SOFA `Data.Delay`).
    pub delay: Vec<f64>,
}

struct Guard(*mut Hrtf);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { mysofa_free(self.0) };
    }
}

fn slice(a: &Array) -> &[f32] {
    if a.values.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(a.values, a.elements as usize) } }
}

/// Loads a SOFA file. Keeps only the measurements at the largest radius (the
/// far field, for sets measured at several distances), and puts the left ear
/// (the receiver with the larger y: SOFA's y points left) first.
pub fn load(path: &str) -> Result<Sofa, String> {
    let c = CString::new(path).map_err(|_| format!("{path}: bad path"))?;
    let mut err: c_int = 0;
    let h = unsafe { mysofa_load(c.as_ptr(), &mut err) };
    if h.is_null() || err != 0 {
        if !h.is_null() {
            unsafe { mysofa_free(h) };
        }
        return Err(format!("{path}: {}", error_name(err)));
    }
    let g = Guard(h);
    let rc = unsafe { mysofa_check(g.0) };
    if rc != 0 {
        return Err(format!("{path}: {}", error_name(rc)));
    }
    unsafe { mysofa_tocartesian(g.0) };
    let x = unsafe { &*g.0 };
    let (m, r, n) = (x.m as usize, x.r as usize, x.n as usize);
    if r != 2 {
        return Err(format!("{path}: {r} receivers, need 2 (left and right ear)"));
    }
    let rate = slice(&x.data_sampling_rate).first().copied().unwrap_or(0.0) as f64;
    if !(rate > 0.0) {
        return Err(format!("{path}: no sampling rate"));
    }
    let src = slice(&x.source_position);
    let ir = slice(&x.data_ir);
    let rcv = slice(&x.receiver_position);
    let dly = slice(&x.data_delay);
    if src.len() < 3 * m || ir.len() < m * r * n || rcv.len() < 6 {
        return Err(format!("{path}: arrays shorter than their dimensions"));
    }
    let swap = rcv[1] < rcv[4];
    let radius = |i: usize| (src[3 * i] as f64).hypot(src[3 * i + 1] as f64).hypot(src[3 * i + 2] as f64);
    let r_max = (0..m).map(radius).fold(0.0, f64::max);
    let mut out = Sofa { rate, n, dirs: Vec::new(), ir: Vec::new(), delay: Vec::new() };
    for i in (0..m).filter(|&i| radius(i) > r_max - 0.01) {
        let (sx, sy, sz) = (src[3 * i] as f64, src[3 * i + 1] as f64, src[3 * i + 2] as f64);
        let az = sy.atan2(sx).to_degrees();
        let el = sz.atan2(sx.hypot(sy)).to_degrees();
        out.dirs.push((az, el));
        for ear in 0..2 {
            let rcv_i = if swap { 1 - ear } else { ear };
            out.ir.extend_from_slice(&ir[(i * r + rcv_i) * n..(i * r + rcv_i + 1) * n]);
            // Data.Delay is [I][R] (one per receiver) or [M][R].
            let d = if dly.len() >= m * r { dly[i * r + rcv_i] } else { dly.get(rcv_i).copied().unwrap_or(0.0) };
            out.delay.push(d as f64);
        }
    }
    Ok(out)
}
