//! Bass management through the plugin's C interface (approach A, user
//! 2026-12-10): small speakers high-passed, their bass low-passed into the
//! bass speakers with those speakers' own timing, full-range speakers through
//! the matching allpass, so what the speakers play together sums flat. One
//! test: the configuration files are process-wide.

use std::f64::consts::{PI, SQRT_2};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use master_ambisonics::{ffi, ladspa_descriptor};

const N_POS: usize = 35;
const RATE: u32 = 48000;
const FL: usize = 0;
const LFE: usize = 3;
const SL: usize = 4;
const FLW: usize = 20;
const SERIAL: usize = 2 * N_POS;
const APPLIED: usize = 2 * N_POS + 1;
const MAX_CALL: usize = 8192;

fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("spatial-audio-bass-{}", std::process::id()))
}

const SEVEN_ONE: &str = "FL,FR,FC,LFE,SL,SR,RL,RR";

/// Settings first, then the serial (the order the plugin's writers keep), on 7.1.
fn configure(serial: u32, settings: &str) {
    configure_on(serial, SEVEN_ONE, settings);
}

fn configure_on(serial: u32, positions: &str, settings: &str) {
    let d = dir();
    std::fs::write(d.join("settings.ini"), format!("[device \"d\"]\n{settings}")).unwrap();
    let active = format!("[spatial-audio-active]\nserial={serial}\ndevice=d\npositions={positions}\ntype=speakers\n");
    std::fs::write(d.join("active"), active).unwrap();
}

/// The Master on 7.1 at RATE, past its design's arrival and any crossfade.
struct Master {
    desc: &'static ffi::Descriptor,
    h: ffi::Handle,
    ports: Vec<Vec<f32>>,
    /// Every output played so far.
    out: Vec<Vec<f32>>,
}

impl Master {
    fn new(serial: u32) -> Master {
        let desc = unsafe { &*ladspa_descriptor(0) };
        let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; MAX_CALL]).collect();
        let h = unsafe { (desc.instantiate.unwrap())(desc, RATE as _) };
        assert!(!h.is_null());
        ports[SERIAL][0] = serial as f32;
        for (p, buf) in ports.iter_mut().enumerate() {
            unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
        }
        unsafe { (desc.activate.unwrap())(h) };
        let m = Master { desc, h, ports, out: vec![Vec::new(); N_POS] };
        let t = Instant::now();
        while m.ports[APPLIED][0] != serial as f32 {
            unsafe { (m.desc.run.unwrap())(m.h, 64) };
            assert!(t.elapsed() < Duration::from_secs(20), "serial {serial} never applied");
            std::thread::sleep(Duration::from_millis(2));
        }
        // Silence past any crossfade, so every run starts from the same state.
        for _ in 0..RATE as usize / 1024 {
            unsafe { (m.desc.run.unwrap())(m.h, 1024) };
        }
        m
    }

    /// Plays `input` (port, samples) from `at` for `len` samples; returns `Applied`.
    fn call(&mut self, input: &[(usize, &[f32])], at: usize, len: usize) -> f32 {
        for &(p, x) in input {
            self.ports[p][..len].copy_from_slice(&x[at..at + len]);
        }
        unsafe { (self.desc.run.unwrap())(self.h, len as _) };
        for (o, v) in self.out.iter_mut().enumerate() {
            v.extend_from_slice(&self.ports[N_POS + o][..len]);
        }
        self.ports[APPLIED][0]
    }

    fn play(mut self, input: &[(usize, &[f32])], call: usize) -> Vec<Vec<f32>> {
        let n = input[0].1.len();
        let mut at = 0;
        while at < n {
            let len = call.min(n - at);
            self.call(input, at, len);
            at += len;
        }
        std::mem::take(&mut self.out)
    }
}

impl Drop for Master {
    fn drop(&mut self) {
        unsafe { (self.desc.cleanup.unwrap())(self.h) };
    }
}

/// The Master's outputs for `input` with these settings, in calls of `call`.
fn render(settings: &str, input: &[(usize, &[f32])], call: usize) -> Vec<Vec<f32>> {
    render_on(SEVEN_ONE, settings, input, call)
}

fn render_on(positions: &str, settings: &str, input: &[(usize, &[f32])], call: usize) -> Vec<Vec<f32>> {
    configure_on(1, positions, settings);
    Master::new(1).play(input, call)
}

/// LR4's allpass at `fc` (the sum of its low- and high-pass), derived here
/// from the analog prototype (s² - √2 s + 1) / (s² + √2 s + 1) by the bilinear
/// transform prewarped at fc, in direct form I.
fn allpass(fc: f64, x: &[f64]) -> Vec<f64> {
    let k = (PI * fc / RATE as f64).tan();
    let d = 1.0 + SQRT_2 * k + k * k;
    let (a1, a2) = (2.0 * (k * k - 1.0) / d, (1.0 - SQRT_2 * k + k * k) / d);
    let (b0, b1, b2) = (a2, a1, 1.0);
    let mut y = vec![0.0; x.len()];
    for n in 0..x.len() {
        let at = |v: &[f64], j: usize| if n >= j { v[n - j] } else { 0.0 };
        y[n] = b0 * x[n] + b1 * at(x, 1) + b2 * at(x, 2) - a1 * at(&y, 1) - a2 * at(&y, 2);
    }
    y
}

fn delta(n: usize) -> Vec<f64> {
    let mut d = vec![0.0; n];
    d[0] = 1.0;
    d
}

/// The largest difference and where.
fn worst(a: &[f64], b: &[f64]) -> (f64, usize) {
    a.iter().zip(b).enumerate().map(|(k, (x, y))| ((x - y).abs(), k)).fold((0.0, 0), |m, v| if v.0 > m.0 { v } else { m })
}

fn impulse(n: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; n];
    x[0] = 0.5;
    x
}

/// Noise with plenty of bass: white noise plus a slow random walk.
fn noise(n: usize) -> Vec<f32> {
    let mut walk = 0.0f32;
    (0..n as u32)
        .map(|k| {
            let r = (k.wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 - 0.5;
            walk = 0.995 * walk + 0.05 * r;
            0.1 * r + walk
        })
        .collect()
}

fn a_small_speaker_and_its_sub_sum_flat() {
    let n = RATE as usize;
    let x = impulse(n);
    let out = render("mode = passthrough\ncrossover = FL:80\n", &[(FL, &x)], 1024);
    let sum: Vec<f64> = (0..n).map(|k| (out[FL][k] + out[LFE][k]) as f64 / 0.5).collect();
    let (e, k) = worst(&sum, &allpass(80.0, &delta(n)));
    assert!(e < 1e-5, "FL + LFE differ from the allpass by {e} at sample {k}");
    let dc: f64 = out[FL].iter().map(|&v| v as f64).sum();
    assert!(dc.abs() < 1e-5, "FL is high-passed: its DC gain is {dc}");
}

/// The brief said the bus "lags" FL's high part; with the sub farther it
/// leads it at the outputs, and both line up at the listener: what is checked.
fn the_bass_arrives_with_the_subs_timing() {
    let n = RATE as usize;
    let x = impulse(n);
    let ap = allpass(80.0, &delta(n));
    // round(1 m / 343 m/s x 48 kHz) = 140 samples, and the nearer speaker at 2/3.
    let (d, g) = (140, 2.0 / 3.0);
    // The sub farther than FL: FL plays late; at the listener they line up.
    let out = render("mode = speakers\nvirtual = none\ncrossover = FL:80\ndistances = FL:2, LFE:3\n", &[(FL, &x)], 1024);
    assert!(out[FL][..d].iter().all(|&v| v == 0.0) && out[FL][d] != 0.0, "FL is {d} samples late");
    assert!(out[LFE][0] != 0.0, "the sub's bass is not delayed");
    let sum: Vec<f64> = (0..n - d).map(|k| (out[FL][k + d] as f64 / g + out[LFE][k] as f64) / 0.5).collect();
    let (e, k) = worst(&sum, &ap[..n - d]);
    assert!(e < 1e-5, "sub farther: off the allpass by {e} at sample {k}");
    // The sub nearer than FL: the bass plays late, at the sub's level.
    let out = render("mode = speakers\nvirtual = none\ncrossover = FL:80\ndistances = FL:3, LFE:2\n", &[(FL, &x)], 1024);
    assert!(out[LFE][..d].iter().all(|&v| v == 0.0) && out[LFE][d] != 0.0, "the sub's bass is {d} samples late");
    let sum: Vec<f64> = (0..n - d).map(|k| (out[FL][k] as f64 + out[LFE][k + d] as f64 / g) / 0.5).collect();
    let (e, k) = worst(&sum, &ap[..n - d]);
    assert!(e < 1e-5, "sub nearer: off the allpass by {e} at sample {k}");
}

fn the_stage_is_exact_in_any_call_size() {
    let x = noise(20000);
    let settings = "mode = speakers\nvirtual = none\ncrossover = FL:80, FR:80, SL:100\ndistances = FL:2, LFE:3, SL:2.5\n";
    let reference = render(settings, &[(FL, &x), (SL, &x)], 1024);
    for call in [1, 63, 64, 1000, 8192] {
        let out = render(settings, &[(FL, &x), (SL, &x)], call);
        for o in 0..N_POS {
            assert!(out[o] == reference[o], "calls of {call}: output {o} differs");
        }
    }
}

/// A changed crossover is a new design: the old set plays alone until the
/// new one (its stage settled, if it has one) fades in over 20 ms, as if it
/// had always run; to and from a design without a stage too (Review Focus 5).
fn a_crossover_change_crossfades() {
    for (from, to) in [("crossover = FL:80\n", "crossover = FL:120\n"), ("crossover = FL:80\n", ""), ("", "crossover = FL:80\n")] {
        crossfade_case(&format!("mode = passthrough\n{from}"), &format!("mode = passthrough\n{to}"));
    }
}

fn crossfade_case(from: &str, to: &str) {
    let n = RATE as usize;
    let x = noise(n);
    let input = [(FL, &x[..])];
    let a = render(from, &input, 256);
    let b = render(to, &input, 256);
    // From one to the other a quarter of the way in.
    configure(1, from);
    let mut m = Master::new(1);
    let mut switch = None;
    let mut at = 0;
    while at < n {
        if at >= n / 4 && m.ports[SERIAL][0] != 2.0 {
            configure(2, to);
            m.ports[SERIAL][0] = 2.0;
        }
        let len = 256.min(n - at);
        if m.call(&input, at, len) == 2.0 && switch.is_none() {
            switch = Some(at);
        }
        at += len;
        if at >= n / 4 && switch.is_none() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let c = std::mem::take(&mut m.out);
    let s0 = switch.unwrap_or_else(|| panic!("{to:?} never applied"));
    assert!(s0 + 8 * 960 < n, "the switch came too late to check ({s0})");
    for o in [FL, LFE] {
        if a[o] == b[o] {
            continue; // nothing to tell apart (LFE without a stage on either side)
        }
        // The old design alone, sample for sample, until the new one fades in.
        let fade = (s0..n).find(|&k| c[o][k] != a[o][k]).unwrap_or(n);
        assert!(fade < n - 2 * 960, "{from:?} -> {to:?}, output {o}: no crossfade after the switch at {s0}");
        // Then the 20 ms crossfade to the new design, as if it had always run.
        let step = 1.0 / 960.0f32;
        for k in fade - 1..n {
            let w = ((k + 1 - fade) as f32 * step).min(1.0) as f64;
            let want = w * b[o][k] as f64 + (1.0 - w) * a[o][k] as f64;
            let e = (c[o][k] as f64 - want).abs();
            assert!(e < 1e-5, "{from:?} -> {to:?}, output {o} at sample {k} ({} after the switch, fading from {fade}): {} against {want}", k - s0, c[o][k]);
        }
    }
}

fn a_shared_source_stays_flat_in_mixed_layouts() {
    let n = RATE as usize;
    let x = impulse(n);
    // FLW (60°) pans between FL (30°, full range) and SL (90°, small).
    let plain = render("mode = passthrough\n", &[(FLW, &x)], 1024);
    let (g_fl, g_sl) = (plain[FL][0] as f64 / 0.5, plain[SL][0] as f64 / 0.5);
    assert!(g_fl > 0.1 && g_sl > 0.1, "FLW pans between FL and SL: {g_fl} {g_sl}");
    let out = render("mode = passthrough\ncrossover = SL:80\n", &[(FLW, &x)], 1024);
    let sum: Vec<f64> = (0..n).map(|k| (out[FL][k] + out[SL][k] + out[LFE][k]) as f64 / 0.5 / (g_fl + g_sl)).collect();
    let (e, k) = worst(&sum, &allpass(80.0, &delta(n)));
    assert!(e < 1e-5, "FL + SL + LFE differ from the allpass by {e} at sample {k}");
}

/// The bass speakers' own limiter (user, 2026-12-10): five inputs' bass in
/// phase overloads the sub; only the sub is turned down. At an eighth of the
/// level nothing limits, and everything here scales exactly by powers of two.
fn a_bass_overload_turns_only_the_bass_down() {
    let n = RATE as usize / 2;
    let sine: Vec<f32> = (0..n).map(|k| 0.9 * (2.0 * PI * 40.0 * k as f64 / RATE as f64).sin() as f32).collect();
    let low: Vec<f32> = sine.iter().map(|&v| v * 0.125).collect();
    let mains = [FL, 1, 2, SL, 5];
    let settings = "mode = passthrough\ncrossover = FL:80, FR:80, FC:80, SL:80, SR:80, RL:80, RR:80\n";
    let full = render(settings, &mains.map(|o| (o, &sine[..])), 1024);
    let quiet = render(settings, &mains.map(|o| (o, &low[..])), 1024);
    let thr = 10f32.powf(-0.5 / 20.0);
    let peak = full[LFE].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(peak <= thr * (1.0 + 1e-6) && peak > 0.9 * thr, "the sub's peak is {peak} (threshold {thr})");
    let quiet_peak = quiet[LFE].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(quiet_peak < thr, "at an eighth nothing limits ({quiet_peak})");
    for o in mains {
        let k = (0..n).find(|&k| full[o][k] != 8.0 * quiet[o][k]);
        assert!(k.is_none(), "output {o} was turned down at sample {k:?}: {} against {}", full[o][k.unwrap()], 8.0 * quiet[o][k.unwrap()]);
    }
}

/// Without a sub the full-range speakers carry the bus and every speaker
/// shares one limiter (user, 2026-12-10): an overload turns all of them down
/// by the same gain, the small ones too, so the image stays put.
fn without_a_sub_every_speaker_shares_one_limiter() {
    let n = RATE as usize / 2;
    let sine: Vec<f32> = (0..n).map(|k| 0.9 * (2.0 * PI * 40.0 * k as f64 / RATE as f64).sin() as f32).collect();
    let low: Vec<f32> = sine.iter().map(|&v| v * 0.125).collect();
    let speakers = [FL, 1, 2, SL, 5];
    let settings = "mode = passthrough\ncrossover = SL:80, SR:80\n";
    let full = render_on("FL,FR,FC,SL,SR", settings, &speakers.map(|o| (o, &sine[..])), 1024);
    let quiet = render_on("FL,FR,FC,SL,SR", settings, &speakers.map(|o| (o, &low[..])), 1024);
    let thr = 10f32.powf(-0.5 / 20.0);
    let peak = full.iter().flatten().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(peak <= thr * (1.0 + 1e-6) && peak > 0.9 * thr, "the peak is {peak} (threshold {thr})");
    // Where both carry signal, FL's gain (the bus's speaker) is SL's (a small one).
    let mut seen = 0;
    for k in 0..n {
        let (a, b) = (8.0 * quiet[FL][k] as f64, 8.0 * quiet[SL][k] as f64);
        if a.abs() > 1e-3 && b.abs() > 1e-3 {
            let (ga, gb) = (full[FL][k] as f64 / a, full[SL][k] as f64 / b);
            assert!((ga - gb).abs() < 1e-5, "sample {k}: FL's gain {ga}, SL's {gb}");
            seen += (ga < 0.99) as usize;
        }
    }
    assert!(seen > 100, "the limiter turned both down ({seen} samples)");
}

/// The bass bus counts nothing in the beds' headroom (user, 2026-12-10): with
/// the LFE channel playing along, the outputs are the ones without headroom.
fn the_bus_turns_no_speaker_down() {
    let x = noise(20000);
    let input: Vec<(usize, &[f32])> = [FL, 1, 2, LFE, SL, 5, 9, 10].iter().map(|&o| (o, &x[..])).collect();
    let small = "mode = passthrough\ncrossover = FL:80, FR:80, FC:80, SL:80, SR:80, RL:80, RR:80\n";
    let with = render(small, &input, 1024);
    let without = render(&format!("{small}[global]\ntest_no_headroom = 1\n"), &input, 1024);
    for o in 0..N_POS {
        let k = (0..x.len()).find(|&k| with[o][k] != without[o][k]);
        assert!(k.is_none(), "output {o} turned down at sample {k:?}");
    }
}

/// Finite inputs whose sum overflows to inf in the mix poison a recursive
/// filter for good: the stage resets it and counts it in the status.
fn an_overflow_in_the_stage_is_reset_and_counted() {
    let n = RATE as usize / 2;
    let mut x: Vec<f32> = noise(n).iter().map(|v| 0.05 * v).collect();
    x[..64].fill(3e38);
    // FLC (22.5°) pans mostly onto FL: FL's mix overflows, and so does the bus.
    configure(1, "mode = passthrough\ncrossover = FL:80\n");
    let mut m = Master::new(1);
    let mut at = 0;
    while at < n {
        m.call(&[(FL, &x), (6, &x)], at, 1024.min(n - at));
        at += 1024;
    }
    for (o, v) in m.out.iter().enumerate() {
        assert!(v.iter().all(|s| s.is_finite()), "output {o} is not finite at sample {:?}", v.iter().position(|s| !s.is_finite()));
    }
    let status = dir().join("spatial-audio").join("master.status");
    let t = Instant::now();
    loop {
        let text = std::fs::read_to_string(&status).unwrap_or_default();
        if text.lines().any(|l| l.starts_with("nonfinite_replaced=")) {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(10), "no count in the status:\n{text}");
        m.call(&[(FL, &x), (6, &x)], n - 64, 64);
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// No crossover: the outputs are what they were before bass management (the
/// side-by-side comparison with v3.0.1's build is the gate's, Task 9).
fn nothing_set_is_bit_identical() {
    let x = noise(20000);
    for settings in ["mode = passthrough\n", "mode = speakers\nvirtual = none\ndistances = FL:2, LFE:3\n"] {
        let out = render(settings, &[(FL, &x)], 1000);
        let (late, g) = if settings.contains("distances") { (140, 2.0f64 / 3.0) } else { (0, 1.0) };
        let want: Vec<f32> = (0..x.len()).map(|k| if k < late { 0.0 } else { (x[k - late] as f64 * (g as f32) as f64) as f32 }).collect();
        assert!(out[FL] == want, "{settings:?}: FL is not the input as it was");
        assert!(out.iter().enumerate().all(|(o, v)| o == FL || v.iter().all(|&s| s == 0.0)), "{settings:?}: another output plays");
    }
}

#[test]
fn bass_management() {
    let d = dir();
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", d.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", d.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &d);
        std::env::set_var("SPATIAL_AUDIO_CACHE", d.join("cache"));
    }
    nothing_set_is_bit_identical();
    a_small_speaker_and_its_sub_sum_flat();
    the_bass_arrives_with_the_subs_timing();
    a_shared_source_stays_flat_in_mixed_layouts();
    the_stage_is_exact_in_any_call_size();
    a_crossover_change_crossfades();
    a_bass_overload_turns_only_the_bass_down();
    without_a_sub_every_speaker_shares_one_limiter();
    the_bus_turns_no_speaker_down();
    an_overflow_in_the_stage_is_reset_and_counted();
    let _ = std::fs::remove_dir_all(&d);
}
