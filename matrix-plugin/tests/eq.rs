//! Per-speaker EQ through the plugin's C interface (v3 item 9). The EQ runs
//! last before the headroom and the limiters, once per plugin, so with the
//! headroom off and quiet signals every case checks one rule: the output with
//! EQ is the curve applied to the same run's output without it. One test:
//! the configuration files are process-wide.

use std::f64::consts::PI;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use master_ambisonics::{ffi, ladspa_descriptor};

const N_POS: usize = 35;
const RATE: u32 = 48000;
const FL: usize = 0;
const FR: usize = 1;
const LFE: usize = 3;
const SL: usize = 4;
const SERIAL: usize = 2 * N_POS;
const APPLIED: usize = 2 * N_POS + 1;
const MAX_CALL: usize = 8192;
const NAMES: [&str; 8] = ["FL", "FR", "FC", "LFE", "SL", "SR", "RL", "RR"];

fn dir() -> PathBuf {
    std::env::temp_dir().join(format!("spatial-audio-eq-{}", std::process::id()))
}

/// The curve files of device "d" (`eq/d/<type>/<NAME>.txt` beside settings.ini).
fn curves(kind: &str, files: &[(&str, &str)]) {
    let base = dir().join("eq").join("d");
    let _ = std::fs::remove_dir_all(&base);
    for (name, text) in files {
        let p = base.join(kind).join(format!("{name}.txt"));
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
}

/// Settings first, then the serial; the headroom off (the EQ is checked alone).
fn configure(serial: u32, positions: &str, settings: &str) {
    let d = dir();
    std::fs::write(d.join("settings.ini"), format!("[global]\ntest_no_headroom = 1\n[device \"d\"]\n{settings}")).unwrap();
    std::fs::write(d.join("active"), format!("[spatial-audio-active]\nserial={serial}\ndevice=d\npositions={positions}\ntype=speakers\n")).unwrap();
}

struct Master {
    desc: &'static ffi::Descriptor,
    h: ffi::Handle,
    ports: Vec<Vec<f32>>,
    out: Vec<Vec<f32>>,
}

impl Master {
    /// Instantiated and activated only: it plays from its very first call.
    fn start(serial: u32) -> Master {
        let desc = unsafe { &*ladspa_descriptor(0) };
        let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; MAX_CALL]).collect();
        let h = unsafe { (desc.instantiate.unwrap())(desc, RATE as _) };
        assert!(!h.is_null());
        ports[SERIAL][0] = serial as f32;
        for (p, buf) in ports.iter_mut().enumerate() {
            unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
        }
        unsafe { (desc.activate.unwrap())(h) };
        Master { desc, h, ports, out: vec![Vec::new(); N_POS] }
    }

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
        // Applied, its status written, and past any stand-in (a GraphicEQ
        // being built, the panning while the HRTF tables are built).
        while m.ports[APPLIED][0] != serial as f32 || !status().contains(&format!("serial={serial}\n")) || status().contains("being built") || status().contains("while the HRTF tables are built") {
            unsafe { (m.desc.run.unwrap())(m.h, 64) };
            assert!(t.elapsed() < Duration::from_secs(120), "serial {serial} never applied:\n{}", status());
            std::thread::sleep(Duration::from_millis(2));
        }
        for _ in 0..RATE as usize / 1024 {
            unsafe { (m.desc.run.unwrap())(m.h, 1024) };
        }
        m
    }

    fn call(&mut self, input: &[(usize, &[f32])], at: usize, len: usize) {
        for &(p, x) in input {
            self.ports[p][..len].copy_from_slice(&x[at..at + len]);
        }
        unsafe { (self.desc.run.unwrap())(self.h, len as _) };
        for (o, v) in self.out.iter_mut().enumerate() {
            v.extend_from_slice(&self.ports[N_POS + o][..len]);
        }
    }

    /// Plays `input` in calls of `call`; at `switch` (a sample count, a
    /// multiple of `call`) `change` writes the new configuration, then after
    /// one more call the test waits, making no calls, until the worker has
    /// published the new serial: the switch falls on the same call in every run.
    fn play(mut self, input: &[(usize, &[f32])], call: usize, switch: Option<(usize, &dyn Fn())>) -> Vec<Vec<f32>> {
        let n = input[0].1.len();
        let mut at = 0;
        while at < n {
            let len = call.min(n - at);
            if let Some((s, change)) = switch
                && at == s
            {
                change();
                self.ports[SERIAL][0] = 2.0;
                self.call(input, at, len);
                at += len;
                let t = Instant::now();
                while !status().contains("serial=2\n") {
                    assert!(t.elapsed() < Duration::from_secs(60), "serial 2 never built");
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(300));
                continue;
            }
            self.call(input, at, len);
            at += len;
        }
        std::mem::take(&mut self.out)
    }
}

impl Master {
    /// A pause: filter-graph activates an instance that has run again
    /// (`impl_reset`): its signal starts over.
    fn pause(&mut self) {
        unsafe { (self.desc.activate.unwrap())(self.h) };
    }

    /// Plays `input` in the given call sizes; at call index `edit.0` the
    /// change is written and the serial set, that call made, then the test
    /// waits for the worker. Returns the outputs and, per edit, where its
    /// first chunk starts.
    fn play_calls(mut self, input: &[(usize, &[f32])], calls: &[usize], edits: &[(usize, u32, &dyn Fn())]) -> (Vec<Vec<f32>>, Vec<usize>) {
        let (mut at, mut firsts) = (0, Vec::new());
        for (i, &len) in calls.iter().enumerate() {
            if let Some(&(_, serial, change)) = edits.iter().find(|e| e.0 == i) {
                change();
                self.ports[SERIAL][0] = serial as f32;
                self.call(input, at, len);
                at += len;
                firsts.push(at);
                let t = Instant::now();
                while !status().contains(&format!("serial={serial}\n")) {
                    assert!(t.elapsed() < Duration::from_secs(60), "serial {serial} never built");
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(300));
                continue;
            }
            self.call(input, at, len);
            at += len;
        }
        (std::mem::take(&mut self.out), firsts)
    }

    /// As `play`, with several edits: at each (sample, serial, change) the
    /// change is written and the serial set, one call made, then the test
    /// waits, making no calls, until the worker has published that serial;
    /// the instance takes it at the next call (the edit's first chunk).
    fn play_edits(mut self, input: &[(usize, &[f32])], call: usize, edits: &[(usize, u32, &dyn Fn())]) -> Vec<Vec<f32>> {
        let n = input[0].1.len();
        let mut at = 0;
        while at < n {
            let len = call.min(n - at);
            if let Some(&(_, serial, change)) = edits.iter().find(|e| e.0 == at) {
                change();
                self.ports[SERIAL][0] = serial as f32;
                self.call(input, at, len);
                at += len;
                let t = Instant::now();
                while !status().contains(&format!("serial={serial}\n")) {
                    assert!(t.elapsed() < Duration::from_secs(60), "serial {serial} never built");
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(300));
                continue;
            }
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

fn status() -> String {
    std::fs::read_to_string(dir().join("spatial-audio").join("master.status")).unwrap_or_default()
}

/// The Master's outputs for `input` with these settings and curves.
fn render(positions: &str, settings: &str, input: &[(usize, &[f32])], call: usize) -> Vec<Vec<f32>> {
    configure(1, positions, settings);
    Master::new(1).play(input, call, None)
}

/// RBJ's peaking filter (the cookbook), independent of the plugin's code.
fn peaking(fc: f64, gain_db: f64, q: f64) -> [f64; 5] {
    let w0 = 2.0 * PI * fc / RATE as f64;
    let (sn, cs) = w0.sin_cos();
    let (a, alpha) = (10f64.powf(gain_db / 40.0), sn / (2.0 * q));
    let a0 = 1.0 + alpha / a;
    [(1.0 + alpha * a) / a0, -2.0 * cs / a0, (1.0 - alpha * a) / a0, -2.0 * cs / a0, (1.0 - alpha / a) / a0]
}

fn apply(chain: &[[f64; 5]], x: &[f32]) -> Vec<f64> {
    let mut z = vec![[0.0f64; 2]; chain.len()];
    x.iter()
        .map(|&v| {
            let mut v = v as f64;
            for (c, z) in chain.iter().zip(z.iter_mut()) {
                let y = c[0] * v + z[0];
                z[0] = c[1] * v - c[3] * y + z[1];
                z[1] = c[2] * v - c[4] * y;
                v = y;
            }
            v
        })
        .collect()
}

fn worst(got: &[f32], want: &[f64]) -> (f64, usize) {
    got.iter().zip(want).enumerate().map(|(k, (&g, &w))| ((g as f64 - w).abs(), k)).fold((0.0, 0), |m, v| if v.0 > m.0 { v } else { m })
}

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut walk = 0.0f32;
    (0..n as u32)
        .map(|k| {
            let r = ((k ^ seed).wrapping_mul(2654435761) >> 8) as f32 / 16777216.0 - 0.5;
            walk = 0.995 * walk + 0.05 * r;
            0.05 * r + 0.3 * walk
        })
        .collect()
}

const PK_FL: &str = "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1.0\nFilter 2: ON PK Fc 80 Hz Gain -4 dB Q 2.0\n";
const PK_SL: &str = "Preamp: -3 dB\nFilter 1: ON PK Fc 300 Hz Gain 4 dB Q 0.7\n";

fn a_parametric_curve_per_channel_plays() {
    let x = noise(24000, 1);
    let input = [(FL, &x[..]), (SL, &x[..]), (FR, &x[..])];
    let plain = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\n", &input, 1024);
    curves("parametric", &[("FL", PK_FL), ("SL", PK_SL)]);
    let eq = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\n", &input, 1024);
    for (o, chain) in [(FL, vec![peaking(1000.0, 6.0, 1.0), peaking(80.0, -4.0, 2.0)]), (SL, vec![peaking(300.0, 4.0, 0.7)])] {
        let (e, k) = worst(&eq[o], &apply(&chain, &plain[o]));
        assert!(e < 1e-5, "output {o}: off by {e} at sample {k}");
    }
    assert!(eq[FR] == plain[FR], "a channel without a curve plays as before");
    assert!(status().contains("eq=parametric"), "the status:\n{}", status());
}

fn the_all_channels_toggle_plays_one_curve_everywhere() {
    let x = noise(12000, 2);
    let input: Vec<(usize, &[f32])> = [FL, FR, LFE, SL].iter().map(|&o| (o, &x[..])).collect();
    let plain = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\n", &input, 1024);
    curves("parametric", &[("all", PK_SL), ("FL", PK_FL)]);
    let eq = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\neq_all = on\n", &input, 1024);
    for o in [FL, FR, LFE, SL] {
        let (e, k) = worst(&eq[o], &apply(&[peaking(300.0, 4.0, 0.7)], &plain[o]));
        assert!(e < 1e-5, "{}: off by {e} at sample {k}", NAMES[o]);
    }
}

/// With bass management each channel's curve runs on its whole output: the
/// sub's on the bass bus it plays, a small speaker's on its high-passed share.
fn the_eq_runs_on_bass_managements_output() {
    let x = noise(24000, 4);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let xo = "mode = passthrough\ncrossover = FL:80, FR:80, FC:80, SL:80, SR:80, RL:80, RR:80\n";
    let plain = render("FL,FR,FC,LFE,SL,SR,RL,RR", xo, &input, 1024);
    curves("parametric", &[("LFE", "Filter 1: ON PK Fc 60 Hz Gain -6 dB Q 1.0\n"), ("FL", PK_FL)]);
    let eq = render("FL,FR,FC,LFE,SL,SR,RL,RR", &format!("{xo}eq = parametric\n"), &input, 1024);
    let sub = [peaking(60.0, -6.0, 1.0)];
    assert!(worst(&plain[LFE], &apply(&sub, &plain[LFE])).0 > 1e-3, "the bus carries what the sub's curve changes");
    for (o, chain) in [(FL, vec![peaking(1000.0, 6.0, 1.0), peaking(80.0, -4.0, 2.0)]), (LFE, sub.to_vec())] {
        let (e, k) = worst(&eq[o], &apply(&chain, &plain[o]));
        assert!(e < 1e-5, "{}: off by {e} at sample {k}", NAMES[o]);
    }
    assert!(eq[SL] == plain[SL], "a channel without a curve plays as before");
    assert!(status().contains("bass=") && status().contains("eq=parametric"), "the status:\n{}", status());
}

/// What cannot play is flat, and the status says why: a GraphicEQ line in a
/// ParametricEQ curve; a filter at or above half the rate, dropped at that
/// rate only.
fn a_curve_that_cannot_play_is_flat_with_a_warning() {
    let x = noise(12000, 5);
    let input = [(FL, &x[..]), (FR, &x[..])];
    let plain = render("FL,FR", "mode = passthrough\n", &input, 1024);
    curves("parametric", &[("FL", "GraphicEQ: 20 3; 20000 3\n"), ("FR", "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1.0\nFilter 2: ON PK Fc 30000 Hz Gain 6 dB Q 1.0\n")]);
    let eq = render("FL,FR", "mode = passthrough\neq = parametric\n", &input, 1024);
    assert!(eq[FL] == plain[FL], "nothing in FL's curve plays: flat");
    let st = status();
    assert!(st.contains("eq=parametric FR\n") && st.contains("eq FL: nothing in it plays"), "{st}");
    assert!(st.contains("eq FR: the filter at 30000 Hz is at or above half the rate (48000 Hz): dropped"), "{st}");
    let (e, k) = worst(&eq[FR], &apply(&[peaking(1000.0, 6.0, 1.0)], &plain[FR]));
    assert!(e < 1e-5, "FR's 1 kHz filter plays: off by {e} at sample {k}");
    // At 96 kHz the 30 kHz filter plays (the status written at instantiate).
    let desc = unsafe { &*ladspa_descriptor(0) };
    let h = unsafe { (desc.instantiate.unwrap())(desc, 96000) };
    assert!(!h.is_null());
    let st = status();
    unsafe { (desc.cleanup.unwrap())(h) };
    assert!(st.contains("eq=parametric FR\n") && !st.contains("dropped"), "at 96 kHz:\n{st}");
}

fn headphones_ears_get_their_own_curve() {
    // HRTF tables: optimised builds only (unoptimised they take minutes), as no_alloc.rs.
    if cfg!(debug_assertions) || !std::path::Path::new("/usr/share/libmysofa/default.sofa").exists() {
        return;
    }
    let x = noise(24000, 3);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let plain = render("FL,FR", "mode = headphones\n", &input, 1024);
    assert!(!status().contains("while the HRTF tables are built"), "rendered on the HRTF design:\n{}", status());
    curves("parametric", &[("FL", PK_FL), ("FR", PK_SL)]);
    let eq = render("FL,FR", "mode = headphones\neq = parametric\n", &input, 1024);
    assert!(!status().contains("while the HRTF tables are built"), "rendered on the HRTF design:\n{}", status());
    let (e, k) = worst(&eq[FL], &apply(&[peaking(1000.0, 6.0, 1.0), peaking(80.0, -4.0, 2.0)], &plain[FL]));
    assert!(e < 1e-5, "the left ear: off by {e} at sample {k}");
    let (e, k) = worst(&eq[FR], &apply(&[peaking(300.0, 4.0, 0.7)], &plain[FR]));
    assert!(e < 1e-5, "the right ear: off by {e} at sample {k}");
}

/// AutoEQ-like: a bass shelf and a presence dip at AutoEQ's frequencies.
fn graphic_line() -> (String, Vec<(f64, f64)>) {
    let pts: Vec<(f64, f64)> = (0..127)
        .map(|k| {
            let f = (20.0 * 1.0563f64.powi(k)).round();
            let g = 5.0 / (1.0 + (f / 90.0).powi(2)) - 3.5 * (-((f / 3000.0).ln() / 0.35).powi(2)).exp();
            (f, (g * 10.0).round() / 10.0)
        })
        .collect();
    (format!("GraphicEQ: {}\n", pts.iter().map(|(f, g)| format!("{f} {g}")).collect::<Vec<_>>().join("; ")), pts)
}

fn interpolate(p: &[(f64, f64)], f: f64) -> f64 {
    if f <= p[0].0 {
        return p[0].1;
    }
    let i = p.iter().position(|q| q.0 > f).unwrap_or(p.len());
    if i == p.len() {
        return p[p.len() - 1].1;
    }
    let (a, b) = (p[i - 1], p[i]);
    a.1 + (f / a.0).ln() / (b.0 / a.0).ln() * (b.1 - a.1)
}

fn a_graphic_curve_plays_within_0_1_db() {
    let (line, pts) = graphic_line();
    curves("graphic", &[("FL", &line)]);
    let mut x = vec![0.0f32; RATE as usize];
    x[0] = 0.5;
    let out = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n", &[(FL, &x)], 1024);
    let h: Vec<f64> = out[FL].iter().map(|&v| v as f64 / 0.5).collect();
    assert!(h[0].abs() > 0.1, "the EQ adds no latency: the response starts at sample 0 ({})", h[0]);
    for f in [25.0, 60.0, 200.0, 1000.0, 3000.0, 12000.0] {
        let w = 2.0 * PI * f / RATE as f64;
        let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(re, im), (k, &v)| (re + v * (w * k as f64).cos(), im - v * (w * k as f64).sin()));
        let got = 10.0 * (re * re + im * im).log10();
        assert!((got - interpolate(&pts, f)).abs() < 0.1, "{f} Hz: {got} dB against {}", interpolate(&pts, f));
    }
}

fn a_design_change_keeps_the_eq() {
    let x = noise(48000, 4);
    let input = [(FL, &x[..])];
    let before = "mode = speakers\nvirtual = none\n";
    let after = "mode = speakers\nvirtual = none\ndistances = FL:2, FR:3\n";
    configure(1, "FL,FR,FC,LFE,SL,SR,RL,RR", before);
    let plain = Master::new(1).play(&input, 512, Some((12288, &|| configure(2, "FL,FR,FC,LFE,SL,SR,RL,RR", after))));
    curves("parametric", &[("FL", PK_FL)]);
    let eq_on = |s: &str| format!("{s}eq = parametric\n");
    configure(1, "FL,FR,FC,LFE,SL,SR,RL,RR", &eq_on(before));
    let eq = Master::new(1).play(&input, 512, Some((12288, &|| configure(2, "FL,FR,FC,LFE,SL,SR,RL,RR", &eq_on(after)))));
    let (e, k) = worst(&eq[FL], &apply(&[peaking(1000.0, 6.0, 1.0), peaking(80.0, -4.0, 2.0)], &plain[FL]));
    assert!(e < 1e-5, "the EQ runs on through the design's crossfade: off by {e} at sample {k}");
}

fn an_eq_edit_crossfades_old_to_new() {
    let x = noise(48000, 5);
    let input = [(FL, &x[..])];
    let plain = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\n", &input, 512);
    curves("parametric", &[("FL", PK_FL)]);
    configure(1, "FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\n");
    let edit = || {
        curves("parametric", &[("FL", PK_SL)]);
        configure(2, "FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\n");
    };
    let out = Master::new(1).play(&input, 512, Some((12288, &edit)));
    let old = apply(&[peaking(1000.0, 6.0, 1.0), peaking(80.0, -4.0, 2.0)], &plain[FL]);
    let new = apply(&[peaking(300.0, 4.0, 0.7)], &plain[FL]);
    // Where the fade starts: the first sample visibly off the old EQ is at or
    // after it (a weight of 1/960 can hide a small difference), so the start
    // is the one, of the 64 samples up to there, that explains the output.
    let seen = (12288..x.len()).find(|&k| (out[FL][k] as f64 - old[k]).abs() > 1e-5).expect("the new EQ fades in");
    assert!(seen < x.len() - 2000, "fades in after the switch at 12288 (seen from {seen})");
    let blend = |fade: usize, k: usize| {
        let w = if k + 1 < fade { 0.0 } else { (((k + 1 - fade) as f32) / 960.0).min(1.0) as f64 };
        (1.0 - w) * old[k] + w * new[k]
    };
    let err = |fade: usize| (0..x.len()).map(|k| (out[FL][k] as f64 - blend(fade, k)).abs()).fold(0.0, f64::max);
    let fade = (seen - 64..=seen).min_by(|&a, &b| err(a).total_cmp(&err(b))).unwrap();
    for k in 0..x.len() {
        let want = blend(fade, k);
        assert!((out[FL][k] as f64 - want).abs() < 1e-5, "sample {k} (fading from {fade}): {} against {want}", out[FL][k]);
    }
    assert!(fade > 12288 + 512, "the new EQ became ready before it faded in (from {fade})");
}

fn exact_in_any_call_size() {
    let x = noise(20000, 6);
    let (line, _) = graphic_line();
    curves("graphic", &[("FL", &line), ("SL", &line)]);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let reference = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n", &input, 1024);
    // A convolution is exact in any call size, but its rounding follows the
    // engine's block sizes (as the design filters'): equal to rounding.
    for call in [1, 63, 64, 1000, 8192] {
        let out = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n", &input, call);
        for o in [FL, SL] {
            let r: Vec<f64> = reference[o].iter().map(|&v| v as f64).collect();
            let (e, k) = worst(&out[o], &r);
            assert!(e < 1e-6, "GraphicEQ, calls of {call}, output {o}: off by {e} at sample {k}");
        }
    }
    curves("parametric", &[("FL", PK_FL), ("SL", PK_SL)]);
    let reference = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\n", &input, 1024);
    for call in [1, 63, 1000] {
        let out = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = parametric\n", &input, call);
        assert!(out[FL] == reference[FL] && out[SL] == reference[SL], "ParametricEQ, calls of {call}");
    }
}

/// A curve this process designed: a new instance has it from its first sample.
fn a_new_instance_has_a_cached_graphic_eq_from_its_first_sample() {
    let (line, _) = graphic_line();
    curves("graphic", &[("FL", &line)]);
    let x = noise(8192, 8);
    let input = [(FL, &x[..])];
    let warm = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n", &input, 1024);
    configure(1, "FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n");
    let m = Master::start(1);
    assert!(status().contains("eq=graphic FL") && !status().contains("being built"), "at instantiate:\n{}", status());
    let out = m.play(&input, 1024, None);
    let r: Vec<f64> = warm[FL].iter().map(|&v| v as f64).collect();
    let (e, k) = worst(&out[FL], &r);
    assert!(e < 1e-6, "from the first sample: off by {e} at sample {k}");
}

/// A curve not designed yet: a new instance plays flat while the worker
/// builds it (never on PipeWire's main thread), then fades it in; the other
/// allowed rates are prebuilt onto the disk.
fn a_new_graphic_eq_plays_flat_then_fades_in() {
    let line = "GraphicEQ: 20 2; 150 2; 400 -3; 2500 -3; 6000 4; 20000 4\n";
    curves("graphic", &[("FL", line)]);
    let x = noise(RATE as usize * 4, 9);
    let input = [(FL, &x[..])];
    configure(1, "FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n");
    std::fs::write(dir().join("active"), "[spatial-audio-active]\nserial=1\ndevice=d\npositions=FL,FR,FC,LFE,SL,SR,RL,RR\ntype=speakers\nallowed_rates=48000,96000\n").unwrap();
    let mut m = Master::start(1);
    assert!(status().contains("being built"), "at instantiate:\n{}", status());
    // Calls paced while the worker builds it (played faster than real time,
    // the signal would end first).
    let mut at = 0;
    while at < x.len() {
        let len = 1024.min(x.len() - at);
        m.call(&input, at, len);
        at += len;
        if status().contains("being built") {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    let out = std::mem::take(&mut m.out);
    drop(m);
    // Flat until the worker's EQ is exact (at least its FIR's length: an
    // optimised build may publish it within the first call).
    assert!(out[FL][..64] == x[..64], "flat while it is built");
    let cached = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = graphic\n", &input, 1024);
    let n = x.len();
    let r: Vec<f64> = cached[FL][n - RATE as usize..].iter().map(|&v| v as f64).collect();
    let (e, k) = worst(&out[FL][n - RATE as usize..], &r);
    assert!(e < 1e-6, "faded in: the last second off by {e} at {k}");
    let t = Instant::now();
    while !std::fs::read_dir(dir().join("cache")).unwrap().flatten().any(|f| f.file_name().to_string_lossy().ends_with("-96000.geq")) {
        assert!(t.elapsed() < Duration::from_secs(60), "the 96 kHz FIR was never prebuilt");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The AutoEQ-like curve with every gain moved by `db`.
fn graphic_offset(db: f64) -> String {
    let (_, pts) = graphic_line();
    format!("GraphicEQ: {}\n", pts.iter().map(|(f, g)| format!("{f} {:.1}", g + db)).collect::<Vec<_>>().join("; "))
}

/// 21 points, +-3 dB in half-octave steps from 20 Hz: the longest FIR here
/// (about 15600 taps at 48 kHz).
fn wiggle_line() -> String {
    format!("GraphicEQ: {}\n", (0..21).map(|k| format!("{:.2} {:.2}", 20.0 * 2f64.powf(k as f64 / 2.0), 3.0 * (k as f64).sin())).collect::<Vec<_>>().join("; "))
}

/// The crossfade from `old` to `new` starting at sample `fade`, weighed as
/// the plugin weighs it (960 samples at 48 kHz).
fn blend(old: &[f32], new: &[f32], fade: usize, k: usize) -> f64 {
    let w = if k + 1 < fade { 0.0 } else { (((k + 1 - fade) as f32) / 960.0).min(1.0) as f64 };
    (1.0 - w) * old[k] as f64 + w * new[k] as f64
}

/// Where a fade from `old` to `new` starts in `out` (searched from `from`):
/// the first sample visibly off `old`, then, of the 64 samples up to it, the
/// start that explains the output best.
fn fade_start(out: &[f32], old: &[f32], new: &[f32], from: usize) -> usize {
    let seen = (from..out.len()).find(|&k| (out[k] as f64 - old[k] as f64).abs() > 1e-5).expect("the new EQ fades in");
    let err = |fade: usize| (from..out.len()).map(|k| (out[k] as f64 - blend(old, new, fade, k)).abs()).fold(0.0, f64::max);
    (seen.saturating_sub(64).max(from)..=seen).min_by(|&a, &b| err(a).total_cmp(&err(b))).unwrap()
}

/// `out` is the crossfade from `old` to `new` starting at `fade`, over
/// samples [from, to): within 1e-5, and `new` alone within 1e-6 once faded.
fn check_blend(out: &[f32], old: &[f32], new: &[f32], fade: usize, from: usize, to: usize, what: &str) {
    for k in from..to {
        let want = blend(old, new, fade, k);
        assert!((out[k] as f64 - want).abs() < 1e-5, "{what}, sample {k} (fading from {fade}): {} against {want}", out[k]);
        if k >= fade + 960 {
            assert!((out[k] - new[k]).abs() < 1e-6, "{what}, sample {k}: {} against the new EQ's {}", out[k], new[k]);
        }
    }
}

const LAYOUT: &str = "FL,FR,FC,LFE,SL,SR,RL,RR";
const GRAPHIC: &str = "mode = passthrough\neq = graphic\n";

/// An edit that keeps the GraphicEQ's channels takes over its state: the
/// crossfade starts with the edit's first chunk, no settle-in.
fn a_graphic_eq_edit_takes_over_at_once() {
    let x = noise(48000, 11);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let (a, b) = (graphic_offset(0.0), graphic_offset(2.0));
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    let old = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &b), ("SL", &b)]);
    let new = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let edit = || {
        curves("graphic", &[("FL", &b), ("SL", &b)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let out = Master::new(1).play_edits(&input, 512, &[(12288, 2, &edit)]);
    for o in [FL, SL] {
        let fade = fade_start(&out[o], &old[o], &new[o], 12288);
        assert_eq!(fade, 12288 + 512, "output {o}: the crossfade starts with the edit's first chunk");
        check_blend(&out[o], &old[o], &new[o], fade, 0, x.len(), &format!("output {o}"));
    }
}

/// The takeover soon after a channel change, its wait pinned: exactly the new
/// filter's length (W's, measured as v3.0.4's path waits it, in the same
/// plugin) less the state's age.
fn a_takeover_soon_after_a_channel_change_waits_the_rest() {
    let x = noise(48000, 12);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let (a, w) = (graphic_offset(0.0), wiggle_line());
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    let old = render(LAYOUT, GRAPHIC, &input, 512);
    // W's FIR length: a channel change to W starts from silence and fades in
    // after exactly that many samples.
    curves("graphic", &[("FL", &w), ("SL", &w)]);
    let all_w = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let to_w = || {
        curves("graphic", &[("FL", &w), ("SL", &w)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let out = Master::new(1).play_edits(&input, 512, &[(12288, 2, &to_w)]);
    let l_w = fade_start(&out[FL], &old[FL], &all_w[FL], 12288) - (12288 + 512);
    assert!(l_w > 10000 && l_w <= 18432, "W's FIR: {l_w} taps");
    curves("graphic", &[("FL", &w), ("SL", &a)]);
    let new = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let edit1 = || {
        curves("graphic", &[("FL", &a), ("SL", &a)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let edit2 = || {
        curves("graphic", &[("FL", &w), ("SL", &a)]);
        configure(3, LAYOUT, GRAPHIC);
    };
    let (s1, s2) = (12288, 12288 + 8192);
    let out = Master::new(1).play_edits(&input, 512, &[(s1, 2, &edit1), (s2, 3, &edit2)]);
    let (start1, start2) = (s1 + 512, s2 + 512);
    let age = start2 - start1;
    let fade = fade_start(&out[FL], &old[FL], &new[FL], s2);
    assert_eq!(fade - start2, l_w - age, "it waits exactly the rest of W's {l_w} taps (the state {age} samples old)");
    check_blend(&out[FL], &old[FL], &new[FL], fade, s2, x.len(), "FL");
    check_blend(&out[SL], &old[SL], &new[SL], fade, s2, x.len(), "SL");
}

/// An instance's first EQ started with its signal (its past is silence): a
/// takeover right after the start needs no wait, even by a long filter.
fn a_takeover_soon_after_the_instance_starts_needs_no_wait() {
    let x = noise(24000, 16);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let (a, w) = (graphic_offset(0.0), wiggle_line());
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    let old = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &w), ("SL", &w)]);
    let new = render(LAYOUT, GRAPHIC, &input, 512);
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let m = Master::start(1);
    assert!(status().contains("eq=graphic") && !status().contains("being built"), "the FIRs cached by the tests before:\n{}", status());
    let edit = || {
        curves("graphic", &[("FL", &w), ("SL", &w)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let out = m.play_edits(&input, 512, &[(2048, 2, &edit)]);
    for o in [FL, SL] {
        let fade = fade_start(&out[o], &old[o], &new[o], 2048);
        assert_eq!(fade, 2048 + 512, "output {o}: no wait right after the instance's start");
        check_blend(&out[o], &old[o], &new[o], fade, 0, x.len(), &format!("output {o}"));
    }
}

/// Call sizes from 1 to 8192 in runs (so the engine's blocks change), the
/// same in every run of a seed.
fn schedule(total: usize, seed: u32) -> Vec<usize> {
    let sizes = [1usize, 37, 64, 1000, 4097, 8192, 256, 513, 1024, 2048, 63, 700, 128, 3000];
    let (mut v, mut s, mut at) = (Vec::new(), seed, 0);
    while at < total {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let n = sizes[(s >> 16) as usize % sizes.len()];
        for _ in 0..1 + (s >> 8) as usize % 6 {
            if at >= total {
                break;
            }
            let len = n.min(total - at);
            v.push(len);
            at += len;
        }
    }
    v
}

/// A takeover in calls of 1 to 8192, the size changing within its crossfade:
/// it starts with the edit's first chunk and is exact (the final review's
/// test A).
fn a_takeover_in_any_call_size() {
    let x = noise(96000, 21);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let (a, w) = (graphic_offset(0.0), wiggle_line());
    for seed in [1u32, 2, 3] {
        let calls = schedule(x.len(), seed);
        let mut acc = 0;
        let edit = calls.iter().position(|&n| {
            acc += n;
            acc > 30000
        }).unwrap();
        curves("graphic", &[("FL", &a), ("SL", &a)]);
        configure(1, LAYOUT, GRAPHIC);
        let (old, _) = Master::new(1).play_calls(&input, &calls, &[]);
        curves("graphic", &[("FL", &w), ("SL", &w)]);
        configure(1, LAYOUT, GRAPHIC);
        let (new, _) = Master::new(1).play_calls(&input, &calls, &[]);
        curves("graphic", &[("FL", &a), ("SL", &a)]);
        configure(1, LAYOUT, GRAPHIC);
        let e = || {
            curves("graphic", &[("FL", &w), ("SL", &w)]);
            configure(2, LAYOUT, GRAPHIC);
        };
        let (out, at) = Master::new(1).play_calls(&input, &calls, &[(edit, 2, &e)]);
        for o in [FL, SL] {
            let fade = fade_start(&out[o], &old[o], &new[o], at[0]);
            assert_eq!(fade, at[0], "seed {seed}, output {o}: the crossfade starts with the edit's first chunk");
            check_blend(&out[o], &old[o], &new[o], fade, 0, x.len(), &format!("seed {seed}, output {o}"));
        }
    }
}

/// A pause while a takeover's crossfade runs: the newest EQ plays from
/// silence (the transition dropped), and a takeover right after needs no wait
/// (the final review's test B).
fn a_pause_during_a_takeover_starts_the_newest_over() {
    let x = noise(48000, 24);
    let y = noise(24000, 25);
    let (a, b, w) = (graphic_offset(0.0), graphic_offset(2.0), wiggle_line());
    curves("graphic", &[("FL", &b), ("SL", &b)]);
    let newest = render(LAYOUT, GRAPHIC, &[(FL, &y[..]), (SL, &y[..])], 512);
    curves("graphic", &[("FL", &w), ("SL", &w)]);
    let after = render(LAYOUT, GRAPHIC, &[(FL, &y[..]), (SL, &y[..])], 512);
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let mut m = Master::new(1);
    for at in (0..24576).step_by(512) {
        m.call(&[(FL, &x[..]), (SL, &x[..])], at, 512);
    }
    // The edit to B (a takeover); the call after the worker's publish takes it.
    curves("graphic", &[("FL", &b), ("SL", &b)]);
    configure(2, LAYOUT, GRAPHIC);
    m.ports[SERIAL][0] = 2.0;
    m.call(&[(FL, &x[..]), (SL, &x[..])], 24576, 512);
    let t = Instant::now();
    while !status().contains("serial=2\n") {
        assert!(t.elapsed() < Duration::from_secs(60), "serial 2 never built");
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(300));
    // 256 samples into the takeover's 960-sample crossfade: the pause.
    m.call(&[(FL, &x[..]), (SL, &x[..])], 25088, 256);
    let before = m.out[FL].len();
    m.pause();
    let e = || {
        curves("graphic", &[("FL", &w), ("SL", &w)]);
        configure(3, LAYOUT, GRAPHIC);
    };
    let out = m.play_edits(&[(FL, &y[..]), (SL, &y[..])], 512, &[(2048, 3, &e)]);
    for o in [FL, SL] {
        let post = &out[o][before..];
        for k in 0..2048 + 512 {
            assert!((post[k] - newest[o][k]).abs() < 1e-6, "output {o}, sample {k} after the pause: {} against B from silence {}", post[k], newest[o][k]);
        }
        let fade = fade_start(post, &newest[o], &after[o], 2048);
        assert_eq!(fade, 2048 + 512, "output {o}: no wait after a pause during a takeover");
        check_blend(post, &newest[o], &after[o], fade, 0, y.len(), &format!("output {o} after the pause"));
    }
}

/// A restart within a takeover that waits (its young state, after a channel
/// change, is shorter than the new filter): the transition restarts from the
/// filter that plays to the newest one, in calls of 700 (within a block),
/// exact (the final review's test C).
fn a_restart_within_a_waiting_takeover_starts_from_the_playing_filter() {
    let x = noise(64000, 26);
    let input = [(FL, &x[..]), (SL, &x[..])];
    let (a, w, c) = (graphic_offset(0.0), wiggle_line(), graphic_offset(-3.0));
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    let old = render(LAYOUT, GRAPHIC, &input, 700);
    curves("graphic", &[("FL", &c), ("SL", &c)]);
    let new = render(LAYOUT, GRAPHIC, &input, 700);
    curves("graphic", &[("FL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let e1 = || {
        curves("graphic", &[("FL", &a), ("SL", &a)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let e2 = || {
        curves("graphic", &[("FL", &w), ("SL", &a)]);
        configure(3, LAYOUT, GRAPHIC);
    };
    let e3 = || {
        curves("graphic", &[("FL", &c), ("SL", &c)]);
        configure(4, LAYOUT, GRAPHIC);
    };
    let (s1, s2, s3) = (700 * 17, 700 * 29, 700 * 33);
    let out = Master::new(1).play_edits(&input, 700, &[(s1, 2, &e1), (s2, 3, &e2), (s3, 4, &e3)]);
    let start3 = s3 + 700;
    for o in [FL, SL] {
        for k in s2..start3 {
            assert!((out[o][k] - old[o][k]).abs() < 1e-5, "output {o}, sample {k}: edit 2 still waits");
        }
        let fade = fade_start(&out[o], &old[o], &new[o], start3);
        assert_eq!(fade, start3, "output {o}: the restart's crossfade starts with its first chunk");
        check_blend(&out[o], &old[o], &new[o], fade, start3, x.len(), &format!("output {o}"));
    }
}

/// After a pause the signal starts over: the state's past is silence, and a
/// takeover right after needs no wait, even by a long filter.
fn a_takeover_after_a_pause_needs_no_wait() {
    let x = noise(48000, 14);
    let y = noise(24000, 15);
    let (a, w) = (graphic_offset(0.0), wiggle_line());
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    let old = render(LAYOUT, GRAPHIC, &[(FL, &y[..]), (SL, &y[..])], 512);
    curves("graphic", &[("FL", &w), ("SL", &w)]);
    let new = render(LAYOUT, GRAPHIC, &[(FL, &y[..]), (SL, &y[..])], 512);
    curves("graphic", &[("FL", &a), ("SL", &a)]);
    configure(1, LAYOUT, GRAPHIC);
    let mut m = Master::new(1);
    for at in (0..47616).step_by(512) {
        m.call(&[(FL, &x[..]), (SL, &x[..])], at, 512);
    }
    let before = m.out[FL].len();
    m.pause();
    let edit = || {
        curves("graphic", &[("FL", &w), ("SL", &w)]);
        configure(2, LAYOUT, GRAPHIC);
    };
    let out = m.play_edits(&[(FL, &y[..]), (SL, &y[..])], 512, &[(2048, 2, &edit)]);
    for o in [FL, SL] {
        let post = &out[o][before..];
        let fade = fade_start(post, &old[o], &new[o], 2048);
        assert_eq!(fade, 2048 + 512, "output {o}: no wait after a pause");
        check_blend(post, &old[o], &new[o], fade, 0, y.len(), &format!("output {o} after the pause"));
    }
}

fn nothing_set_is_as_before() {
    let x = noise(12000, 7);
    curves("parametric", &[("FL", PK_FL)]);
    let out = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\n", &[(FL, &x)], 1000);
    assert!(out[FL] == x, "curve files without `eq` change nothing");
    let out = render("FL,FR,FC,LFE,SL,SR,RL,RR", "mode = passthrough\neq = off\n", &[(FL, &x)], 1000);
    assert!(out[FL] == x, "`eq = off` changes nothing");
}

#[test]
fn per_speaker_eq() {
    let d = dir();
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", d.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", d.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &d);
        std::env::set_var("SPATIAL_AUDIO_CACHE", d.join("cache"));
    }
    nothing_set_is_as_before();
    a_parametric_curve_per_channel_plays();
    the_all_channels_toggle_plays_one_curve_everywhere();
    a_graphic_curve_plays_within_0_1_db();
    exact_in_any_call_size();
    a_design_change_keeps_the_eq();
    an_eq_edit_crossfades_old_to_new();
    the_eq_runs_on_bass_managements_output();
    a_curve_that_cannot_play_is_flat_with_a_warning();
    a_new_instance_has_a_cached_graphic_eq_from_its_first_sample();
    a_new_graphic_eq_plays_flat_then_fades_in();
    headphones_ears_get_their_own_curve();
    a_graphic_eq_edit_takes_over_at_once();
    a_takeover_soon_after_a_channel_change_waits_the_rest();
    a_takeover_after_a_pause_needs_no_wait();
    a_takeover_soon_after_the_instance_starts_needs_no_wait();
    a_takeover_in_any_call_size();
    a_pause_during_a_takeover_starts_the_newest_over();
    a_restart_within_a_waiting_takeover_starts_from_the_playing_filter();
    let _ = std::fs::remove_dir_all(&d);
}
