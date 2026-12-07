//! Headphones (M4) and speakers (M5) modes through the plugin's C interface.
//! One test: the configuration files are process-wide.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::config::Config;
use crate::ffi;
use crate::hrtf;
use crate::{ctc, design, virt};
use crate::positions::{AZ, EL, N_POS};
use crate::sh::NCH;

const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
const RATE: u32 = 48000;
const MARGIN: usize = hrtf::ONSET_MARGIN_SAMPLES as usize;
/// Test impulses stay below the limiter's threshold (-0.5 dBFS); `render`
/// scales the outputs back by 1 / AMP.
const AMP: f32 = 0.5;

struct Plugin {
    desc: &'static ffi::Descriptor,
    handle: ffi::Handle,
    audio: Vec<Vec<f32>>,
    controls: Vec<Box<f32>>, // Serial, Applied, latency
    n_in: usize,
}

impl Plugin {
    fn new(label: &str) -> Plugin {
        let desc = (0..)
            .map(|i| crate::ladspa_descriptor(i))
            .take_while(|d| !d.is_null())
            .map(|d| unsafe { &*d })
            .find(|d| unsafe { std::ffi::CStr::from_ptr(d.label) }.to_str() == Ok(label))
            .unwrap();
        let handle = unsafe { (desc.instantiate.unwrap())(desc, RATE as _) };
        assert!(!handle.is_null());
        let (mut audio, mut controls, mut n_in) = (Vec::new(), Vec::new(), 0);
        for p in 0..desc.port_count as usize {
            let k = unsafe { *desc.port_descriptors.add(p) };
            let data: *mut f32 = if k & ffi::PORT_AUDIO != 0 {
                if k & ffi::PORT_INPUT != 0 {
                    n_in += 1;
                }
                audio.push(vec![0.0f32; 8192]);
                audio.last_mut().unwrap().as_mut_ptr()
            } else {
                controls.push(Box::new(0.0f32));
                &mut **controls.last_mut().unwrap()
            };
            unsafe { (desc.connect_port.unwrap())(handle, p as _, data) };
        }
        unsafe { (desc.activate.unwrap())(handle) };
        Plugin { desc, handle, audio, controls, n_in }
    }

    fn latency(&self) -> f32 {
        *self.controls[2]
    }

    /// Runs `x` (per input: samples) through in calls of `block` samples and
    /// returns FL and FR.
    fn render(&mut self, x: &[(usize, Vec<f32>)], len: usize, block: &[usize]) -> [Vec<f32>; 2] {
        let mut out = [Vec::new(), Vec::new()];
        let (mut pos, mut k) = (0, 0);
        while pos < len {
            let n = block[k % block.len()].min(len - pos);
            k += 1;
            for i in 0..self.n_in {
                self.audio[i][..n].iter_mut().for_each(|s| *s = 0.0);
            }
            for (i, sig) in x {
                for t in 0..n {
                    self.audio[*i][t] = sig.get(pos + t).copied().unwrap_or(0.0);
                }
            }
            unsafe { (self.desc.run.unwrap())(self.handle, n as _) };
            for (e, o) in out.iter_mut().enumerate() {
                o.extend(self.audio[self.n_in + e][..n].iter().map(|&y| y / AMP));
            }
            pos += n;
        }
        out
    }

    /// Silence until the history is clean and any crossfade is over.
    fn flush(&mut self) {
        self.render(&[], 48000, &[1024]);
    }
}

impl Drop for Plugin {
    fn drop(&mut self) {
        unsafe { (self.desc.cleanup.unwrap())(self.handle) };
    }
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("spatial-audio-hp-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn configure(d: &PathBuf, serial: u32, extra: &str) {
    configure_as(d, serial, "headphones", extra);
}

/// Returns the configuration as the plugin will read it.
fn configure_as(d: &PathBuf, serial: u32, mode: &str, extra: &str) -> Config {
    // Mechanism checks: the beds' headroom (checked in check_plugin.py) bypassed.
    let settings = format!("[global]\nmode = {mode}\ntest_no_headroom = 1\n{extra}");
    let active = format!("[spatial-audio-active]\nserial={serial}\ndevice=test\npositions=FL,FR\ntype=speakers\n");
    std::fs::write(d.join("settings.ini"), &settings).unwrap();
    std::fs::write(d.join("active"), &active).unwrap();
    Config::from_text(&active, &settings)
}

fn status(d: &PathBuf, label: &str) -> String {
    std::fs::read_to_string(d.join("spatial-audio").join(format!("{label}.status"))).unwrap_or_default()
}

/// Runs silence until the status file says `want` (the worker built the real design).
fn wait_for(p: &mut Plugin, d: &PathBuf, label: &str, want: &str) {
    let start = Instant::now();
    while !status(d, label).contains(want) {
        assert!(start.elapsed() < Duration::from_secs(60), "{label}: no {want:?} in\n{}", status(d, label));
        p.render(&[], 256, &[256]);
        std::thread::sleep(Duration::from_millis(5));
    }
    p.flush();
}

fn impulse(n: usize) -> Vec<f32> {
    let mut v = vec![0.0; n];
    v[0] = AMP;
    v
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn modes_through_the_plugin() {
    if cfg!(debug_assertions) {
        // Unoptimised, building the HRTF tables takes minutes; `cargo test --release` runs this.
        eprintln!("skipped in debug builds");
        return;
    }
    if !std::path::Path::new(KEMAR).exists() {
        eprintln!("skipped: {KEMAR} missing");
        return;
    }
    let d = dir();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", d.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", d.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &d);
    }
    configure(&d, 1, "");

    // Beds. Cold: the stand-in already reports the final latency.
    let mut m = Plugin::new("master");
    assert_eq!(m.latency(), MARGIN as f32, "stand-in latency");
    assert!(status(&d, "master").contains("panning while the HRTF tables are built"), "{}", status(&d, "master"));
    wait_for(&mut m, &d, "master", "HRTF pairs");
    assert!(status(&d, "master").contains(&format!("reported_latency={MARGIN}")), "{}", status(&d, "master"));
    let set = hrtf::set(KEMAR).unwrap();
    let (fl, fr, lfe) = (0usize, 1usize, 3usize);
    let (taps, want) = hrtf::filters_at(&set, &[(AZ[fl], EL[fl])], RATE as f64);
    let len = taps + 256;
    let got = m.render(&[(fl, impulse(len))], len, &[64]);
    for ear in 0..2 {
        let w = &want[ear * taps..(ear + 1) * taps];
        let e = max_diff(&got[ear][..taps], w);
        assert!(e < 2e-6, "FL impulse, ear {ear}: off by {e}");
        assert!(got[ear][taps..].iter().all(|&x| x.abs() < 1e-7), "FL impulse: tail after {taps} taps");
    }
    m.flush();
    for blocks in [vec![1024usize], vec![1000, 37, 1, 256, 2048], vec![32]] {
        let again = m.render(&[(fl, impulse(len))], len, &blocks);
        m.flush();
        for ear in 0..2 {
            let e = max_diff(&again[ear], &got[ear]);
            assert!(e < 1e-6, "blocks {blocks:?}: ear {ear} off by {e}");
        }
    }
    let mirror = m.render(&[(fr, impulse(len))], len, &[64]);
    m.flush();
    let e = max_diff(&mirror[0], &got[1]).max(max_diff(&mirror[1], &got[0]));
    assert!(e < 4e-6, "FR is not the mirror of FL: {e}"); // two f32 engine paths
    let low = m.render(&[(lfe, impulse(64))], 64, &[64]);
    m.flush();
    for ear in 0..2 {
        for (t, &x) in low[ear].iter().enumerate() {
            let w = if t == MARGIN { 0.5 } else { 0.0 };
            assert!((x - w).abs() < 1e-7, "LFE ear {ear} sample {t}: {x}");
        }
    }
    eprintln!("master headphones: FL/FR = HRTF pair ({taps} taps), mirror, block sizes, LFE diotic at -6 dB after {MARGIN} samples");

    // The scene: SH filters through the mirror-pair path.
    let mut dec = Plugin::new("master_decoder");
    assert_eq!(dec.latency(), MARGIN as f32);
    wait_for(&mut dec, &d, "master_decoder", "SH filters");
    let hp = hrtf::headphone_sh(KEMAR, RATE).unwrap();
    assert!(hp.symmetric);
    let t2 = hp.taps;
    for c in [0usize, 1, 2, 3, 4, 8, 15, 63] {
        let got = dec.render(&[(c, impulse(t2 + 64))], t2 + 64, &[128]);
        dec.flush();
        for ear in 0..2 {
            let w = &hp.filters[(ear * NCH + c) * t2..(ear * NCH + c + 1) * t2];
            let e = max_diff(&got[ear][..t2], w);
            assert!(e < 2e-6, "ACN {c} ear {ear}: off by {e}");
        }
    }
    eprintln!("decoder headphones: ACN impulses = SH filters ({t2} taps) through L = A + B, R = A - B");

    // A latency: everything D later, and the port says D + margin.
    configure(&d, 2, "latency_ms = 10\n");
    drop(m);
    let mut m = Plugin::new("master");
    let dl = 480;
    assert_eq!(m.latency(), (MARGIN + dl) as f32);
    wait_for(&mut m, &d, "master", "Fixed");
    let len2 = dl + taps + 64;
    let late = m.render(&[(fl, impulse(len2)), (lfe, impulse(len2))], len2, &[256]);
    for ear in 0..2 {
        let mut w = vec![0.0f32; len2];
        for t in 0..taps {
            w[dl + t] = want[ear * taps + t];
        }
        w[dl + MARGIN] += 0.5;
        let e = max_diff(&late[ear], &w);
        assert!(e < 2e-6, "latency 10 ms, ear {ear}: off by {e}");
    }
    eprintln!("latency_ms = 10: output {dl} samples later, latency port {}", MARGIN + dl);
    drop(m);
    drop(dec);
    speakers(&d);
    let _ = N_POS;
}

/// Speakers mode on desk stereo (FL/FR at +-30): direct paths tau late,
/// virtual speakers through crosstalk cancellation on FL/FR.
fn speakers(d: &PathBuf) {
    let cfg = configure_as(d, 3, "speakers", "");
    let set = hrtf::set(KEMAR).unwrap();
    let rate = RATE as f64;
    let tau = ctc::tau_samples(rate);
    let v = virt::choose(&cfg).unwrap();
    // Every Master position the desk pair can't cover (no target layout).
    assert_eq!(virt::names(&v.virt), "SL,SR,RC,RL,RR,TC,TFL,TFC,TFR,TRL,TRC,TRR,RLC,RRC,FLW,FRW,FLH,FCH,FRH,TFLC,TFRC,TSL,TSR,BC,BLC,BRC");
    let mut m = Plugin::new("master");
    assert_eq!(m.latency(), tau as f32);
    wait_for(&mut m, d, "master", "crosstalk cancellation");
    let pos = |n: &str| crate::config::position_index(n).unwrap();
    let (fl, fr) = (pos("FL"), pos("FR"));
    let len = ctc::taps(&set, rate) + 128;
    let unit_at = |t0: usize, g: f32| {
        let mut w = vec![0.0f32; len];
        w[t0] = g;
        w
    };
    // FL: 1:1, tau late. FC: phantom centre, tau late.
    let y = m.render(&[(fl, impulse(len))], len, &[256]);
    m.flush();
    let nz = |v: &[f32]| v.iter().enumerate().filter(|(_, x)| x.abs() > 1e-9).map(|(i, x)| format!("{i}:{x:.4}")).take(8).collect::<Vec<_>>().join(" ");
    assert!(max_diff(&y[0], &unit_at(tau, 1.0)) == 0.0 && y[1].iter().all(|&x| x == 0.0), "FL not 1:1 at tau {tau}: FL [{}] FR [{}]\n{}", nz(&y[0]), nz(&y[1]), status(d, "master"));
    let y = m.render(&[(pos("FC"), impulse(len))], len, &[256]);
    m.flush();
    for e in 0..2 {
        assert!(max_diff(&y[e], &unit_at(tau, std::f32::consts::FRAC_1_SQRT_2)) < 1e-7, "FC ear {e}");
    }
    let y = m.render(&[(pos("LFE"), impulse(len))], len, &[256]);
    m.flush();
    for e in 0..2 {
        assert!(max_diff(&y[e], &unit_at(tau, 0.5)) < 1e-7, "LFE {e}");
    }
    // Virtual speakers: exactly their crosstalk filters on FL/FR.
    let mut sl = [vec![], vec![]];
    for name in ["SL", "SR", "RL", "TFL", "TRR"] {
        let t = pos(name);
        let w = ctc::filters(&set, rate, [cfg.angles[fl], cfg.angles[fr]], cfg.angles[t]);
        let y = m.render(&[(t, impulse(len))], len, &[64, 1000, 256]);
        m.flush();
        for e in 0..2 {
            let mut want = vec![0.0f32; len];
            want[..w[e].len()].copy_from_slice(&w[e]);
            let err = max_diff(&y[e], &want);
            assert!(err < 2e-6, "{name} -> {}: off by {err}", ["FL", "FR"][e]);
        }
        if name == "SL" {
            sl = y;
        } else if name == "SR" {
            let err = max_diff(&y[0], &sl[1]).max(max_diff(&y[1], &sl[0]));
            assert!(err < 4e-6, "SR is not the mirror of SL: {err}");
        }
    }
    eprintln!("speakers (stereo desk): FL 1:1 and FC at -3 dB {tau} samples late, LFE -6 dB; SL/SR/RL/TFL/TRR = crosstalk filters ({} taps), SR mirrors SL", ctc::taps(&set, rate));

    // The scene: W = real gains (tau late) + virtual feeds through their filters.
    let mut dec = Plugin::new("master_decoder");
    assert_eq!(dec.latency(), tau as f32);
    wait_for(&mut dec, d, "master_decoder", "crosstalk cancellation");
    let (g, gv, _) = design::scene_matrix_v(&cfg, &v);
    for c in [0usize, 1, 4] {
        let mut want = [vec![0.0f64; len], vec![0.0f64; len]];
        for (e, o) in [fl, fr].into_iter().enumerate() {
            want[e][tau] += g[o * NCH + c];
        }
        for (k, (&t, &(a, b))) in v.virt.iter().zip(&v.pairs).enumerate() {
            let w = ctc::filters(&set, rate, [cfg.angles[a], cfg.angles[b]], cfg.angles[t]);
            for e in 0..2 {
                for (i, &x) in w[e].iter().enumerate() {
                    want[e][i] += gv[k * NCH + c] * x as f64;
                }
            }
        }
        let y = dec.render(&[(c, impulse(len))], len, &[512]);
        dec.flush();
        for e in 0..2 {
            let want: Vec<f32> = want[e].iter().map(|&x| x as f32).collect();
            let err = max_diff(&y[e], &want);
            assert!(err < 4e-6, "scene ACN {c} ear {e}: off by {err}");
        }
    }
    eprintln!("speakers scene: ACN impulses = AllRAD over real + virtual, virtual feeds through crosstalk filters");
}
