//! Headphones mode through the plugin's C interface (M4). One test: the
//! configuration files are process-wide.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::ffi;
use crate::hrtf;
use crate::positions::{AZ, EL, N_POS};
use crate::sh::NCH;

const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
const RATE: u32 = 48000;
const MARGIN: usize = hrtf::ONSET_MARGIN_SAMPLES as usize;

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
                o.extend_from_slice(&self.audio[self.n_in + e][..n]);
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
    std::fs::write(d.join("settings.ini"), format!("[global]\nmode = headphones\n{extra}")).unwrap();
    std::fs::write(d.join("active"), format!("[spatial-audio-active]\nserial={serial}\ndevice=test\npositions=FL,FR\ntype=headphones\n")).unwrap();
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
    v[0] = 1.0;
    v
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn headphones_through_the_plugin() {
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
    let _ = N_POS;
}
