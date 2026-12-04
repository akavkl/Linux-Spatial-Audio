//! A design: what one plugin instance needs to render one configuration,
//! computed off the audio thread (in `instantiate` or on the worker). M1a
//! renders by gains only:
//!
//! - beds (`master`): a channel the device has goes 1:1 to it, any other is
//!   panned with VBAP over the device's speakers, LFE-type channels go to an
//!   LFE output, else to the front pair at -6 dB each (else equally);
//! - the scene (`master_decoder`): AllRAD (max-rE) over the device's speakers.
//!
//! Headphones and virtual speakers arrive with M4/M5; until then every mode
//! renders like pass-through. Ports of `generate.py`'s `bed_matrix` and
//! `scene_matrix`, its test references.

use std::sync::{Arc, Mutex};

use crate::config::Config;
use crate::geometry::Hull;
use crate::positions::{IS_LFE, NAMES, N_POS, ZERO};
use crate::sh::{self, NCH, ORDER};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Channel beds: the 35 positions.
    Master,
    /// The Ambisonics scene: 64 ACN channels.
    Decoder,
}

impl Kind {
    pub fn n_in(self) -> usize {
        match self {
            Kind::Master => N_POS,
            Kind::Decoder => NCH,
        }
    }
}

pub struct Design {
    /// Row-major `[N_POS outputs][n_in]`.
    pub gains: Vec<f32>,
    /// Outputs that can carry signal: the device's speakers and LFE outputs.
    pub live: u64,
    /// Added latency in samples (always 0 for gain-only designs).
    pub latency: u32,
    /// What is actually rendered, for the status file.
    pub rendering: &'static str,
    pub imaginary: Vec<(f64, f64)>,
}

/// The device's real speakers (not LFE) in enum order; FL/FR if it has none
/// (a MONO or AUX-only device: PipeWire's channel mixer folds them).
pub fn speakers(cfg: &Config) -> Vec<usize> {
    let real: Vec<usize> = (0..N_POS).filter(|&i| cfg.positions >> i & 1 != 0 && !IS_LFE[i]).collect();
    if real.is_empty() { vec![0, 1] } else { real }
}

fn lfe_outputs(cfg: &Config) -> Vec<usize> {
    (0..N_POS).filter(|&i| cfg.positions >> i & 1 != 0 && IS_LFE[i]).collect()
}

fn clean(x: f64) -> f64 {
    if x.abs() > ZERO { x } else { 0.0 }
}

/// Beds: gains `[N_POS outputs][N_POS inputs]`.
pub fn bed_matrix(cfg: &Config) -> (Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let dirs: Vec<(f64, f64)> = real.iter().map(|&i| cfg.angles[i]).collect();
    let hull = Hull::new(&dirs);
    let lfe_outs = lfe_outputs(cfg);
    let lfe_g = 10f64.powf(cfg.lfe_gain_db / 20.0);
    let lfe_main = NAMES.iter().position(|n| *n == "LFE").unwrap();
    let (fl, fr) = (0usize, 1usize);
    let mut g = vec![0.0; N_POS * N_POS];
    let mut set = |o: usize, i: usize, v: f64| g[o * N_POS + i] = v;
    for i in 0..N_POS {
        if IS_LFE[i] {
            if lfe_outs.contains(&i) {
                set(i, i, lfe_g);
            } else if !lfe_outs.is_empty() {
                set(if lfe_outs.contains(&lfe_main) { lfe_main } else { lfe_outs[0] }, i, lfe_g);
            } else if real.contains(&fl) && real.contains(&fr) {
                set(fl, i, 0.5 * lfe_g);
                set(fr, i, 0.5 * lfe_g);
            } else {
                for &r in &real {
                    set(r, i, lfe_g / real.len() as f64);
                }
            }
        } else if real.contains(&i) {
            set(i, i, 1.0);
        } else {
            // Unmatched beds are panned from their standard direction.
            let p = hull.pan(crate::positions::AZ[i], crate::positions::EL[i]);
            for (&r, &v) in real.iter().zip(&p) {
                set(r, i, clean(v));
            }
        }
    }
    (g, hull.imag)
}

/// AllRAD (max-rE) decoder: one row per real speaker, energy-normalised so the
/// mean output energy over the sphere is 1.
fn allrad_decoder(dirs: &[(f64, f64)]) -> (Vec<[f64; NCH]>, Vec<(f64, f64)>) {
    let hull = Hull::new(dirs);
    let grid = sh::sphere_grid(2 * ORDER + 7);
    let a = sh::max_re_weights();
    let mut d = vec![[0.0; NCH]; dirs.len()];
    let pi4 = 4.0 * std::f64::consts::PI;
    for &(az, el, w) in &grid {
        let g = hull.pan(az, el);
        let y = sh::sh(az, el);
        let mut row = [0.0; NCH];
        for n in 0..=ORDER {
            for k in 0..2 * n + 1 {
                let c = n * n + k;
                row[c] = w / pi4 * (2 * n + 1) as f64 * a[n] * y[c];
            }
        }
        for (r, &gs) in g.iter().enumerate() {
            if gs == 0.0 {
                continue;
            }
            for c in 0..NCH {
                d[r][c] += gs * row[c];
            }
        }
    }
    let (mut e_sum, mut w_sum) = (0.0, 0.0);
    for &(az, el, w) in &grid {
        let y = sh::sh(az, el);
        let e: f64 = d.iter().map(|r| r.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>().powi(2)).sum();
        e_sum += w * e;
        w_sum += w;
    }
    let scale = 1.0 / (e_sum / w_sum).sqrt();
    for r in &mut d {
        for x in r.iter_mut() {
            *x *= scale;
        }
    }
    (d, hull.imag)
}

/// Scene: gains `[N_POS outputs][NCH inputs]`; LFE outputs stay silent.
pub fn scene_matrix(cfg: &Config) -> (Vec<f64>, Vec<(f64, f64)>) {
    let real = speakers(cfg);
    let dirs: Vec<(f64, f64)> = real.iter().map(|&i| cfg.angles[i]).collect();
    let (d, imag) = allrad_decoder(&dirs);
    let mut g = vec![0.0; N_POS * NCH];
    for (&r, row) in real.iter().zip(&d) {
        for c in 0..NCH {
            g[r * NCH + c] = clean(row[c]);
        }
    }
    (g, imag)
}

fn compute(kind: Kind, cfg: &Config) -> Design {
    let (g, imaginary) = match kind {
        Kind::Master => bed_matrix(cfg),
        Kind::Decoder => scene_matrix(cfg),
    };
    let mut live = speakers(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    if kind == Kind::Master {
        live |= lfe_outputs(cfg).iter().fold(0u64, |m, &i| m | 1 << i);
    }
    Design {
        gains: g.iter().map(|&x| x as f32).collect(),
        live,
        latency: 0,
        rendering: "panning (pass-through; HRTF modes arrive with M4/M5)",
        imaginary,
    }
}

/// The part of a configuration a design depends on.
fn design_key(cfg: &Config) -> Config {
    Config { serial: 0, device: String::new(), warnings: Vec::new(), ..cfg.clone() }
}

const CACHE_SIZE: usize = 8;
static CACHE: Mutex<Vec<(Kind, Config, Arc<Design>)>> = Mutex::new(Vec::new());

/// The design for a configuration, from the in-process cache when possible
/// (plugin instances are recreated on every suspend/resume). Never called on
/// the audio thread.
pub fn get(kind: Kind, cfg: &Config) -> Arc<Design> {
    let key = design_key(cfg);
    {
        let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = c.iter().position(|(k, kc, _)| *k == kind && *kc == key) {
            let e = c.remove(pos);
            let d = e.2.clone();
            c.push(e);
            return d;
        }
    }
    let d = Arc::new(compute(kind, &key));
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    c.push((kind, key, d.clone()));
    if c.len() > CACHE_SIZE {
        c.remove(0);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(positions: &str) -> Config {
        Config::from_text(&format!("[spatial-audio-active]\npositions={positions}\n"), "")
    }

    #[test]
    fn matched_beds_are_one_to_one() {
        let c = cfg("FL,FR,FC,LFE,RL,RR,SL,SR");
        let (g, _) = bed_matrix(&c);
        for name in ["FL", "FR", "FC", "LFE", "RL", "RR", "SL", "SR"] {
            let i = NAMES.iter().position(|n| *n == name).unwrap();
            for o in 0..N_POS {
                assert_eq!(g[o * N_POS + i], if o == i { 1.0 } else { 0.0 }, "{name} -> {}", NAMES[o]);
            }
        }
    }

    #[test]
    fn panned_beds_have_unit_power() {
        let c = cfg("FL,FR");
        let (g, _) = bed_matrix(&c);
        for i in 0..N_POS {
            if IS_LFE[i] {
                continue;
            }
            let p: f64 = (0..N_POS).map(|o| g[o * N_POS + i].powi(2)).sum();
            assert!((p - 1.0).abs() < 1e-12, "{}: power {p}", NAMES[i]);
        }
    }
}
