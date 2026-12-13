//! Disk cache of the HRTF tables (M7): the analysed set of a SOFA file
//! (rate-independent) and the headphone SH filters per rate, in
//! `~/.cache/spatial-audio/` (`SPATIAL_AUDIO_CACHE` overrides it; unit tests
//! use no disk cache unless they pass a directory).
//!
//! - Names: `<path>-<sofa>-<build>.set` and `<path>-<sofa>-<build>-<rate>.sh`,
//!   each a 16-digit hex XXH64: of the SOFA path as configured, of the SOFA
//!   file's bytes, and of the plugin's sources (`build.rs`). Any change to the
//!   SOFA file or to the code is another key (user, 2026-12-05).
//! - A file: a 64-byte header (magic, format, what, the three hashes, rate,
//!   payload length, payload XXH64), then the payload, little-endian; f64
//!   values are kept as f64, so a loaded table is bit-identical to a built one.
//! - Anything wrong (missing, short, other key, bad checksum, inconsistent
//!   sizes) is a miss: the caller rebuilds, and the new file replaces the bad
//!   one (written under a temporary name, then renamed).
//! - Writing a file deletes the files of the same SOFA path under any other
//!   (SOFA, build) key; other SOFA paths' files stay (user, 2026-12-05).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::geometry::{Mesh, Vec3};
use crate::hash::xxh64;
use crate::hrtf::{Bank, HeadphoneSh, HrtfSet, ShFit};
use crate::sh::NCH;

const MAGIC: [u8; 8] = *b"SPAHRTF\0";
const FORMAT: u32 = 1;
const HEADER: usize = 64;
const WHAT_SET: u32 = 1;
const WHAT_SH: u32 = 2;
const WHAT_GEQ: u32 = 3;
const WHAT_BANK: u32 = 4;

/// The plugin's build hash (`build.rs`).
pub fn build_hash() -> u64 {
    u64::from_str_radix(env!("SPATIAL_AUDIO_BUILD_HASH"), 16).unwrap_or(0)
}

/// The directory a host set for this process (`set_dir`).
static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();

/// Sets the cache directory for this process, for a host without a HOME of
/// its own (the Android port, in audioserver); `None`: no disk cache.
/// Consulted before `SPATIAL_AUDIO_CACHE`. The first call wins; returns
/// whether this one did. Call it before the first instance.
pub fn set_dir(d: Option<PathBuf>) -> bool {
    DIR.set(d).is_ok()
}

/// The cache directory, or `None` for no disk cache.
pub fn dir() -> Option<PathBuf> {
    dir_from(DIR.get())
}

/// `dir` with the host's setting given (`None`: not set).
fn dir_from(set: Option<&Option<PathBuf>>) -> Option<PathBuf> {
    if let Some(d) = set {
        return d.clone();
    }
    if let Some(d) = std::env::var_os("SPATIAL_AUDIO_CACHE") {
        return Some(PathBuf::from(d));
    }
    if cfg!(any(test, feature = "test-api")) {
        return None;
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/spatial-audio"))
}

/// What a cache file belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub path: u64,
    pub sofa: u64,
    pub build: u64,
}

impl Key {
    /// The key of a SOFA file as it is now (reads the whole file), or `None`
    /// if it can't be read.
    pub fn of(path: &str) -> Option<Key> {
        let bytes = std::fs::read(path).ok()?;
        Some(Key { path: xxh64(path.as_bytes()), sofa: xxh64(&bytes), build: build_hash() })
    }

    fn stem(&self) -> String {
        format!("{:016x}-{:016x}-{:016x}", self.path, self.sofa, self.build)
    }

    fn set_name(&self) -> String {
        format!("{}.set", self.stem())
    }

    fn sh_name(&self, rate: u32) -> String {
        format!("{}-{rate}.sh", self.stem())
    }

    fn geq_name(&self, rate: u32) -> String {
        format!("{}-{rate}.geq", self.stem())
    }

    fn bank_name(&self, rate: u32) -> String {
        format!("{}-{rate}.bank", self.stem())
    }
}

// ---- little-endian writer / bounds-checked reader ----

struct W(Vec<u8>);

impl W {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64s(&mut self, v: impl ExactSizeIterator<Item = f64>) {
        self.u64(v.len() as u64);
        for x in v {
            self.f64(x);
        }
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        for x in v {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
}

struct R<'a> {
    b: &'a [u8],
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.b.len() {
            return None;
        }
        let (a, rest) = self.b.split_at(n);
        self.b = rest;
        Some(a)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    /// A length prefix for elements of `size` bytes, checked against what is left.
    fn len(&mut self, size: usize) -> Option<usize> {
        let n = usize::try_from(self.u64()?).ok()?;
        (n.checked_mul(size)? <= self.b.len()).then_some(n)
    }
    fn f64s(&mut self) -> Option<Vec<f64>> {
        let n = self.len(8)?;
        Some(self.take(8 * n)?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn f32s(&mut self) -> Option<Vec<f32>> {
        let n = self.len(4)?;
        Some(self.take(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

fn pairs(v: &[f64]) -> Option<Vec<(f64, f64)>> {
    (v.len() % 2 == 0).then(|| v.chunks_exact(2).map(|c| (c[0], c[1])).collect())
}

// ---- payloads ----

fn set_payload(s: &HrtfSet) -> Vec<u8> {
    let mut w = W(Vec::with_capacity(16 + 4 * s.mag_db.len() + 64 * s.dirs.len()));
    w.f64(s.source_rate);
    w.f64(s.band_top);
    w.f64(s.length_s);
    w.u32(s.n_measured as u32);
    w.u32(s.symmetric as u32);
    w.f64s(s.freqs.iter().copied());
    w.f64s(s.dirs.iter().flat_map(|d| [d.0, d.1]).collect::<Vec<_>>().into_iter());
    w.f64s(s.mesh.vecs.iter().flatten().copied().collect::<Vec<_>>().into_iter());
    w.f64s(s.area.iter().copied());
    w.f32s(&s.mag_db);
    w.f64s(s.onset.iter().copied());
    w.f64s(s.fit_dirs.iter().flat_map(|d| [d.0, d.1]).collect::<Vec<_>>().into_iter());
    w.u64(s.fit_w.len() as u64);
    for t in &s.fit_w {
        for &(i, g) in t {
            w.u32(i as u32);
            w.f64(g);
        }
    }
    w.f64s(s.fit_area.iter().copied());
    w.0
}

fn read_set(b: &[u8]) -> Option<HrtfSet> {
    let mut r = R { b };
    let source_rate = r.f64()?;
    let band_top = r.f64()?;
    let length_s = r.f64()?;
    let n_measured = r.u32()? as usize;
    let symmetric = r.u32()? != 0;
    let freqs = r.f64s()?;
    let dirs = pairs(&r.f64s()?)?;
    let flat = r.f64s()?;
    if flat.len() % 3 != 0 {
        return None;
    }
    let vecs: Vec<Vec3> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let area = r.f64s()?;
    let mag_db = r.f32s()?;
    let onset = r.f64s()?;
    let fit_dirs = pairs(&r.f64s()?)?;
    let n_fit = r.len(36)?;
    let mut fit_w = Vec::with_capacity(n_fit);
    for _ in 0..n_fit {
        let mut t = [(0usize, 0.0f64); 3];
        for e in &mut t {
            *e = (r.u32()? as usize, r.f64()?);
        }
        fit_w.push(t);
    }
    let fit_area = r.f64s()?;
    let n = dirs.len();
    let ok = r.b.is_empty()
        && n >= 4
        && (4..=n).contains(&n_measured)
        && vecs.len() == n
        && area.len() == n
        && freqs.len() >= 2
        && mag_db.len() == n * 2 * freqs.len()
        && onset.len() == 2 * n
        && fit_w.len() == fit_dirs.len()
        && fit_area.len() == fit_dirs.len()
        && fit_w.iter().all(|t| t.iter().all(|&(i, _)| i < n));
    if !ok {
        return None;
    }
    // The mesh is rebuilt from its points: the same code (same build hash)
    // gives the same triangles.
    let real: Vec<bool> = (0..n).map(|i| i < n_measured).collect();
    let mesh = Mesh::new(vecs, &real);
    Some(HrtfSet { source_rate, freqs, dirs, n_measured, mesh, area, mag_db, onset, band_top, length_s, symmetric, fit_dirs, fit_w, fit_area })
}

fn sh_payload(h: &HeadphoneSh) -> Vec<u8> {
    let mut w = W(Vec::with_capacity(40 + 4 * h.filters.len()));
    w.u32(h.taps as u32);
    w.u32(h.symmetric as u32);
    w.u32(h.fit.passes as u32);
    w.f64(h.fit.magls_db);
    w.f64(h.fit.ls_db);
    w.f32s(&h.filters);
    w.0
}

fn read_sh(b: &[u8]) -> Option<HeadphoneSh> {
    let mut r = R { b };
    let taps = r.u32()? as usize;
    let symmetric = r.u32()? != 0;
    let passes = r.u32()? as usize;
    let magls_db = r.f64()?;
    let ls_db = r.f64()?;
    let filters = r.f32s()?;
    (r.b.is_empty() && taps > 0 && filters.len() == 2 * NCH * taps)
        .then_some(HeadphoneSh { taps, filters, symmetric, fit: ShFit { passes, magls_db, ls_db } })
}

// ---- files ----

fn header(key: &Key, what: u32, rate: u32, payload: &[u8]) -> Vec<u8> {
    let mut w = W(Vec::with_capacity(HEADER + payload.len()));
    w.0.extend_from_slice(&MAGIC);
    w.u32(FORMAT);
    w.u32(what);
    w.u64(key.path);
    w.u64(key.sofa);
    w.u64(key.build);
    w.u32(rate);
    w.u32(0);
    w.u64(payload.len() as u64);
    w.u64(xxh64(payload));
    debug_assert_eq!(w.0.len(), HEADER);
    w.0
}

/// The header's fields if it is ours and for this key; the payload length.
fn check_header(h: &[u8], key: &Key, what: u32, rate: u32) -> Option<(u64, u64)> {
    let mut r = R { b: h };
    let ok = r.take(8)? == MAGIC
        && r.u32()? == FORMAT
        && r.u32()? == what
        && r.u64()? == key.path
        && r.u64()? == key.sofa
        && r.u64()? == key.build
        && r.u32()? == rate;
    let _reserved = r.u32()?;
    let (len, sum) = (r.u64()?, r.u64()?);
    ok.then_some((len, sum))
}

fn load(dir: &Path, name: &str, key: &Key, what: u32, rate: u32) -> Option<Vec<u8>> {
    let mut bytes = std::fs::read(dir.join(name)).ok()?;
    let (len, sum) = check_header(bytes.get(..HEADER)?, key, what, rate)?;
    if bytes.len() as u64 != HEADER as u64 + len || xxh64(&bytes[HEADER..]) != sum {
        return None;
    }
    bytes.drain(..HEADER);
    Some(bytes)
}

static TMP_SERIAL: AtomicU64 = AtomicU64::new(0);

fn store(dir: &Path, name: &str, key: &Key, what: u32, rate: u32, payload: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut bytes = header(key, what, rate, payload);
    bytes.extend_from_slice(payload);
    let tmp = dir.join(format!("{name}.{}.{}.tmp", std::process::id(), TMP_SERIAL.fetch_add(1, Ordering::Relaxed)));
    let r = std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, dir.join(name)));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r?;
    prune(dir, key);
    Ok(())
}

/// Deletes the files of `key`'s SOFA path that belong to another key.
fn prune(dir: &Path, key: &Key) {
    let path = format!("{:016x}-", key.path);
    let keep = key.stem();
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.starts_with(&path) && !name.starts_with(&keep) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

pub fn load_set(dir: &Path, key: &Key) -> Option<HrtfSet> {
    read_set(&load(dir, &key.set_name(), key, WHAT_SET, 0)?)
}

pub fn save_set(dir: &Path, key: &Key, s: &HrtfSet) -> std::io::Result<()> {
    store(dir, &key.set_name(), key, WHAT_SET, 0, &set_payload(s))
}

pub fn load_sh(dir: &Path, key: &Key, rate: u32) -> Option<HeadphoneSh> {
    read_sh(&load(dir, &key.sh_name(rate), key, WHAT_SH, rate)?)
}

pub fn save_sh(dir: &Path, key: &Key, rate: u32, h: &HeadphoneSh) -> std::io::Result<()> {
    store(dir, &key.sh_name(rate), key, WHAT_SH, rate, &sh_payload(h))
}

/// The minimum-phase bank of a SOFA file at `rate` (`hrtf::Bank`).
pub fn load_bank(dir: &Path, key: &Key, rate: u32) -> Option<Bank> {
    let b = load(dir, &key.bank_name(rate), key, WHAT_BANK, rate)?;
    let mut r = R { b: &b };
    let taps = r.u32()? as usize;
    let points = r.u32()? as usize;
    let ir = r.f32s()?;
    (r.b.is_empty() && taps > 0 && points > 0 && ir.len() == points * 2 * taps).then(|| Bank::from_parts(rate, taps, ir))
}

pub fn save_bank(dir: &Path, key: &Key, b: &Bank) -> std::io::Result<()> {
    let mut w = W(Vec::with_capacity(16 + 4 * b.ir.len()));
    w.u32(b.taps as u32);
    w.u32(b.points() as u32);
    w.f32s(&b.ir);
    store(dir, &key.bank_name(b.rate), key, WHAT_BANK, b.rate, &w.0)
}

/// Whether the bank for `rate` is on disk, judged as `has_sh` judges.
pub fn has_bank(dir: &Path, key: &Key, rate: u32) -> bool {
    has(dir, &key.bank_name(rate), key, WHAT_BANK, rate)
}

/// Whether SH filters for `rate` are on disk, judged by the header and the
/// file length only (the checksum is checked when they are loaded).
/// The key of a GraphicEQ's FIR (per-speaker EQ): its points' XXH64 in place
/// of a SOFA path, no SOFA, the build.
pub fn geq_key(points: u64) -> Key {
    Key { path: points, sofa: 0, build: build_hash() }
}

/// A GraphicEQ's FIR and its deviation from the curve (dB) at `rate`.
pub fn load_geq(dir: &Path, key: &Key, rate: u32) -> Option<(Vec<f32>, f64)> {
    let b = load(dir, &key.geq_name(rate), key, WHAT_GEQ, rate)?;
    let mut r = R { b: &b };
    let dev = r.f64()?;
    let taps = r.f32s()?;
    (r.b.is_empty() && !taps.is_empty()).then_some((taps, dev))
}

pub fn save_geq(dir: &Path, key: &Key, rate: u32, taps: &[f32], dev: f64) -> std::io::Result<()> {
    let mut w = W(Vec::with_capacity(16 + 4 * taps.len()));
    w.f64(dev);
    w.f32s(taps);
    store(dir, &key.geq_name(rate), key, WHAT_GEQ, rate, &w.0)
}

pub fn has_sh(dir: &Path, key: &Key, rate: u32) -> bool {
    has(dir, &key.sh_name(rate), key, WHAT_SH, rate)
}

fn has(dir: &Path, name: &str, key: &Key, what: u32, rate: u32) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(dir.join(name)) else { return false };
    let mut h = [0u8; HEADER];
    if f.read_exact(&mut h).is_err() {
        return false;
    }
    let Some((len, _)) = check_header(&h, key, what, rate) else { return false };
    f.metadata().is_ok_and(|m| m.len() == HEADER as u64 + len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_set_directory_comes_first() {
        let d = PathBuf::from("/data/misc/audioserver/lsa/cache");
        assert_eq!(dir_from(Some(&Some(d.clone()))), Some(d));
        assert_eq!(dir_from(Some(&None)), None, "set to none: no disk cache, whatever the environment");
    }
    use crate::geometry::unit;

    #[test]
    fn xxh64_matches_xxh64sum() {
        // reference values from xxh64sum 0.8
        assert_eq!(xxh64(b""), 0xef46db3751d8e999);
        assert_eq!(xxh64(b"a"), 0xd24ec4f1a98c6e5b);
        assert_eq!(xxh64(b"abc"), 0x44bc2cf5ad770999);
        assert_eq!(xxh64(b"Nobody inspects the spammish repetition"), 0xfbcea83c8a378bf1);
        assert_eq!(xxh64(b"0123456789abcdef0123456789abcdef0123456789abcdef!"), 0xbc7c85eebf06937f);
    }

    /// A small but complete set: an octahedron plus two points, random data.
    fn fake_set(seed: u64) -> HrtfSet {
        let mut x = seed | 1;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let dirs = vec![(0.0, 0.0), (90.0, 0.0), (180.0, 0.0), (-90.0, 0.0), (0.0, 90.0), (0.0, -90.0), (45.0, 30.0), (-135.0, -20.0)];
        let vecs: Vec<Vec3> = dirs.iter().map(|d| unit(d.0, d.1)).collect();
        let n = dirs.len();
        let real: Vec<bool> = (0..n).map(|i| i < 7).collect();
        let freqs: Vec<f64> = (0..20).map(|i| 20.0 * 2f64.powf(i as f64 / 2.0)).collect();
        HrtfSet {
            source_rate: 44100.0,
            mesh: Mesh::new(vecs, &real),
            area: (0..n).map(|_| rnd()).collect(),
            mag_db: (0..n * 2 * freqs.len()).map(|_| (rnd() * 40.0 - 20.0) as f32).collect(),
            onset: (0..2 * n).map(|_| rnd() * 1e-3).collect(),
            freqs,
            dirs: dirs.clone(),
            n_measured: 7,
            band_top: 19_845.0,
            length_s: rnd() * 0.02,
            symmetric: seed % 2 == 0,
            fit_dirs: dirs[..5].to_vec(),
            fit_w: (0..5).map(|p| [(p, rnd()), ((p + 1) % n, rnd()), ((p + 2) % n, rnd())]).collect(),
            fit_area: (0..5).map(|_| rnd()).collect(),
        }
    }

    fn fake_sh(taps: usize) -> HeadphoneSh {
        HeadphoneSh {
            taps,
            filters: (0..2 * NCH * taps).map(|i| ((i * 7919) % 1000) as f32 * 1e-3 - 0.5).collect(),
            symmetric: true,
            fit: ShFit { passes: 17, magls_db: 1.58, ls_db: 5.12 },
        }
    }

    fn same_set(a: &HrtfSet, b: &HrtfSet) {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(a.source_rate.to_bits(), b.source_rate.to_bits());
        assert_eq!(a.band_top.to_bits(), b.band_top.to_bits());
        assert_eq!(a.length_s.to_bits(), b.length_s.to_bits());
        assert_eq!((a.n_measured, a.symmetric), (b.n_measured, b.symmetric));
        assert_eq!(bits(&a.freqs), bits(&b.freqs));
        assert_eq!(a.dirs, b.dirs);
        assert_eq!(a.mesh.vecs, b.mesh.vecs);
        assert_eq!(a.mesh.tris, b.mesh.tris);
        assert_eq!(a.mesh.adj, b.mesh.adj);
        assert_eq!(bits(&a.area), bits(&b.area));
        assert_eq!(a.mag_db.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.mag_db.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        assert_eq!(bits(&a.onset), bits(&b.onset));
        assert_eq!(a.fit_dirs, b.fit_dirs);
        assert_eq!(a.fit_w, b.fit_w);
        assert_eq!(bits(&a.fit_area), bits(&b.fit_area));
    }

    struct TmpDir(PathBuf);
    impl TmpDir {
        fn new(tag: &str) -> TmpDir {
            let d = std::env::temp_dir().join(format!("spatial-cache-test-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            TmpDir(d)
        }
        fn names(&self) -> Vec<String> {
            let mut v: Vec<String> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
            v.sort();
            v
        }
    }
    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const KEY: Key = Key { path: 0x1111, sofa: 0x2222, build: 0x3333 };

    #[test]
    fn hit_returns_exactly_what_was_saved() {
        let d = TmpDir::new("hit");
        let s = fake_set(4);
        save_set(&d.0, &KEY, &s).unwrap();
        same_set(&s, &load_set(&d.0, &KEY).expect("set hit"));
        for (rate, taps) in [(48000, 5), (192000, 9)] {
            let h = fake_sh(taps);
            save_sh(&d.0, &KEY, rate, &h).unwrap();
            assert!(has_sh(&d.0, &KEY, rate));
            let g = load_sh(&d.0, &KEY, rate).expect("sh hit");
            assert_eq!((g.taps, g.symmetric, g.fit.passes), (h.taps, h.symmetric, h.fit.passes));
            assert_eq!((g.fit.magls_db.to_bits(), g.fit.ls_db.to_bits()), (h.fit.magls_db.to_bits(), h.fit.ls_db.to_bits()));
            assert_eq!(g.filters.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), h.filters.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        // no temporary files left behind
        assert!(d.names().iter().all(|n| !n.ends_with(".tmp")), "{:?}", d.names());
    }

    #[test]
    fn another_key_or_rate_is_a_miss() {
        let d = TmpDir::new("miss");
        assert!(load_set(&d.0, &KEY).is_none(), "empty cache");
        save_set(&d.0, &KEY, &fake_set(1)).unwrap();
        save_sh(&d.0, &KEY, 48000, &fake_sh(4)).unwrap();
        for k in [Key { sofa: 0x2223, ..KEY }, Key { build: 0x3334, ..KEY }, Key { path: 0x1112, ..KEY }] {
            assert!(load_set(&d.0, &k).is_none(), "{k:?}");
            assert!(load_sh(&d.0, &k, 48000).is_none(), "{k:?}");
            assert!(!has_sh(&d.0, &k, 48000), "{k:?}");
        }
        assert!(load_sh(&d.0, &KEY, 44100).is_none() && !has_sh(&d.0, &KEY, 44100));
        // a file renamed to another key's name is still a miss (the header holds the key)
        let other = Key { sofa: 0x9999, ..KEY };
        std::fs::copy(d.0.join(KEY.set_name()), d.0.join(other.set_name())).unwrap();
        assert!(load_set(&d.0, &other).is_none());
    }

    #[test]
    fn corruption_is_a_miss_and_a_new_save_repairs_it() {
        let d = TmpDir::new("corrupt");
        let s = fake_set(2);
        save_set(&d.0, &KEY, &s).unwrap();
        save_sh(&d.0, &KEY, 48000, &fake_sh(6)).unwrap();
        let set_path = d.0.join(KEY.set_name());
        let sh_path = d.0.join(KEY.sh_name(48000));
        let good = std::fs::read(&set_path).unwrap();
        let good_sh = std::fs::read(&sh_path).unwrap();
        let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
        for at in [0, 9, 20, HEADER - 1, HEADER, HEADER + 100, good.len() - 1] {
            let mut b = good.clone();
            b[at] ^= 0x10;
            cases.push(("flipped byte", b));
        }
        cases.push(("truncated", good[..good.len() - 3].to_vec()));
        cases.push(("header only", good[..HEADER].to_vec()));
        cases.push(("short header", good[..HEADER / 2].to_vec()));
        cases.push(("empty", Vec::new()));
        let mut longer = good.clone();
        longer.push(0);
        cases.push(("extended", longer));
        for (what, bytes) in cases {
            std::fs::write(&set_path, &bytes).unwrap();
            assert!(load_set(&d.0, &KEY).is_none(), "set: {what}");
        }
        let mut b = good_sh.clone();
        b[HEADER + 50] ^= 1;
        std::fs::write(&sh_path, &b).unwrap();
        assert!(load_sh(&d.0, &KEY, 48000).is_none(), "sh: flipped payload byte");
        assert!(has_sh(&d.0, &KEY, 48000), "has_sh reads the header and length only");
        std::fs::write(&sh_path, &good_sh[..good_sh.len() - 1]).unwrap();
        assert!(!has_sh(&d.0, &KEY, 48000), "truncated");
        // the rebuild's save replaces the bad file
        save_set(&d.0, &KEY, &s).unwrap();
        same_set(&s, &load_set(&d.0, &KEY).expect("repaired"));
    }

    /// KEMAR from disk renders exactly as KEMAR built now (release only: the
    /// tables take minutes unoptimised).
    #[cfg(not(debug_assertions))]
    #[test]
    fn kemar_from_disk_renders_identically() {
        const KEMAR: &str = "/usr/share/libmysofa/default.sofa";
        if !Path::new(KEMAR).exists() {
            eprintln!("skipped: {KEMAR} missing");
            return;
        }
        let d = TmpDir::new("kemar");
        let key = Key::of(KEMAR).unwrap();
        let built = crate::hrtf::set(KEMAR).unwrap();
        save_set(&d.0, &key, &built).unwrap();
        let t0 = std::time::Instant::now();
        let loaded = load_set(&d.0, &key).expect("hit");
        let ms_set = t0.elapsed().as_secs_f64() * 1e3;
        same_set(&built, &loaded);
        // filters anywhere, at two rates: bit-identical
        let dirs: Vec<(f64, f64)> = (0..40).map(|i| (i as f64 * 37.0 - 180.0, (i as f64 * 13.0) % 120.0 - 40.0)).collect();
        for rate in [44100.0, 192000.0] {
            let (a, b) = (crate::hrtf::filters_at(&built, &dirs, rate), crate::hrtf::filters_at(&loaded, &dirs, rate));
            assert_eq!(a.0, b.0);
            assert!(a.1.iter().zip(&b.1).all(|(x, y)| x.to_bits() == y.to_bits()), "filters differ at {rate}");
        }
        let sh = crate::hrtf::build_headphone_sh(&built, 192000.0).unwrap();
        save_sh(&d.0, &key, 192000, &sh).unwrap();
        let t0 = std::time::Instant::now();
        let back = load_sh(&d.0, &key, 192000).expect("hit");
        let ms_sh = t0.elapsed().as_secs_f64() * 1e3;
        assert!(back.filters.iter().zip(&sh.filters).all(|(x, y)| x.to_bits() == y.to_bits()));
        let size = |n: String| std::fs::metadata(d.0.join(n)).unwrap().len() as f64 / 1e6;
        eprintln!(
            "KEMAR: set {:.2} MB loaded in {ms_set:.1} ms; SH at 192 kHz {:.2} MB loaded in {ms_sh:.1} ms",
            size(key.set_name()),
            size(key.sh_name(192000))
        );
    }

    #[test]
    fn a_new_write_deletes_other_builds_of_the_same_path_only() {
        let d = TmpDir::new("prune");
        let old_build = Key { build: 0x3330, ..KEY };
        let old_sofa = Key { sofa: 0x2220, ..KEY };
        let other_path = Key { path: 0x1110, ..KEY };
        // older files as a previous build left them (saving them here would prune each other)
        for k in [old_build, old_sofa] {
            std::fs::write(d.0.join(k.set_name()), b"old").unwrap();
            std::fs::write(d.0.join(k.sh_name(96000)), b"old").unwrap();
        }
        std::fs::write(d.0.join(format!("{}.123.0.tmp", old_build.sh_name(48000))), b"crashed write").unwrap();
        save_set(&d.0, &other_path, &fake_set(3)).unwrap();
        save_sh(&d.0, &other_path, 96000, &fake_sh(3)).unwrap();
        save_sh(&d.0, &KEY, 44100, &fake_sh(3)).unwrap();
        save_set(&d.0, &KEY, &fake_set(3)).unwrap();
        let mut want = vec![KEY.set_name(), KEY.sh_name(44100), other_path.set_name(), other_path.sh_name(96000)];
        want.sort();
        assert_eq!(d.names(), want);
        assert!(load_set(&d.0, &other_path).is_some(), "another SOFA path's files stay usable");
    }

    #[test]
    fn a_graphic_fir_round_trips_through_the_disk_cache() {
        let d = TmpDir::new("geq");
        let key = geq_key(0x1234);
        let taps: Vec<f32> = (0..777).map(|k| (k as f32 * 0.37).sin() * 0.5).collect();
        save_geq(&d.0, &key, 96000, &taps, 0.034).unwrap();
        let (t, dev) = load_geq(&d.0, &key, 96000).expect("on disk");
        assert!(t == taps && dev == 0.034);
        assert!(load_geq(&d.0, &key, 48000).is_none(), "another rate");
        assert!(load_geq(&d.0, &Key { build: 1, ..key }, 96000).is_none(), "another build");
        assert!(load_geq(&d.0, &geq_key(0x1235), 96000).is_none(), "another curve");
    }
}
