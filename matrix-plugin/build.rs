//! Build hash for the HRTF disk cache: XXH64 over the crate's sources
//! (`src/*.rs` sorted by name, `build.rs`, `Cargo.toml`, `Cargo.lock`), each
//! as name, length, bytes. Any source change gives a new key, so a cache file
//! is never read by code other than the code that wrote it (user, 2026-12-05).

include!("src/hash.rs");

fn main() {
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir("src")
        .expect("src")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .collect();
    files.sort();
    files.extend(["build.rs", "Cargo.toml", "Cargo.lock"].map(std::path::PathBuf::from));
    let mut all = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).unwrap_or_default();
        all.extend_from_slice(f.to_string_lossy().as_bytes());
        all.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        all.extend_from_slice(&bytes);
    }
    println!("cargo:rustc-env=SPATIAL_AUDIO_BUILD_HASH={:016x}", xxh64(&all));
    for p in ["src", "build.rs", "Cargo.toml", "Cargo.lock"] {
        println!("cargo:rerun-if-changed={p}");
    }
}
