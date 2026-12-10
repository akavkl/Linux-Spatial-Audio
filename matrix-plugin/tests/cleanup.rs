//! `cleanup` runs on PipeWire's main thread (every suspend and rate change
//! ends an instance) and joins the instance's worker. A worker in the middle
//! of a cold build (after an update the disk cache misses: the HRTF analysis
//! and the headphone filters take seconds) must stop at once, or PipeWire's
//! main thread waits for it.

use std::time::{Duration, Instant};

use master_ambisonics::ladspa_descriptor;

#[test]
fn cleanup_does_not_wait_for_a_cold_build() {
    let dir = std::env::temp_dir().join(format!("spatial-audio-cleanup-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
    }
    std::fs::write(dir.join("settings.ini"), "[global]\nmode = headphones\n").unwrap();
    std::fs::write(dir.join("active"), "[spatial-audio-active]\nserial=1\ndevice=test\npositions=FL,FR\ntype=headphones\n").unwrap();

    // master_decoder: the scene's headphone filters are the longest build.
    let desc = (0..3).map(|i| unsafe { &*ladspa_descriptor(i) }).find(|d| {
        unsafe { std::ffi::CStr::from_ptr(d.label) }.to_bytes() == b"master_decoder"
    });
    let desc = desc.expect("master_decoder");
    let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; 1024]).collect();
    let h = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
    assert!(!h.is_null());
    for (p, buf) in ports.iter_mut().enumerate() {
        unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
    }
    unsafe { (desc.activate.unwrap())(h) };
    std::thread::sleep(Duration::from_millis(50));
    let t = Instant::now();
    unsafe { (desc.cleanup.unwrap())(h) };
    let waited = t.elapsed();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(waited < Duration::from_millis(300), "cleanup waited {waited:?} for the worker's build");
}
