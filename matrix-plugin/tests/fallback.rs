//! A new instance whose speaker distances are rejected renders the device's
//! design without them (user, 2026-12-07). When the HRTF tables are not built
//! yet (the first instance after every update) it starts on that design's
//! panning stand-in; its worker must then build the design itself, not only
//! retry the rejected configuration and leave the stand-in playing.

use std::time::{Duration, Instant};

use master_ambisonics::ladspa_descriptor;

#[test]
fn a_rejected_new_instance_completes_its_fallback() {
    let dir = std::env::temp_dir().join(format!("spatial-audio-fallback-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
    }
    // FR 2400 m: the crosstalk filters cannot hold that delay (v2.2.0's live check).
    std::fs::write(dir.join("settings.ini"), "[global]\nmode = speakers\n[device \"test\"]\ndistances = FL:2, FR:2400\n").unwrap();
    std::fs::write(dir.join("active"), "[spatial-audio-active]\nserial=1\ndevice=test\npositions=FL,FR\ntype=speakers\n").unwrap();

    let desc = unsafe { &*ladspa_descriptor(0) };
    let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; 1024]).collect();
    let h = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
    assert!(!h.is_null());
    for (p, buf) in ports.iter_mut().enumerate() {
        unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
    }
    unsafe { (desc.activate.unwrap())(h) };
    let status = dir.join("spatial-audio").join("master.status");
    let start = Instant::now();
    let mut text = String::new();
    let done = loop {
        text = std::fs::read_to_string(&status).unwrap_or(text);
        let rendering = text.lines().find_map(|l| l.strip_prefix("rendering=")).unwrap_or("");
        let error = text.lines().find_map(|l| l.strip_prefix("error=")).unwrap_or("");
        if rendering.contains("by crosstalk cancellation") && error.contains("rendering without the speaker distances and levels") {
            break true;
        }
        if start.elapsed() > Duration::from_secs(40) {
            break false;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    unsafe { (desc.cleanup.unwrap())(h) };
    let _ = std::fs::remove_dir_all(&dir);
    assert!(done, "after 40 s the status is still:\n{text}");
}
