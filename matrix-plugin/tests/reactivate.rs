//! A pause runs `activate` again on the same instance (filter-graph's
//! impl_reset, after it has flushed the streams; this plugin has no
//! `deactivate`). LADSPA says activation re-initialises the plugin: nothing
//! played before the pause may come out after it (here an impulse still held
//! back by a 10 ms fixed latency and a filter).

use std::time::{Duration, Instant};

use master_ambisonics::ladspa_descriptor;

const N_POS: usize = 35;
const CALL: usize = 128;

#[test]
fn activate_starts_the_signal_over() {
    let dir = std::env::temp_dir().join(format!("spatial-audio-reactivate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
    }
    let taps: Vec<String> = (0..2000).map(|k| format!("{}", 0.01 * (1.0 - k as f64 / 2000.0))).collect();
    std::fs::write(dir.join("fir.txt"), format!("0 0 {}\n", taps.join(" "))).unwrap();
    std::fs::write(
        dir.join("settings.ini"),
        format!("[global]\nmode = passthrough\ntest_fir = {}\nlatency_ms = 10\n", dir.join("fir.txt").display()),
    )
    .unwrap();
    std::fs::write(dir.join("active"), "[spatial-audio-active]\nserial=1\ndevice=test\npositions=FL,FR\ntype=speakers\n").unwrap();

    let desc = unsafe { &*ladspa_descriptor(0) }; // master
    let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; CALL]).collect();
    let h = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
    assert!(!h.is_null());
    ports[2 * N_POS][0] = 1.0; // Serial
    for (p, buf) in ports.iter_mut().enumerate() {
        unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
    }
    unsafe { (desc.activate.unwrap())(h) };
    let run = |_ports: &mut Vec<Vec<f32>>| unsafe { (desc.run.unwrap())(h, CALL as _) };
    // Silence until the test filter's design is in place.
    let status = dir.join("spatial-audio").join("master.status");
    let start = Instant::now();
    loop {
        run(&mut ports);
        let text = std::fs::read_to_string(&status).unwrap_or_default();
        if ports[2 * N_POS + 1][0] == 1.0 && text.contains("test filters") {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "the test filter's design never applied:\n{text}");
        std::thread::sleep(Duration::from_millis(5));
    }
    for _ in 0..40 {
        run(&mut ports);
    }
    // An impulse, then a pause before its delayed output has come out.
    ports[0][0] = 0.5;
    run(&mut ports);
    ports[0][0] = 0.0;
    unsafe { (desc.activate.unwrap())(h) };
    let mut leaked = Vec::new();
    for call in 0..20 {
        run(&mut ports);
        for (o, out) in ports[N_POS..2 * N_POS].iter().enumerate() {
            if let Some(k) = out.iter().position(|&v| v != 0.0) {
                leaked.push((call, o, k, out[k]));
            }
        }
    }
    unsafe { (desc.cleanup.unwrap())(h) };
    let _ = std::fs::remove_dir_all(&dir);
    assert!(leaked.is_empty(), "audio from before the pause came out after it: {:?}", &leaked[..leaked.len().min(5)]);
}
