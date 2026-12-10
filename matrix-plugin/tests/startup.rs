//! Start-up: PipeWire calls `activate` right after `instantiate` on its main
//! thread, possibly before the instance's worker thread has run at all. The
//! status file must still record the latency PipeWire read at activation
//! (`reported_latency`): the `spatial-audio` command compares it with the
//! design's latency to decide whether PipeWire must re-activate the plugin.

use std::time::{Duration, Instant};

use master_ambisonics::ladspa_descriptor;

unsafe extern "C" {
    fn sched_getcpu() -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
}

#[test]
fn the_status_records_the_latency_read_at_activation() {
    let dir = std::env::temp_dir().join(format!("spatial-audio-startup-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
    }
    std::fs::write(dir.join("settings.ini"), "[global]\nmode = passthrough\n").unwrap();
    std::fs::write(dir.join("active"), "[spatial-audio-active]\nserial=1\ndevice=test\npositions=FL,FR\ntype=speakers\n").unwrap();

    // One CPU for this thread and the threads it starts: a new worker cannot
    // run before this thread sleeps, as when PipeWire's main thread goes on
    // from instantiate to activate at once.
    let cpu = unsafe { sched_getcpu() }.max(0) as usize;
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1 << (cpu % 64);
    assert_eq!(unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) }, 0);

    let desc = unsafe { &*ladspa_descriptor(0) };
    let status = dir.join("spatial-audio").join("master.status");
    for round in 0..3 {
        let _ = std::fs::remove_file(&status);
        let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; 1024]).collect();
        let h = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
        assert!(!h.is_null());
        for (p, buf) in ports.iter_mut().enumerate() {
            unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
        }
        unsafe { (desc.activate.unwrap())(h) };
        let latency = ports[desc.port_count as usize - 1][0];
        // The worker's rewrite after activate records it; it can run only once
        // this thread sleeps (30 s leaves room for a loaded machine).
        let start = Instant::now();
        let mut text = String::new();
        while start.elapsed() < Duration::from_secs(30) {
            text = std::fs::read_to_string(&status).unwrap_or_default();
            if text.contains("reported_latency=") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        unsafe { (desc.cleanup.unwrap())(h) };
        assert!(
            text.contains(&format!("reported_latency={}\n", latency as u32)),
            "round {round}: the status lacks reported_latency={latency}:\n{text}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
