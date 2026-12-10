//! The worker builds a configuration once. Its 1 s poll of the config files
//! (for hand edits) can build a new active file before the instance's
//! `Serial` control asks for that serial; the request must not build it again
//! (a second, identical design would be crossfaded in up to a second later).
//! Every build rewrites the status file through a rename. The status of the
//! poll's build is kept open, so no later file can get its inode (ext4 hands
//! a freed inode to the next new file): another inode at that path is a
//! rewrite. Waits for the worker are on conditions, with room for CPU load.

use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::time::{Duration, Instant};

use master_ambisonics::ladspa_descriptor;

/// Waits until `f` holds (the worker polls every second; 30 s leaves room
/// for a loaded machine).
fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(start.elapsed() < Duration::from_secs(30), "{what} within 30 s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_serial_the_poll_already_built_is_not_built_again() {
    let dir = std::env::temp_dir().join(format!("spatial-audio-double-build-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    unsafe {
        std::env::set_var("SPATIAL_AUDIO_CONFIG", dir.join("active"));
        std::env::set_var("SPATIAL_AUDIO_SETTINGS", dir.join("settings.ini"));
        std::env::set_var("XDG_RUNTIME_DIR", &dir);
        std::env::set_var("SPATIAL_AUDIO_CACHE", dir.join("cache"));
    }
    let active = |serial: u32| {
        let tmp = dir.join("active.tmp");
        std::fs::write(&tmp, format!("[spatial-audio-active]\nserial={serial}\ndevice=test\npositions=FL,FR\ntype=speakers\n")).unwrap();
        std::fs::rename(&tmp, dir.join("active")).unwrap();
    };
    std::fs::write(dir.join("settings.ini"), "[global]\nmode = passthrough\n").unwrap();
    active(1);

    let desc = unsafe { &*ladspa_descriptor(0) };
    let mut ports: Vec<Vec<f32>> = (0..desc.port_count).map(|_| vec![0.0f32; 256]).collect();
    let serial_port = desc.port_count as usize - 3;
    ports[serial_port][0] = 1.0;
    let h = unsafe { (desc.instantiate.unwrap())(desc, 48000) };
    assert!(!h.is_null());
    for (p, buf) in ports.iter_mut().enumerate() {
        unsafe { (desc.connect_port.unwrap())(h, p as _, buf.as_mut_ptr()) };
    }
    unsafe { (desc.activate.unwrap())(h) };
    let run = || unsafe { (desc.run.unwrap())(h, 256) };
    run();
    let status = dir.join("spatial-audio").join("master.status");
    let text = || std::fs::read_to_string(&status).unwrap_or_default();
    // The rewrite after activate (the latency PipeWire read).
    wait_until("the status rewritten after activate", || text().contains("reported_latency="));

    // A new active file, and no Serial yet: the poll builds it.
    active(2);
    wait_until("the poll's build of serial 2", || text().contains("serial=2\n"));
    let mut held = std::fs::File::open(&status).unwrap();
    let mut built = String::new();
    held.read_to_string(&mut built).unwrap();
    assert!(built.contains("serial=2\n"), "the status kept open is the poll's build:\n{built}");
    let built_ino = held.metadata().unwrap().ino();

    // Now the control asks for serial 2: the worker wakes at once.
    ports[serial_port][0] = 2.0;
    for _ in 0..4 {
        run();
        std::thread::sleep(Duration::from_millis(400));
    }
    assert_eq!(std::fs::metadata(&status).unwrap().ino(), built_ino, "serial 2 was built again when its request arrived");
    assert_eq!(ports[serial_port + 1][0], 2.0, "Applied");
    drop(held);
    unsafe { (desc.cleanup.unwrap())(h) };
    let _ = std::fs::remove_dir_all(&dir);
}
