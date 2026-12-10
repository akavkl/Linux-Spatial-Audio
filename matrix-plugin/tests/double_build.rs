//! The worker builds a configuration once. Its 1 s poll of the config files
//! (for hand edits) can build a new active file before the instance's
//! `Serial` control asks for that serial; the request must not build it again
//! (a second, identical design would be crossfaded in up to a second later).
//! Every build rewrites the status file through a rename, so its inode counts
//! the builds.

use std::os::unix::fs::MetadataExt;
use std::time::Duration;

use master_ambisonics::ladspa_descriptor;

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
    let inode = || std::fs::metadata(&status).map(|m| m.ino()).unwrap_or(0);
    std::thread::sleep(Duration::from_millis(1300)); // the rewrite after activate

    // A new active file, and no Serial yet: the poll builds it.
    active(2);
    std::thread::sleep(Duration::from_millis(1300));
    let text = std::fs::read_to_string(&status).unwrap_or_default();
    assert!(text.contains("serial=2\n"), "the poll did not build serial 2:\n{text}");
    let built = inode();

    // Now the control asks for serial 2.
    ports[serial_port][0] = 2.0;
    for _ in 0..4 {
        run();
        std::thread::sleep(Duration::from_millis(400));
    }
    assert_eq!(inode(), built, "serial 2 was built again when its request arrived");
    assert_eq!(ports[serial_port + 1][0], 2.0, "Applied");
    unsafe { (desc.cleanup.unwrap())(h) };
    let _ = std::fs::remove_dir_all(&dir);
}
