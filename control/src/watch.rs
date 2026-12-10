//! inotify watches on the three places the command and the GUI read: the
//! settings file, the active-device file and the plugins' status files. All
//! three writers replace their files by rename, so whole directories are
//! watched and events are matched by file name. A directory that does not
//! exist yet is watched through its parent until it appears. A settings file
//! that is a symlink is watched at its target too, where it is written.

use std::ffi::OsString;
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};

use inotify::{Inotify, WatchDescriptor, WatchMask};

use crate::state::Paths;

pub const SETTINGS: u8 = 1;
pub const ACTIVE: u8 = 2;
pub const STATUS: u8 = 4;

/// One watched place: a directory, and the file in it (`None`: any `*.status`).
struct Target {
    dir: PathBuf,
    file: Option<OsString>,
    bit: u8,
    /// The directory's own watch, once it exists.
    wd: Option<WatchDescriptor>,
    /// The parent's watch while the directory does not exist.
    parent_wd: Option<WatchDescriptor>,
}

pub struct Watcher {
    inotify: Inotify,
    targets: Vec<Target>,
    buf: Vec<u8>,
}

impl Watcher {
    pub fn new(paths: &Paths) -> io::Result<Watcher> {
        let file_of = |p: &Path| p.file_name().map(OsString::from);
        let target = |dir: &Path, file: Option<OsString>, bit| Target { dir: dir.to_path_buf(), file, bit, wd: None, parent_wd: None };
        let mut w = Watcher {
            inotify: Inotify::init()?,
            targets: vec![
                target(parent(&paths.settings), file_of(&paths.settings), SETTINGS),
                target(parent(&paths.active), file_of(&paths.active), ACTIVE),
                target(&paths.status_dir, None, STATUS),
            ],
            buf: vec![0; 4096],
        };
        // A symlinked settings file is written where its target is (`ini::update`).
        if let Ok(real) = crate::ini::resolve(&paths.settings)
            && real != paths.settings
        {
            w.targets.push(target(parent(&real), file_of(&real), SETTINGS));
        }
        for i in 0..w.targets.len() {
            w.arm(i);
        }
        Ok(w)
    }

    /// Watch target `i`'s directory, or its parent while it does not exist.
    /// Returns true when the directory itself is now watched.
    fn arm(&mut self, i: usize) -> bool {
        let dir = self.targets[i].dir.clone();
        if let Ok(wd) = self.inotify.watches().add(&dir, WatchMask::CLOSE_WRITE | WatchMask::MOVED_TO | WatchMask::CREATE) {
            self.targets[i].wd = Some(wd);
            self.targets[i].parent_wd = None;
            return true;
        }
        self.targets[i].wd = None;
        self.targets[i].parent_wd = self.inotify.watches().add(parent(&dir), WatchMask::CREATE | WatchMask::MOVED_TO).ok();
        false
    }

    /// The inotify file descriptor (non-blocking), for a loop to watch.
    pub fn fd(&self) -> RawFd {
        self.inotify.as_raw_fd()
    }

    /// The bits of the files that changed since the last call; never blocks.
    pub fn drain(&mut self) -> u8 {
        let mut bits = 0;
        let mut rearm: Vec<usize> = Vec::new();
        loop {
            let events = match self.inotify.read_events(&mut self.buf) {
                Ok(ev) => ev,
                Err(_) => break, // WouldBlock: nothing more to read
            };
            let mut any = false;
            for ev in events {
                any = true;
                for (i, t) in self.targets.iter_mut().enumerate() {
                    if t.wd.as_ref() == Some(&ev.wd) {
                        if ev.mask.contains(inotify::EventMask::IGNORED) {
                            // The directory went away: watch for it again.
                            t.wd = None;
                            rearm.push(i);
                            continue;
                        }
                        let matches = match (&t.file, ev.name) {
                            (Some(f), Some(n)) => f.as_os_str() == n,
                            (None, Some(n)) => n.to_string_lossy().ends_with(".status"),
                            _ => false,
                        };
                        if matches {
                            bits |= t.bit;
                        }
                    } else if t.parent_wd.as_ref() == Some(&ev.wd) && ev.name.is_some_and(|n| Some(n) == t.dir.file_name()) {
                        rearm.push(i);
                    }
                }
            }
            if !any {
                break;
            }
        }
        for i in rearm {
            if self.arm(i) {
                bits |= SETTINGS | ACTIVE | STATUS;
            }
        }
        bits
    }
}

fn parent(p: &Path) -> &Path {
    p.parent().unwrap_or(Path::new("/"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sa-watch-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn paths(root: &Path) -> Paths {
        Paths { settings: root.join("cfg/settings.ini"), active: root.join("state/active"), status_dir: root.join("run/spatial-audio") }
    }

    /// Drains until `want` is seen or a second passes (events are asynchronous).
    fn wait_for(w: &mut Watcher, want: u8) -> u8 {
        let start = Instant::now();
        let mut got = 0;
        while got & want != want && start.elapsed() < Duration::from_secs(1) {
            got |= w.drain();
            std::thread::sleep(Duration::from_millis(5));
        }
        got
    }

    fn replace(path: &Path, text: &str) {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, text).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    #[test]
    fn rename_into_place_is_seen() {
        let root = temp("rename");
        let p = paths(&root);
        for d in [p.settings.parent().unwrap(), p.active.parent().unwrap(), &p.status_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        let mut w = Watcher::new(&p).unwrap();
        assert_eq!(w.drain(), 0);
        replace(&p.settings, "[global]\n");
        assert_eq!(wait_for(&mut w, SETTINGS) & SETTINGS, SETTINGS);
        replace(&p.active, "serial=1\n");
        assert_eq!(wait_for(&mut w, ACTIVE) & ACTIVE, ACTIVE);
        replace(&p.status_dir.join("master.status"), "serial=1\n");
        assert_eq!(wait_for(&mut w, STATUS) & STATUS, STATUS);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn unrelated_files_are_ignored() {
        let root = temp("unrelated");
        let p = paths(&root);
        for d in [p.settings.parent().unwrap(), p.active.parent().unwrap(), &p.status_dir] {
            std::fs::create_dir_all(d).unwrap();
        }
        let mut w = Watcher::new(&p).unwrap();
        std::fs::write(p.settings.parent().unwrap().join("other.ini"), "x").unwrap();
        std::fs::write(p.active.parent().unwrap().join("default-nodes"), "x").unwrap();
        std::fs::write(p.status_dir.join("notes.txt"), "x").unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(w.drain(), 0);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_settings_file_behind_a_symlink_is_watched_where_it_is_written() {
        // The writers write through a symlinked settings.ini to its target,
        // in another directory.
        let root = temp("symlink");
        let p = paths(&root);
        for d in [p.settings.parent().unwrap(), p.active.parent().unwrap(), &p.status_dir, &root.join("real")] {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(root.join("real/settings.ini"), "[global]\n").unwrap();
        std::os::unix::fs::symlink(root.join("real/settings.ini"), &p.settings).unwrap();
        let mut w = Watcher::new(&p).unwrap();
        crate::ini::write_edits(&p.settings, &[crate::ini::Edit::Set { device: None, key: "mode".into(), value: "auto".into() }]).unwrap();
        assert_eq!(wait_for(&mut w, SETTINGS) & SETTINGS, SETTINGS);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn watch_picks_up_a_directory_created_later() {
        let root = temp("later");
        let p = paths(&root);
        std::fs::create_dir_all(p.settings.parent().unwrap()).unwrap();
        std::fs::create_dir_all(p.active.parent().unwrap()).unwrap();
        std::fs::create_dir_all(p.status_dir.parent().unwrap()).unwrap();
        let mut w = Watcher::new(&p).unwrap();
        std::fs::create_dir_all(&p.status_dir).unwrap();
        wait_for(&mut w, STATUS);
        replace(&p.status_dir.join("master.status"), "serial=1\n");
        assert_eq!(wait_for(&mut w, STATUS) & STATUS, STATUS);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
