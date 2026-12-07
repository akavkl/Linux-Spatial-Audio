//! One GUI at a time: an exclusive lock on a file in the runtime directory,
//! held for the life of the process (the kernel releases it on exit, crashes
//! included).

use std::fs::File;
use std::path::{Path, PathBuf};

/// `$XDG_RUNTIME_DIR/spatial-audio-gui.lock` (`/tmp` when unset).
pub fn lock_path() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp")).join("spatial-audio-gui.lock")
}

/// The lock, held while the returned file lives; an error when another GUI holds it.
pub fn acquire(path: &Path) -> Result<File, String> {
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => Err("already running".into()),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("cannot lock {}: {e}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_one_holder_at_a_time() {
        let path = std::env::temp_dir().join(format!("sa-gui-lock-{}", std::process::id()));
        let first = acquire(&path).expect("the first GUI gets the lock");
        assert_eq!(acquire(&path).unwrap_err(), "already running");
        drop(first);
        let again = acquire(&path).expect("free again once the first GUI is gone");
        drop(again);
        std::fs::remove_file(&path).unwrap();
    }
}
