//! Waiting for the plugins to apply a change: the rules of the Python
//! command's `settle()`, as a state machine the command drives in a blocking
//! loop and the GUI drives from events.

use std::time::Duration;

use crate::state::{Kv, PLUGINS};

pub const TIMEOUT: Duration = Duration::from_secs(15);

pub const MSG_REACTIVATE: &str = "re-activating the Master so PipeWire reads the new latency (a short gap)";
pub const MSG_NOTHING: &str = "nothing is playing: the plugins check this setting when playback starts (see spatial-audio status)";
pub const MSG_TIMEOUT: &str = "note: the plugins didn't confirm the change within 15 s (see spatial-audio status)";
pub const MSG_UNREACHABLE: &str = "note: the WirePlumber script isn't reachable; the change applies within about a second anyway";

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Wait,
    NothingPlaying,
    /// Every running plugin reports the new serial.
    Done { reactivate: bool, errors: Vec<String> },
    TimedOut,
}

/// One wait for a change made when the active serial was `before`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settle {
    pub before: u64,
    /// Bit i: `PLUGINS[i]`'s sink was running when the wait began.
    pub running: u8,
}

impl Settle {
    /// `running`: the running plugins as a bitmask over `PLUGINS`; `None`
    /// when PipeWire could not be asked, so all three count.
    pub fn new(before: u64, running: Option<u8>) -> Settle {
        Settle { before, running: running.unwrap_or(0b111) }
    }

    pub fn step(&self, active_serial: u64, statuses: &[Kv; 3], elapsed: Duration) -> Outcome {
        if self.running == 0 {
            return Outcome::NothingPlaying;
        }
        let serial = active_serial.to_string();
        let mut present = (0..3).filter(|&i| self.running >> i & 1 != 0 && !statuses[i].is_empty()).peekable();
        if active_serial > self.before && present.peek().is_some() && present.clone().all(|i| statuses[i].get("serial") == Some(serial.as_str())) {
            let reactivate = present.any(|i| {
                let s = &statuses[i];
                s.get("reported_latency").is_some() && s.get("latency_samples") != s.get("reported_latency")
            });
            return Outcome::Done { reactivate, errors: plugin_errors(statuses, self.running) };
        }
        if elapsed >= TIMEOUT { Outcome::TimedOut } else { Outcome::Wait }
    }
}

/// "<plugin>: <error>" for every running plugin whose status has an error.
pub fn plugin_errors(statuses: &[Kv; 3], running: u8) -> Vec<String> {
    (0..3)
        .filter(|&i| running >> i & 1 != 0)
        .filter_map(|i| statuses[i].get("error").map(|e| format!("{}: {e}", PLUGINS[i])))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kv(text: &str) -> Kv {
        Kv::parse(text)
    }

    fn statuses(master: &str, decoder: &str, objects: &str) -> [Kv; 3] {
        [kv(master), kv(decoder), kv(objects)]
    }

    const T0: Duration = Duration::ZERO;

    #[test]
    fn error_exit_after_reactivation() {
        let st = statuses("serial=6\nerror=filter too long\n", "serial=6\nlatency_samples=188\nreported_latency=48\n", "");
        assert_eq!(
            Settle::new(5, Some(0b011)).step(6, &st, T0),
            Outcome::Done { reactivate: true, errors: vec!["master: filter too long".into()] }
        );
    }

    #[test]
    fn success() {
        let st = statuses("serial=6\nlatency_samples=48\nreported_latency=48\n", "serial=6\nlatency_samples=48\nreported_latency=48\n", "");
        assert_eq!(Settle::new(5, Some(0b011)).step(6, &st, T0), Outcome::Done { reactivate: false, errors: vec![] });
    }

    #[test]
    fn nothing_playing() {
        assert_eq!(Settle::new(5, Some(0)).step(5, &statuses("", "", ""), T0), Outcome::NothingPlaying);
    }

    #[test]
    fn pipewire_unknown_counts_all_three() {
        let st = statuses("serial=6\n", "", "");
        assert_eq!(Settle::new(5, None).running, 0b111);
        assert_eq!(Settle::new(5, None).step(6, &st, T0), Outcome::Done { reactivate: false, errors: vec![] });
    }

    #[test]
    fn waits_for_old_serial() {
        let s = Settle::new(5, Some(0b001));
        let st = statuses("serial=5\n", "", "");
        assert_eq!(s.step(6, &st, T0), Outcome::Wait);
        assert_eq!(s.step(6, &st, TIMEOUT), Outcome::TimedOut);
        assert_eq!(s.step(5, &statuses("serial=5\n", "", ""), T0), Outcome::Wait, "the active serial has not moved yet");
    }

    #[test]
    fn missing_status_file_waits() {
        assert_eq!(Settle::new(5, Some(0b001)).step(6, &statuses("", "serial=6\n", ""), T0), Outcome::Wait);
    }

    #[test]
    fn a_missing_reported_latency_does_not_reactivate() {
        let st = statuses("serial=6\nlatency_samples=48\n", "", "");
        assert_eq!(Settle::new(5, Some(1)).step(6, &st, T0), Outcome::Done { reactivate: false, errors: vec![] });
    }

    #[test]
    fn errors_only_of_running_plugins() {
        let st = statuses("error=a\n", "error=b\n", "error=c\n");
        assert_eq!(plugin_errors(&st, 0b101), vec!["master: a".to_string(), "master_objects: c".into()]);
    }
}
