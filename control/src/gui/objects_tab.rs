//! The Objects tab: Master Objects' 64 objects (position, gain, ramp,
//! distance effects). Edits are held until Apply, which sends every changed
//! object in one Props message, each object's Commit bumped last.

use eframe::egui;

use crate::pw::{N_OBJ, ObjValues, next_commit};

/// The objects' values with the held edits; bit n of `dirty`: object n edited.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObjHeld {
    pub values: ObjValues,
    pub dirty: u64,
}

impl ObjHeld {
    pub fn from(current: &ObjValues) -> ObjHeld {
        ObjHeld { values: *current, dirty: 0 }
    }

    pub fn set(&mut self, n: usize, c: usize, v: f32) {
        self.values[n][c] = v;
        self.dirty |= 1 << n;
    }

    /// Objects not edited follow the node's values.
    pub fn follow(&mut self, current: &ObjValues) {
        for (n, row) in current.iter().enumerate() {
            if self.dirty >> n & 1 == 0 {
                self.values[n] = *row;
            }
        }
    }

    /// Each edited object's six values and the Commit after the node's
    /// (`next_commit`), in object order.
    pub fn changes(&self, current: &ObjValues) -> Vec<(usize, [f32; 7])> {
        (0..N_OBJ)
            .filter(|&n| self.dirty >> n & 1 != 0)
            .map(|n| {
                let mut v = self.values[n];
                v[6] = next_commit(current[n][6]);
                (n, v)
            })
            .collect()
    }

    pub fn discard(&mut self, current: &ObjValues) {
        *self = ObjHeld::from(current);
    }
}

impl Default for ObjHeld {
    fn default() -> ObjHeld {
        ObjHeld { values: [[0.0; 7]; N_OBJ], dirty: 0 }
    }
}

pub fn show(ui: &mut egui::Ui, held: &mut ObjHeld, current: Option<&ObjValues>) {
    let Some(current) = current else {
        ui.label("Master Objects is not available (no master_objects node in PipeWire).");
        return;
    };
    held.follow(current);
    ui.weak("Positions are listener-relative in metres (x right, y up, z back). Object values are not saved: they reset when PipeWire restarts.");
    ui.add_space(6.0);
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        egui::Grid::new("objects").striped(true).num_columns(7).spacing([10.0, 4.0]).show(ui, |ui| {
            for t in ["Object", "X", "Y", "Z", "Gain", "Ramp", "Distance effects"] {
                ui.strong(t);
            }
            ui.end_row();
            for n in 0..N_OBJ {
                let edited = held.dirty >> n & 1 != 0;
                let label = format!("{}{}", n + 1, if edited { " •" } else { "" });
                ui.label(label);
                for (c, suffix, speed) in [(0, " m", 0.01), (1, " m", 0.01), (2, " m", 0.01), (3, "", 0.01), (4, " ms", 1.0)] {
                    let mut v = held.values[n][c] as f64;
                    let mut w = egui::DragValue::new(&mut v).speed(speed).suffix(suffix);
                    if c == 4 {
                        w = w.range(0.0..=f64::MAX).clamp_existing_to_range(false);
                    }
                    if ui.add(w).changed() && v.is_finite() {
                        held.set(n, c, v as f32);
                    }
                }
                let mut on = held.values[n][5] >= 0.5;
                if ui.checkbox(&mut on, "").changed() {
                    held.set(n, 5, if on { 1.0 } else { 0.0 });
                }
                ui.end_row();
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node() -> ObjValues {
        let mut v = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; N_OBJ];
        v[2][6] = 5.0;
        v[9][6] = 1.0;
        v
    }

    #[test]
    fn changes_bump_commit_and_keep_order() {
        let cur = node();
        let mut h = ObjHeld::from(&cur);
        assert!(h.changes(&cur).is_empty());
        h.set(9, 3, 0.5);
        h.set(2, 0, 1.5);
        h.set(2, 2, -2.0);
        assert_eq!(h.changes(&cur), vec![(2, [1.5, 0.0, -2.0, 1.0, 0.0, 0.0, 6.0]), (9, [0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 2.0])]);
        h.discard(&cur);
        assert_eq!((h.dirty, h.values), (0, cur));
    }

    #[test]
    fn the_commit_sent_always_changes_and_is_finite() {
        // From 2^24 up one more is the same f32; a NaN or infinite Commit left
        // by an app stays so: the plugin would apply neither.
        for cur in [16_777_216.0f32, 3.0e38, f32::MAX, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = node();
            v[0][6] = cur;
            let mut h = ObjHeld::from(&v);
            h.set(0, 0, 1.0);
            let sent = h.changes(&v)[0].1[6];
            assert!(sent.is_finite() && sent != cur, "{cur} -> {sent}");
        }
    }

    #[test]
    fn clean_rows_follow_the_node() {
        let mut cur = node();
        let mut h = ObjHeld::from(&cur);
        h.set(0, 0, 3.0);
        cur[0][0] = 9.0;
        cur[1][0] = 7.0;
        h.follow(&cur);
        assert_eq!((h.values[0][0], h.values[1][0]), (3.0, 7.0), "edited rows keep the edit");
    }
}
