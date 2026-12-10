//! The EQ tab: a device's per-speaker EQ. The type (off, GraphicEQ,
//! ParametricEQ), the all-channels toggle, and per channel (or "all") the
//! curve as text, pasted, written or imported, with its warnings and a plot
//! of what plays (`eq::response_db` at the device's rate). Held until Apply.

use std::path::Path;

use eframe::egui;

use crate::config::Mode;
use crate::eq::{self, Kind};
use crate::gui::model::{EQ_ALL, Model};
use crate::positions::NAMES;

/// Points per plot, log-spaced from 20 Hz to 20 kHz (below half the rate).
pub const PLOT_POINTS: usize = 256;

/// The tab's state between frames.
#[derive(Default)]
pub struct EqView {
    /// The channel shown (a position, or `EQ_ALL`).
    pub slot: Option<usize>,
    /// The last import's error.
    pub note: String,
}

/// What a curve's plot shows: (Hz, dB), and the parser's warnings.
pub struct Plot {
    pub points: Vec<(f64, f64)>,
    pub warnings: Vec<String>,
}

/// The plot's frequencies: `PLOT_POINTS` log-spaced from 20 Hz to 20 kHz,
/// held below half the rate.
fn plot_freqs(rate: f64) -> impl Iterator<Item = f64> {
    let hi = 20000f64.min(0.49 * rate);
    (0..PLOT_POINTS).map(move |i| 20.0 * (hi / 20.0).powf(i as f64 / (PLOT_POINTS - 1) as f64))
}

/// The plot of `slot`'s `kind` curve as `model` holds it: the curve the
/// plugin will play at the device's rate.
pub fn plot_of(model: &Model, kind: Kind, slot: usize) -> Plot {
    let c = eq::parse(kind, model.curve(kind, slot));
    let rate = model.eq_rate();
    Plot { points: plot_freqs(rate).map(|f| (f, eq::response_db(&c, f, rate))).collect(), warnings: c.warnings }
}

/// Reads `path` (lossily, as the plugin reads curves) and holds its text as
/// `slot`'s `kind` curve.
pub fn import(model: &mut Model, kind: Kind, slot: usize, path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    model.set_curve(kind, slot, String::from_utf8_lossy(&bytes).into_owned());
    Ok(())
}

fn type_label(kind: Kind) -> &'static str {
    match kind {
        Kind::Graphic => "GraphicEQ",
        Kind::Parametric => "ParametricEQ",
    }
}

/// A slot's name; in headphones mode FL and FR are the ears.
fn slot_name(slot: usize, ears: bool) -> String {
    match slot {
        EQ_ALL => "All channels".into(),
        i if ears && NAMES[i] == "FL" => "FL (left ear)".into(),
        i if ears && NAMES[i] == "FR" => "FR (right ear)".into(),
        i => NAMES[i].into(),
    }
}

pub fn show(ui: &mut egui::Ui, model: &mut Model, view: &mut EqView) {
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| body(ui, model, view));
}

fn body(ui: &mut egui::Ui, model: &mut Model, view: &mut EqView) {
    let kind = model.eq_type();
    ui.horizontal(|ui| {
        ui.label("EQ:");
        for (k, label) in [(None, "Off"), (Some(Kind::Graphic), "GraphicEQ"), (Some(Kind::Parametric), "ParametricEQ")] {
            if ui.radio(kind == k, label).clicked() {
                model.set_eq_type(k);
            }
        }
        ui.separator();
        let mut all = model.eq_all();
        if ui.checkbox(&mut all, "One curve on every channel").changed() {
            model.set_eq_all(all);
        }
    });
    let (warn, err) = (ui.visuals().warn_fg_color, ui.visuals().error_fg_color);
    let ears = model.effective_mode() == Some(Mode::Headphones);
    for (k, slot, e) in model.eq_errors() {
        ui.colored_label(err, format!("{} {}: {e}", type_label(k), slot_name(slot, ears)));
    }
    let Some(kind) = model.eq_type() else {
        ui.label("No EQ plays on this device.");
        return;
    };
    let slots = if model.eq_all() { vec![EQ_ALL] } else { model.eq_channels() };
    let Some(&first) = slots.first() else {
        ui.label("This device has no channels to set a curve for.");
        return;
    };
    if !view.slot.is_some_and(|s| slots.contains(&s)) {
        view.slot = Some(first);
    }
    ui.horizontal_wrapped(|ui| {
        for &s in &slots {
            let name = slot_name(s, ears);
            let label = if model.curve(kind, s).trim().is_empty() { name } else { format!("{name} •") };
            if ui.add(egui::Button::selectable(view.slot == Some(s), label)).clicked() {
                view.slot = Some(s);
            }
        }
    });
    let slot = view.slot.unwrap_or(first);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.strong(format!("{} {}", type_label(kind), slot_name(slot, ears)));
        if ui.button("Import…").clicked()
            && let Some(p) = rfd::FileDialog::new().add_filter("EqualizerAPO / AutoEQ text", &["txt"]).add_filter("All files", &["*"]).pick_file()
        {
            view.note = import(model, kind, slot, &p).err().unwrap_or_default();
        }
        if !view.note.is_empty() {
            ui.colored_label(err, &view.note);
        }
    });
    let plot = plot_of(model, kind, slot);
    draw(ui, &plot.points);
    for w in &plot.warnings {
        ui.colored_label(warn, format!("warning: {w}"));
    }
    let hint = match kind {
        Kind::Graphic => "Paste or write a GraphicEQ line, e.g. GraphicEQ: 20 2; 150 2; 400 -3; 20000 -3",
        Kind::Parametric => "Paste or write ParametricEQ filters, one per line, e.g. Filter 1: ON PK Fc 100 Hz Gain -3 dB Q 2",
    };
    let mut text = model.curve(kind, slot).to_string();
    let edit = egui::TextEdit::multiline(&mut text).code_editor().desired_rows(12).desired_width(f32::INFINITY).hint_text(hint).id_salt(("eq-curve", kind, slot));
    if ui.add(edit).changed() {
        model.set_curve(kind, slot, text);
    }
}

/// The curve as magnitude in dB over log frequency, on a grid.
fn draw(ui: &mut egui::Ui, points: &[(f64, f64)]) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 200.0), egui::Sense::hover());
    let (Some(&(f0, _)), Some(&(f1, _))) = (points.first(), points.last()) else { return };
    let p = ui.painter_at(rect);
    let v = ui.visuals();
    p.rect_filled(rect, 2.0, v.extreme_bg_color);
    let grid = egui::Stroke::new(1.0, v.widgets.noninteractive.bg_stroke.color);
    let (text, font) = (v.weak_text_color(), egui::FontId::proportional(11.0));
    // The span in 6 dB steps from the largest finite value, at most 60 dB.
    let peak = points.iter().map(|q| q.1.abs()).filter(|d| d.is_finite()).fold(0.0, f64::max).min(60.0);
    let r = ((peak / 6.0).ceil().max(1.0) * 6.0) as f32;
    let x = |f: f64| rect.left() + ((f / f0).ln() / (f1 / f0).ln()) as f32 * rect.width();
    let y = |db: f32| rect.center().y - db.clamp(-r, r) / r * (rect.height() / 2.0 - 8.0);
    for f in [50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0] {
        if f > f0 && f < f1 {
            let fx = x(f);
            p.line_segment([egui::pos2(fx, rect.top()), egui::pos2(fx, rect.bottom())], grid);
            let label = if f >= 1000.0 { format!("{}k", f / 1000.0) } else { format!("{f}") };
            p.text(egui::pos2(fx + 2.0, rect.bottom() - 2.0), egui::Align2::LEFT_BOTTOM, label, font.clone(), text);
        }
    }
    for k in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
        let db = k * r;
        let py = y(db);
        p.line_segment([egui::pos2(rect.left(), py), egui::pos2(rect.right(), py)], grid);
        let label = if db == 0.0 { "0 dB".to_string() } else { format!("{db:+} dB") };
        p.text(egui::pos2(rect.left() + 2.0, py - 1.0), egui::Align2::LEFT_BOTTOM, label, font.clone(), text);
    }
    let line: Vec<egui::Pos2> = points.iter().map(|&(f, d)| egui::pos2(x(f), y(if d.is_finite() { d as f32 } else { -r }))).collect();
    p.add(egui::Shape::line(line, egui::Stroke::new(2.0, v.selection.stroke.color)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::position_index;
    use crate::gui::model::{Scope, active_text};

    fn fl() -> usize {
        position_index("FL").unwrap()
    }

    #[test]
    fn the_plot_is_the_curve_that_plays() {
        // At the device's rate: at 96 kHz the 25 kHz peak plays (at 48 kHz it is dropped).
        let active = format!("{}clock_rate=96000\n", active_text("dev", "FL,FR", "speakers"));
        let mut m = Model::load(Scope::Device("dev".into()), "[device \"dev\"]\neq = parametric\n", Some(&active));
        let text = "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1\nFilter 2: ON PK Fc 25000 Hz Gain 12 dB Q 0.5\n";
        m.set_curve(Kind::Parametric, fl(), text.into());
        let plot = plot_of(&m, Kind::Parametric, fl());
        let c = eq::parse(Kind::Parametric, text);
        assert!(eq::biquad(&c.filters[1], 96000.0).is_some() && eq::biquad(&c.filters[1], 48000.0).is_none());
        assert_eq!(plot.points.len(), PLOT_POINTS);
        assert_eq!(plot.points[0].0, 20.0);
        assert!((plot.points[PLOT_POINTS - 1].0 - 20000.0).abs() < 1e-6);
        for &(f, db) in &plot.points {
            assert_eq!(db, eq::response_db(&c, f, 96000.0), "{f} Hz");
        }
        let last = plot.points[PLOT_POINTS - 1];
        assert!(last.1 - eq::response_db(&c, last.0, 48000.0) > 3.0, "the peak plays at the device's rate: {last:?}");
        // A GraphicEQ: its interpolation, and the parser's warnings.
        let g = "GraphicEQ: 20 1; 1000 -3; 20000 2\nnot a curve line\n";
        m.set_curve(Kind::Graphic, fl(), g.into());
        let plot = plot_of(&m, Kind::Graphic, fl());
        let c = eq::parse(Kind::Graphic, g);
        for &(f, db) in &plot.points {
            assert_eq!(db, eq::graphic_db(&c.points, f), "{f} Hz");
        }
        assert!(!c.warnings.is_empty());
        assert_eq!(plot.warnings, c.warnings);
    }

    #[test]
    fn an_imported_file_is_held_as_its_text() {
        let dir = std::env::temp_dir().join(format!("sa-eq-import-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // AutoEQ's file as downloaded, CRLF and a byte that is not UTF-8 in a
        // comment: read as the plugin reads curves.
        let path = dir.join("ParametricEQ.txt");
        std::fs::write(&path, b"Preamp: -6.2 dB\r\n# \xE9\r\nFilter 1: ON LSC Fc 105 Hz Gain 5.8 dB Q 0.70\r\n").unwrap();
        let mut m = Model::load(Scope::Device("dev".into()), "", Some(&active_text("dev", "FL,FR", "speakers")));
        import(&mut m, Kind::Parametric, fl(), &path).unwrap();
        assert_eq!(m.curve(Kind::Parametric, fl()), "Preamp: -6.2 dB\r\n# \u{FFFD}\r\nFilter 1: ON LSC Fc 105 Hz Gain 5.8 dB Q 0.70\r\n");
        let err = import(&mut m, Kind::Parametric, position_index("FR").unwrap(), &dir.join("missing.txt")).unwrap_err();
        assert!(err.starts_with("cannot read"), "{err}");
        assert_eq!(m.curve_writes().len(), 1, "nothing held for the file that could not be read");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
