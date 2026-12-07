//! The Settings tab: one row per settings key, with where its value comes
//! from (the scope's own, `[global]`'s, or the plugin's default) and a reset.

use eframe::egui;

use crate::config::Mode;
use crate::fmt::g;
use crate::gui::model::{KEYS, Model, Scope};
use crate::layouts::LAYOUTS;
use crate::lists::number;

/// The plugin's defaults (`config.rs`), shown when nothing is set.
const DEFAULTS: [&str; 8] = ["auto", "7.1.4", "auto", "0", "/usr/share/libmysofa/default.sofa", "0", "100", "1"];
const LABELS: [&str; 8] = [
    "Mode",
    "Target layout",
    "Virtual speakers",
    "Latency (ms)",
    "HRTF (SOFA file)",
    "LFE gain (dB)",
    "Object max distance (m)",
    "Object min distance (m)",
];
const MODES: [&str; 4] = ["auto", "headphones", "speakers", "passthrough"];

pub fn show(ui: &mut egui::Ui, model: &mut Model, bufs: &mut [String; 8]) {
    let errors = model.field_errors();
    let device = matches!(model.scope, Scope::Device(_));
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        egui::Grid::new("settings").num_columns(3).spacing([16.0, 10.0]).striped(true).show(ui, |ui| {
            for k in 0..KEYS.len() {
                let own = model.own(k);
                let inherited = model.inherited(k);
                let cur = own.clone().or_else(|| inherited.clone()).unwrap_or_else(|| DEFAULTS[k].to_string());
                ui.label(LABELS[k]);
                ui.vertical(|ui| {
                    value_widget(ui, model, bufs, k, &cur);
                    if let Some((_, e)) = errors.iter().find(|(i, _)| *i == k) {
                        ui.colored_label(ui.visuals().error_fg_color, e);
                    }
                });
                ui.horizontal(|ui| {
                    match (&own, device, &inherited) {
                        (Some(_), true, _) => ui.label("overrides global"),
                        (Some(_), false, _) => ui.label("set"),
                        (None, true, Some(v)) => ui.weak(format!("from global: {v}")),
                        (None, _, _) => ui.weak("default"),
                    };
                    if own.is_some() && ui.small_button("Reset").on_hover_text(if device { "use the global value" } else { "use the default" }).clicked() {
                        model.reset_key(k);
                    }
                });
                ui.end_row();
            }
        });
    });
}

/// The editor of `KEYS[k]`; edits become held edits of the model.
fn value_widget(ui: &mut egui::Ui, model: &mut Model, bufs: &mut [String; 8], k: usize, cur: &str) {
    match KEYS[k] {
        "mode" => {
            ui.horizontal(|ui| {
                for m in MODES {
                    if ui.radio(cur == m, m).clicked() {
                        model.set_key(k, m.to_string());
                    }
                }
            });
            let renders = match model.effective_mode() {
                Some(Mode::Headphones) => "renders: headphones".to_string(),
                Some(Mode::Speakers) => "renders: speakers".to_string(),
                Some(Mode::Passthrough) => "renders: pass-through".to_string(),
                None => "auto (resolved per device)".to_string(),
            };
            ui.weak(renders);
        }
        "target" => {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("target").selected_text(cur).show_ui(ui, |ui| {
                    for (name, list) in LAYOUTS {
                        if ui.selectable_label(cur == name, name).on_hover_text(list).clicked() {
                            model.set_key(k, name.to_string());
                        }
                    }
                });
                text(ui, model, bufs, k, cur, "or positions, e.g. FL,FR,SL,SR");
            });
        }
        "virtual" => {
            ui.horizontal(|ui| {
                for v in ["auto", "none"] {
                    if ui.radio(cur == v, v).clicked() {
                        model.set_key(k, v.to_string());
                    }
                }
                text(ui, model, bufs, k, cur, "or positions, e.g. SL,SR,RL,RR");
            });
        }
        "hrtf" => {
            ui.horizontal(|ui| {
                text(ui, model, bufs, k, cur, "a .sofa file");
                if ui.button("Browse…").clicked()
                    && let Some(p) = rfd::FileDialog::new().add_filter("SOFA", &["sofa"]).pick_file()
                {
                    model.set_key(k, p.to_string_lossy().to_string());
                }
            });
        }
        key => {
            let (lo, hi, speed, suffix) = match key {
                "latency_ms" => (0.0, 400.0, 0.5, " ms"),
                "object_max_distance" => (0.0, 1000.0, 1.0, " m"),
                "object_min_distance" => (0.01, 100.0, 0.05, " m"),
                _ => (f64::MIN, f64::MAX, 0.1, " dB"),
            };
            let mut v = number(cur).unwrap_or(0.0);
            if ui.add(egui::DragValue::new(&mut v).range(lo..=hi).clamp_existing_to_range(false).speed(speed).suffix(suffix)).changed() {
                model.set_key(k, g(v));
            }
        }
    }
}

/// A text field that shows the current value unless it is being typed in.
fn text(ui: &mut egui::Ui, model: &mut Model, bufs: &mut [String; 8], k: usize, cur: &str, hint: &str) {
    let id = ui.make_persistent_id(("text", k));
    if !ui.memory(|m| m.has_focus(id)) {
        bufs[k] = cur.to_string();
    }
    let r = ui.add(egui::TextEdit::singleline(&mut bufs[k]).id(id).hint_text(hint).desired_width(260.0));
    if r.changed() {
        model.set_key(k, bufs[k].trim().to_string());
    }
}
