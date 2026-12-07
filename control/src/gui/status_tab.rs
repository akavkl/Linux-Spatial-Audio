//! The Status tab: what `spatial-audio status` prints, kept current by the
//! file watcher.

use eframe::egui;

pub fn show(ui: &mut egui::Ui, status: &str) {
    egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(status).monospace()).wrap());
    });
}
