//! The Speakers tab: the 3D calibration view of a connected device's real
//! speakers (drag them freely) and a table of exact values.

use eframe::egui;

use crate::config::{CROSSOVER_RANGE, MIN_DISTANCE_M, MIN_LEVEL_DB, Mode};
use crate::gui::model::Model;
use crate::gui::view3d::{Camera, Frame, View, drag_on_plane, from_xyz, pick, project_all, to_xyz};
use crate::layouts::PAIR_TOL;
use crate::positions::{IS_LFE, N_POS, NAMES};

/// The view's state between frames.
pub struct ViewState {
    pub cam: Camera,
    pub frame: Frame,
    /// The speaker being dragged and the point the drag plane goes through.
    pub dragging: Option<(usize, [f64; 3])>,
    pub rect: egui::Rect,
}

impl Default for ViewState {
    fn default() -> ViewState {
        ViewState { cam: Camera::default(), frame: Frame::default(), dragging: None, rect: egui::Rect::NOTHING }
    }
}

pub fn show(ui: &mut egui::Ui, model: &mut Model, state: &mut ViewState) {
    if model.held().present == 0 {
        state.frame = Frame::default();
        ui.label("This device has no named speaker positions to calibrate.");
        return;
    }
    egui::Panel::right("speaker-table").resizable(true).default_size(500.0).show(ui, |ui| {
        notes(ui, model);
        table(ui, model);
    });
    egui::CentralPanel::default().show(ui, |ui| view(ui, model, state));
}

/// The pair warnings: only in speakers mode, where virtual speakers render on pairs.
pub fn pair_warnings(model: &Model) -> Vec<String> {
    if model.effective_mode() != Some(Mode::Speakers) {
        return Vec::new();
    }
    model
        .broken_pairs()
        .into_iter()
        .map(|(l, r)| {
            format!(
                "{} / {} no longer mirror each other within {}°: the virtual speakers rendered on them move to another pair or become imaginary",
                NAMES[l], NAMES[r], PAIR_TOL
            )
        })
        .collect()
}

fn notes(ui: &mut egui::Ui, model: &Model) {
    if model.effective_mode() == Some(Mode::Speakers) {
        for w in pair_warnings(model) {
            ui.colored_label(ui.visuals().warn_fg_color, w);
        }
    } else {
        ui.weak("Distances and levels act in speakers mode only; crossovers in speakers and pass-through mode.");
    }
    ui.add_space(6.0);
}

fn table(ui: &mut egui::Ui, model: &mut Model) {
    let dd = model.display_dist();
    let h = *model.held();
    // An explicit scope: the pair warnings above come and go while a value is
    // typed (an azimuth that breaks a pair), and the automatic ids of every
    // field after them would change with them, taking the field's focus after
    // the first digit (seen live, 2026-12-07).
    ui.scope_builder(egui::UiBuilder::new().scope_id(egui::Id::unique("spatial-audio-speaker-table")), |ui| table_rows(ui, model, &dd, &h));
}

fn table_rows(ui: &mut egui::Ui, model: &mut Model, dd: &[f64; N_POS], h: &crate::gui::model::Layout) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        egui::Grid::new("speakers").striped(true).num_columns(6).spacing([10.0, 6.0]).show(ui, |ui| {
            for t in ["Speaker", "Azimuth", "Elevation", "Distance", "Level", "Crossover"] {
                ui.strong(t);
            }
            ui.end_row();
            for i in (0..N_POS).filter(|&i| h.present >> i & 1 != 0) {
                let b = 1u64 << i;
                if IS_LFE[i] {
                    ui.label(NAMES[i]).on_hover_text("low frequencies: only its distance and level count");
                } else {
                    ui.label(NAMES[i]);
                }
                ui.horizontal(|ui| {
                    let mut az = h.az[i];
                    if ui.add(egui::DragValue::new(&mut az).range(-180.0..=360.0).clamp_existing_to_range(false).speed(0.5).suffix("°")).changed() {
                        model.set_angle(i, az, h.el[i]);
                    }
                    if h.angle_item & b != 0 && ui.small_button("↺").on_hover_text("back to the global or standard direction").clicked() {
                        model.reset_angle(i);
                    }
                });
                let mut el = h.el[i];
                if ui.add(egui::DragValue::new(&mut el).range(-90.0..=90.0).clamp_existing_to_range(false).speed(0.5).suffix("°")).changed() {
                    model.set_angle(i, h.az[i], el);
                }
                ui.horizontal(|ui| {
                    let mut d = dd[i];
                    if ui.add(egui::DragValue::new(&mut d).range(MIN_DISTANCE_M..=1.0e6).clamp_existing_to_range(false).speed(0.01).suffix(" m")).changed() {
                        model.set_distance(i, d);
                    }
                    if h.dist_set & b != 0 {
                        if ui.small_button("↺").on_hover_text("not set: as far as the farthest speaker").clicked() {
                            model.reset_distance(i);
                        }
                    } else {
                        ui.weak("not set");
                    }
                });
                ui.horizontal(|ui| {
                    let mut l = h.level[i];
                    if ui.add(egui::DragValue::new(&mut l).range(MIN_LEVEL_DB..=0.0).clamp_existing_to_range(false).speed(0.1).suffix(" dB")).changed() {
                        model.set_level(i, l);
                    }
                    if h.level_set & b != 0 && ui.small_button("↺").on_hover_text("0 dB").clicked() {
                        model.reset_level(i);
                    }
                });
                // Bass management: a small speaker's crossover; unset, the speaker
                // plays full range (its field says so; a drag or a number sets it).
                ui.horizontal(|ui| {
                    if IS_LFE[i] {
                        ui.weak("plays the bass");
                        return;
                    }
                    let set = h.xover_set & b != 0;
                    let mut hz = if set { h.xover[i] } else { CROSSOVER_RANGE.0 };
                    let field = egui::DragValue::new(&mut hz).range(CROSSOVER_RANGE.0..=CROSSOVER_RANGE.1).clamp_existing_to_range(false).speed(1.0);
                    let field = if set { field.suffix(" Hz") } else { field.custom_formatter(|_, _| "full range".to_string()) };
                    let hint = "below it, what the speaker would play goes to the LFE outputs (without one, to the speakers without a crossover)";
                    if ui.add(field).on_hover_text(hint).changed() {
                        model.set_crossover(i, hz);
                    }
                    if set && ui.small_button("↺").on_hover_text("full range").clicked() {
                        model.reset_crossover(i);
                    }
                });
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.button("Reset angles").clicked() {
                model.reset_all_angles();
            }
            if ui.button("Reset distances").clicked() {
                model.reset_all_distances();
            }
            if ui.button("Reset levels").clicked() {
                model.reset_all_levels();
            }
            if ui.button("Reset crossovers").clicked() {
                model.reset_all_crossovers();
            }
        });
    });
}

fn pos2(s: [f32; 2]) -> egui::Pos2 {
    egui::pos2(s[0], s[1])
}

fn view(ui: &mut egui::Ui, model: &mut Model, state: &mut ViewState) {
    let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
    let rect = response.rect;
    state.rect = rect;
    let dd = model.display_dist();
    let far = dd.iter().copied().fold(1.0, f64::max);
    state.cam.clamp(far);
    let mk_view = |cam| View { cam, rect_min: [rect.min.x, rect.min.y], rect_size: [rect.width(), rect.height()] };
    let h = *model.held();
    let pos: [[f64; 3]; N_POS] = std::array::from_fn(|i| if h.present >> i & 1 != 0 { to_xyz(h.az[i], h.el[i], dd[i]) } else { [0.0; 3] });
    let v = mk_view(state.cam);
    project_all(&v, &pos, h.present, &mut state.frame);

    // Interaction: drag a speaker on the plane facing the camera; orbit; zoom.
    if response.drag_started_by(egui::PointerButton::Primary)
        && let Some(p) = ui.input(|i| i.pointer.press_origin())
        && let Some(i) = pick(&state.frame, [p.x, p.y], 16.0)
    {
        state.dragging = Some((i, pos[i]));
    }
    if let Some((i, through)) = state.dragging
        && response.dragged_by(egui::PointerButton::Primary)
        && let Some(p) = response.interact_pointer_pos()
    {
        let (az, el, r) = from_xyz(drag_on_plane(&v, through, [p.x, p.y]));
        model.set_angle(i, az, el);
        model.set_distance(i, r);
    }
    if response.drag_stopped() {
        state.dragging = None;
    }
    if response.dragged_by(egui::PointerButton::Secondary) || response.dragged_by(egui::PointerButton::Middle) {
        let d = response.drag_delta();
        state.cam.yaw_deg -= d.x as f64 * 0.4;
        state.cam.pitch_deg += d.y as f64 * 0.4;
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y) as f64;
        if scroll != 0.0 {
            state.cam.dist *= (-scroll * 0.002).exp();
        }
    }
    if response.double_clicked() && response.interact_pointer_pos().and_then(|p| pick(&state.frame, [p.x, p.y], 16.0)).is_none() {
        state.cam = Camera::default();
    }
    state.cam.clamp(far);

    // Drawing, far to near.
    let vis = ui.visuals().clone();
    let weak = vis.weak_text_color();
    let painter = painter.with_clip_rect(rect);
    painter.rect_filled(rect, 4.0, vis.extreme_bg_color);
    let v = mk_view(state.cam);
    let rings = far.ceil() as usize;
    for r in 1..=rings {
        let pts: Vec<Option<egui::Pos2>> =
            (0..=72).map(|k| v.project(to_xyz(k as f64 * 5.0, 0.0, r as f64)).map(|(s, _)| pos2(s))).collect();
        for w in pts.windows(2) {
            if let (Some(a), Some(b)) = (w[0], w[1]) {
                painter.line_segment([a, b], egui::Stroke::new(1.0, weak.gamma_multiply(0.5)));
            }
        }
    }
    let edge = rings as f64 + 0.5;
    for (az, label) in [(0.0, "front"), (90.0, "left"), (180.0, "back"), (-90.0, "right")] {
        if let (Some((a, _)), Some((b, _))) = (v.project([0.0; 3]), v.project(to_xyz(az, 0.0, edge - 0.3))) {
            painter.line_segment([pos2(a), pos2(b)], egui::Stroke::new(1.0, weak.gamma_multiply(0.35)));
        }
        if let Some((s, _)) = v.project(to_xyz(az, 0.0, edge)) {
            painter.text(pos2(s), egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(13.0), weak);
        }
    }
    if let (Some((head, d)), Some((nose, _))) = (v.project([0.0; 3]), v.project(to_xyz(0.0, 0.0, 0.3))) {
        let r = (60.0 / d as f32).clamp(5.0, 14.0);
        painter.circle_stroke(pos2(head), r, egui::Stroke::new(2.0, vis.text_color()));
        painter.line_segment([pos2(head), pos2(nose)], egui::Stroke::new(2.0, vis.text_color()));
    }
    let f = state.frame;
    for &i in &f.order[..f.n as usize] {
        let i = i as usize;
        let s = pos2(f.screen[i]);
        let color = if IS_LFE[i] { vis.warn_fg_color } else { vis.selection.bg_fill };
        if let Some((floor, _)) = v.project([pos[i][0], pos[i][1], 0.0]) {
            painter.line_segment([s, pos2(floor)], egui::Stroke::new(1.0, color.gamma_multiply(0.5)));
        }
        let r = (84.0 / f.depth[i] as f32).clamp(6.0, 18.0);
        let dragged = state.dragging.is_some_and(|(d, _)| d == i);
        if h.dist_set >> i & 1 != 0 {
            painter.circle_filled(s, r, color);
        } else {
            painter.circle_stroke(s, r, egui::Stroke::new(2.0, color));
        }
        if dragged {
            painter.circle_stroke(s, r + 3.0, egui::Stroke::new(1.5, vis.strong_text_color()));
        }
        painter.text(s + egui::vec2(r + 4.0, -r), egui::Align2::LEFT_BOTTOM, NAMES[i], egui::FontId::proportional(13.0), vis.text_color());
    }
    painter.text(
        rect.left_bottom() + egui::vec2(8.0, -6.0),
        egui::Align2::LEFT_BOTTOM,
        "drag a speaker · right-drag to orbit · wheel to zoom · double-click to reset the view",
        egui::FontId::proportional(12.0),
        weak,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::position_index;
    use crate::gui::model::{Scope, active_text};

    fn run(ctx: &egui::Context, model: &mut Model, state: &mut ViewState, events: Vec<egui::Event>) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))),
            events,
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| show(ui, model, state));
        })
        .textures_delta
        .clear();
    }

    fn button(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() }
    }

    #[test]
    fn pointer_drag_moves_fl() {
        let fl = position_index("FL").unwrap();
        let mut model = Model::load(Scope::Device("dev".into()), "", Some(&active_text("dev", "FL,FR", "speakers")));
        let mut state = ViewState::default();
        let ctx = egui::Context::default();
        // The side panel settles its width on the second frame: read FL's place after it.
        run(&ctx, &mut model, &mut state, vec![]);
        run(&ctx, &mut model, &mut state, vec![]);
        assert!(state.frame.visible >> fl & 1 != 0, "FL is drawn");
        let p = egui::pos2(state.frame.screen[fl][0], state.frame.screen[fl][1]);
        run(&ctx, &mut model, &mut state, vec![egui::Event::PointerMoved(p)]);
        run(&ctx, &mut model, &mut state, vec![button(p, true)]);
        for dx in [10.0, 20.0, 30.0, 40.0] {
            run(&ctx, &mut model, &mut state, vec![egui::Event::PointerMoved(p + egui::vec2(dx, 0.0))]);
        }
        run(&ctx, &mut model, &mut state, vec![button(p + egui::vec2(40.0, 0.0), false)]);
        assert!(model.held().az[fl] < 30.0, "dragged right, towards the centre: {}", model.held().az[fl]);
        assert!(model.held().dist_set >> fl & 1 != 0, "the drag sets FL's distance");
        assert_eq!(model.applied().az[fl], 30.0, "nothing applied until Apply");
        assert!(state.dragging.is_none(), "released");
    }

    #[test]
    fn pair_warning_only_in_speakers_mode() {
        let fl = position_index("FL").unwrap();
        let mut m = Model::load(Scope::Device("dev".into()), "", Some(&active_text("dev", "FL,FR", "speakers")));
        m.set_angle(fl, 30.6, 0.0);
        let w = pair_warnings(&m);
        assert_eq!(w.len(), 1);
        assert!(w[0].starts_with("FL / FR no longer mirror each other within 0.5°"), "{w:?}");
        let mut h = Model::load(Scope::Device("dev".into()), "", Some(&active_text("dev", "FL,FR", "headphones")));
        h.set_angle(fl, 30.6, 0.0);
        assert!(pair_warnings(&h).is_empty(), "headphones mode renders no virtual speakers on pairs");
    }

    /// One frame; the accessibility tree's spin buttons (DragValues) by their
    /// place on screen, top to bottom, left to right.
    fn frame_spins(ctx: &egui::Context, model: &mut Model, state: &mut ViewState, events: Vec<egui::Event>) -> Vec<egui::Pos2> {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| show(ui, model, state));
        });
        out.textures_delta.clear();
        let mut spins: Vec<egui::Pos2> = out
            .platform_output
            .accesskit_update
            .map(|u| {
                u.nodes
                    .iter()
                    .filter(|(_, n)| n.role() == egui::accesskit::Role::SpinButton)
                    .filter_map(|(_, n)| n.bounds())
                    .map(|b| egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32))
                    .collect()
            })
            .unwrap_or_default();
        spins.sort_by(|a, b| (a.y, a.x).partial_cmp(&(b.y, b.x)).unwrap());
        spins
    }

    fn key(k: egui::Key, pressed: bool) -> egui::Event {
        egui::Event::Key { key: k, physical_key: Some(k), pressed, repeat: false, modifiers: Default::default() }
    }

    #[test]
    fn typing_a_distance_keeps_every_digit() {
        let fl = position_index("FL").unwrap();
        let settings = "[device \"dev\"]\nmode = speakers\nangles = FL:30:0, FR:-30:0\ndistances = FL:1, FR:1\n";
        let mut model = Model::load(Scope::Device("dev".into()), settings, Some(&active_text("dev", "FL,FR", "speakers")));
        let mut state = ViewState::default();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        frame_spins(&ctx, &mut model, &mut state, vec![]);
        let spins = frame_spins(&ctx, &mut model, &mut state, vec![]);
        assert_eq!(spins.len(), 10, "FL and FR rows: azimuth, elevation, distance, level, crossover");
        let dist = spins[2]; // FL's distance
        frame_spins(&ctx, &mut model, &mut state, vec![egui::Event::PointerMoved(dist)]);
        frame_spins(&ctx, &mut model, &mut state, vec![button(dist, true)]);
        frame_spins(&ctx, &mut model, &mut state, vec![button(dist, false)]);
        for (k, c) in [(egui::Key::Num2, "2"), (egui::Key::Period, "."), (egui::Key::Num5, "5")] {
            frame_spins(&ctx, &mut model, &mut state, vec![key(k, true), egui::Event::Text(c.into())]);
            frame_spins(&ctx, &mut model, &mut state, vec![key(k, false)]);
        }
        frame_spins(&ctx, &mut model, &mut state, vec![]);
        assert_eq!(model.held().dist[fl], 2.5, "typed 2.5 into FL's distance");
    }

    /// An unset crossover shows "full range" in its field; typing a number
    /// there sets it (bass management).
    #[test]
    fn typing_a_crossover_into_full_range_sets_it() {
        let fl = position_index("FL").unwrap();
        let settings = "[device \"dev\"]\nmode = passthrough\n";
        let mut model = Model::load(Scope::Device("dev".into()), settings, Some(&active_text("dev", "FL,FR,LFE", "speakers")));
        let mut state = ViewState::default();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        frame_spins(&ctx, &mut model, &mut state, vec![]);
        let spins = frame_spins(&ctx, &mut model, &mut state, vec![]);
        assert_eq!(spins.len(), 14, "FL and FR: five fields each; LFE: no crossover");
        let xo = spins[4]; // FL's crossover
        frame_spins(&ctx, &mut model, &mut state, vec![egui::Event::PointerMoved(xo)]);
        frame_spins(&ctx, &mut model, &mut state, vec![button(xo, true)]);
        frame_spins(&ctx, &mut model, &mut state, vec![button(xo, false)]);
        for (k, c) in [(egui::Key::Num8, "8"), (egui::Key::Num0, "0")] {
            frame_spins(&ctx, &mut model, &mut state, vec![key(k, true), egui::Event::Text(c.into())]);
            frame_spins(&ctx, &mut model, &mut state, vec![key(k, false)]);
        }
        frame_spins(&ctx, &mut model, &mut state, vec![key(egui::Key::Enter, true)]);
        frame_spins(&ctx, &mut model, &mut state, vec![]);
        let h = model.held();
        assert_eq!((h.xover[fl], h.xover_set >> fl & 1), (80.0, 1), "typed 80 into FL's crossover");
    }

    #[test]
    fn renders_without_speakers() {
        let mut model = Model::load(Scope::Device("dev".into()), "", Some(&active_text("dev", "AUX0,AUX1", "speakers")));
        let mut state = ViewState::default();
        run(&egui::Context::default(), &mut model, &mut state, vec![]);
        assert_eq!(state.frame.visible, 0);
    }
}
