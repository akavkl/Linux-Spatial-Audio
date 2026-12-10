//! The window: scope bar, tabs, Apply / Discard and the settle feedback.
//! `App::show` draws everything; `eframe` only calls it.

use std::time::Instant;

use eframe::egui;

use crate::apply::{MSG_NOTHING, MSG_REACTIVATE, MSG_TIMEOUT, MSG_UNREACHABLE, Outcome, Settle, TIMEOUT};
use crate::cli::status_text;
use crate::devtype::device_type;
use crate::gui::gpu::{self, GpuEntry};
use crate::config::eq_file_in;
use crate::eq::Kind;
use crate::gui::eq_tab::{self, EqView};
use crate::gui::model::{EQ_ALL, EQ_SLOTS, Model, Scope, active_text, eq_index};
use crate::gui::objects_tab::{self, ObjHeld};
use crate::gui::{settings_panel, speakers_tab, status_tab};
use crate::ini::{Settings, read_text, update, write_beside};
use crate::positions::NAMES;
use crate::pw::{Cmd, Graph};
use crate::state::{Kv, Paths, read_statuses};
use crate::watch::{ACTIVE, SETTINGS};

/// The PipeWire thread as the window sees it (a stand-in in the tests).
pub trait Backend {
    /// Cheap: the window takes a `snapshot` only when this changed.
    fn generation(&self) -> u64;
    fn snapshot(&self) -> (u64, Graph);
    /// The `watch` bits of the files changed since the last call.
    fn take_files(&self) -> u8;
    fn poked(&self) -> Option<(u64, bool)>;
    fn send(&self, cmd: Cmd);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Settings,
    Speakers,
    Eq,
    Objects,
    Status,
}

/// The answer to "apply the held edits before switching?".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    Apply,
    Discard,
    Cancel,
}

/// A change written and poked, waiting for the plugins.
struct Waiting {
    id: u64,
    before: u64,
    running: u8,
    settle: Option<(Settle, Instant)>,
    /// Lines shown before the outcome ("dropped unreadable item ...").
    lines: Vec<String>,
}

pub struct App {
    backend: Box<dyn Backend>,
    paths: Paths,
    gpus: Vec<GpuEntry>,
    generation: u64,
    graph: Graph,
    active: Kv,
    settings_text: String,
    model: Model,
    tab: Tab,
    pending: Option<Scope>,
    waiting: Option<Waiting>,
    poke_id: u64,
    result: String,
    status: String,
    show_prefs: bool,
    pref_note: String,
    /// Text being typed into the text fields, per settings key.
    bufs: [String; crate::gui::model::KEYS.len()],
    view: speakers_tab::ViewState,
    eq_view: EqView,
    objects: ObjHeld,
}

impl App {
    pub fn new(backend: Box<dyn Backend>, paths: Paths, gpus: Vec<GpuEntry>) -> App {
        let (generation, graph) = backend.snapshot();
        let active = Kv::read(&paths.active);
        let settings_text = read_text(&paths.settings);
        let mut app = App {
            backend,
            paths,
            gpus,
            generation,
            graph,
            active,
            settings_text,
            model: Model::load(Scope::Global, "", None),
            tab: Tab::Settings,
            pending: None,
            waiting: None,
            poke_id: 0,
            result: String::new(),
            status: String::new(),
            show_prefs: false,
            pref_note: String::new(),
            bufs: Default::default(),
            view: speakers_tab::ViewState::default(),
            eq_view: EqView::default(),
            objects: ObjHeld::default(),
        };
        if let Some((_, v)) = &app.graph.objects {
            app.objects = ObjHeld::from(v);
        }
        let start = match app.active.get("device") {
            Some(d) if !d.is_empty() => Scope::Device(d.to_string()),
            _ => Scope::Global,
        };
        app.switch(start);
        app.refresh_status();
        app
    }

    /// The device facts the plugin would read for `scope`: the active file for
    /// the Master's device, PipeWire's facts for another connected sink.
    fn active_for(&self, scope: &Scope) -> Option<String> {
        let Scope::Device(d) = scope else { return None };
        if self.active.get("device") == Some(d.as_str()) {
            return std::fs::read_to_string(&self.paths.active).ok();
        }
        let sink = self.graph.sinks.iter().find(|s| &s.name == d)?;
        Some(active_text(d, &sink.positions, device_type(sink, &self.graph.devices)))
    }

    fn switch(&mut self, scope: Scope) {
        let active = self.active_for(&scope);
        self.model = Model::load(scope, &self.settings_text, active.as_deref());
        self.load_eq_files();
        self.pending = None;
        let t = self.tab;
        self.set_tab(t);
    }

    /// A device's scope: the EQ tab is there.
    pub fn is_device(&self) -> bool {
        matches!(self.model.scope, Scope::Device(_))
    }

    /// The scope's curve files into the model: a device's, read lossily as
    /// the plugin reads them (only the names it reads: a position's, `all`).
    fn load_eq_files(&mut self) {
        let mut files = vec![None; 2 * EQ_SLOTS];
        if let Scope::Device(d) = &self.model.scope {
            for kind in [Kind::Graphic, Kind::Parametric] {
                let all = eq_file_in(&self.paths.settings, d, kind, None);
                let Some(entries) = all.parent().and_then(|dir| std::fs::read_dir(dir).ok()) else { continue };
                for e in entries.flatten() {
                    let name = e.file_name();
                    let Some(stem) = name.to_str().and_then(|n| n.strip_suffix(".txt")) else { continue };
                    let Some(slot) = (if stem == "all" { Some(EQ_ALL) } else { NAMES.iter().position(|n| *n == stem) }) else { continue };
                    if let Ok(b) = std::fs::read(e.path()) {
                        files[eq_index(kind, slot)] = Some(String::from_utf8_lossy(&b).into_owned());
                    }
                }
            }
        }
        self.model.set_eq_files(files);
    }

    /// A connected device: the Speakers tab is there.
    pub fn has_layout(&self) -> bool {
        self.model.active().is_some()
    }

    fn refresh_status(&mut self) {
        self.status = status_text(&self.paths, &Settings::parse(&self.settings_text));
    }

    /// New graph facts and changed files since the last frame.
    fn refresh(&mut self) {
        let mut facts = false;
        if self.backend.generation() != self.generation {
            (self.generation, self.graph) = self.backend.snapshot();
            facts = true;
        }
        let files = self.backend.take_files();
        if files & SETTINGS != 0 {
            self.settings_text = read_text(&self.paths.settings);
            self.model.reload(&self.settings_text);
        }
        if files & ACTIVE != 0 {
            self.active = Kv::read(&self.paths.active);
            facts = true;
        }
        if facts {
            let active = self.active_for(&self.model.scope);
            if active.as_deref() != self.model.active() {
                self.model.set_active(active.as_deref());
            }
        }
        // A curve written outside (`spatial-audio eq-curve` writes, then pokes).
        if files & (SETTINGS | ACTIVE) != 0 {
            self.load_eq_files();
        }
        if files != 0 {
            self.refresh_status();
        }
    }

    /// The settle machine, one step per frame while a change is waiting.
    fn progress(&mut self, ctx: &egui::Context) {
        let Some(w) = &mut self.waiting else { return };
        if w.settle.is_none() {
            match self.backend.poked() {
                Some((id, true)) if id == w.id => w.settle = Some((Settle::new(w.before, Some(w.running)), Instant::now())),
                Some((id, false)) if id == w.id => {
                    w.lines.push(MSG_UNREACHABLE.into());
                    self.result = w.lines.join("\n");
                    self.waiting = None;
                    return;
                }
                _ => return,
            }
        }
        let Some((settle, start)) = w.settle else { return };
        let outcome = settle.step(Kv::read(&self.paths.active).serial(), &read_statuses(&self.paths), start.elapsed());
        let mut lines = std::mem::take(&mut w.lines);
        match outcome {
            Outcome::Wait => {
                w.lines = lines;
                ctx.request_repaint_after(TIMEOUT.saturating_sub(start.elapsed()));
                return;
            }
            Outcome::NothingPlaying => lines.push(MSG_NOTHING.into()),
            Outcome::TimedOut => lines.push(MSG_TIMEOUT.into()),
            Outcome::Done { reactivate, errors } => {
                if reactivate {
                    self.backend.send(Cmd::Reactivate);
                    lines.push(MSG_REACTIVATE.into());
                }
                if errors.is_empty() {
                    lines.push("applied".into());
                } else {
                    lines.extend(errors.iter().map(|e| format!("error: {e} (the plugin keeps rendering as before)")));
                }
            }
        }
        self.result = lines.join("\n");
        self.waiting = None;
    }

    /// Held edits anywhere: settings of the scope or objects.
    pub fn has_edits(&self) -> bool {
        self.model.has_edits() || self.objects.dirty != 0
    }

    pub fn objects_mut(&mut self) -> &mut ObjHeld {
        &mut self.objects
    }

    /// Writes the held edits in one atomic write, merged into the file as it
    /// is then (`ini::update`), pokes once, waits; sends the held object
    /// values in one Props message. False when nothing could be applied (a
    /// marked field, the settings file not writable): the held edits stay.
    pub fn apply(&mut self) -> bool {
        if !self.model.field_errors().is_empty() || !self.model.eq_errors().is_empty() {
            self.result = "fix the marked fields first".into();
            return false;
        }
        if let Some((_, current)) = &self.graph.objects {
            let changes = self.objects.changes(current);
            if !changes.is_empty() {
                self.backend.send(Cmd::SetObjects(changes));
                self.objects.dirty = 0;
                self.result = "objects sent".into();
            }
        }
        if !self.model.has_edits() {
            return true;
        }
        let before = Kv::read(&self.paths.active).serial();
        // The curves first: the plugin reads them with the settings, and the
        // poke comes after both (as `spatial-audio eq-curve` writes them).
        if let Scope::Device(d) = &self.model.scope {
            for (kind, pos, text) in self.model.curve_writes() {
                let path = eq_file_in(&self.paths.settings, d, kind, pos);
                if let Err(e) = write_beside(&self.paths.settings, &path, text.as_deref().map(str::as_bytes)) {
                    self.result = format!("cannot write {}: {e}", path.display());
                    return false;
                }
            }
        }
        let model = &self.model;
        let dropped = match update(&self.paths.settings, |s| model.edits(s)) {
            Ok(dropped) => dropped,
            Err(e) => {
                self.result = format!("cannot write {}: {e}", self.paths.settings.display());
                return false;
            }
        };
        self.settings_text = read_text(&self.paths.settings);
        self.model.discard();
        self.model.reload(&self.settings_text);
        self.load_eq_files();
        self.refresh_status();
        let lines: Vec<String> = dropped.iter().map(|d| format!("dropped unreadable item {d}")).collect();
        if !self.graph.connected || !self.graph.metadata {
            let mut lines = lines;
            lines.push(MSG_UNREACHABLE.into());
            self.result = lines.join("\n");
            self.waiting = None;
            return true;
        }
        self.poke_id += 1;
        self.backend.send(Cmd::Poke { id: self.poke_id });
        self.waiting = Some(Waiting { id: self.poke_id, before, running: self.graph.master_running, settle: None, lines });
        self.result = "waiting for the plugins…".into();
        true
    }

    pub fn discard(&mut self) {
        self.model.discard();
        if let Some((_, current)) = &self.graph.objects {
            self.objects.discard(current);
        } else {
            self.objects.dirty = 0;
        }
    }

    pub fn result_line(&self) -> &str {
        &self.result
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    pub fn scope(&self) -> &Scope {
        &self.model.scope
    }

    /// Switch scope; with held edits, ask first (see `pending_scope`, `resolve`).
    pub fn request_scope(&mut self, s: Scope) {
        if &s == self.scope() {
            return;
        }
        if self.model.has_edits() {
            self.pending = Some(s);
        } else {
            self.switch(s);
        }
    }

    pub fn pending_scope(&self) -> Option<&Scope> {
        self.pending.as_ref()
    }

    pub fn resolve(&mut self, c: Choice) {
        let Some(s) = self.pending.take() else { return };
        match c {
            Choice::Apply => {
                if self.apply() {
                    self.switch(s);
                }
            }
            Choice::Discard => {
                self.model.discard();
                self.switch(s);
            }
            Choice::Cancel => {}
        }
    }

    pub fn set_tab(&mut self, t: Tab) {
        self.tab = match t {
            Tab::Speakers if !self.has_layout() => Tab::Settings,
            Tab::Eq if !self.is_device() => Tab::Settings,
            t => t,
        };
    }

    /// The scope list: (scope, label).
    pub fn scopes(&self) -> Vec<(Scope, String)> {
        let master = self.active.get("device").unwrap_or("");
        let mut out = vec![(Scope::Global, "Global".to_string())];
        for s in &self.graph.sinks {
            let mark = if s.name == master { "  ▶ Master" } else { "" };
            let label = if s.description.is_empty() { s.name.clone() } else { s.description.clone() };
            out.push((Scope::Device(s.name.clone()), format!("{label}{mark}")));
        }
        let settings = Settings::parse(&self.settings_text);
        for d in settings.device_names() {
            if !self.graph.sinks.iter().any(|s| s.name == d) {
                out.push((Scope::Device(d.to_string()), format!("{d} (not connected)")));
            }
        }
        out
    }

    /// Draws the whole window.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        self.refresh();
        self.progress(ui.ctx());
        egui::Panel::top("bar").show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("result").show(ui, |ui| {
            ui.add_space(2.0);
            ui.label(if self.result.is_empty() { "—" } else { self.result.as_str() });
            ui.add_space(2.0);
        });
        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Settings => settings_panel::show(ui, &mut self.model, &mut self.bufs),
            Tab::Speakers => speakers_tab::show(ui, &mut self.model, &mut self.view),
            Tab::Eq => eq_tab::show(ui, &mut self.model, &mut self.eq_view),
            Tab::Objects => objects_tab::show(ui, &mut self.objects, self.graph.objects.as_ref().map(|(_, v)| v)),
            Tab::Status => status_tab::show(ui, &self.status),
        });
        self.scope_question(ui.ctx());
        self.preferences(ui.ctx());
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let scopes = self.scopes();
            let current = scopes.iter().find(|(s, _)| s == self.scope()).map(|(_, l)| l.clone()).unwrap_or_default();
            let mut chosen = None;
            egui::ComboBox::from_id_salt("scope").width(340.0).selected_text(current).show_ui(ui, |ui| {
                for (s, l) in &scopes {
                    if ui.selectable_label(s == self.scope(), l).clicked() {
                        chosen = Some(s.clone());
                    }
                }
            });
            if let Some(s) = chosen {
                self.request_scope(s);
            }
            ui.separator();
            for (t, name) in [(Tab::Settings, "Settings"), (Tab::Speakers, "Speakers"), (Tab::Eq, "EQ"), (Tab::Objects, "Objects"), (Tab::Status, "Status")] {
                let enabled = (t != Tab::Speakers || self.has_layout()) && (t != Tab::Eq || self.is_device());
                if ui.add_enabled(enabled, egui::Button::selectable(self.tab == t, name)).clicked() {
                    self.set_tab(t);
                }
            }
            ui.separator();
            let can_apply = self.has_edits() && self.model.field_errors().is_empty() && self.model.eq_errors().is_empty();
            if ui.add_enabled(can_apply, egui::Button::new("Apply")).clicked() {
                let _ = self.apply();
            }
            if ui.add_enabled(self.has_edits(), egui::Button::new("Discard")).clicked() {
                self.discard();
            }
            if !self.graph.connected {
                ui.colored_label(ui.visuals().warn_fg_color, "PipeWire not connected");
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Preferences").clicked() {
                    self.show_prefs = true;
                }
            });
        });
        ui.add_space(4.0);
    }

    fn scope_question(&mut self, ctx: &egui::Context) {
        if self.pending.is_none() {
            return;
        }
        let mut choice = None;
        egui::Modal::new(egui::Id::unique("scope-question")).show(ctx, |ui| {
            ui.label("Apply the held edits before switching?");
            let can_apply = self.model.field_errors().is_empty() && self.model.eq_errors().is_empty();
            if !can_apply {
                ui.weak("A marked field must be fixed before these edits can be applied.");
            }
            ui.horizontal(|ui| {
                if ui.add_enabled(can_apply, egui::Button::new("Apply")).clicked() {
                    choice = Some(Choice::Apply);
                }
                if ui.button("Discard").clicked() {
                    choice = Some(Choice::Discard);
                }
                if ui.button("Cancel").clicked() {
                    choice = Some(Choice::Cancel);
                }
            });
        });
        if let Some(c) = choice {
            self.resolve(c);
        }
    }

    fn preferences(&mut self, ctx: &egui::Context) {
        let mut open = self.show_prefs;
        egui::Window::new("Preferences").open(&mut open).resizable(false).show(ctx, |ui| {
            ui.strong("GPU");
            if self.gpus.is_empty() {
                ui.label("No adapter list (the window is not drawn through wgpu).");
            }
            let path = self.paths.settings.with_file_name("gui.ini");
            let saved = gpu::load_pref(&path);
            for g in &self.gpus {
                let chosen = saved.as_ref().map_or(g.in_use, |k| *k == g.key);
                let mark = if g.in_use { " (in use)" } else { "" };
                if ui.radio(chosen, format!("{} — {}, {}{mark}", g.name, g.kind, g.key.backend)).clicked() {
                    self.pref_note = match gpu::save_pref(&path, &g.key) {
                        Ok(()) => "applies at the next start".into(),
                        Err(e) => format!("cannot write {}: {e}", path.display()),
                    };
                }
            }
            if !self.pref_note.is_empty() {
                ui.label(&self.pref_note);
            }
        });
        self.show_prefs = open;
    }
}

impl Backend for crate::pw::Service {
    fn generation(&self) -> u64 {
        self.shared().lock().unwrap().generation
    }
    fn snapshot(&self) -> (u64, Graph) {
        let sh = self.shared();
        let s = sh.lock().unwrap();
        (s.generation, s.graph.clone())
    }
    fn take_files(&self) -> u8 {
        std::mem::take(&mut self.shared().lock().unwrap().files)
    }
    fn poked(&self) -> Option<(u64, bool)> {
        self.shared().lock().unwrap().poked
    }
    fn send(&self, cmd: Cmd) {
        crate::pw::Service::send(self, cmd)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::config::position_index;
    use crate::gui::model::{HRTF, LATENCY, MODE};
    use crate::pw::{Shared, Sink};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    pub(crate) struct Stub(pub(crate) Arc<Mutex<(Shared, Vec<Cmd>)>>);

    impl Backend for Stub {
        fn generation(&self) -> u64 {
            self.0.lock().unwrap().0.generation
        }
        fn snapshot(&self) -> (u64, Graph) {
            let s = self.0.lock().unwrap();
            (s.0.generation, s.0.graph.clone())
        }
        fn take_files(&self) -> u8 {
            std::mem::take(&mut self.0.lock().unwrap().0.files)
        }
        fn poked(&self) -> Option<(u64, bool)> {
            self.0.lock().unwrap().0.poked
        }
        fn send(&self, cmd: Cmd) {
            self.0.lock().unwrap().1.push(cmd);
        }
    }

    impl Stub {
        pub(crate) fn sent(&self) -> Vec<Cmd> {
            self.0.lock().unwrap().1.clone()
        }
        pub(crate) fn with(&self, f: impl FnOnce(&mut Shared)) {
            let mut s = self.0.lock().unwrap();
            f(&mut s.0);
            s.0.generation += 1;
        }
    }

    pub(crate) const X4: &str = "alsa_output.x4";

    pub(crate) struct Env {
        pub(crate) root: PathBuf,
        pub(crate) paths: Paths,
        pub(crate) stub: Stub,
    }

    impl Drop for Env {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Private files with the X4 active (FL,FR, speakers) and connected.
    pub(crate) fn env(name: &str) -> Env {
        let root = std::env::temp_dir().join(format!("sa-app-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("run/spatial-audio")).unwrap();
        let paths = Paths { settings: root.join("settings.ini"), active: root.join("active"), status_dir: root.join("run/spatial-audio") };
        std::fs::write(&paths.active, format!("[spatial-audio-active]\nserial=5\ndevice={X4}\npositions=FL,FR\ntype=speakers\n")).unwrap();
        std::fs::write(&paths.settings, "[global]\nmode = auto\n").unwrap();
        let stub = Stub::default();
        stub.with(|s| {
            s.graph.connected = true;
            s.graph.metadata = true;
            s.graph.master_running = 0b001;
            s.graph.sinks = vec![
                Sink { id: 1, name: X4.into(), description: "Sound Blaster X4".into(), positions: "FL,FR".into(), ..Sink::default() },
                Sink { id: 2, name: "hdmi".into(), description: "HDMI".into(), positions: "FL,FR".into(), ..Sink::default() },
            ];
        });
        Env { root, paths, stub }
    }

    pub(crate) fn frame(app: &mut App, ctx: &egui::Context) {
        let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0))), ..Default::default() };
        // Headless: nothing uploads the textures, so drop their deltas.
        ctx.run_ui(input, |ui| app.show(ui)).textures_delta.clear();
    }

    fn app(e: &Env) -> App {
        App::new(Box::new(e.stub.clone()), e.paths.clone(), vec![])
    }

    #[test]
    fn starts_on_the_masters_device() {
        let e = env("start");
        let a = app(&e);
        assert_eq!(a.scope(), &Scope::Device(X4.into()));
        let labels: Vec<String> = a.scopes().into_iter().map(|(_, l)| l).collect();
        assert_eq!(labels[0], "Global");
        assert!(labels.iter().any(|l| l.contains("Sound Blaster X4") && l.contains("Master")), "{labels:?}");
    }

    #[test]
    fn every_tab_and_scope_renders() {
        let e = env("render");
        std::fs::write(&e.paths.settings, "[global]\nmode = auto\n\n[device \"offline\"]\nmode = headphones\n").unwrap();
        let mut a = app(&e);
        let ctx = egui::Context::default();
        let scopes: Vec<Scope> = a.scopes().into_iter().map(|(s, _)| s).collect();
        assert!(scopes.contains(&Scope::Device("offline".into())), "devices only in settings are listed");
        for s in scopes {
            a.request_scope(s);
            for t in [Tab::Settings, Tab::Speakers, Tab::Eq, Tab::Objects, Tab::Status] {
                a.set_tab(t);
                frame(&mut a, &ctx);
            }
        }
    }

    #[test]
    fn apply_writes_one_atomic_edit_and_pokes_once() {
        let e = env("apply");
        let mut a = app(&e);
        a.model_mut().set_key(LATENCY, "10".into());
        a.model_mut().set_key(MODE, "headphones".into());
        a.apply();
        let text = std::fs::read_to_string(&e.paths.settings).unwrap();
        assert!(text.contains(&format!("[device \"{X4}\"]\nmode = headphones\nlatency_ms = 10\n")), "{text}");
        assert_eq!(e.stub.sent(), vec![Cmd::Poke { id: 1 }]);
        assert!(!a.model().has_edits(), "the held edits are now the file's");
    }

    #[test]
    fn apply_writes_the_held_curves_and_the_eq_settings() {
        let e = env("eq-apply");
        let (fl, fr) = (position_index("FL").unwrap(), position_index("FR").unwrap());
        let file = |p: usize| crate::config::eq_file_in(&e.paths.settings, X4, Kind::Parametric, Some(p));
        std::fs::create_dir_all(file(fr).parent().unwrap()).unwrap();
        std::fs::write(file(fr), "Filter 1: ON PK Fc 200 Hz Gain -2 dB Q 1\n").unwrap();
        let mut a = app(&e);
        assert_eq!(a.model().curve(Kind::Parametric, fr), "Filter 1: ON PK Fc 200 Hz Gain -2 dB Q 1\n", "read with the scope");
        a.model_mut().set_eq_type(Some(Kind::Parametric));
        a.model_mut().set_curve(Kind::Parametric, fl, "GraphicEQ: 20 1\n".into());
        assert!(!a.apply(), "a curve with nothing that plays is refused");
        assert_eq!(a.result_line(), "fix the marked fields first");
        a.model_mut().set_curve(Kind::Parametric, fl, "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1\n".into());
        // FR's file changes outside meanwhile: not held, so left as it is then.
        std::fs::write(file(fr), "Filter 1: ON PK Fc 300 Hz Gain -1 dB Q 1\n").unwrap();
        assert!(a.apply());
        assert_eq!(std::fs::read_to_string(file(fl)).unwrap(), "Filter 1: ON PK Fc 1000 Hz Gain 6 dB Q 1\n");
        assert_eq!(std::fs::read_to_string(file(fr)).unwrap(), "Filter 1: ON PK Fc 300 Hz Gain -1 dB Q 1\n");
        let text = std::fs::read_to_string(&e.paths.settings).unwrap();
        assert!(text.contains(&format!("[device \"{X4}\"]\neq = parametric\n")), "{text}");
        assert_eq!(e.stub.sent(), vec![Cmd::Poke { id: 1 }]);
        assert!(!a.has_edits());
        assert_eq!(a.model().curve(Kind::Parametric, fr), "Filter 1: ON PK Fc 300 Hz Gain -1 dB Q 1\n", "the files as they are after Apply");
    }

    #[test]
    fn a_curve_written_outside_shows_once_the_files_change() {
        let e = env("eq-outside");
        let mut a = app(&e);
        let ctx = egui::Context::default();
        let fl = position_index("FL").unwrap();
        let file = crate::config::eq_file_in(&e.paths.settings, X4, Kind::Graphic, Some(fl));
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, "GraphicEQ: 20 1\n").unwrap();
        // `spatial-audio eq-curve` writes, then pokes: the active file changes.
        e.stub.with(|s| s.files |= crate::watch::ACTIVE);
        frame(&mut a, &ctx);
        assert_eq!(a.model().curve(Kind::Graphic, fl), "GraphicEQ: 20 1\n");
    }

    #[test]
    fn the_eq_tab_is_a_devices() {
        let e = env("eq-tab");
        let mut a = app(&e);
        a.set_tab(Tab::Eq);
        assert_eq!(a.tab, Tab::Eq);
        a.request_scope(Scope::Global);
        assert_eq!(a.tab, Tab::Settings, "[global] has no EQ");
        a.set_tab(Tab::Eq);
        assert_eq!(a.tab, Tab::Settings);
    }

    /// Clicks the EQ tab's curve box in the whole window and types `text`
    /// keystroke by keystroke, as `type_into` does.
    #[test]
    fn typing_a_curve_in_the_window_holds_it() {
        let e = env("typing-eq");
        std::fs::write(&e.paths.settings, format!("[device \"{X4}\"]\neq = graphic\n")).unwrap();
        let mut a = app(&e);
        a.set_tab(Tab::Eq);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let run = |a: &mut App, events: Vec<egui::Event>| -> Vec<egui::Pos2> {
            let input = egui::RawInput { screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1180.0, 760.0))), events, ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| a.show(ui));
            out.textures_delta.clear();
            out.platform_output
                .accesskit_update
                .map(|u| {
                    u.nodes
                        .iter()
                        .filter(|(_, n)| n.role() == egui::accesskit::Role::MultilineTextInput)
                        .filter_map(|(_, n)| n.bounds())
                        .map(|b| egui::pos2(((b.x0 + b.x1) / 2.0) as f32, ((b.y0 + b.y1) / 2.0) as f32))
                        .collect()
                })
                .unwrap_or_default()
        };
        let click = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        let key = |k, pressed| egui::Event::Key { key: k, physical_key: Some(k), pressed, repeat: false, modifiers: Default::default() };
        run(&mut a, vec![]);
        let boxes = run(&mut a, vec![]);
        assert_eq!(boxes.len(), 1, "FL's curve: {boxes:?}");
        run(&mut a, vec![egui::Event::PointerMoved(boxes[0])]);
        run(&mut a, vec![click(boxes[0], true)]);
        run(&mut a, vec![click(boxes[0], false)]);
        let text = "GraphicEQ: 20 1; 20000 -1";
        for c in text.chars() {
            let k = egui::Key::from_name(&c.to_string()).unwrap_or(egui::Key::Period);
            run(&mut a, vec![key(k, true), egui::Event::Text(c.to_string())]);
            run(&mut a, vec![]);
            run(&mut a, vec![key(k, false)]);
        }
        let fl = position_index("FL").unwrap();
        assert_eq!(a.model().curve(Kind::Graphic, fl), text);
        assert!(a.has_edits());
    }

    #[test]
    fn settle_reactivates_then_reports() {
        let e = env("settle");
        let mut a = app(&e);
        let ctx = egui::Context::default();
        a.model_mut().set_key(LATENCY, "10".into());
        a.apply();
        frame(&mut a, &ctx);
        // The script acknowledged the poke, bumped the serial; the plugin applied with a new latency.
        std::fs::write(&e.paths.active, format!("serial=6\ndevice={X4}\npositions=FL,FR\ntype=speakers\n")).unwrap();
        std::fs::write(e.paths.status(0), "serial=6\nlatency_samples=528\nreported_latency=48\n").unwrap();
        e.stub.with(|s| {
            s.poked = Some((1, true));
            s.files |= crate::watch::ACTIVE | crate::watch::STATUS;
        });
        frame(&mut a, &ctx);
        frame(&mut a, &ctx);
        assert_eq!(e.stub.sent(), vec![Cmd::Poke { id: 1 }, Cmd::Reactivate]);
        assert!(a.result_line().contains(MSG_REACTIVATE), "{}", a.result_line());
        assert!(a.result_line().contains("applied"), "{}", a.result_line());
    }

    #[test]
    fn settle_reports_plugin_errors() {
        let e = env("errors");
        let mut a = app(&e);
        let ctx = egui::Context::default();
        a.model_mut().set_distance(0, 2000.0);
        a.apply();
        std::fs::write(&e.paths.active, format!("serial=6\ndevice={X4}\n")).unwrap();
        std::fs::write(e.paths.status(0), "serial=6\nerror=filter too long\n").unwrap();
        e.stub.with(|s| s.poked = Some((1, true)));
        frame(&mut a, &ctx);
        assert!(a.result_line().contains("error: master: filter too long"), "{}", a.result_line());
    }

    #[test]
    fn backend_disconnected_still_writes_settings() {
        let e = env("disconnected");
        e.stub.with(|s| s.graph.connected = false);
        let mut a = app(&e);
        a.model_mut().set_key(LATENCY, "7".into());
        a.apply();
        assert!(std::fs::read_to_string(&e.paths.settings).unwrap().contains("latency_ms = 7"));
        assert_eq!(a.result_line(), MSG_UNREACHABLE);
        assert!(e.stub.sent().is_empty(), "no poke sent");
    }

    #[test]
    fn poke_nack_shows_unreachable() {
        let e = env("nack");
        let mut a = app(&e);
        let ctx = egui::Context::default();
        a.model_mut().set_key(LATENCY, "7".into());
        a.apply();
        e.stub.with(|s| s.poked = Some((1, false)));
        frame(&mut a, &ctx);
        assert_eq!(a.result_line(), MSG_UNREACHABLE);
    }

    #[test]
    fn outside_settings_change_reloads() {
        let e = env("outside");
        let mut a = app(&e);
        let ctx = egui::Context::default();
        a.model_mut().set_key(LATENCY, "9".into());
        std::fs::write(&e.paths.settings, format!("[global]\nmode = auto\n\n[device \"{X4}\"]\nhrtf = /x.sofa\n")).unwrap();
        e.stub.with(|s| s.files |= SETTINGS);
        frame(&mut a, &ctx);
        assert_eq!(a.model().own(HRTF).as_deref(), Some("/x.sofa"), "the new value is shown");
        assert_eq!(a.model().own(LATENCY).as_deref(), Some("9"), "the held edit stays");
    }

    /// A settings file with one Latin-1 byte (a degree sign in a comment).
    fn latin1(latency: &str) -> Vec<u8> {
        let mut b = format!("[device \"{X4}\"]\n# FL at 30").into_bytes();
        b.push(0xb0);
        b.extend_from_slice(format!("\nlatency_ms = {latency}\n").as_bytes());
        b
    }

    #[test]
    fn a_latin1_settings_file_is_read_and_applied() {
        let e = env("latin1");
        std::fs::write(&e.paths.settings, latin1("7")).unwrap();
        let mut a = app(&e);
        let ctx = egui::Context::default();
        assert_eq!(a.model().own(LATENCY).as_deref(), Some("7"), "read at start");
        std::fs::write(&e.paths.settings, latin1("9")).unwrap();
        e.stub.with(|s| s.files |= SETTINGS);
        frame(&mut a, &ctx);
        assert_eq!(a.model().own(LATENCY).as_deref(), Some("9"), "read again after an outside change");
        a.model_mut().set_key(MODE, "headphones".into());
        assert!(a.apply(), "{}", a.result_line());
        let mut want = latin1("9");
        want.extend_from_slice(b"mode = headphones\n");
        assert_eq!(std::fs::read(&e.paths.settings).unwrap(), want, "the Latin-1 byte kept");
        assert_eq!(a.model().own(LATENCY).as_deref(), Some("9"), "read again after Apply");
    }

    #[test]
    fn apply_merges_speaker_edits_into_the_file_as_it_is_then() {
        // The command sets FR's distance just before Apply, before the window
        // has seen the change: Apply still writes only FL's.
        let e = env("merge");
        std::fs::write(&e.paths.settings, format!("[device \"{X4}\"]\ndistances = FL:1, FR:1\n")).unwrap();
        let mut a = app(&e);
        a.model_mut().set_distance(0, 3.0);
        std::fs::write(&e.paths.settings, format!("[device \"{X4}\"]\ndistances = FL:1, FR:2\n")).unwrap();
        assert!(a.apply(), "{}", a.result_line());
        let text = std::fs::read_to_string(&e.paths.settings).unwrap();
        assert!(text.contains("distances = FL:3, FR:2\n"), "{text}");
        assert_eq!(a.model().held().dist[1], 2.0, "the window shows the file as written");
    }

    #[test]
    fn apply_sends_objects_and_settings_together() {
        let e = env("objects");
        let mut values = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; 64];
        values[4][6] = 2.0;
        e.stub.with(|s| s.graph.objects = Some((52, values)));
        let mut a = app(&e);
        a.objects_mut().set(4, 0, 1.0);
        assert!(a.has_edits());
        a.apply();
        assert_eq!(e.stub.sent(), vec![Cmd::SetObjects(vec![(4, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0])])], "no poke without settings edits");
        assert!(!a.has_edits());
        a.objects_mut().set(4, 1, 2.0);
        a.model_mut().set_key(LATENCY, "4".into());
        a.apply();
        let sent = e.stub.sent();
        assert_eq!(sent.len(), 3);
        assert!(sent[1..].contains(&Cmd::Poke { id: 1 }) && sent[1..].iter().any(|c| matches!(c, Cmd::SetObjects(_))), "{sent:?}");
    }

    #[test]
    fn failed_apply_from_the_scope_question_keeps_the_edits() {
        let e = env("failedswitch");
        let mut a = app(&e);
        a.model_mut().set_key(LATENCY, "9".into());
        a.model_mut().set_key(HRTF, "/nonexistent.sofa".into());
        a.request_scope(Scope::Global);
        a.resolve(Choice::Apply);
        assert_eq!(a.scope(), &Scope::Device(X4.into()), "not switched: the apply failed");
        assert_eq!(a.model().own(LATENCY).as_deref(), Some("9"), "the held edits are kept");
        assert!(a.result_line().contains("fix the marked fields first"), "{}", a.result_line());
        assert!(!std::fs::read_to_string(&e.paths.settings).unwrap().contains("latency_ms"));
    }

    #[test]
    fn out_of_range_values_from_the_file_are_not_edits() {
        let e = env("outofrange");
        std::fs::write(&e.paths.settings, format!("[device \"{X4}\"]\nlatency_ms = 500\nobject_max_distance = 5000\nangles = FL:30:95\nlevels = FR:-30\n")).unwrap();
        let mut values = [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; 64];
        values[0][4] = -5.0; // a negative ramp, set by an app
        e.stub.with(|s| s.graph.objects = Some((52, values)));
        let mut a = app(&e);
        let ctx = egui::Context::default();
        for t in [Tab::Settings, Tab::Speakers, Tab::Objects] {
            a.set_tab(t);
            frame(&mut a, &ctx);
            frame(&mut a, &ctx);
        }
        assert!(!a.has_edits(), "showing a value must not edit it");
    }

    /// Clicks field `field` of the Speakers table (row by row: azimuth,
    /// elevation, distance, level, crossover) in the whole window and types `text`
    /// keystroke by keystroke, as the live window received it (2026-12-07):
    /// key and text, empty IME pre-edits and repaints without input, release.
    fn type_into(name: &str, field: usize, text: &str) -> (Env, App) {
        let e = env(name);
        std::fs::write(&e.paths.settings, format!("[device \"{X4}\"]\nmode = speakers\nangles = FL:30:0, FR:-30:0\ndistances = FL:1, FR:1\n")).unwrap();
        let mut a = app(&e);
        a.set_tab(Tab::Speakers);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let spins = |a: &mut App, events: Vec<egui::Event>| -> Vec<egui::Pos2> {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1180.0, 760.0))),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| a.show(ui));
            out.textures_delta.clear();
            let mut v: Vec<egui::Pos2> = out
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
            v.sort_by(|p, q| (p.y, p.x).partial_cmp(&(q.y, q.x)).unwrap());
            v
        };
        let click = |pos, pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        let key = |k, pressed| egui::Event::Key { key: k, physical_key: Some(k), pressed, repeat: false, modifiers: Default::default() };
        let preedit = || egui::Event::Ime(egui::ImeEvent::Preedit { text: String::new(), active_range_chars: None });
        spins(&mut a, vec![]);
        let all = spins(&mut a, vec![]);
        assert_eq!(all.len(), 10, "FL and FR: azimuth, elevation, distance, level, crossover: {all:?}");
        let at = all[field];
        spins(&mut a, vec![egui::Event::PointerMoved(at)]);
        spins(&mut a, vec![click(at, true)]);
        spins(&mut a, vec![click(at, false)]);
        for c in text.chars() {
            let k = egui::Key::from_name(&c.to_string()).unwrap_or(egui::Key::Period);
            spins(&mut a, vec![key(k, true), egui::Event::Text(c.to_string())]);
            spins(&mut a, vec![preedit()]);
            spins(&mut a, vec![]);
            spins(&mut a, vec![]);
            spins(&mut a, vec![key(k, false)]);
        }
        spins(&mut a, vec![]);
        (e, a)
    }

    #[test]
    fn typing_a_distance_in_the_window_keeps_every_digit() {
        // "1" first: the text changes while the value (1 m) does not.
        let (_e, a) = type_into("typing-dist", 2, "12.5");
        let fl = crate::config::position_index("FL").unwrap();
        assert_eq!(a.model().held().dist[fl], 12.5);
    }

    #[test]
    fn typing_an_azimuth_that_breaks_the_pair_keeps_every_digit() {
        // Live (2026-12-07): FL's azimuth typed as 1 broke the FL/FR pair, the
        // pair warning appeared above the table, and the field lost its focus.
        let (_e, a) = type_into("typing-az", 0, "12");
        let fl = crate::config::position_index("FL").unwrap();
        assert_eq!(a.model().held().az[fl], 12.0);
    }

    #[test]
    fn scope_switch_with_edits_asks() {
        let e = env("switch");
        let mut a = app(&e);
        a.model_mut().set_key(LATENCY, "9".into());
        a.request_scope(Scope::Global);
        assert_eq!(a.pending_scope(), Some(&Scope::Global));
        assert_eq!(a.scope(), &Scope::Device(X4.into()), "not switched yet");
        a.resolve(Choice::Cancel);
        assert_eq!((a.pending_scope(), a.scope()), (None, &Scope::Device(X4.into())));
        assert!(a.model().has_edits());
        a.request_scope(Scope::Global);
        a.resolve(Choice::Discard);
        assert_eq!(a.scope(), &Scope::Global);
        assert!(!a.model().has_edits());
        assert!(!std::fs::read_to_string(&e.paths.settings).unwrap().contains("latency_ms"), "discarded, not written");
    }
}
