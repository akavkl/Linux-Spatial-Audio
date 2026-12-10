//! The GUI (`spatial-audio-gui`): an eframe window drawn through wgpu.

pub mod app;
pub mod eq_tab;
pub mod gpu;
pub mod model;
pub mod settings_panel;
pub mod status_tab;

use std::sync::Arc;

use eframe::{egui, egui_wgpu, wgpu};

use crate::state::Paths;

/// The window, as eframe sees it.
struct Window(app::App);

impl eframe::App for Window {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.0.show(ui);
    }
}

/// The adapters for the Preferences list, the one in use marked.
fn gpu_entries(rs: &egui_wgpu::RenderState) -> Vec<gpu::GpuEntry> {
    let in_use = gpu::key_of(&rs.adapter.get_info());
    rs.available_adapters
        .iter()
        .map(|a| {
            let i = a.get_info();
            let key = gpu::key_of(&i);
            gpu::GpuEntry { in_use: key == in_use, key, name: i.name.clone(), kind: format!("{:?}", i.device_type) }
        })
        .collect()
}

/// Opens the window; returns when it is closed.
pub fn run() -> Result<(), String> {
    // One GUI at a time (user, 2026-12-07); held until the window closes.
    let _lock = single::acquire(&single::lock_path())?;
    let paths = Paths::from_env();
    let saved = gpu::load_pref(&paths.settings.with_file_name("gui.ini"));
    let displays = gpu::display_gpus();
    let selector: egui_wgpu::NativeAdapterSelectorMethod = Arc::new(move |adapters: &[wgpu::Adapter], surface: Option<&wgpu::Surface<'_>>| {
        let cands: Vec<gpu::Cand> = adapters
            .iter()
            .map(|a| {
                let i = a.get_info();
                gpu::Cand {
                    key: gpu::key_of(&i),
                    rank: gpu::rank(i.device_type),
                    present: surface.is_none_or(|s| a.is_surface_supported(s)),
                    drives_display: displays.contains(&(i.vendor, i.device)),
                }
            })
            .collect();
        match gpu::pick(&cands, saved.as_ref()) {
            Some(i) => {
                let info = adapters[i].get_info();
                eprintln!("spatial-audio-gui: drawing on {} ({:?}, {})", info.name, info.device_type, cands[i].key.backend);
                Ok(adapters[i].clone())
            }
            None => {
                let tried: Vec<String> = adapters.iter().map(|a| a.get_info().name).collect();
                Err(format!("no GPU adapter can present to the window (tried: {})", tried.join(", ")))
            }
        }
    });
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_app_id("spatial-audio").with_title("Linux Spatial Audio").with_inner_size([1180.0, 760.0]),
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew { native_adapter_selector: Some(selector), ..egui_wgpu::WgpuSetupCreateNew::without_display_handle() }),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "spatial-audio",
        options,
        Box::new(move |cc| {
            let ctx = cc.egui_ctx.clone();
            let service = crate::pw::serve(paths.clone(), Arc::new(move || ctx.request_repaint()));
            let gpus = cc.wgpu_render_state.as_ref().map(gpu_entries).unwrap_or_default();
            Ok(Box::new(Window(app::App::new(Box::new(service), paths, gpus))))
        }),
    )
    .map_err(|e| e.to_string())
}
pub mod view3d;
pub mod speakers_tab;
pub mod objects_tab;
pub mod single;
