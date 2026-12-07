//! `spatial-audio-gui`: modes, overrides, speaker calibration, Master Objects
//! and live status for the PipeWire Master.

fn main() {
    if let Err(e) = spatial_audio::gui::run() {
        eprintln!("spatial-audio-gui: {e}");
        std::process::exit(1);
    }
}
