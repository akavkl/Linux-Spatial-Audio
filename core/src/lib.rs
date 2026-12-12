//! Linux Spatial Audio's renderer (`lsa-core`): everything but the PipeWire,
//! WirePlumber and LADSPA glue (spec
//! `docs/superpowers/specs/2026-12-12-core-crate-design.md`). The LADSPA plugin
//! (`matrix-plugin`) and the Android port (`/mnt/User_data/Android_spatial_audio`)
//! use it by path.
//!
//! - `render::Instance`: one instance of a sink (Master, Master Ambisonics,
//!   Master Objects) for any host: the host hands over its buffers per call.
//! - `worker`: the thread that builds designs off the audio thread, reading
//!   the configuration from the host's `worker::ConfigSource`.
//! - `config`: the settings model and its parser (`settings.ini`'s format).
//! - The rest is what renders: HRTF and SOFA (`hrtf`, `mysofa`, `cache`), the
//!   designs (`design`, `virt`, `ctc`, `crossover`, `eq`, `eqk`), the
//!   convolution engine (`engine`, with its forward transform on aarch64,
//!   `fft`), the fused passes (`fused`, `kernel`,
//!   `limiter`), Master Objects' encoder (`objects`), and the shared tables
//!   (`positions`, `sh`, `geometry`, `hash`).

pub mod cache;
pub mod config;
pub mod crossover;
pub mod ctc;
pub mod design;
pub mod engine;
pub mod eq;
pub mod eqk;
pub mod fft;
pub mod fused;
pub mod geometry;
pub mod hash;
pub mod hrtf;
pub mod kernel;
pub mod limiter;
mod mysofa;
pub mod objects;
pub mod positions;
pub mod render;
pub mod rotation;
pub mod sh;
pub mod virt;
pub mod worker;

// The moved modules name these by `crate::CHUNK` / `crate::OUT_ROWS`, as when
// they sat beside the plugin's lib.rs.
pub use render::{CHUNK, OUT_ROWS};
