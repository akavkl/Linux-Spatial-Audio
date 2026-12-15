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
//!
//! Cargo features (`Cargo.toml`; all on by default):
//! - `mysofa`: the HRTF sets through libmysofa, and everything that renders
//!   with them (every module but the ones below);
//! - `objects`: Master Objects' encoder, which a host can build alone, with
//!   what it rests on (`block`, `kernel`, `sh`, `rotation`, `geometry`,
//!   `positions`): no libmysofa, no FFT crate;
//! - `scene`: the 64-input scene (Master Ambisonics, Master Objects): its
//!   rows of the input pass and the set render, its designs and instances.

// What the encoder rests on: built whatever the features.
pub mod block;
pub mod geometry;
pub mod hash;
pub mod kernel;
pub mod positions;
pub mod probe;
pub mod rotation;
pub mod sh;

#[cfg(feature = "objects")]
pub mod objects;

// The renderer.
#[cfg(feature = "mysofa")]
pub mod cache;
#[cfg(feature = "mysofa")]
pub mod config;
#[cfg(feature = "mysofa")]
pub mod crossover;
#[cfg(feature = "mysofa")]
pub mod ctc;
#[cfg(feature = "mysofa")]
pub mod design;
#[cfg(feature = "mysofa")]
pub mod engine;
#[cfg(feature = "mysofa")]
pub mod eq;
#[cfg(feature = "mysofa")]
pub mod eqk;
#[cfg(feature = "mysofa")]
pub mod fft;
#[cfg(feature = "mysofa")]
pub mod fused;
#[cfg(feature = "mysofa")]
pub mod hrtf;
#[cfg(feature = "mysofa")]
pub mod limiter;
#[cfg(feature = "mysofa")]
mod mysofa;
#[cfg(feature = "mysofa")]
pub mod render;
#[cfg(feature = "mysofa")]
pub mod virt;
#[cfg(feature = "mysofa")]
pub mod worker;

// The moved modules name these by `crate::CHUNK` / `crate::OUT_ROWS`, as when
// they sat beside the plugin's lib.rs.
#[cfg(feature = "mysofa")]
pub use render::{CHUNK, OUT_ROWS};
