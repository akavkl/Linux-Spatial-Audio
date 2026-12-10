//! The `spatial-audio` command and GUI for the PipeWire Master (Linux Spatial Audio).
//!
//! The plugin's own `positions.rs`, `config.rs` and `eq.rs` are compiled in from
//! `matrix-plugin/src`, so effective values come from the parser the plugin uses.

#[allow(dead_code)]
#[path = "../../matrix-plugin/src/positions.rs"]
pub mod positions;

#[allow(dead_code)]
#[path = "../../matrix-plugin/src/config.rs"]
pub mod config;

#[allow(dead_code)]
#[path = "../../matrix-plugin/src/eq.rs"]
pub mod eq;

pub mod fmt;
pub mod layouts;
pub mod ini;
pub mod lists;
pub mod apply;
pub mod state;
pub mod pw;
pub mod watch;
pub mod cli;
pub mod devtype;
#[cfg(feature = "gui")]
pub mod gui;
