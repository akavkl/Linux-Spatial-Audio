//! The `spatial-audio` command (see `spatial_audio::cli::USAGE`).

use spatial_audio::cli::{Io, RealLive, run};
use spatial_audio::state::Paths;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let paths = Paths::from_env();
    let mut live = RealLive::new(&paths);
    let (mut out, mut err) = (std::io::stdout().lock(), std::io::stderr().lock());
    let code = run(&args, &paths, &mut live, &mut Io { out: &mut out, err: &mut err });
    std::process::exit(code);
}
