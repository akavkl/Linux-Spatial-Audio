//! The `spatial-audio` command (see `spatial_audio::cli::USAGE`).

use spatial_audio::cli::{Io, RealLive, run, utf8_args};
use spatial_audio::state::Paths;

fn main() {
    let args = match utf8_args(std::env::args_os().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    let paths = Paths::from_env();
    let mut live = RealLive::new(&paths);
    let (mut out, mut err) = (std::io::stdout().lock(), std::io::stderr().lock());
    let mut inp = std::io::stdin().lock();
    let code = run(&args, &paths, &mut live, &mut Io { out: &mut out, err: &mut err, inp: &mut inp });
    std::process::exit(code);
}
