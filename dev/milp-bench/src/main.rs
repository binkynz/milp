//! Internal benchmark and regression harness for `milp`.

#![deny(missing_docs)]

use clap::Parser;

/// Command-line arguments for `milp-bench`.
#[derive(Debug, Parser)]
#[command(version = milp::version(), about)]
struct Cli {}

fn main() {
    let _ = Cli::parse();
}
