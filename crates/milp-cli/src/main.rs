//! Command-line interface for the exact-certified `milp` solver.

#![deny(missing_docs)]

use clap::Parser;

/// Command-line arguments for `milp-cli`.
#[derive(Debug, Parser)]
#[command(version = milp::version(), about)]
struct Cli {}

fn main() {
    let _ = Cli::parse();
}
