//! Binary entrypoint for `milp-bench`.

#![forbid(unsafe_code)]

use clap::Parser as _;

fn main() {
    milp_bench::cli::Cli::parse().run();
}
