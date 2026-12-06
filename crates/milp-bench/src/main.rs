//! Entry point for the `milp-bench` benchmark harness binary.

use std::process::ExitCode;

fn main() -> ExitCode {
    milp_bench::run_from_env()
}
