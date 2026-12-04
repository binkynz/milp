//! Entry point for the `milp` command-line tool.

use std::process::ExitCode;

fn main() -> ExitCode {
    milp_cli::run_from_env()
}
