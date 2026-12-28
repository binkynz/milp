//! Minimal quickstart example for `milp`.

use std::io::{self, Write};

fn main() -> io::Result<()> {
    writeln!(io::stdout(), "milp {}", milp::version())
}
