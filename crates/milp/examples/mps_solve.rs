//! Demonstrates `.mps` parsing, exact rescaling, solving, and checking (`mps` feature).

use milp::prelude::*;
use milp::{check, mps};

fn main() -> Result<(), milp::Error> {
    let sample_mps = "\
NAME          TINY_MIXED
OBJSENSE
  MAX
ROWS
 N  OBJ
 L  CAP
COLUMNS
    X1        OBJ       3   CAP       1
    X2        OBJ       2   CAP       1
RHS
    RHS1      CAP       4.5
BOUNDS
 UP BND1      X1        2
 UI BND1      X2        5
ENDATA
";

    let loaded = mps::load_str(sample_mps)?;

    println!(
        "Loaded MPS `{}`: sense={:?}, vars={}, rows={}, scaled={}",
        loaded.name(),
        loaded.sense(),
        loaded.num_vars(),
        loaded.num_rows(),
        loaded.is_scaled(),
    );

    let out = loaded.solve(&Options::default())?;
    check::check_mps(&loaded, &out)?;
    println!("MPS objective = {:?}", out.objective());

    Ok(())
}
