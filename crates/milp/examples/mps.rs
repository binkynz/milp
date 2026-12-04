//! Loading and solving an MPS model with fractional data from disk (and from memory), with
//! exact rational rescaling back into original MPS units.

use std::fs;

use milp::{mps, options, solve};

const SAMPLE_MPS: &str = "\
NAME          BLEND
OBJSENSE
 MAX
ROWS
 N  PROFIT
 L  CAP_A
 L  CAP_B
COLUMNS
    x_cont    PROFIT            2.5   CAP_A             0.5
    x_cont    CAP_B             1.0
    MARK0000  'MARKER'                 'INTORG'
    y_int     PROFIT            4.0   CAP_A             1.0
    y_int     CAP_B             0.5
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs       CAP_A             3.5   CAP_B             3.0
BOUNDS
 UP bnd       x_cont            2.5
 UP bnd       y_int             3.0
ENDATA
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::temp_dir().join("milp-example-blend.mps");
    fs::write(&path, SAMPLE_MPS)?;

    let loaded = mps::load_file(&path)?;
    let _ = fs::remove_file(&path);

    let outcome = loaded.solve(&options::Options::default())?;
    if outcome.status() == solve::Status::Optimal
        && let (Some(obj), Some(sol)) = (outcome.objective(), outcome.solution())
    {
        println!(
            "MPS '{}' (sense={:?}, scaled={}): optimal = {obj} (~{:.4})",
            loaded.name(),
            loaded.sense(),
            loaded.is_scaled(),
            obj.to_f64_lossy(),
        );
        for (name, var) in loaded.vars() {
            if let Some(val) = sol.value(var) {
                println!("  {name} = {val}");
            }
        }
    }

    Ok(())
}
