//! Demonstrates `.mps` parsing, exact rescaling, solving, and checking (`mps` feature).

use std::{
    env, fs,
    time::{SystemTime, UNIX_EPOCH},
};

use milp::{check, mps, options};

fn main() -> Result<(), Box<dyn std::error::Error>> {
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

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = env::temp_dir().join(format!("milp_v3_example_{stamp}.mps"));
    fs::write(&path, sample_mps)?;

    let loaded = mps::load_file(&path)?;
    let _ = fs::remove_file(&path);

    println!(
        "Loaded MPS `{}`: sense={:?}, vars={}, rows={}, scaled={}",
        loaded.name(),
        loaded.sense(),
        loaded.num_vars(),
        loaded.num_rows(),
        loaded.is_scaled(),
    );

    let out = loaded.solve(&options::Options::default())?;
    check::check_mps(&loaded, &out)?;
    println!("MPS objective = {:?}", out.objective());

    Ok(())
}
