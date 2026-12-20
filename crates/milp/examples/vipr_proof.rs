//! Demonstrates certified solving and exact VIPR 1.0 proof export + verification (`vipr` feature).

use std::{
    env, fs,
    time::{SystemTime, UNIX_EPOCH},
};

use milp::{certificate, model, options, outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut m = model::Model::new();
    let x = m.bin_var_named("x")?;
    let y = m.bin_var_named("y")?;

    // Pure 0-1 integer program with coprime integer objective (`2*x + 3*y`) and fractional LP root -> optimum x=1, y=1 (5).
    m.constrain((2 * x + 2 * y).ge(3))?;
    m.minimize(2 * x + 3 * y)?;

    let built = m.build()?;
    let cert_opts = options::Options::new().with_certification(
        options::Certification::new().with_proof_memory(options::proof_memory!(4 MiB)),
    );
    let out = built.solve_certified(&cert_opts)?;

    let outcome::Outcome::Optimal(opt) = out else {
        return Err("expected optimal certified solve".into());
    };
    let cert = opt
        .certificate()
        .ok_or("missing certificate on solve_certified outcome")?;

    cert.verify()?;
    println!("In-memory VIPR SHA-256 = {}", cert.sha256_hex()?);

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = env::temp_dir().join(format!("milp_v3_example_{stamp}.vipr"));
    cert.write_vipr(&path)?;
    certificate::verify_vipr(&path)?;
    let _ = fs::remove_file(&path);

    println!(
        "Certified objective = {} (VIPR verified on disk)",
        opt.objective()
    );

    Ok(())
}
