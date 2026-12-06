//! Certified MILP solve exporting a standalone VIPR 1.0 proof file and checking it with the
//! built-in exact rational VIPR verifier (including parallel multi-worker certification).

use std::fs;

use milp::{certificate, exec, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_named_var("x", model::Bounds::binary(), model::VarKind::Integer)?;
    let y = b.add_named_var("y", model::Bounds::binary(), model::VarKind::Integer)?;
    b.add_le([(x, 2), (y, 3)], 4)?;
    b.set_objective(model::Sense::Maximize, [(x, 5), (y, 7)])?;
    let mdl = b.build()?;

    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?))?;
    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB))
        .with_execution(exec::Execution::pool(&pool, exec::WorkerCount::new(2)?))
        .with_seed(7);
    let out = mdl.solve_certified(&cert_opts)?;
    if out.verdict() == solve::Verdict::Optimal
        && let Some(cert) = out.certificate()
        && cert.is_certified()
    {
        let path = std::env::temp_dir().join("milp-example-proof.vipr");
        cert.write_vipr(&path)?;
        let text = fs::read_to_string(&path)?;
        certificate::verify_vipr(&text)?;
        println!(
            "verified VIPR proof ({} bytes) for optimal = {:?}",
            text.len(),
            out.objective(),
        );
        let _ = fs::remove_file(&path);
    }

    Ok(())
}
