//! Caller-supplied `WarmStart`, shared `exec::ThreadPool`, and cooperative `CancelToken`.

use milp::{exec, model, options, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = model::Builder::new();
    let x = b.add_binary()?;
    let y = b.add_binary()?;
    let z = b.add_continuous(0, 10)?;
    b.add_ge([(x, 2), (y, 3), (z, 1)], 5)?;
    b.set_objective(model::Sense::Minimize, [(x, 5), (y, 7), (z, 2)])?;
    let mdl = b.build()?;

    // Share one bounded pool cleanly across parallel solves.
    let pool = exec::ThreadPool::new(exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?))?;
    let opts = options::Options::default()
        .with_execution(exec::Execution::pool(&pool, exec::WorkerCount::new(2)?))
        .with_seed(42);

    // Supply a feasible integer warm start; continuous z is completed and verified automatically.
    let ws = solve::WarmStart::new([(x, 1), (y, 1)]);
    let out = mdl.solve_with_warm_starts(&opts, &[ws], None)?;
    println!(
        "warm-started solve: verdict={:?}, obj={:?}, nodes={}",
        out.verdict(),
        out.objective(),
        out.stats().nodes,
    );

    // Demonstrate prompt cooperative cancellation via `CancelToken`.
    let cancel = options::CancelToken::new();
    cancel.cancel();
    let cancelled = mdl.solve_with_cancel(&opts, &cancel)?;
    println!(
        "cancelled solve: verdict={:?}, stop_reason={:?}",
        cancelled.verdict(),
        cancelled.stop_reason(),
    );

    Ok(())
}
