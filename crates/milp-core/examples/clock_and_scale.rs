//! Demonstrates worker-local deterministic clocks (`WorkClock`, `ClockView`, `ClockFrame`),
//! bounded `ThreadPool` epoch execution, exact `RawModel` scaling via `ExactScaler`, and
//! independent exact solution verification via `check::check_raw`.

use std::error::Error;
use std::sync::{Arc, Mutex};

use milp_core::{check, clock, exec, raw, scale};
use milp_exact::{decimal, number};

fn main() -> Result<(), Box<dyn Error>> {
    // 1. Worker-local deterministic work clock, nested ClockFrame, and GlobalClock merge.
    let weights = clock::FamilyWeights::default();
    let pool = exec::ThreadPool::new(
        exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?).with_name_prefix("example-worker"),
    )?;
    let solve = pool.next_solve_id();
    let deltas = Arc::new(Mutex::new(Vec::new()));
    let deltas_ref = Arc::clone(&deltas);

    let worker_totals =
        pool.execute_epoch(solve, exec::WorkerCount::new(3)?, None, move |worker| {
            let mut local = clock::WorkClock::new(worker, weights);
            let mut frame = local.push_frame(1_000);
            frame.record(clock::CounterFamily::Engine, 64);
            frame.record(clock::CounterFamily::Propagation, 64);
            let spent = frame.view().spent_raw();
            let _elapsed = frame.finish();
            let delta = local.take_delta();
            if let Ok(mut guard) = deltas_ref.lock() {
                guard.push(delta);
            }
            spent
        })?;

    let mut global = clock::GlobalClock::new(weights);
    if let Ok(mut guard) = deltas.lock() {
        global.merge_deltas(guard.drain(..));
    }
    println!(
        "Epoch {} merged {} raw units across workers {:?} (outcome={:?})",
        global.epoch(),
        global.total_raw(),
        worker_totals,
        global.check(Some(10_000), None),
    );

    // 2. Build an unscaled decimal RawModel, scale it exactly, and verify a primal point.
    let cols = vec![
        raw::RawColumn::new(
            "x_cont",
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(
                Some("0.25".parse::<decimal::Decimal>()?),
                Some("2.5".parse::<decimal::Decimal>()?),
            ),
        ),
        raw::RawColumn::new("y_int", raw::RawVarKind::Integer, raw::RawBounds::binary()),
    ];
    let rows = vec![raw::RawRow::at_most(
        "cap",
        vec![
            (0, "0.5".parse::<decimal::Decimal>()?),
            (1, "1.5".parse::<decimal::Decimal>()?),
        ],
        "2.25".parse::<decimal::Decimal>()?,
    )];
    let objectives = vec![raw::RawObjective::new(
        "profit",
        raw::RawSense::Maximize,
        vec![
            (0, "3.5".parse::<decimal::Decimal>()?),
            (1, "7".parse::<decimal::Decimal>()?),
        ],
        "1.25".parse::<decimal::Decimal>()?,
    )];
    let model = raw::RawModel::new("example_mip", cols, rows, objectives)?;

    let scaled = scale::ExactScaler::exact().scale(&model, None)?;
    println!(
        "Scaled '{}' -> {} columns, {} rows; col[0] bounds=[{}, {}]",
        scaled.name,
        scaled.columns.len(),
        scaled.rows.len(),
        scaled.columns.first().map_or(0, |c| c.bounds.lower()),
        scaled.columns.first().map_or(0, |c| c.bounds.upper()),
    );

    // Check candidate point (x = 3/2, y = 1) directly on RawModel and round-trip via Rescale.
    let candidate = vec![number::Rational::new(3, 2)?, number::Rational::one()];
    let obj_values = check::check_raw(&model, &candidate, check::CheckMode::Integral)?;
    let scaled_point = scaled.rescale.scale_primal(&candidate)?;
    let unscaled_point = scaled.rescale.unscale_primal(&scaled_point)?;
    if candidate != unscaled_point {
        return Err(format!(
            "round-trip point mismatch: expected {candidate:?}, got {unscaled_point:?}"
        )
        .into());
    }
    println!("Verified raw objective values: {obj_values:?}");

    Ok(())
}
