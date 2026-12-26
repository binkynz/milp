//! Demonstrates canonical immutable `problem::Problem` construction (native linear, indicator,
//! and cardinality constraints), unified deterministic `clock::DetClock` frames and
//! `DummyClockGuard` speculative probes, bounded `ThreadPool` epoch execution, exact scaling,
//! Farkas certification, and independent exact feasibility verification.

use std::error::Error;
use std::sync::{Arc, Mutex};

use milp_core::{check, clock, exec, problem, proof, raw, scale};
use milp_exact::{decimal, number};

fn clock_epoch_example() -> Result<(), Box<dyn Error>> {
    // 1. Worker-local DetClock with nested QuantizedCap frame and RAII DummyClockGuard isolation.
    let weights = clock::FamilyWeights::default();
    let pool = exec::ThreadPool::new(
        exec::ThreadPoolConfig::new(exec::WorkerCount::new(2)?).with_name_prefix("example-worker"),
    )?;
    let solve = pool.next_solve_id();
    let deltas = Arc::new(Mutex::new(Vec::new()));
    let deltas_ref = Arc::clone(&deltas);

    let worker_totals =
        pool.execute_epoch(solve, exec::WorkerCount::new(3)?, None, move |worker| {
            let mut local = clock::DetClock::new(worker, weights);
            let mut frame = local.push_frame(clock::QuantizedCap::from_ticks(1_000));
            frame.record(clock::CounterFamily::Engine, 64);
            frame.record(clock::CounterFamily::Propagation, 64);
            {
                let mut dummy = frame.enter_dummy();
                dummy.clock_mut().record(clock::CounterFamily::Cut, 256);
                let _probe_ticks = dummy.finish();
            }
            let spent = frame.view().spent_sub_ticks();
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
        "Epoch {} merged {} sub-ticks ({} work units) across workers {:?} (outcome={:?})",
        global.epoch(),
        global.level_sub_ticks(),
        clock::DetClock::sub_ticks_to_work_units(global.level_sub_ticks()),
        worker_totals,
        global.check(
            Some(clock::QuantizedCap::from_ticks(10_000).sub_ticks()),
            None
        ),
    );
    Ok(())
}

fn canonical_problem_example() -> Result<(), Box<dyn Error>> {
    // 2. Build an immutable Problem with linear, indicator, and cardinality constraints.
    let mut builder = problem::builder::Builder::new();
    let s = builder.add_binary()?;
    let x = builder.add_integer(0, 10)?;
    let tag = problem::constraint::Origin::Model(problem::constraint::Tag::new(0));
    builder.add_indicator(
        s,
        problem::constraint::ActiveOn::One,
        problem::constraint::IndicatorMode::If,
        vec![(x, 1)],
        problem::scalar::LinearRange::ge(4),
        tag,
    )?;
    builder.add_cardinality(
        vec![s],
        problem::constraint::CardinalitySense::Equal,
        1,
        tag,
    )?;
    let o0 = builder.objective(vec![(x, 3), (s, 2)])?;
    builder.level(problem::objective::Level::new(
        o0,
        0,
        None,
        problem::objective::HoldRule::Exact,
        None,
        problem::objective::Position::Last,
    ))?;
    let prob = builder.build()?;

    let ok_pt = vec![number::Rational::one(), number::Rational::from(5)];
    let ok_vals = check::check_problem(&prob, &ok_pt, check::CheckMode::Integral)?;
    println!("Verified canonical Problem objective values: {ok_vals:?}");

    let c1 = problem::constraint::Id::new(1);
    let dual = proof::farkas::DualBoundCertificate::new(
        problem::objective::LevelId::new(0),
        number::Rational::from(2),
        vec![(c1, number::Rational::from(2))],
        vec![],
        prob.validity(),
    );
    let proved_lb = dual.verify(&prob)?;
    println!("Verified Farkas dual lower bound: {proved_lb}");
    Ok(())
}

fn raw_scaling_example() -> Result<(), Box<dyn Error>> {
    // 3. Exact decimal RawModel -> ExactScaler round-trip check.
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
    let candidate = vec![number::Rational::new(3, 2)?, number::Rational::one()];
    let raw_vals = check::check_raw(&model, &candidate, check::CheckMode::Integral)?;
    let scaled_pt = scaled.rescale.scale_primal(&candidate)?;
    let roundtrip = scaled.rescale.unscale_primal(&scaled_pt)?;
    if candidate != roundtrip {
        return Err(format!("round-trip mismatch: {candidate:?} != {roundtrip:?}").into());
    }
    println!("Verified RawModel objective values: {raw_vals:?}");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    clock_epoch_example()?;
    canonical_problem_example()?;
    raw_scaling_example()?;
    Ok(())
}
