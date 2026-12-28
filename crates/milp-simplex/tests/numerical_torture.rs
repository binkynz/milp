//! Differential oracle and numerical torture tests over `milp-testkit` generators.
//!
//! Solves multi-scale, extreme-cost-ratio, near-singular, and mixed-bound LPs across
//! every solver strategy and presolve mode, asserting zero disagreement on certified
//! statuses and exact optimal objective values.

use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::exec::Execution;
use milp_exact::value::Value;
use milp_simplex::counter::RunControl;
use milp_simplex::model::Model;
use milp_simplex::outcome::LpOutcome;
use milp_simplex::policy::{EngineKind, PresolveMode, SimplexPolicy, SolveStrategy};
use milp_simplex::slot::LpCol;
use milp_simplex::{Error, solve};
use milp_testkit::lp_gen::{LpFamily, MultiScaleLpGenerator, RawLpSpec};

const WORK_CAP: u64 = 50_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CertifiedTag {
    Optimal(Value),
    Infeasible,
    Unbounded,
}

fn spec_to_model(spec: &RawLpSpec) -> Result<Model, Error> {
    let mut builder = Model::builder();
    builder.set_sense(spec.sense);
    builder.set_obj_offset(spec.obj_offset)?;
    let mut cols: Vec<LpCol> = Vec::with_capacity(spec.var_bounds.len());
    for (&bounds, &coeff) in spec.var_bounds.iter().zip(&spec.obj) {
        cols.push(builder.add_var(bounds, coeff)?);
    }
    for row_spec in &spec.rows {
        let row = builder.add_row(row_spec.bounds)?;
        for &(col_idx, coeff) in &row_spec.entries {
            if let Some(&col) = cols.get(col_idx) {
                builder.add_entry(row, col, coeff)?;
            }
        }
    }
    builder.build()
}

fn run_one(
    model: &Model,
    strategy: SolveStrategy,
    presolve: PresolveMode,
) -> Result<Option<CertifiedTag>, Error> {
    let policy = SimplexPolicy::default()
        .with_strategy(strategy)
        .with_presolve(presolve);
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock)
        .with_stop(StopCap::new(Work::new(WORK_CAP)))
        .with_iteration_limit(Some(5_000));
    match solve(model, policy, &Execution::Inline, &mut control) {
        Ok(LpOutcome::Optimal(cert)) => {
            cert.reverify(model)?;
            Ok(Some(CertifiedTag::Optimal(
                cert.objective().as_value().ok_or(Error::ExactOverflow)?,
            )))
        }
        Ok(LpOutcome::Infeasible(cert)) => {
            cert.reverify(model)?;
            Ok(Some(CertifiedTag::Infeasible))
        }
        Ok(LpOutcome::Unbounded(cert)) => {
            cert.reverify(model)?;
            Ok(Some(CertifiedTag::Unbounded))
        }
        Ok(_) | Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => Ok(None),
        Err(err) => Err(err),
    }
}

#[test]
fn differential_oracle_agrees_across_multiscale_families() -> Result<(), Box<dyn std::error::Error>>
{
    let families = [
        (LpFamily::MultiScale, 6, 10),
        (LpFamily::ExtremeCostRatio, 6, 10),
        (LpFamily::NearSingularBlock, 6, 8),
        (LpFamily::MixedBounds, 6, 9),
    ];
    let strategies = [
        SolveStrategy::Auto,
        SolveStrategy::Explicit(EngineKind::Dual),
        SolveStrategy::Explicit(EngineKind::Primal),
        SolveStrategy::Explicit(EngineKind::Sifting),
        SolveStrategy::Explicit(EngineKind::Barrier),
    ];

    let mut certified_total = 0_usize;
    let mut optimal_total = 0_usize;
    let mut infeasible_total = 0_usize;
    let mut unbounded_total = 0_usize;

    for (family_idx, &(family, rows, cols)) in families.iter().enumerate() {
        for seed in 0_u64..12 {
            let mixed_seed = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::try_from(family_idx)? * 17 + 1);
            let mut generator = MultiScaleLpGenerator::new(mixed_seed);
            let spec = generator.generate(family, rows, cols);
            let model = spec_to_model(&spec)?;

            let mut reference: Option<(SolveStrategy, PresolveMode, CertifiedTag)> = None;
            for presolve in [PresolveMode::Off, PresolveMode::Auto] {
                for &strategy in &strategies {
                    let Some(tag) = run_one(&model, strategy, presolve)? else {
                        continue;
                    };
                    certified_total += 1;
                    match reference {
                        None => {
                            match tag {
                                CertifiedTag::Optimal(_) => optimal_total += 1,
                                CertifiedTag::Infeasible => infeasible_total += 1,
                                CertifiedTag::Unbounded => unbounded_total += 1,
                            }
                            reference = Some((strategy, presolve, tag));
                        }
                        Some((ref_strategy, ref_presolve, ref_tag)) => {
                            assert_eq!(
                                tag, ref_tag,
                                "disagreement on {family:?} seed={seed}: \
                                 {ref_strategy:?}/{ref_presolve:?}={ref_tag:?} vs \
                                 {strategy:?}/{presolve:?}={tag:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    assert!(
        certified_total > 100,
        "expected substantial certified coverage, got {certified_total}"
    );
    assert!(optimal_total > 0, "expected at least one optimal model");
    assert!(
        infeasible_total + unbounded_total > 0,
        "expected non-optimal coverage too"
    );
    Ok(())
}
