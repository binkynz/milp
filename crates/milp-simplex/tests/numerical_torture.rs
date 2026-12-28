//! Differential oracle and numerical torture tests over `milp-testkit` generators.
//!
//! Solves multi-scale, extreme-cost-ratio, near-singular, and mixed-bound LPs across
//! every solver method and presolve mode, asserting zero disagreement on certified
//! statuses and exact optimal objective values.

use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_exact::value::Value;
use milp_simplex::counter::RunControl;
use milp_simplex::model::Model;
use milp_simplex::outcome::LpOutcome;
use milp_simplex::policy::{Method, PresolveMode, SimplexPolicy};
use milp_simplex::slot::Var;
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
    let mut vars: Vec<Var> = Vec::with_capacity(spec.var_bounds.len());
    for (&bounds, &coeff) in spec.var_bounds.iter().zip(&spec.obj) {
        vars.push(builder.add_var(bounds, coeff)?);
    }
    for row_spec in &spec.rows {
        let row = builder.add_row(row_spec.bounds)?;
        for &(var_idx, coeff) in &row_spec.entries {
            if let Some(&var) = vars.get(var_idx) {
                builder.add_entry(row, var, coeff)?;
            }
        }
    }
    builder.build()
}

fn run_one(
    model: &Model,
    method: Method,
    presolve: PresolveMode,
) -> Result<Option<CertifiedTag>, Error> {
    let policy = SimplexPolicy::default()
        .with_method(method)
        .with_presolve(presolve)
        .with_max_iterations(Some(5_000));
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(WORK_CAP)));
    match solve(model, policy, &mut control) {
        Ok(LpOutcome::Optimal(cert)) => {
            cert.reverify(model)?;
            Ok(Some(CertifiedTag::Optimal(cert.objective())))
        }
        Ok(LpOutcome::Infeasible(cert)) => {
            cert.reverify(model)?;
            Ok(Some(CertifiedTag::Infeasible))
        }
        Ok(LpOutcome::Unbounded(_)) => Ok(Some(CertifiedTag::Unbounded)),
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
    let methods = [
        Method::Auto,
        Method::Dual,
        Method::Primal,
        Method::Sifting,
        Method::Barrier,
    ];

    let mut certified_total = 0_usize;
    let mut optimal_total = 0_usize;
    let mut infeasible_total = 0_usize;
    let mut unbounded_total = 0_usize;

    for (family_idx, &(family, rows, vars)) in families.iter().enumerate() {
        for seed in 0_u64..12 {
            let mixed_seed = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::try_from(family_idx)? * 17 + 1);
            let mut generator = MultiScaleLpGenerator::new(mixed_seed);
            let spec = generator.generate(family, rows, vars);
            let model = spec_to_model(&spec)?;

            let mut reference: Option<(Method, PresolveMode, CertifiedTag)> = None;
            for presolve in [PresolveMode::Off, PresolveMode::Auto] {
                for &method in &methods {
                    let Some(tag) = run_one(&model, method, presolve)? else {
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
                            reference = Some((method, presolve, tag));
                        }
                        Some((ref_method, ref_presolve, ref_tag)) => {
                            assert_eq!(
                                tag, ref_tag,
                                "disagreement on {family:?} seed={seed}: \
                                 {ref_method:?}/{ref_presolve:?}={ref_tag:?} vs \
                                 {method:?}/{presolve:?}={tag:?}"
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
