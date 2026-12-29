//! Differential oracle and numerical torture tests over `milp-testkit` generators
//! plus hand-crafted ill-scaled, Hilbert-like, large-offset, Min/Max, and ranged/free/fixed cases.

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_simplex::cert::CertValue;
use milp_simplex::lp::{Model, WorkingView};
use milp_simplex::types::{
    BoundError, EngineKind, Error, LpCol, Policy, RunControl, RunLimits, ScalingMode,
};
use milp_simplex::{LpOutcome, solve};
use milp_testkit::lp_gen::{LpFamily, MultiScaleLpGenerator, RawLpSpec};

const ITER_CAP: u64 = 5_000;

#[derive(Clone, Debug, PartialEq, Eq)]
enum CertifiedTag {
    Optimal(CertValue),
    Infeasible,
    Unbounded,
}

fn iv(lo: Option<i64>, hi: Option<i64>) -> Result<Interval<i64>, Error> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).map_err(|_| Error::InvalidBound(BoundError::Inverted))
}

fn spec_to_model(spec: &RawLpSpec) -> Result<Model, Error> {
    let mut builder = Model::builder().with_sense(spec.sense);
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
    engine: EngineKind,
    scaling: ScalingMode,
) -> Result<Option<CertifiedTag>, Error> {
    let policy = Policy::new().with_engine(engine).with_scaling(scaling);
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut control = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(ITER_CAP));
    let view = WorkingView::from_model(model);
    match solve(model, &policy, &Execution::Inline, &mut control) {
        Ok(LpOutcome::Optimal(cert)) => {
            cert.verify_against(view)?;
            Ok(Some(CertifiedTag::Optimal(cert.objective().clone())))
        }
        Ok(LpOutcome::Infeasible(cert)) => {
            cert.verify_against(view)?;
            Ok(Some(CertifiedTag::Infeasible))
        }
        Ok(LpOutcome::Unbounded(cert)) => {
            cert.verify_against(view)?;
            Ok(Some(CertifiedTag::Unbounded))
        }
        Ok(_) | Err(Error::NumericalFailure { .. } | Error::SingularBasis) => Ok(None),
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
    let configs = [
        (EngineKind::Dual, ScalingMode::Equilibrate),
        (EngineKind::Primal, ScalingMode::Equilibrate),
        (EngineKind::Dual, ScalingMode::Off),
        (EngineKind::Primal, ScalingMode::Off),
    ];

    let mut skipped_total = 0_usize;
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

            let mut reference: Option<(EngineKind, ScalingMode, CertifiedTag)> = None;
            for &(engine, scaling) in &configs {
                let Some(tag) = run_one(&model, engine, scaling)? else {
                    skipped_total += 1;
                    continue;
                };
                certified_total += 1;
                match &reference {
                    None => {
                        match tag {
                            CertifiedTag::Optimal(_) => optimal_total += 1,
                            CertifiedTag::Infeasible => infeasible_total += 1,
                            CertifiedTag::Unbounded => unbounded_total += 1,
                        }
                        reference = Some((engine, scaling, tag));
                    }
                    Some((ref_engine, ref_scaling, ref_tag)) => {
                        assert_eq!(
                            &tag, ref_tag,
                            "disagreement on {family:?} seed={seed}: \
                             {ref_engine:?}/{ref_scaling:?}={ref_tag:?} vs \
                             {engine:?}/{scaling:?}={tag:?}"
                        );
                    }
                }
            }
        }
    }

    assert!(
        certified_total > 100,
        "expected substantial certified coverage, got {certified_total}"
    );
    assert!(
        skipped_total < certified_total,
        "too many uncertified runs: skipped={skipped_total} vs certified={certified_total}"
    );
    assert!(optimal_total > 0, "expected at least one optimal model");
    assert!(
        infeasible_total + unbounded_total > 0,
        "expected non-optimal coverage too"
    );
    Ok(())
}

#[test]
fn hilbert_like_and_large_offset_and_mixed_sense_cases() -> Result<(), Error> {
    // 1. Cleared-denominator 4x4 Hilbert system: A_{ij} = 840 / (i + j + 1)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let cols: Vec<_> = (0..4)
        .map(|_| b.add_var(iv(Some(0), None)?, 1))
        .collect::<Result<_, _>>()?;
    let lcm = 840_i64;
    for i in 0..4_i64 {
        let mut rhs = 0_i64;
        let mut entries = Vec::new();
        for (j, &col) in cols.iter().enumerate() {
            let j_i64 = i64::try_from(j).map_err(|_| Error::DimensionMismatch)?;
            let a_ij = lcm / (i + j_i64 + 1);
            rhs += a_ij;
            entries.push((col, a_ij));
        }
        let _ = b.add_row_with_entries(iv(Some(rhs), Some(rhs))?, &entries)?;
    }
    let hilbert = b.build()?;
    for engine in [EngineKind::Dual, EngineKind::Primal] {
        let tag = run_one(&hilbert, engine, ScalingMode::Equilibrate)?;
        assert_eq!(tag, Some(CertifiedTag::Optimal(CertValue::from_i64(4))));
    }

    // 2. Large objective offset + Maximize sense + ranged/free/fixed variables
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    b.set_obj_offset(1_000_000_000_000)?;
    let x_free = b.add_var(iv(None, None)?, 3)?;
    let x_fixed = b.add_var(iv(Some(5), Some(5))?, 2)?;
    let x_ranged = b.add_var(iv(Some(-2), Some(4))?, -1)?;
    let _ = b.add_row_with_entries(iv(Some(1), Some(7))?, &[(x_free, 1), (x_ranged, 1)])?;
    let _ = b.add_row_with_entries(iv(Some(5), Some(5))?, &[(x_fixed, 1)])?;
    let mixed = b.build()?;
    // Max offset + 3*x_free + 10 - x_ranged s.t. 1 <= x_free + x_ranged <= 7, -2 <= x_ranged <= 4
    // Set x_free + x_ranged = 7, x_ranged = -2 -> x_free = 9 -> 1e12 + 27 + 10 + 2 = 1e12 + 39
    let expected = CertValue::from_i64(1_000_000_000_039);
    for engine in [EngineKind::Dual, EngineKind::Primal] {
        let tag = run_one(&mixed, engine, ScalingMode::Equilibrate)?;
        assert_eq!(tag, Some(CertifiedTag::Optimal(expected.clone())));
    }

    // 3. Ill-scaled diagonal (1..10^8) with exact integer solution
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut vars = Vec::new();
    for &scale in &[1_i64, 1_000, 1_000_000, 100_000_000] {
        let v = b.add_var(iv(Some(0), Some(10))?, 1)?;
        let _ = b.add_row_with_entries(iv(Some(3 * scale), None)?, &[(v, scale)])?;
        vars.push(v);
    }
    let scaled = b.build()?;
    for engine in [EngineKind::Dual, EngineKind::Primal] {
        let tag = run_one(&scaled, engine, ScalingMode::Equilibrate)?;
        assert_eq!(tag, Some(CertifiedTag::Optimal(CertValue::from_i64(12))));
    }

    // 4. Degenerate cycling-prone model (Beale-style scaled integers)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x1 = b.add_var(iv(Some(0), None)?, -75)?;
    let x2 = b.add_var(iv(Some(0), None)?, 20_000)?;
    let x3 = b.add_var(iv(Some(0), None)?, -25)?;
    let x4 = b.add_var(iv(Some(0), None)?, 600)?;
    let _ = b.add_row_with_entries(
        iv(None, Some(0))?,
        &[(x1, 25), (x2, -800), (x3, -4), (x4, 900)],
    )?;
    let _ = b.add_row_with_entries(
        iv(None, Some(0))?,
        &[(x1, 50), (x2, -1_200), (x3, -5), (x4, 600)],
    )?;
    let _ = b.add_row_with_entries(iv(None, Some(100))?, &[(x3, 100)])?;
    let beale = b.build()?;
    let dual_tag = run_one(&beale, EngineKind::Dual, ScalingMode::Equilibrate)?;
    let primal_tag = run_one(&beale, EngineKind::Primal, ScalingMode::Equilibrate)?;
    assert_eq!(dual_tag, primal_tag);
    let beale_expected = CertValue::from_i64(-65)
        .checked_div(&CertValue::from_i64(2))
        .ok_or(Error::ExactOverflow)?;
    assert_eq!(dual_tag, Some(CertifiedTag::Optimal(beale_expected)));
    Ok(())
}
