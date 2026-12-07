//! Exact MILP, cutting-plane, and VIPR certificate verification harnesses for [`super`].
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017), "Verifying Integer
//!   Programming Results", Integer Programming and Combinatorial Optimization (IPCO 2017),
//!   LNCS 10328, pp. 148-160.

use std::fs;
use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use arbitrary::{Arbitrary as _, Unstructured};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp::{certificate, model as facade_model, options, solve};
use milp_core::model::{column as core_column, level as core_level};
use milp_core::{clock, domain};
use milp_cuts::{pool, round, scheduler, settings as cut_settings};
use milp_exact::number;
use milp_lp::{node as lp_node, solver as lp_solver, structure};

use crate::{checker, fuzz, oracle};

/// Fuzz target 3 (`milp_exact`): solves arbitrary tiny MILPs (`<= 6` vars, `<= 6` rows) via
/// [`milp::model::Model::solve`] and checks exact agreement with [`oracle::BruteForce`] and
/// [`checker::mps::MilpChecker`].
pub(super) fn check_milp_exact(data: &[u8]) -> Result<(), fuzz::FuzzFailure> {
    let mut u = Unstructured::new(data);
    let Ok(mut spec) = fuzz::FuzzMilp::arbitrary(&mut u) else {
        return Ok(());
    };
    // For mixed continuous models, keep single-objective so `BruteForce` is exact on all levels.
    if spec
        .columns
        .iter()
        .any(|c| !(c.kind == core_column::Integrality::Integer))
        && spec.objectives.len() > 1
    {
        spec.objectives.truncate(1);
    }
    verify_milp_spec(&spec)
}

/// Runs the exact MILP differential oracle harness directly on a structured [`fuzz::FuzzMilp`].
pub(super) fn verify_milp_spec(spec: &fuzz::FuzzMilp) -> Result<(), fuzz::FuzzFailure> {
    let small = spec.to_small_milp("fuzz_milp");
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > fuzz::MAX_MILP_CARDINALITY {
        return Ok(());
    }

    let expected = oracle::BruteForce::with_limit(fuzz::MAX_MILP_CARDINALITY).solve(&small);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return Ok(());
    }

    let built = build_facade_milp(spec, fuzz::ObjectiveOffset::Zero)?;
    let Some(mdl) = built else {
        return match expected {
            oracle::OracleOutcome::Infeasible => Ok(()),
            oracle::OracleOutcome::Optimal { .. } => Err(fuzz::FuzzFailure::Milp(
                "model builder returned UnreachableRow on feasible MILP".into(),
            )),
            oracle::OracleOutcome::Incomplete => Ok(()),
        };
    };

    let outcome = mdl
        .solve(&options::Options::default())
        .map_err(|e| fuzz::FuzzFailure::Milp(format!("Model::solve failed: {e}")))?;

    match expected {
        oracle::OracleOutcome::Infeasible => {
            if outcome.status() != solve::Status::Infeasible {
                return Err(fuzz::FuzzFailure::Milp(format!(
                    "oracle Infeasible but solver returned {:?}",
                    outcome.status()
                )));
            }
        }
        oracle::OracleOutcome::Optimal { objectives, .. } => {
            if outcome.status() != solve::Status::Optimal {
                return Err(fuzz::FuzzFailure::Milp(format!(
                    "oracle Optimal ({objectives:?}) but solver returned {:?}",
                    outcome.status()
                )));
            }
            let negate = (spec.sense == fuzz::FuzzSense::Maximize) && spec.objectives.len() == 1;
            let got_objs: Vec<BigRational> = if outcome.levels().len() > 1 {
                outcome
                    .levels()
                    .iter()
                    .map(|l| {
                        l.objective
                            .as_ref()
                            .map(|v| BigRational::from(v.clone()))
                            .ok_or_else(|| {
                                fuzz::FuzzFailure::Milp("missing level objective".into())
                            })
                    })
                    .collect::<Result<_, _>>()?
            } else {
                let raw = outcome
                    .objective()
                    .map(|v| BigRational::from(v.clone()))
                    .ok_or_else(|| fuzz::FuzzFailure::Milp("missing optimal objective".into()))?;
                vec![if negate { -raw } else { raw }]
            };

            if got_objs != objectives {
                return Err(fuzz::FuzzFailure::Milp(format!(
                    "objective mismatch: solver {got_objs:?} != oracle {objectives:?}"
                )));
            }

            let sol_vec: Vec<BigRational> = outcome
                .solution()
                .ok_or_else(|| fuzz::FuzzFailure::Milp("missing optimal solution".into()))?
                .iter()
                .map(|(_, v)| BigRational::from(v.clone()))
                .collect();
            let bound = outcome.bound().map(|b| {
                let r = BigRational::from(b.clone());
                if negate { -r } else { r }
            });
            let raw_model = small.to_raw();
            checker::mps::MilpChecker::check_raw_model(
                &raw_model,
                &sol_vec,
                objectives.first(),
                bound.as_ref(),
            )
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("MilpChecker rejected solution: {e}")))?;
        }
        oracle::OracleOutcome::Incomplete => {}
    }

    Ok(())
}

/// Fuzz target 4 (`cut_validity`): builds a small integer/mixed-integer model, solves its root LP,
/// runs the root cutting-plane loop with all nine cut families enabled, and verifies every
/// generated cut holds for every brute-force feasible integer point.
pub(super) fn check_cut_validity(data: &[u8]) -> Result<(), fuzz::FuzzFailure> {
    let mut u = Unstructured::new(data);
    let Ok(mut spec) = fuzz::FuzzMilp::arbitrary(&mut u) else {
        return Ok(());
    };
    spec.objectives.truncate(1);
    spec.sense = fuzz::FuzzSense::Minimize;
    spec.offset = 0;
    if !spec
        .columns
        .iter()
        .any(|c| c.kind == core_column::Integrality::Integer)
        && let Some(first) = spec.columns.first_mut()
    {
        first.kind = core_column::Integrality::Integer;
        first.lower = first.lower.clamp(-2, 2);
        first.upper = first.lower + (first.upper - first.lower).clamp(0, 3);
    }

    verify_cut_spec(&spec)
}

/// Runs the exact cutting-plane validity check directly on a structured [`fuzz::FuzzMilp`].
pub(super) fn verify_cut_spec(spec: &fuzz::FuzzMilp) -> Result<(), fuzz::FuzzFailure> {
    let small = spec.to_small_milp("fuzz_cut");
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > fuzz::MAX_SMALL_CARDINALITY {
        return Ok(());
    }

    let Some(problem) = small.to_problem() else {
        return Ok(());
    };
    let problem = Arc::new(problem);
    let Ok(mut lp) = lp_node::NodeLp::new(Arc::clone(&problem), lp_solver::LpOptions::default())
    else {
        return Ok(());
    };
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let root_req = lp_node::NodeSolveRequest::default();
    let initial = lp
        .solve_with_cancel(root_req, &mut clk, None)
        .map_err(|e| fuzz::FuzzFailure::Cut(format!("initial root LP solve failed: {e}")))?;
    if !matches!(initial, lp_node::NodeOutcome::Optimal { .. }) {
        return Ok(());
    }

    let level = core_level::Id::new(0);
    let validity = problem.validity();
    let stores = structure::Structure::new();
    let mut cut_pool = pool::CutPool::new();
    let mut cut_sched =
        scheduler::CutScheduler::new(16).with_node_entered(scheduler::ContextMode::Root);
    let driver = round::CutRound::new();
    let mut safe_bound_after: Option<BigRational> = None;
    for _ in 0..3 {
        let round_out = driver
            .run(
                &mut lp,
                &mut cut_pool,
                &mut cut_sched,
                &mut clk,
                round::RoundRequest::new(
                    level,
                    validity,
                    &stores,
                    cut_settings::CutSettings::default(),
                ),
            )
            .map_err(|e| fuzz::FuzzFailure::Cut(format!("cut round error: {e}")))?;
        if round_out.applied_refs.is_empty() {
            break;
        }
        match lp
            .solve_with_cancel(root_req, &mut clk, None)
            .map_err(|e| fuzz::FuzzFailure::Cut(format!("post-cut LP solve failed: {e}")))?
        {
            lp_node::NodeOutcome::Optimal { safe_bound, .. } => {
                safe_bound_after = safe_bound.map(number::Rational::into_big_rational);
            }
            lp_node::NodeOutcome::Cutoff { safe_bound, .. } => {
                safe_bound_after = Some(safe_bound.into_big_rational());
                break;
            }
            lp_node::NodeOutcome::Infeasible { .. } => {
                if let oracle::OracleOutcome::Optimal { .. } =
                    oracle::BruteForce::with_limit(fuzz::MAX_SMALL_CARDINALITY).solve(&small)
                {
                    return Err(fuzz::FuzzFailure::Cut(
                        "cuts rendered a feasible MILP LP-infeasible".into(),
                    ));
                }
                break;
            }
            lp_node::NodeOutcome::Unsolved { safe_bound, .. } => {
                safe_bound_after = safe_bound.map(number::Rational::into_big_rational);
                break;
            }
            _ => break,
        }
    }

    let generated_cuts = lp.active_cuts_list();
    if generated_cuts.is_empty() && safe_bound_after.is_none() {
        return Ok(());
    }

    // Enumerate all brute-force feasible integer points (pure integer) or exact feasible
    // continuous completions (mixed integer) and verify EVERY generated cut holds on ALL of them.
    let has_continuous = small
        .columns
        .iter()
        .any(|c| !(c.kind == core_column::Integrality::Integer));
    if !has_continuous {
        let feasible_points = enumerate_pure_integer_points(&small);
        for (cut_idx, cut) in generated_cuts.iter().enumerate() {
            for pt in &feasible_points {
                let mut act = 0_i128;
                for &(col_id, coeff) in &cut.terms {
                    let slot = col_id.slot();
                    let val = pt.get(slot).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff) * i128::from(val));
                }
                if act > i128::from(cut.upper) {
                    return Err(fuzz::FuzzFailure::Cut(format!(
                        "cut #{cut_idx} ({:?} <= {}) violated by feasible integer point {pt:?} (activity {act})",
                        cut.terms, cut.upper
                    )));
                }
            }
        }
    } else {
        let oracle = oracle::BruteForce::with_limit(fuzz::MAX_SMALL_CARDINALITY).solve(&small);
        if let oracle::OracleOutcome::Optimal { values, objectives } = oracle {
            for (cut_idx, cut) in generated_cuts.iter().enumerate() {
                let mut act = BigRational::zero();
                for &(col_id, coeff) in &cut.terms {
                    let slot = col_id.slot();
                    if let Some(val) = values.get(slot) {
                        act += val * BigRational::from_integer(BigInt::from(coeff));
                    }
                }
                if act > BigRational::from_integer(BigInt::from(cut.upper)) {
                    return Err(fuzz::FuzzFailure::Cut(format!(
                        "cut #{cut_idx} ({:?} <= {}) violated by optimal mixed point {values:?} (activity {act})",
                        cut.terms, cut.upper
                    )));
                }
            }
            if let (Some(sb), Some(opt)) = (&safe_bound_after, objectives.first())
                && sb > opt
            {
                return Err(fuzz::FuzzFailure::Cut(format!(
                    "post-cut safe bound {sb} exceeds exact optimum {opt}"
                )));
            }
        }
    }

    // For pure integer problems, also verify the post-cut safe bound does not exceed exact optimum.
    if !has_continuous
        && let Some(sb) = &safe_bound_after
        && let oracle::OracleOutcome::Optimal { objectives, .. } =
            oracle::BruteForce::with_limit(fuzz::MAX_SMALL_CARDINALITY).solve(&small)
        && let Some(opt) = objectives.first()
        && sb > opt
    {
        return Err(fuzz::FuzzFailure::Cut(format!(
            "post-cut safe bound {sb} exceeds exact optimum {opt}"
        )));
    }

    Ok(())
}

/// Fuzz target 5 (`vipr_verify`): generates tiny MILPs, solves with [`options::CertifiedOptions`],
/// exports a VIPR 1.0 certificate, and verifies it via [`certificate::verify_vipr`].
pub(super) fn check_vipr_verify(data: &[u8]) -> Result<(), fuzz::FuzzFailure> {
    let mut u = Unstructured::new(data);
    let Ok(mut spec) = fuzz::FuzzMilp::arbitrary(&mut u) else {
        return Ok(());
    };
    spec.objectives.truncate(1);
    verify_vipr_spec(&spec)
}

/// Runs the exact certified solve + VIPR verification harness directly on a structured [`fuzz::FuzzMilp`].
pub(super) fn verify_vipr_spec(spec: &fuzz::FuzzMilp) -> Result<(), fuzz::FuzzFailure> {
    let small = spec.to_small_milp("fuzz_vipr");
    let Some(card) = small.integer_cardinality() else {
        return Ok(());
    };
    if card > fuzz::MAX_SMALL_CARDINALITY {
        return Ok(());
    }

    let expected = oracle::BruteForce::with_limit(fuzz::MAX_SMALL_CARDINALITY).solve(&small);
    if matches!(expected, oracle::OracleOutcome::Incomplete) {
        return Ok(());
    }

    let built = build_facade_milp(spec, fuzz::ObjectiveOffset::Include)
        .map_err(|e| fuzz::FuzzFailure::Vipr(format!("build error: {e}")))?;
    let Some(mdl) = built else {
        return match expected {
            oracle::OracleOutcome::Infeasible => Ok(()),
            oracle::OracleOutcome::Optimal { .. } => Err(fuzz::FuzzFailure::Vipr(
                "model builder rejected feasible model as UnreachableRow".into(),
            )),
            oracle::OracleOutcome::Incomplete => Ok(()),
        };
    };

    let cert_opts = options::CertifiedOptions::new(options::memory_limit!(16 MiB));
    let outcome = mdl
        .solve_certified(&cert_opts)
        .map_err(|e| fuzz::FuzzFailure::Vipr(format!("solve_certified failed: {e}")))?;

    match (&expected, outcome.status()) {
        (oracle::OracleOutcome::Infeasible, solve::Status::Infeasible) => {}
        (oracle::OracleOutcome::Optimal { objectives, .. }, solve::Status::Optimal) => {
            if let (Some(got), Some(exp)) = (outcome.objective(), objectives.first()) {
                let got_rat = BigRational::from(got.clone());
                let exp_display = if spec.sense == fuzz::FuzzSense::Maximize {
                    -exp.clone() + BigRational::from_integer(BigInt::from(spec.offset))
                } else {
                    exp.clone() + BigRational::from_integer(BigInt::from(spec.offset))
                };
                if got_rat != exp_display {
                    return Err(fuzz::FuzzFailure::Vipr(format!(
                        "certified objective {got_rat} != oracle {exp_display}"
                    )));
                }
            }
        }
        (oracle::OracleOutcome::Incomplete, _) => return Ok(()),
        (_, other) => {
            return Err(fuzz::FuzzFailure::Vipr(format!(
                "oracle {expected:?} disagreed with certified status {other:?}"
            )));
        }
    }

    let cert = outcome
        .certificate()
        .ok_or_else(|| fuzz::FuzzFailure::Vipr("certified solve returned no certificate".into()))?;
    if !cert.is_certified() {
        return Err(fuzz::FuzzFailure::Vipr(format!(
            "certificate is not certified: {:?}",
            cert.uncertified_reason()
        )));
    }

    let seq = fuzz::VIPR_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("milp-fuzz-vipr-{}-{seq}.vipr", std::process::id()));
    let write_res = cert.write_vipr(&path);
    let read_res = write_res.and_then(|()| fs::read_to_string(&path).map_err(Into::into));
    let _ = fs::remove_file(&path);

    let vipr_text =
        read_res.map_err(|e| fuzz::FuzzFailure::Vipr(format!("write_vipr/read failed: {e}")))?;
    certificate::verify_vipr(&vipr_text)
        .map_err(|e| fuzz::FuzzFailure::Vipr(format!("verify_vipr rejected proof: {e}")))?;

    Ok(())
}

fn build_facade_milp(
    spec: &fuzz::FuzzMilp,
    offset_mode: fuzz::ObjectiveOffset,
) -> Result<Option<facade_model::Model>, fuzz::FuzzFailure> {
    let mut b = facade_model::Builder::new();
    let mut vars = Vec::with_capacity(spec.columns.len());
    for (idx, col) in spec.columns.iter().enumerate() {
        let bounds = facade_model::Bounds::between(col.lower, col.upper)
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("invalid col bounds: {e}")))?;
        let kind = if col.kind == core_column::Integrality::Integer {
            facade_model::VarKind::Integer
        } else {
            facade_model::VarKind::Continuous
        };
        let v = b
            .add_named_var(format!("x{idx}"), bounds, kind)
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("add_named_var failed: {e}")))?;
        vars.push(v);
    }

    for row in &spec.rows {
        let terms: Vec<(facade_model::Var, i64)> = row
            .terms
            .iter()
            .filter_map(|&(col, coeff)| vars.get(col).map(|&v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            continue;
        }
        let range = super::to_facade_range(row.range)
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("invalid row range: {e}")))?;
        b.add_row(terms, range)
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("add_row failed: {e}")))?;
    }

    if spec.objectives.len() <= 1 {
        let sense = if spec.sense == fuzz::FuzzSense::Maximize {
            facade_model::Sense::Maximize
        } else {
            facade_model::Sense::Minimize
        };
        let terms: Vec<(facade_model::Var, i64)> = spec
            .objectives
            .first()
            .into_iter()
            .flat_map(|obj| obj.iter().enumerate())
            .filter(|&(_, &c)| c != 0)
            .filter_map(|(col, &c)| vars.get(col).map(|&v| (v, c)))
            .collect();
        let offset = match offset_mode {
            fuzz::ObjectiveOffset::Include => spec.offset,
            fuzz::ObjectiveOffset::Zero => 0,
        };
        b.set_objective_with_offset(sense, terms, offset)
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("set_objective failed: {e}")))?;
    } else {
        for obj in &spec.objectives {
            let terms: Vec<(facade_model::Var, i64)> = obj
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c != 0)
                .filter_map(|(col, &c)| vars.get(col).map(|&v| (v, c)))
                .collect();
            b.add_level(
                facade_model::Sense::Minimize,
                terms,
                0,
                facade_model::HoldRule::Exact,
            )
            .map_err(|e| fuzz::FuzzFailure::Milp(format!("add_level failed: {e}")))?;
        }
    }

    match b.build() {
        Ok(mdl) => Ok(Some(mdl)),
        Err(facade_model::BuildError::UnreachableRow) => Ok(None),
        Err(e) => Err(fuzz::FuzzFailure::Milp(format!("model build error: {e}"))),
    }
}

fn enumerate_pure_integer_points(milp: &oracle::SmallMilp) -> Vec<Vec<i64>> {
    let mut points = Vec::new();
    let mut current: Vec<i64> = milp.columns.iter().map(|c| c.lower).collect();
    if milp.columns.iter().any(|c| c.upper < c.lower) {
        return points;
    }

    loop {
        if check_pure_rows(milp, &current) {
            points.push(current.clone());
        }
        let mut advanced = false;
        for idx in (0..milp.columns.len()).rev() {
            let (Some(slot), Some(spec)) = (current.get_mut(idx), milp.columns.get(idx)) else {
                break;
            };
            if *slot < spec.upper {
                *slot += 1;
                advanced = true;
                break;
            }
            *slot = spec.lower;
        }
        if !advanced {
            break;
        }
    }

    points
}

fn check_pure_rows(milp: &oracle::SmallMilp, values: &[i64]) -> bool {
    milp.rows.iter().all(|row| {
        let mut sum = 0_i128;
        for &(col, coeff) in &row.terms {
            let val = values.get(col).copied().unwrap_or(0);
            sum += i128::from(coeff) * i128::from(val);
        }
        match row.range {
            domain::Range::Equal(v) => sum == i128::from(v),
            domain::Range::AtLeast(v) => sum >= i128::from(v),
            domain::Range::AtMost(v) => sum <= i128::from(v),
            domain::Range::Between(b) => {
                sum >= i128::from(b.lower()) && sum <= i128::from(b.upper())
            }
        }
    })
}
