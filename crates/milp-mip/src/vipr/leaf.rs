//! Generic exact Farkas and dual-bound leaf derivation into [`dag::ProofDag`] or [`stitch::WorkerProofFragment`].

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::{domain, raw};
use milp_lp::solver as lp_solver;

use crate::node::store;
use crate::vipr::{self, basis, dag, derive, stitch};

/// Shared immutable inputs for deriving an exact LP Farkas or dual-bound proof at one leaf.
struct LeafDerivationInput<'a> {
    problem: &'a problem::MipProblem,
    active_level: level::Id,
    basis: &'a basis::ProblemBasis,
    cutoff: Option<&'a (basis::ProofStepId, BigRational)>,
    cutoff_policy: vipr::CutoffUsage,
}

enum RawLeafResult<R> {
    Absurd(R),
    Bound { step: R, bound: BigRational },
}

/// Derives an exact assumption-free root [`basis::ProvedClaim`] without attaching a leaf claim
/// to [`store::NodeId::ROOT`].
pub(crate) fn derive_exact_root_claim_into_dag(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    derive_claim_into_dag(
        rec,
        problem,
        active_level,
        store::NodeId::ROOT,
        dag::StepScope::Global,
        vipr::CutoffUsage::Disabled,
    )
}

/// Derives an exact leaf [`basis::ProvedClaim`] for `node_id` directly inside `rec`.
pub(crate) fn derive_exact_leaf_into_dag(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: store::NodeId,
    cutoff_policy: vipr::CutoffUsage,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    let claim = derive_claim_into_dag(
        rec,
        problem,
        active_level,
        node_id,
        dag::StepScope::Node(node_id),
        cutoff_policy,
    )?;
    rec.record_leaf(node_id, claim.clone())?;

    Ok(claim)
}

fn derive_claim_into_dag(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: store::NodeId,
    scope: dag::StepScope,
    cutoff_policy: vipr::CutoffUsage,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    let active_bounds = rec
        .node_bounds(node_id)
        .cloned()
        .ok_or(vipr::ViprError::UnknownReference)?;
    let basis = Arc::clone(rec.dag().basis());
    let cutoff = rec.dag().active_cutoff();
    let input = LeafDerivationInput {
        problem,
        active_level,
        basis: &basis,
        cutoff: cutoff.as_ref(),
        cutoff_policy,
    };
    let mut sink = rec.dag_mut().scoped_sink(scope);
    let raw = derive_exact_leaf_generic(&input, &active_bounds, &mut sink)?;
    let claim = match raw {
        RawLeafResult::Absurd(step) => basis::ProvedClaim::Absurd(step),
        RawLeafResult::Bound { step, bound } => basis::ProvedClaim::Bound { step, bound },
    };

    Ok(claim)
}

/// Derives an exact leaf [`stitch::LocalClaim`] for `node_id` inside worker fragment `frag`.
pub(crate) fn derive_exact_leaf_into_fragment(
    frag: &mut stitch::WorkerProofFragment,
    problem: &problem::MipProblem,
    active_level: level::Id,
    snap: &stitch::ViprEpochSnapshot,
    active_bounds: &stitch::FragmentActiveBounds,
    node_id: store::NodeId,
    cutoff_policy: vipr::CutoffUsage,
) -> Result<stitch::LocalClaim, vipr::ViprError> {
    let input = LeafDerivationInput {
        problem,
        active_level,
        basis: snap.basis(),
        cutoff: snap.cutoff(),
        cutoff_policy,
    };
    let mut sink = frag.sink(stitch::StepOwner::Node(node_id));
    let raw = derive_exact_leaf_generic(&input, active_bounds, &mut sink)?;
    let claim = match raw {
        RawLeafResult::Absurd(step_ref) => stitch::LocalClaim::Absurd(step_ref),
        RawLeafResult::Bound { step, bound } => stitch::LocalClaim::Bound { step, bound },
    };
    frag.record_leaf(node_id, claim.clone());

    Ok(claim)
}

/// Derives a crossed-bound `Absurd` leaf inside worker fragment `frag` when node deltas crossed
/// a variable domain before LP construction.
pub(crate) fn derive_crossed_leaf_into_fragment(
    frag: &mut stitch::WorkerProofFragment,
    active_bounds: &stitch::FragmentActiveBounds,
    node_id: store::NodeId,
) -> Result<stitch::LocalClaim, vipr::ViprError> {
    let mut sink = frag.sink(stitch::StepOwner::Node(node_id));
    let step_ref = derive::derive_any_crossed_bound_with(active_bounds, &mut sink)?;
    let claim = stitch::LocalClaim::Absurd(step_ref);
    frag.record_leaf(node_id, claim.clone());

    Ok(claim)
}

fn derive_exact_leaf_generic<S, B>(
    input: &LeafDerivationInput<'_>,
    active_bounds: &B,
    sink: &mut S,
) -> Result<RawLeafResult<S::Ref>, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let lvl = input
        .problem
        .objectives()
        .level(input.active_level)
        .ok_or(vipr::ViprError::InvalidLevel(input.active_level))?;
    let obj = input
        .problem
        .objectives()
        .objective(lvl.objective())
        .ok_or(vipr::ViprError::InvalidLevel(input.active_level))?;

    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(input.problem.columns().len());
    for (col_id, col_def) in input.problem.columns().iter() {
        let mut lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let mut hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        if let Some((_, val)) = active_bounds.lower_bound(col_id.slot())
            && let Some(v) = val.to_integer().to_i64()
        {
            lo = match lo {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.max(v)),
            };
        }
        if let Some((_, val)) = active_bounds.upper_bound(col_id.slot())
            && let Some(v) = val.to_integer().to_i64()
        {
            hi = match hi {
                domain::Endpoint::Free => domain::Endpoint::Finite(v),
                domain::Endpoint::Finite(cur) => domain::Endpoint::Finite(cur.min(v)),
            };
        }
        match builder.add_var(lo, hi) {
            Ok(v) => vars.push(v),
            Err(err) => {
                if let Ok(step) =
                    derive::derive_crossed_bound_with(active_bounds, col_id.slot(), sink)
                {
                    return Ok(RawLeafResult::Absurd(step));
                }
                return Err(err.into());
            }
        }
    }

    let mut row_map = Vec::with_capacity(input.problem.rows().len());
    for (row_id, row_def) in input.problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            if !row_def.domain_range().contains(0) {
                let step = derive::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(step));
            }
            continue;
        }
        match builder.add_row(terms, row_def.domain_range()) {
            Ok(r) => row_map.push((r, row_id)),
            Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
                let step = derive::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(step));
            }
            Err(err) => return Err(err.into()),
        }
    }

    let obj_terms: Vec<(lp_solver::Var, i64)> = obj
        .terms()
        .iter()
        .filter(|&&(_, c)| c != 0)
        .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
        .collect();
    builder.set_objective(raw::RawSense::Minimize, obj_terms)?;

    let opts = lp_solver::LpOptions::new()
        .with_presolve(lp_solver::PresolveMode::Off)
        .with_polish(lp_solver::PolishMode::Auto);
    let mut lp = match builder.build_with_options(opts) {
        Ok(lp) => lp,
        Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
            for &(_, row_id) in &row_map {
                if let Ok(step) = derive::derive_unreachable_row_with(
                    input.basis,
                    input.problem,
                    active_bounds,
                    row_id,
                    sink,
                ) {
                    return Ok(RawLeafResult::Absurd(step));
                }
            }
            return Err(lp_solver::LpError::UnreachableRow.into());
        }
        Err(err) => return Err(err.into()),
    };
    let lp_out = lp.solve()?;

    match lp_out.verdict() {
        lp_solver::LpVerdict::Infeasible => {
            let farkas = lp_out
                .farkas()
                .ok_or(vipr::ViprError::NonContradictoryFarkas)?;
            let mut mults = Vec::with_capacity(farkas.multipliers().len());
            for (r, m) in farkas.multipliers() {
                if let Some(&(_, pid)) = row_map.get(r.index()) {
                    mults.push((pid, m.clone()));
                }
            }
            let step = derive::derive_farkas_with(
                input.basis,
                input.problem,
                active_bounds,
                &mults,
                sink,
            )?;

            Ok(RawLeafResult::Absurd(step))
        }
        lp_solver::LpVerdict::Optimal => {
            let mut duals = Vec::new();
            if let Some(d_iter) = lp_out.duals() {
                for (r, d) in d_iter {
                    if !d.is_zero()
                        && let Some(&(_, pid)) = row_map.get(r.index())
                    {
                        duals.push((pid, d.clone()));
                    }
                }
            }
            let (bound_step, bound) = derive::derive_dual_bound_with(
                input.basis,
                input.problem,
                active_bounds,
                &duals,
                sink,
            )?;
            if input.cutoff_policy == vipr::CutoffUsage::Allowed
                && let Some(&(cutoff_step, ref cutoff_rhs)) = input.cutoff
                && &bound > cutoff_rhs
            {
                let absurd_step = derive::derive_cutoff_absurd_with(
                    bound_step,
                    &bound,
                    cutoff_step,
                    cutoff_rhs,
                    sink,
                )?;
                return Ok(RawLeafResult::Absurd(absurd_step));
            }

            Ok(RawLeafResult::Bound {
                step: bound_step,
                bound,
            })
        }
        lp_solver::LpVerdict::Unbounded => Err(vipr::ViprError::NonCertifiableLeafLp("Unbounded")),
        lp_solver::LpVerdict::InfeasibleOrUnbounded => Err(vipr::ViprError::NonCertifiableLeafLp(
            "InfeasibleOrUnbounded",
        )),
        lp_solver::LpVerdict::PivotLimit => {
            Err(vipr::ViprError::NonCertifiableLeafLp("PivotLimit"))
        }
        lp_solver::LpVerdict::WorkLimit => Err(vipr::ViprError::NonCertifiableLeafLp("WorkLimit")),
        lp_solver::LpVerdict::Cancelled => Err(vipr::ViprError::NonCertifiableLeafLp("Cancelled")),
        lp_solver::LpVerdict::Unsolved | _ => {
            Err(vipr::ViprError::NonCertifiableLeafLp("Unsolved"))
        }
    }
}
