//! Exact leaf dual-bound, basis-solve, and Farkas VIPR certificate generation bridges for
//! VIPR 1.0 DAGs and worker fragments.

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::problem::{self, objective};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_model::kernel::model as kernel_model;
use milp_model::lp_bridge::{basis as lp_basis, direct};
use milp_model::policy;

use crate::cert::{self, basis, dag, derive, stitch};

/// Generic outcome produced by exact leaf derivation before lifting to DAG or fragment claims.
enum LeafOutcome<R> {
    Absurd(R),
    Bound { step: R, bound: BigRational },
}

struct LeafCoreInput<'a, B> {
    basis_ref: &'a basis::ProblemBasis,
    problem: &'a problem::Problem,
    active: &'a B,
    active_level: objective::LevelId,
    lp_policy: &'a policy::LpBridgePolicy,
    hint: Option<basis::LeafHint<'a>>,
    warm_state: Option<&'a lp_basis::BasisState>,
}

/// Derives an exact root LP claim (crossed-box contradiction, cached-basis dual bound, or fresh
/// LP proof) directly into `dag` under `Global` scope.
pub fn derive_exact_root_claim_into_dag(
    dag: &mut dag::ProofDag,
    problem: &problem::Problem,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    cached_basis: Option<&basis::BasisPartition>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    let active = basis::NodeActiveBounds::from_dag(dag);
    if let Some(partition) = cached_basis {
        let claim = derive_exact_leaf_with_hint_into_dag(
            dag,
            problem,
            &active,
            active_level,
            lp_policy,
            Some(basis::LeafHint::Basis(partition)),
            clock,
        )?;
        return Ok(claim);
    }

    let basis_arc = Arc::clone(dag.basis());
    let warm_snapshot = dag.cached_basis().map(|c| c.snapshot.clone());

    if let Some(cached) = dag.cached_basis().cloned() {
        let primal_ok = cached
            .primals
            .as_deref()
            .is_none_or(|p| basis::primals_satisfy_bounds(p, &active));
        if primal_ok {
            let mut sink = dag.scoped_sink(dag::StepScope::Global);
            if let Some((step, bound)) = derive::try_derive_dual_bound_from_basis_with(
                &basis_arc,
                problem,
                &active,
                &cached.partition,
                &mut sink,
            )? {
                return Ok(basis::ProvedClaim::Bound { step, bound });
            }
        }
    }

    let mut cached_out = None;
    let outcome = {
        let mut sink = dag.scoped_sink(dag::StepScope::Global);
        let input = LeafCoreInput {
            basis_ref: &basis_arc,
            problem,
            active: &active,
            active_level,
            lp_policy,
            hint: None,
            warm_state: warm_snapshot.as_ref(),
        };
        derive_leaf_core(&input, &mut cached_out, &mut sink, clock)?
    };
    if let Some(cached) = cached_out {
        dag.set_cached_basis(cached);
    }

    Ok(match outcome {
        LeafOutcome::Absurd(step) => basis::ProvedClaim::Absurd(step),
        LeafOutcome::Bound { step, bound } => basis::ProvedClaim::Bound { step, bound },
    })
}

/// Derives an exact leaf proof claim directly into `dag` using optional pre-solved basis, dual,
/// or Farkas hints before falling back to a local exact LP solve.
pub fn derive_exact_leaf_with_hint_into_dag(
    dag: &mut dag::ProofDag,
    problem: &problem::Problem,
    active: &basis::NodeActiveBounds,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    hint: Option<basis::LeafHint<'_>>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    let warm_snap = dag.cached_basis().map(|c| c.snapshot.clone());
    let basis_arc = Arc::clone(dag.basis());
    let mut cached_out = None;
    let mut sink = dag.scoped_sink(dag::StepScope::Cutoff);
    let input = LeafCoreInput {
        basis_ref: &basis_arc,
        problem,
        active,
        active_level,
        lp_policy,
        hint,
        warm_state: warm_snap.as_ref(),
    };
    let outcome = derive_leaf_core(&input, &mut cached_out, &mut sink, clock)?;

    Ok(match outcome {
        LeafOutcome::Absurd(step) => basis::ProvedClaim::Absurd(step),
        LeafOutcome::Bound { step, bound } => basis::ProvedClaim::Bound { step, bound },
    })
}

/// Derives an exact leaf proof claim directly inside worker-local `frag` at `node_id`.
pub fn derive_exact_leaf_with_hint_into_fragment(
    frag: &mut stitch::FragmentBuilder,
    problem: &problem::Problem,
    node_id: space_node::NodeId,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    hint: Option<basis::LeafHint<'_>>,
    clock: &mut clock::DetClock,
) -> Result<stitch::FragProvedClaim, cert::ViprError> {
    let basis_arc = Arc::clone(frag.basis());
    let active = frag
        .node_bounds(node_id)
        .cloned()
        .ok_or(cert::ViprError::UnknownReference)?;
    frag.set_scope(dag::StepScope::Node(node_id));
    let mut cached_out = None;
    let input = LeafCoreInput {
        basis_ref: &basis_arc,
        problem,
        active: &active,
        active_level,
        lp_policy,
        hint,
        warm_state: None,
    };
    let outcome = derive_leaf_core(&input, &mut cached_out, frag, clock)?;

    Ok(match outcome {
        LeafOutcome::Absurd(step) => stitch::FragProvedClaim::Absurd(step),
        LeafOutcome::Bound { step, bound } => stitch::FragProvedClaim::Bound { step, bound },
    })
}

/// Extracts a canonical MIP [`basis::BasisPartition`] from a captured [`lp_basis::BasisState`].
#[must_use]
pub fn extract_basis_partition(
    km: &kernel_model::Model,
    lowered: &direct::LoweredModel,
    state: &lp_basis::BasisState,
) -> basis::BasisPartition {
    let col_statuses = km
        .columns()
        .iter()
        .map(|spec| {
            state
                .column_basis_status(lowered, spec.id)
                .unwrap_or(lp_basis::BasisStatus::Lower)
        })
        .collect();

    let mut linear_row_statuses = Vec::with_capacity(km.num_linear());
    for (row_slot, spec) in km.linear_rows().iter().enumerate() {
        let status = state
            .linear_row_basis_status(lowered, row_slot)
            .unwrap_or(lp_basis::BasisStatus::Basic);
        linear_row_statuses.push((spec.id, status));
    }

    basis::BasisPartition::new(col_statuses, linear_row_statuses)
}

fn derive_leaf_core<S: basis::ProofSink, B: basis::BoundTable<S::Ref>>(
    input: &LeafCoreInput<'_, B>,
    cached_out: &mut Option<basis::CachedLpBasis>,
    sink: &mut S,
    clock: &mut clock::DetClock,
) -> Result<LeafOutcome<S::Ref>, cert::ViprError> {
    let basis_ref = input.basis_ref;
    let problem = input.problem;
    let active = input.active;

    if let Some(step) = derive::derive_any_crossed_bound_with(active, sink) {
        return Ok(LeafOutcome::Absurd(step));
    }

    if let Some(leaf_hint) = input.hint {
        match leaf_hint {
            basis::LeafHint::Farkas(mults) => {
                let step = derive::derive_farkas_with(basis_ref, problem, active, mults, sink)?;
                return Ok(LeafOutcome::Absurd(step));
            }
            basis::LeafHint::Duals(duals) => {
                if let Some((step, bound)) = derive::try_derive_dual_bound_from_duals_with(
                    basis_ref, problem, active, duals, sink,
                )? {
                    return Ok(LeafOutcome::Bound { step, bound });
                }
            }
            basis::LeafHint::Basis(partition) => {
                if let Some((step, bound)) = derive::try_derive_dual_bound_from_basis_with(
                    basis_ref, problem, active, partition, sink,
                )? {
                    return Ok(LeafOutcome::Bound { step, bound });
                }
            }
        }
    }

    let km = kernel_model::Model::from_problem(problem)
        .map_err(|err| cert::ViprError::Lp(err.to_string()))?;
    let lowered =
        direct::lower_kernel_model(&km).map_err(|err| cert::ViprError::Lp(err.to_string()))?;
    let tightenings = collect_active_tightenings(&km, active);
    let leaf_req = direct::LeafSolveRequest::new(
        &km,
        &lowered,
        input.active_level,
        input.lp_policy,
        &tightenings,
        input.warm_state,
    );

    let solved = direct::solve_leaf_lp(&leaf_req, clock)
        .map_err(|err| cert::ViprError::Lp(err.to_string()))?;

    match solved {
        direct::LeafSolveOutcome::Infeasible(mults) => {
            let step = derive::derive_farkas_with(basis_ref, problem, active, &mults, sink)?;
            Ok(LeafOutcome::Absurd(step))
        }
        direct::LeafSolveOutcome::Optimal { duals, basis_state } => {
            let partition = extract_basis_partition(&km, &lowered, &basis_state);
            *cached_out = Some(basis::CachedLpBasis {
                snapshot: *basis_state,
                partition: partition.clone(),
                primals: None,
            });
            if let Some(ref dual_slice) = duals
                && let Some((step, bound)) = derive::try_derive_dual_bound_from_duals_with(
                    basis_ref, problem, active, dual_slice, sink,
                )?
            {
                return Ok(LeafOutcome::Bound { step, bound });
            }
            let (step, bound) = derive::try_derive_dual_bound_from_basis_with(
                basis_ref, problem, active, &partition, sink,
            )?
            .ok_or(cert::ViprError::NonCertifiableLeafLp(
                "exact basis dual solve failed",
            ))?;
            Ok(LeafOutcome::Bound { step, bound })
        }
        direct::LeafSolveOutcome::NonCertifiable(reason) => {
            Err(cert::ViprError::NonCertifiableLeafLp(reason))
        }
    }
}

fn collect_active_tightenings<R: Clone, B: basis::BoundTable<R>>(
    km: &kernel_model::Model,
    active: &B,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut out = Vec::new();
    for (slot, col_spec) in km.columns().iter().enumerate() {
        if let Some((_, lo_rat)) = active.lower_bound(slot)
            && let Some(lo_i64) = rational_floor_i64(lo_rat)
        {
            let tighter = match col_spec.lower {
                domain::Endpoint::Finite(cur) => lo_i64 > cur,
                domain::Endpoint::Free => true,
            };
            if tighter {
                out.push((col_spec.id, domain::Side::Lower, lo_i64));
            }
        }
        if let Some((_, hi_rat)) = active.upper_bound(slot)
            && let Some(hi_i64) = rational_ceil_i64(hi_rat)
        {
            let tighter = match col_spec.upper {
                domain::Endpoint::Finite(cur) => hi_i64 < cur,
                domain::Endpoint::Free => true,
            };
            if tighter {
                out.push((col_spec.id, domain::Side::Upper, hi_i64));
            }
        }
    }

    out
}

fn rational_floor_i64(r: &BigRational) -> Option<i64> {
    let f = r.floor();
    if f.is_integer() {
        f.numer().to_i64()
    } else {
        None
    }
}

fn rational_ceil_i64(r: &BigRational) -> Option<i64> {
    let c = r.ceil();
    if c.is_integer() {
        c.numer().to_i64()
    } else {
        None
    }
}
