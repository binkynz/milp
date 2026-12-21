//! Exact leaf dual-bound, basis-solve, and Farkas VIPR certificate generation bridges for
//! VIPR 1.0 DAGs and worker fragments.

use std::sync::Arc;

use num_traits::ToPrimitive as _;

use milp_core::problem::{self, objective};
use milp_core::space::node as space_node;
use milp_core::{clock, domain};
use milp_model::kernel::model as kernel_model;
use milp_model::lp_bridge::{basis as lp_basis, direct};
use milp_model::policy;

use crate::{self as cert, basis, dag, derive, stitch};

/// Pre-lowered kernel and direct LP models reused across repeated leaf certifications.
#[derive(Clone, Debug)]
pub struct CachedLeafModel {
    source: problem::Problem,
    km: kernel_model::Model,
    lowered: direct::LoweredModel,
}

impl CachedLeafModel {
    /// Lowers `problem` once into reusable kernel and direct LP representations.
    pub fn from_problem(problem: &problem::Problem) -> Result<Self, cert::ViprError> {
        let km = kernel_model::Model::from_problem(problem)
            .map_err(|err| cert::ViprError::Lp(err.to_string()))?;
        let lowered =
            direct::lower_kernel_model(&km).map_err(|err| cert::ViprError::Lp(err.to_string()))?;
        Ok(Self {
            source: problem.clone(),
            km,
            lowered,
        })
    }

    /// Returns `true` when this cached lowering was built from an identical [`problem::Problem`].
    #[must_use]
    pub fn matches_problem(&self, problem: &problem::Problem) -> bool {
        self.source == *problem
    }

    /// Borrows the pre-lowered kernel model.
    #[must_use]
    pub const fn kernel_model(&self) -> &kernel_model::Model {
        &self.km
    }

    /// Borrows the pre-lowered direct LP model.
    #[must_use]
    pub const fn lowered_model(&self) -> &direct::LoweredModel {
        &self.lowered
    }
}

/// Shared inputs for cached exact leaf dual-bound or Farkas derivation.
#[derive(Clone, Copy, Debug)]
pub struct LeafDerivRequest<'a> {
    /// Original MIP problem whose relaxation is being certified.
    pub problem: &'a problem::Problem,
    /// Active objective level for the leaf LP solve.
    pub active_level: objective::LevelId,
    /// LP bridge policy controlling fallback exact solves.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Optional pre-solved basis, dual, or Farkas hint.
    pub hint: Option<basis::LeafHint<'a>>,
    /// Optional pre-lowered kernel and direct LP models.
    pub cached_model: Option<&'a CachedLeafModel>,
}

/// Generic outcome produced by exact leaf derivation before lifting to DAG or fragment claims.
enum LeafOutcome<R> {
    Absurd(R),
    Bound {
        step: R,
        bound: num_rational::BigRational,
    },
}

struct LeafCoreInput<'a, B> {
    basis_ref: &'a basis::ProblemBasis,
    active: &'a B,
    req: LeafDerivRequest<'a>,
    warm_state: Option<&'a lp_basis::BasisState>,
}

/// Derives an exact root LP claim (crossed-box contradiction, cached-basis dual bound, or fresh
/// LP proof) directly into `dag` under `Global` scope (or `Cutoff` when an active gridded cutoff
/// premise is already installed on `dag`).
pub fn derive_exact_root_claim_into_dag(
    dag: &mut dag::ProofDag,
    problem: &problem::Problem,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    cached_basis: Option<&basis::BasisPartition>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    derive_exact_root_claim_cached_into_dag(
        dag,
        problem,
        active_level,
        lp_policy,
        cached_basis,
        None,
        clock,
    )
}

/// Cached variant of [`derive_exact_root_claim_into_dag`] reusing a pre-lowered
/// [`CachedLeafModel`] across repeated root LP fallback certifications.
pub fn derive_exact_root_claim_cached_into_dag(
    dag: &mut dag::ProofDag,
    problem: &problem::Problem,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    cached_basis: Option<&basis::BasisPartition>,
    cached_model: Option<&CachedLeafModel>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    let active = basis::NodeActiveBounds::from_dag(dag);
    if let Some(partition) = cached_basis {
        let req = LeafDerivRequest {
            problem,
            active_level,
            lp_policy,
            hint: Some(basis::LeafHint::Basis(partition)),
            cached_model,
        };
        let claim = derive_exact_leaf_with_hint_cached_into_dag(dag, &active, &req, clock)?;
        return Ok(claim);
    }

    let basis_arc = Arc::clone(dag.basis());
    let warm_snapshot = dag.cached_basis().map(|c| c.snapshot.clone());
    let scope = if dag.active_cutoff().is_some() {
        dag::StepScope::Cutoff
    } else {
        dag::StepScope::Global
    };

    if let Some(cached) = dag.cached_basis().cloned() {
        let primal_ok = cached
            .primals
            .as_deref()
            .is_none_or(|p| basis::primals_satisfy_bounds(p, &active));
        if primal_ok {
            let mut sink = dag.scoped_sink(scope);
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

    let (outcome, cached_out) = {
        let mut sink = dag.scoped_sink(scope);
        let req = LeafDerivRequest {
            problem,
            active_level,
            lp_policy,
            hint: None,
            cached_model,
        };
        let input = LeafCoreInput {
            basis_ref: &basis_arc,
            active: &active,
            req,
            warm_state: warm_snapshot.as_ref(),
        };
        derive_leaf_core(&input, &mut sink, clock)?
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
///
/// Steps are tagged with the tightest [`dag::StepScope`] required by `active` and any active
/// gridded cutoff premise on `dag`.
pub fn derive_exact_leaf_with_hint_into_dag(
    dag: &mut dag::ProofDag,
    problem: &problem::Problem,
    active: &basis::NodeActiveBounds,
    active_level: objective::LevelId,
    lp_policy: &policy::LpBridgePolicy,
    hint: Option<basis::LeafHint<'_>>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    let req = LeafDerivRequest {
        problem,
        active_level,
        lp_policy,
        hint,
        cached_model: None,
    };
    derive_exact_leaf_with_hint_cached_into_dag(dag, active, &req, clock)
}

/// Cached variant of [`derive_exact_leaf_with_hint_into_dag`] reusing a pre-lowered
/// [`CachedLeafModel`] across repeated leaf derivations.
///
/// Steps are tagged with the tightest [`dag::StepScope`] required by `active` and any active
/// gridded cutoff premise on `dag`.
pub fn derive_exact_leaf_with_hint_cached_into_dag(
    dag: &mut dag::ProofDag,
    active: &basis::NodeActiveBounds,
    req: &LeafDerivRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<basis::ProvedClaim, cert::ViprError> {
    let warm_snap = dag.cached_basis().map(|c| c.snapshot.clone());
    let basis_arc = Arc::clone(dag.basis());
    let scope = leaf_step_scope(dag, active);
    let (outcome, cached_out) = {
        let mut sink = dag.scoped_sink(scope);
        let input = LeafCoreInput {
            basis_ref: &basis_arc,
            active,
            req: *req,
            warm_state: warm_snap.as_ref(),
        };
        derive_leaf_core(&input, &mut sink, clock)?
    };
    if let Some(cached) = cached_out {
        dag.set_cached_basis(cached);
    }

    Ok(match outcome {
        LeafOutcome::Absurd(step) => basis::ProvedClaim::Absurd(step),
        LeafOutcome::Bound { step, bound } => basis::ProvedClaim::Bound { step, bound },
    })
}

fn leaf_step_scope(dag: &dag::ProofDag, active: &basis::NodeActiveBounds) -> dag::StepScope {
    let mut has_cutoff = dag.active_cutoff().is_some();
    let mut deepest_node: Option<(u32, space_node::NodeId)> = None;
    for entry in active.lower.iter().chain(active.upper.iter()) {
        let Some(bound) = entry.as_ref() else {
            continue;
        };
        match dag.step_scope(bound.step) {
            Some(dag::StepScope::Node(nid)) => {
                let key = bound.step.get();
                if deepest_node.is_none_or(|(best, _)| key > best) {
                    deepest_node = Some((key, nid));
                }
            }
            Some(dag::StepScope::Cutoff) => has_cutoff = true,
            Some(dag::StepScope::Global) | None => {}
        }
    }
    if let Some((_, nid)) = deepest_node {
        dag::StepScope::Node(nid)
    } else if has_cutoff {
        dag::StepScope::Cutoff
    } else {
        dag::StepScope::Global
    }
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
    let req = LeafDerivRequest {
        problem,
        active_level,
        lp_policy,
        hint,
        cached_model: None,
    };
    derive_exact_leaf_with_hint_cached_into_fragment(frag, node_id, &req, clock)
}

/// Cached variant of [`derive_exact_leaf_with_hint_into_fragment`] reusing a pre-lowered
/// [`CachedLeafModel`] across repeated worker-local leaf derivations.
pub fn derive_exact_leaf_with_hint_cached_into_fragment(
    frag: &mut stitch::FragmentBuilder,
    node_id: space_node::NodeId,
    req: &LeafDerivRequest<'_>,
    clock: &mut clock::DetClock,
) -> Result<stitch::FragProvedClaim, cert::ViprError> {
    let basis_arc = Arc::clone(frag.basis());
    let active = frag
        .node_bounds(node_id)
        .cloned()
        .ok_or(cert::ViprError::UnknownReference)?;
    frag.set_scope(dag::StepScope::Node(node_id));
    let input = LeafCoreInput {
        basis_ref: &basis_arc,
        active: &active,
        req: *req,
        warm_state: None,
    };
    // Worker fragments do not share mutable DAG basis caches across threads.
    let (outcome, _worker_basis) = derive_leaf_core(&input, frag, clock)?;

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
    sink: &mut S,
    clock: &mut clock::DetClock,
) -> Result<(LeafOutcome<S::Ref>, Option<basis::CachedLpBasis>), cert::ViprError> {
    let basis_ref = input.basis_ref;
    let problem = input.req.problem;
    let active = input.active;

    if let Some(step) = derive::derive_any_crossed_bound_with(active, sink)? {
        return Ok((LeafOutcome::Absurd(step), None));
    }

    if let Some(leaf_hint) = input.req.hint {
        match leaf_hint {
            basis::LeafHint::Farkas(mults) => {
                let step = derive::derive_farkas_with(basis_ref, problem, active, mults, sink)?;
                return Ok((LeafOutcome::Absurd(step), None));
            }
            basis::LeafHint::Duals(duals) => {
                if let Some((step, bound)) = derive::try_derive_dual_bound_from_duals_with(
                    basis_ref, problem, active, duals, sink,
                )? {
                    return Ok((LeafOutcome::Bound { step, bound }, None));
                }
            }
            basis::LeafHint::Basis(partition) => {
                if let Some((step, bound)) = derive::try_derive_dual_bound_from_basis_with(
                    basis_ref, problem, active, partition, sink,
                )? {
                    return Ok((LeafOutcome::Bound { step, bound }, None));
                }
            }
        }
    }

    let owned_model;
    let model_ref = match input.req.cached_model {
        Some(cached) if cached.matches_problem(problem) => cached,
        Some(_) | None => {
            owned_model = CachedLeafModel::from_problem(problem)?;
            &owned_model
        }
    };
    let km = &model_ref.km;
    let lowered = &model_ref.lowered;
    let tightenings = collect_active_tightenings(km, active);
    let leaf_req = direct::LeafSolveRequest::new(
        km,
        lowered,
        input.req.active_level,
        input.req.lp_policy,
        &tightenings,
        input.warm_state,
    );

    let solved = direct::solve_leaf_lp(&leaf_req, clock)
        .map_err(|err| cert::ViprError::Lp(err.to_string()))?;

    match solved {
        direct::LeafSolveOutcome::Infeasible(mults) => {
            let step = derive::derive_farkas_with(basis_ref, problem, active, &mults, sink)?;
            Ok((LeafOutcome::Absurd(step), None))
        }
        direct::LeafSolveOutcome::Optimal { duals, basis_state } => {
            let partition = extract_basis_partition(km, lowered, &basis_state);
            let cached_basis = basis::CachedLpBasis {
                snapshot: *basis_state,
                partition: partition.clone(),
                primals: None,
            };
            if let Some(ref dual_slice) = duals
                && let Some((step, bound)) = derive::try_derive_dual_bound_from_duals_with(
                    basis_ref, problem, active, dual_slice, sink,
                )?
            {
                return Ok((LeafOutcome::Bound { step, bound }, Some(cached_basis)));
            }
            let (step, bound) = derive::try_derive_dual_bound_from_basis_with(
                basis_ref, problem, active, &partition, sink,
            )?
            .ok_or(cert::ViprError::NonCertifiableLeafLp(
                "exact basis dual solve failed",
            ))?;
            Ok((LeafOutcome::Bound { step, bound }, Some(cached_basis)))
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

fn rational_floor_i64(r: &num_rational::BigRational) -> Option<i64> {
    let f = r.floor();
    if f.is_integer() {
        f.numer().to_i64()
    } else {
        None
    }
}

fn rational_ceil_i64(r: &num_rational::BigRational) -> Option<i64> {
    let c = r.ceil();
    if c.is_integer() {
        c.numer().to_i64()
    } else {
        None
    }
}
