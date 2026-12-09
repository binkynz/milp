//! Generic exact Farkas and dual-bound leaf derivation into [`dag::ProofDag`] or [`stitch::WorkerProofFragment`].

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem, row};
use milp_core::{domain, raw};
use milp_exact::number;
use milp_lp::node::{self as lp_node, cuts as lp_cuts};
use milp_lp::{basis as lp_basis, solver as lp_solver};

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

/// Owned relaxation hint extracted from a worker node LP before its undo mark unwinds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OwnedLeafHint {
    /// Active simplex basis partition `(B, N)` over problem columns and rows.
    Basis(basis::BasisPartition),
    /// Exact rational Farkas multipliers over original problem rows.
    Farkas(Vec<(row::Id, number::Rational)>),
}

impl OwnedLeafHint {
    /// Borrows this owned hint as a [`basis::LeafHint`].
    #[must_use]
    pub(crate) fn as_hint(&self) -> basis::LeafHint<'_> {
        match self {
            Self::Basis(partition) => basis::LeafHint::Basis(partition),
            Self::Farkas(mults) => basis::LeafHint::Farkas(mults),
        }
    }
}

/// Extracts an active problem-coordinate [`basis::BasisPartition`] from a solved
/// [`lp_node::NodeLp`], returning `None` when no iterate is available or nonbasic active cutting
/// planes require falling back to a full LP solve.
pub(crate) fn extract_node_lp_basis_hint(
    node_lp: &mut lp_node::NodeLp,
) -> Option<basis::BasisPartition> {
    let active_cuts = node_lp.active_cuts_list();
    let iterate = node_lp.iterate()?;
    for active_cut in &active_cuts {
        if iterate.cut_status(active_cut.row_ref) != Some(lp_basis::VarBasisStatus::Basic) {
            return None;
        }
    }

    let problem = node_lp.problem();
    let mut col_statuses = Vec::with_capacity(problem.columns().len());
    for (col_id, _) in problem.columns().iter() {
        col_statuses.push(iterate.col_status(col_id)?);
    }

    let mut row_statuses = Vec::with_capacity(problem.rows().len());
    for (row_id, _) in problem.rows().iter() {
        row_statuses.push(
            iterate
                .row_status(row_id)
                .unwrap_or(lp_basis::VarBasisStatus::Basic),
        );
    }

    Some(basis::BasisPartition::new(col_statuses, row_statuses))
}

/// Extracts original-problem Farkas multipliers from a [`lp_node::NodeFarkas`] certificate,
/// returning `None` if any non-zero multiplier references an auxiliary cut or unmapped row.
pub(crate) fn extract_node_farkas_hint(
    farkas: &lp_node::NodeFarkas,
) -> Option<Vec<(row::Id, number::Rational)>> {
    let mut out = Vec::new();
    for (origin, mult) in &farkas.multipliers {
        if mult.is_zero() {
            continue;
        }
        match origin {
            lp_cuts::NodeRowOrigin::Problem(row_id) => out.push((*row_id, mult.clone())),
            lp_cuts::NodeRowOrigin::Cut(_) | lp_cuts::NodeRowOrigin::Unmapped | _ => return None,
        }
    }

    (!out.is_empty()).then_some(out)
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
        None,
    )
}

/// Derives an exact leaf [`basis::ProvedClaim`] for `node_id` directly inside `rec`.
#[cfg(test)]
pub(crate) fn derive_exact_leaf_into_dag(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: store::NodeId,
    cutoff_policy: vipr::CutoffUsage,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    derive_exact_leaf_with_hint_into_dag(rec, problem, active_level, node_id, cutoff_policy, None)
}

/// Derives an exact leaf [`basis::ProvedClaim`] for `node_id` directly inside `rec` using an
/// optional [`basis::LeafHint`] with automatic fallback to a warm-started or slack LP solve.
pub(crate) fn derive_exact_leaf_with_hint_into_dag<'a>(
    rec: &mut vipr::ViprRecorder,
    problem: &problem::MipProblem,
    active_level: level::Id,
    node_id: store::NodeId,
    cutoff_policy: vipr::CutoffUsage,
    hint: impl Into<Option<basis::LeafHint<'a>>>,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    let claim = derive_claim_into_dag(
        rec,
        problem,
        active_level,
        node_id,
        dag::StepScope::Node(node_id),
        cutoff_policy,
        hint.into(),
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
    explicit_hint: Option<basis::LeafHint<'_>>,
) -> Result<basis::ProvedClaim, vipr::ViprError> {
    let active_bounds = rec
        .node_bounds(node_id)
        .cloned()
        .ok_or(vipr::ViprError::UnknownReference)?;
    let basis = Arc::clone(rec.dag().basis());
    let cutoff = rec.dag().active_cutoff();
    let cached_basis = rec.dag().cached_basis().cloned();
    let effective_hint = explicit_hint.or_else(|| {
        cached_basis.as_ref().and_then(|cached| {
            cached
                .primals
                .as_deref()
                .filter(|p| basis::primals_satisfy_bounds(p, &active_bounds))
                .map(|_| basis::LeafHint::Basis(&cached.partition))
        })
    });
    let input = LeafDerivationInput {
        problem,
        active_level,
        basis: &basis,
        cutoff: cutoff.as_ref(),
        cutoff_policy,
    };
    let (raw, new_cached) = {
        let mut sink = rec.dag_mut().scoped_sink(scope);
        derive_exact_leaf_generic(
            &input,
            &active_bounds,
            effective_hint,
            cached_basis.as_ref().map(|c| &c.snapshot),
            &mut sink,
        )?
    };
    if let Some(fresh_basis) = new_cached {
        rec.dag_mut().set_cached_basis(fresh_basis);
    }
    let claim = match raw {
        RawLeafResult::Absurd(step) => basis::ProvedClaim::Absurd(step),
        RawLeafResult::Bound { step, bound } => basis::ProvedClaim::Bound { step, bound },
    };

    Ok(claim)
}

/// Target problem, active-bounds snapshot, and leaf settings for fragment proof derivation.
pub(crate) struct FragmentLeafSpec<'a> {
    pub(crate) problem: &'a problem::MipProblem,
    pub(crate) active_level: level::Id,
    pub(crate) snap: &'a stitch::ViprEpochSnapshot,
    pub(crate) active_bounds: &'a stitch::FragmentActiveBounds,
    pub(crate) node_id: store::NodeId,
    pub(crate) cutoff_policy: vipr::CutoffUsage,
}

/// Derives an exact leaf [`stitch::LocalClaim`] inside worker fragment `frag` using an optional
/// [`basis::LeafHint`] with automatic fallback to a warm-started or slack LP solve.
pub(crate) fn derive_exact_leaf_with_hint_into_fragment<'a>(
    frag: &mut stitch::WorkerProofFragment,
    spec: &FragmentLeafSpec<'_>,
    hint: impl Into<Option<basis::LeafHint<'a>>>,
) -> Result<stitch::LocalClaim, vipr::ViprError> {
    derive_leaf_into_fragment_with_opt_hint(frag, spec, hint.into())
}

fn derive_leaf_into_fragment_with_opt_hint(
    frag: &mut stitch::WorkerProofFragment,
    spec: &FragmentLeafSpec<'_>,
    explicit_hint: Option<basis::LeafHint<'_>>,
) -> Result<stitch::LocalClaim, vipr::ViprError> {
    let cached_basis = frag.cached_basis().cloned();
    let effective_hint = explicit_hint.or_else(|| {
        cached_basis.as_ref().and_then(|cached| {
            cached
                .primals
                .as_deref()
                .filter(|p| basis::primals_satisfy_bounds(p, spec.active_bounds))
                .map(|_| basis::LeafHint::Basis(&cached.partition))
        })
    });
    let input = LeafDerivationInput {
        problem: spec.problem,
        active_level: spec.active_level,
        basis: spec.snap.basis(),
        cutoff: spec.snap.cutoff(),
        cutoff_policy: spec.cutoff_policy,
    };
    let (raw, new_cached) = {
        let mut sink = frag.sink(stitch::StepOwner::Node(spec.node_id));
        derive_exact_leaf_generic(
            &input,
            spec.active_bounds,
            effective_hint,
            cached_basis.as_ref().map(|c| &c.snapshot),
            &mut sink,
        )?
    };
    if let Some(fresh_basis) = new_cached {
        frag.set_cached_basis(fresh_basis);
    }
    let claim = match raw {
        RawLeafResult::Absurd(step_ref) => stitch::LocalClaim::Absurd(step_ref),
        RawLeafResult::Bound { step, bound } => stitch::LocalClaim::Bound { step, bound },
    };
    frag.record_leaf(spec.node_id, claim.clone());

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
    hint: Option<basis::LeafHint<'_>>,
    warm_snapshot: Option<&lp_basis::BasisSnapshot>,
    sink: &mut S,
) -> Result<(RawLeafResult<S::Ref>, Option<basis::CachedLpBasis>), vipr::ViprError>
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

    if let Some(leaf_hint) = hint
        && let Some(direct) = try_derive_leaf_from_hint(input, active_bounds, leaf_hint, sink)?
    {
        return Ok((direct, None));
    }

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
                    return Ok((RawLeafResult::Absurd(step), None));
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
                return Ok((RawLeafResult::Absurd(step), None));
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
                return Ok((RawLeafResult::Absurd(step), None));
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
                    return Ok((RawLeafResult::Absurd(step), None));
                }
            }
            return Err(lp_solver::LpError::UnreachableRow.into());
        }
        Err(err) => return Err(err.into()),
    };
    if let Some(snap) = warm_snapshot {
        let _ = lp.load_basis_or_adapt(snap);
    }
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

            Ok((RawLeafResult::Absurd(step), None))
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
            let cached = extract_cached_basis_from_lp(
                &lp,
                &lp_out,
                &vars,
                &row_map,
                input.problem.rows().len(),
            );
            let (bound_step, bound) = derive::derive_dual_bound_with(
                input.basis,
                input.problem,
                active_bounds,
                &duals,
                sink,
            )?;
            let res = finish_dual_bound_claim(input, bound_step, bound, sink)?;

            Ok((res, cached))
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

fn try_derive_leaf_from_hint<S, B>(
    input: &LeafDerivationInput<'_>,
    active_bounds: &B,
    hint: basis::LeafHint<'_>,
    sink: &mut S,
) -> Result<Option<RawLeafResult<S::Ref>>, vipr::ViprError>
where
    S: basis::ProofSink,
    B: basis::BoundTable<S::Ref>,
{
    let cutoff_rhs = if input.cutoff_policy == vipr::CutoffUsage::Allowed {
        input.cutoff.map(|(_, rhs)| rhs)
    } else {
        None
    };
    match hint {
        basis::LeafHint::Farkas(mults) => {
            if mults.is_empty() {
                return Ok(None);
            }
            match derive::derive_farkas_with(input.basis, input.problem, active_bounds, mults, sink)
            {
                Ok(step) => Ok(Some(RawLeafResult::Absurd(step))),
                Err(_) => Ok(None),
            }
        }
        basis::LeafHint::Basis(partition) => {
            let Some((bound_step, bound)) = derive::try_derive_dual_bound_from_basis_with(
                input.basis,
                input.problem,
                active_bounds,
                partition,
                cutoff_rhs,
                sink,
            )?
            else {
                return Ok(None);
            };
            finish_dual_bound_claim(input, bound_step, bound, sink).map(Some)
        }
        basis::LeafHint::Duals(duals) => {
            let Some((bound_step, bound)) = derive::try_derive_dual_bound_from_duals_with(
                input.basis,
                input.problem,
                active_bounds,
                duals,
                cutoff_rhs,
                sink,
            )?
            else {
                return Ok(None);
            };
            finish_dual_bound_claim(input, bound_step, bound, sink).map(Some)
        }
    }
}

fn finish_dual_bound_claim<S: basis::ProofSink>(
    input: &LeafDerivationInput<'_>,
    bound_step: S::Ref,
    bound: BigRational,
    sink: &mut S,
) -> Result<RawLeafResult<S::Ref>, vipr::ViprError> {
    if input.cutoff_policy == vipr::CutoffUsage::Allowed
        && let Some(&(cutoff_step, ref cutoff_rhs)) = input.cutoff
        && &bound > cutoff_rhs
    {
        let absurd_step =
            derive::derive_cutoff_absurd_with(bound_step, &bound, cutoff_step, cutoff_rhs, sink)?;
        return Ok(RawLeafResult::Absurd(absurd_step));
    }

    Ok(RawLeafResult::Bound {
        step: bound_step,
        bound,
    })
}

fn extract_cached_basis_from_lp(
    lp: &lp_solver::LpSolver,
    lp_out: &lp_solver::LpOutcome,
    vars: &[lp_solver::Var],
    row_map: &[(lp_solver::Row, row::Id)],
    num_rows: usize,
) -> Option<basis::CachedLpBasis> {
    let snapshot = lp.basis_snapshot(lp_basis::WeightRetention::Keep);
    let mut col_statuses = Vec::with_capacity(vars.len());
    for &var in vars {
        col_statuses.push(lp.basis_var_status(&snapshot, var)?);
    }
    let mut row_statuses = vec![lp_basis::VarBasisStatus::Basic; num_rows];
    for &(lp_row, prob_row) in row_map {
        let status = lp.basis_row_status(&snapshot, lp_row)?;
        let slot = row_statuses.get_mut(prob_row.slot())?;
        *slot = status;
    }
    let primals = lp_out.primals_slice().map(ToOwned::to_owned);

    Some(basis::CachedLpBasis {
        snapshot,
        partition: basis::BasisPartition::new(col_statuses, row_statuses),
        primals,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::space::node as space_node;
    use milp_core::{clock, domain, exec};
    use milp_exact::number;
    use milp_format::vipr as format_vipr;
    use milp_lp::structure;
    use milp_presolve::postsolve;

    use crate::config;
    use crate::node::{self, state, store, worker};
    use crate::vipr::{self, stitch};

    fn make_hint_test_context() -> (Arc<state::LevelContext>, column::Id, column::Id, column::Id) {
        let mut b = builder::Builder::new();
        let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
            .unwrap();
        let _r0 = b
            .add_row(row::Row::at_least(
                vec![(x0, 2), (x1, 2), (y, 1)],
                3,
                row::Origin::Model(row::Tag::new(0)),
            ))
            .unwrap();
        let obj = b.objective(vec![(x0, 7), (x1, 5), (y, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());
        let ps = Arc::new(postsolve::Postsolve::identity());
        let raw_struct = structure::Structure::new();
        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&prob),
            prob,
            ps,
            &raw_struct,
            level::Id::new(0),
            Vec::new(),
        ));

        (ctx, x0, x1, y)
    }

    fn make_spec<'a>(
        ctx: &'a Arc<state::LevelContext>,
        cfg: &'a config::EngineConfig,
        shared_state: &'a state::SharedState,
        incumbent_bound: Option<&'a number::Rational>,
    ) -> node::NodeRunSpec<'a> {
        node::NodeRunSpec {
            ctx,
            cfg,
            shared: node::NodeSharedSlice {
                global_fixings: &shared_state.tree.global_fixings,
                incumbent_bound,
                topology: node::ExecutionTopology::SingleWorker,
                nodes_processed: 0,
            },
            limits: node::NodeRunLimits {
                slice_mode: node::SliceMode::Whole,
                tree_cuts: node::TreeCutsMode::Off,
                effective_cut_families: 0,
                single_work_remaining: None,
            },
        }
    }

    #[test]
    fn node_step_extracts_basis_and_farkas_hints_only_when_certified() {
        let (ctx, x0, x1, y) = make_hint_test_context();
        let inc = number::Rational::from(8);

        let uncert_cfg = config::EngineConfig::default();
        let mut uncert_worker =
            worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &uncert_cfg).unwrap();
        let uncert_shared =
            state::SharedState::new(ctx.problems.problem.columns().len(), &uncert_cfg);
        let uncert_spec = make_spec(&ctx, &uncert_cfg, &uncert_shared, Some(&inc));
        let mut uncert_tables = node::NodeSolveTables {
            pseudocosts: &uncert_shared.tree.pseudocosts,
            clauses: None,
            cut_pool: None,
            cancel: None,
        };

        let mut uncert_cutoff = store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::MAIN, 1),
            None,
            0.0,
            1,
            0,
            space_node::Lineage::default(),
            vec![store::NodeBoundDelta::new(x0, domain::Side::Lower, 1).with_depth(1)],
        );
        let out_uncert_cut = node::run_node_step(
            &uncert_spec,
            &mut uncert_cutoff,
            &mut uncert_worker,
            &mut uncert_tables,
            |_, _, _, _, _| panic!("expected closed node"),
        )
        .unwrap();
        assert!(matches!(
            out_uncert_cut.kind,
            node::NodeStepKind::ClosedCutoff | node::NodeStepKind::ClosedDominated
        ));
        assert_eq!(out_uncert_cut.vipr_leaf_hint, None);

        let mut uncert_inf = store::NodeRecord::new(
            store::NodeId::new(clock::WorkerId::MAIN, 2),
            None,
            0.0,
            3,
            0,
            space_node::Lineage::default(),
            vec![
                store::NodeBoundDelta::new(x0, domain::Side::Upper, 0).with_depth(1),
                store::NodeBoundDelta::new(y, domain::Side::Upper, 2).with_depth(2),
                store::NodeBoundDelta::new(x1, domain::Side::Upper, 0).with_depth(3),
            ],
        );
        let out_uncert_inf = node::run_node_step(
            &uncert_spec,
            &mut uncert_inf,
            &mut uncert_worker,
            &mut uncert_tables,
            |_, _, _, _, _| panic!("expected infeasible node"),
        )
        .unwrap();
        assert!(matches!(
            out_uncert_inf.kind,
            node::NodeStepKind::DomainCrossed | node::NodeStepKind::ClosedInfeasible
        ));
        assert_eq!(out_uncert_inf.vipr_leaf_hint, None);

        let cert_cfg = config::EngineConfig::certified();
        let mut cert_worker =
            worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &cert_cfg).unwrap();
        let cert_shared = state::SharedState::new(ctx.problems.problem.columns().len(), &cert_cfg);
        let cert_spec_no_inc = make_spec(&ctx, &cert_cfg, &cert_shared, None);
        let cert_spec = make_spec(&ctx, &cert_cfg, &cert_shared, Some(&inc));
        let mut cert_tables = node::NodeSolveTables {
            pseudocosts: &cert_shared.tree.pseudocosts,
            clauses: None,
            cut_pool: None,
            cancel: None,
        };

        let mut rec = vipr::ViprRecorder::new(
            &ctx.problems.problem,
            level::Id::new(0),
            &cert_cfg,
            &exec::Execution::Inline,
            None,
        )
        .unwrap();

        let down_id = store::NodeId::new(clock::WorkerId::MAIN, 1);
        let up_id = store::NodeId::new(clock::WorkerId::MAIN, 2);
        rec.record_branch(store::NodeId::ROOT, x0, 0, down_id, up_id)
            .unwrap();
        let g_lo = store::NodeId::new(clock::WorkerId::MAIN, 3);
        let g_hi = store::NodeId::new(clock::WorkerId::MAIN, 4);
        rec.record_branch(down_id, y, 2, g_lo, g_hi).unwrap();
        let leaf_lo = store::NodeId::new(clock::WorkerId::MAIN, 5);
        let leaf_hi = store::NodeId::new(clock::WorkerId::MAIN, 6);
        rec.record_branch(g_lo, x1, 0, leaf_lo, leaf_hi).unwrap();

        let mut leaf_hi_node = store::NodeRecord::new(
            leaf_hi,
            None,
            0.0,
            3,
            0,
            space_node::Lineage::default(),
            vec![
                store::NodeBoundDelta::new(x0, domain::Side::Upper, 0).with_depth(1),
                store::NodeBoundDelta::new(y, domain::Side::Upper, 2).with_depth(2),
                store::NodeBoundDelta::new(x1, domain::Side::Lower, 1).with_depth(3),
            ],
        );
        let out_leaf_hi = node::run_node_step(
            &cert_spec_no_inc,
            &mut leaf_hi_node,
            &mut cert_worker,
            &mut cert_tables,
            |_, _, _, _, _| panic!("expected integral accepted leaf"),
        )
        .unwrap();
        assert!(matches!(
            out_leaf_hi.kind,
            node::NodeStepKind::IntegralAccepted {
                ref children, ..
            } if children.is_empty()
        ));
        assert!(matches!(
            out_leaf_hi.vipr_leaf_hint,
            Some(super::OwnedLeafHint::Basis(_))
        ));

        let _ = rec.assume_gridded_cutoff(&inc).unwrap();

        let mut up_node = store::NodeRecord::new(
            up_id,
            None,
            0.0,
            1,
            0,
            space_node::Lineage::default(),
            vec![store::NodeBoundDelta::new(x0, domain::Side::Lower, 1).with_depth(1)],
        );
        let out_up = node::run_node_step(
            &cert_spec,
            &mut up_node,
            &mut cert_worker,
            &mut cert_tables,
            |_, _, _, _, _| panic!("expected cutoff/dominated node"),
        )
        .unwrap();
        assert!(matches!(
            out_up.kind,
            node::NodeStepKind::ClosedCutoff | node::NodeStepKind::ClosedDominated
        ));
        assert!(matches!(
            out_up.vipr_leaf_hint,
            Some(super::OwnedLeafHint::Basis(_))
        ));

        let mut leaf_lo_node = store::NodeRecord::new(
            leaf_lo,
            None,
            0.0,
            3,
            0,
            space_node::Lineage::default(),
            vec![
                store::NodeBoundDelta::new(x0, domain::Side::Upper, 0).with_depth(1),
                store::NodeBoundDelta::new(y, domain::Side::Upper, 2).with_depth(2),
                store::NodeBoundDelta::new(x1, domain::Side::Upper, 0).with_depth(3),
            ],
        );
        let out_inf = node::run_node_step(
            &cert_spec,
            &mut leaf_lo_node,
            &mut cert_worker,
            &mut cert_tables,
            |_, _, _, _, _| panic!("expected LP infeasible node"),
        )
        .unwrap();
        assert!(matches!(out_inf.kind, node::NodeStepKind::ClosedInfeasible));
        assert!(matches!(
            out_inf.vipr_leaf_hint,
            Some(super::OwnedLeafHint::Farkas(_))
        ));

        let snap = rec
            .snapshot_for_nodes(&[Some(up_id), Some(leaf_lo), Some(leaf_hi), Some(g_hi)])
            .unwrap();
        let mut frag = stitch::WorkerProofFragment::new(clock::WorkerId::MAIN);

        for (task_slot, nid, policy, hint) in [
            (
                clock::WorkerId::MAIN,
                up_id,
                vipr::CutoffUsage::Allowed,
                out_up.vipr_leaf_hint.as_ref(),
            ),
            (
                clock::WorkerId::new(1),
                leaf_lo,
                vipr::CutoffUsage::Disabled,
                out_inf.vipr_leaf_hint.as_ref(),
            ),
            (
                clock::WorkerId::new(2),
                leaf_hi,
                vipr::CutoffUsage::Disabled,
                out_leaf_hi.vipr_leaf_hint.as_ref(),
            ),
            (
                clock::WorkerId::new(3),
                g_hi,
                vipr::CutoffUsage::Allowed,
                None,
            ),
        ] {
            let bounds =
                stitch::FragmentActiveBounds::from_global(snap.task_bounds(task_slot).unwrap());
            let steps_before = frag.steps.len();
            let _ = super::derive_exact_leaf_with_hint_into_fragment(
                &mut frag,
                &super::FragmentLeafSpec {
                    problem: &ctx.problems.problem,
                    active_level: level::Id::new(0),
                    snap: &snap,
                    active_bounds: &bounds,
                    node_id: nid,
                    cutoff_policy: policy,
                },
                hint.map(super::OwnedLeafHint::as_hint),
            )
            .unwrap();
            if hint.is_some() {
                assert!(frag.steps.len() - steps_before <= 2);
            }
        }

        rec.stitch_fragments(vec![frag]).unwrap();
        let bytes = rec
            .finish_and_emit(
                Some(&[
                    number::Rational::from(0),
                    number::Rational::from(1),
                    number::Rational::from(1),
                ]),
                Some(&inc),
            )
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            format_vipr::checker::Checker::new(&text).check(),
            format_vipr::checker::Verdict::Accepted
        );
    }
}
