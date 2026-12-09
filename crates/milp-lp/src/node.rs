//! Warm-started search-node LP relaxation solver ([`NodeLp`]).
//!
//! Holds a shared immutable [`problem::MipProblem`] (`Arc`), delegates bound trailing directly to
//! the underlying dual simplex engine (avoiding duplicate trail storage), tracks versioned appended
//! cutting planes keyed by [`row_origin::RowRef`], maintains pure value-typed VUB holdouts, and
//! classifies every solve into a single exact-certified [`NodeOutcome`].
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

pub mod cuts;
mod manage;
mod solve;
pub mod view;

use std::sync::Arc;

use thiserror::Error;

use milp_core::model::{
    column as model_col, objective as model_obj, problem, row as model_row, value as model_value,
};
use milp_core::space::{node as space_node, validity};
use milp_core::{clock, domain, invariant as core_invariant, row_origin};
use milp_exact::number;
use milp_simplex::bound::{self as simplex_bound, certificate as simplex_cert};
use milp_simplex::engine::{hold as simplex_hold, trail as simplex_trail};
use milp_simplex::model::column as simplex_column;

use crate::{basis, solver};

/// Opaque checkpoint on [`NodeLp`]'s single engine bound trail.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeMark {
    engine_mark: simplex_trail::Mark,
    generation: u32,
}

/// Opaque single-slot hot-start hold preserving basis, LU factorization, and steepest-edge
/// weights on [`NodeLp`] for zero-refactorization strong branching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeHold {
    simplex_hold: simplex_hold::Hold,
    generation: u32,
}

impl NodeHold {
    pub(crate) const fn new(simplex_hold: simplex_hold::Hold, generation: u32) -> Self {
        Self {
            simplex_hold,
            generation,
        }
    }

    pub(crate) const fn as_simplex(&self) -> &simplex_hold::Hold {
        &self.simplex_hold
    }

    pub(crate) const fn generation(&self) -> u32 {
        self.generation
    }
}

/// Result of attempting to append a cutting plane to [`NodeLp`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutAppended {
    /// Cut accepted and assigned the returned generation-tagged [`cuts::EngineRow`].
    Applied(cuts::EngineRow),
    /// Cut rejected by the engine (outside exact numerical or activity limits).
    Refused,
}

/// Whether [`NodeLp::solve_with_cancel`] should also capture exact safe reduced costs on
/// unfixed integer columns at an optimal relaxation solution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CollectReducedCosts {
    /// Skip reduced-cost extraction (fast default for tree nodes).
    #[default]
    No,
    /// Extract exact safe reduced costs on unfixed anchored integer columns.
    Yes,
}

/// Exact safe dual reduced cost captured for one integer column at a root/node optimum.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeReducedCost {
    /// Problem column identifier.
    pub column: model_col::Id,
    /// Exact rational reduced cost `d_j` in minimized scaled objective units.
    pub reduced_cost: number::Rational,
}

impl SafeReducedCost {
    /// Creates a [`SafeReducedCost`] entry.
    #[must_use]
    pub const fn new(column: model_col::Id, reduced_cost: number::Rational) -> Self {
        Self {
            column,
            reduced_cost,
        }
    }
}

/// Request parameters for a single [`NodeLp::solve_with_cancel`] invocation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeSolveRequest {
    /// Deterministic dual simplex pivot cap for this solve call.
    pub pivot_limit: solver::PivotLimit,
    /// Optional integer objective cutoff; when proved strictly exceeded, terminates early with
    /// [`NodeOutcome::Cutoff`].
    pub cutoff: Option<i64>,
    /// Whether to evaluate the exact safe dual bound automatically on [`NodeOutcome::Unsolved`].
    pub bound_policy: BoundEvaluationPolicy,
    /// Whether to collect exact safe reduced costs on [`NodeOutcome::Optimal`].
    pub collect_reduced_costs: CollectReducedCosts,
}

impl Default for NodeSolveRequest {
    fn default() -> Self {
        Self {
            pivot_limit: solver::PivotLimit::new(50_000),
            cutoff: None,
            bound_policy: BoundEvaluationPolicy::Each,
            collect_reduced_costs: CollectReducedCosts::No,
        }
    }
}

/// Policy controlling when an exact safe dual bound is computed on unsolved node LP stops.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundEvaluationPolicy {
    /// Evaluate the exact safe dual bound before returning [`NodeOutcome::Unsolved`].
    Each,
    /// Evaluate only direct dyadic safe bounds on [`NodeOutcome::Unsolved`] without running
    /// free-column correction or wide widening passes.
    Direct,
    /// Defer exact dual-bound evaluation on [`NodeOutcome::Unsolved`] and skip exact safe
    /// bound evaluation on optimal outcomes unless reduced costs are requested.
    OnDemand,
    /// Skip exact safe dual-bound and reduced-cost evaluation on optimal and unsolved outcomes,
    /// returning approximate objective and primal values for steering while still certifying
    /// infeasible and cutoff outcomes.
    SteeringOnly,
}

/// Reason a [`NodeLp`] solve ended as [`NodeOutcome::Unsolved`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeUnsolvedCause {
    /// Deterministic pivot budget was exhausted.
    Budget,
    /// Cooperative cancellation flag was signaled.
    Cancelled,
    /// Numerical trouble prevented certifying an optimum or infeasibility certificate.
    Numerical,
}

/// Scoped exact Farkas infeasibility proof wrapping the engine certificate and its validity.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeFarkasProof {
    certificate: simplex_cert::Farkas,
    validity: validity::Validity,
}

impl NodeFarkasProof {
    pub(crate) fn new(certificate: simplex_cert::Farkas, validity: validity::Validity) -> Self {
        Self {
            certificate,
            validity,
        }
    }

    /// Returns the lexicographic and tree-region [`validity::Validity`] of this proof.
    #[must_use]
    pub const fn validity(&self) -> validity::Validity {
        self.validity
    }

    #[expect(dead_code, reason = "kept for downstream certificate inspection")]
    pub(crate) fn certificate(&self) -> &simplex_cert::Farkas {
        &self.certificate
    }
}

/// Certified Farkas infeasibility proof returned by [`NodeLp`] when a node LP is infeasible.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeFarkas {
    /// Scoped proof object wrapping the verified Farkas certificate and its validity.
    pub proof: NodeFarkasProof,
    /// Exact contradiction margin as a canonical [`number::Rational`].
    pub margin: number::Rational,
    /// Non-zero `(cuts::NodeRowOrigin, number::Rational)` multipliers.
    pub multipliers: Vec<(cuts::NodeRowOrigin, number::Rational)>,
}

/// Exact-certified terminal outcome of [`NodeLp::solve_with_cancel`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum NodeOutcome {
    /// Node LP solved to optimality.
    Optimal {
        /// Floating-point primal objective at the iterate (steering only).
        objective_approx: f64,
        /// Exact safe dual lower bound, when representable without steering stand-in sides.
        safe_bound: Option<number::Rational>,
        /// Compact `i128` ratio bound when `safe_bound` fits in [`model_value::Value`].
        safe_value: Option<model_value::Value>,
        /// Floating-point primal column values in problem column order (steering only).
        primals_approx: Vec<f64>,
        /// Optional exact safe reduced costs captured when requested at optimal termination.
        reduced_costs: Vec<SafeReducedCost>,
    },
    /// Node LP proven infeasible with an exact [`NodeFarkas`] certificate.
    Infeasible {
        /// Exact scoped Farkas infeasibility proof.
        farkas: NodeFarkas,
    },
    /// Exact safe dual bound proved the active LP strictly exceeds the requested cutoff.
    Cutoff {
        /// Exact safe dual lower bound exceeding the cutoff.
        safe_bound: number::Rational,
        /// Compact `i128` ratio bound when representable in [`model_value::Value`].
        safe_value: Option<model_value::Value>,
    },
    /// Solve halted before proving optimality, infeasibility, or cutoff.
    Unsolved {
        /// Reason the solve stopped.
        cause: NodeUnsolvedCause,
        /// Optional exact safe dual bound at the stopped iterate.
        safe_bound: Option<number::Rational>,
        /// Compact `i128` ratio bound when representable in [`model_value::Value`].
        safe_value: Option<model_value::Value>,
    },
}

/// Errors returned by [`NodeLp`] construction, bound updates, cuts, or basis restoration.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum NodeError {
    /// Problem lowering or unreachable finite-box error.
    #[error("problem lowering failed: {reason}")]
    Lowering {
        /// Plain explanation of the lowering failure.
        reason: &'static str,
    },
    /// Trail mark was stale, came from another solver, or spanned an engine rebuild.
    #[error("node trail mark is stale")]
    StaleMark,
    /// Referenced column or row id was not present in the problem or engine.
    #[error("unknown problem column or row identifier")]
    UnknownTarget,
    /// Requested bound tightening would widen the active bound.
    #[error("requested bound would widen the active bound")]
    WidensBound,
    /// Duplicate cut [`row_origin::RowRef`] was already registered in this node LP.
    #[error("duplicate cut reference {0}")]
    DuplicateCut(row_origin::RowRef),
    /// Referenced cut [`row_origin::RowRef`] was not found.
    #[error("unknown cut reference {0}")]
    UnknownCut(row_origin::RowRef),
    /// Basis snapshot validation or load failed.
    #[error(transparent)]
    Basis(#[from] basis::BasisError),
    /// Engine invariant violation.
    #[error(transparent)]
    Invariant(#[from] core_invariant::Error),
}

/// Warm-started LP relaxation solver for a branch-and-bound search node.
#[non_exhaustive]
pub struct NodeLp {
    pub(crate) model: manage::NodeModel,
    pub(crate) runtime: manage::NodeRuntime,
    pub(crate) cuts: cuts::CutTable,
    pub(crate) scope: manage::NodeScope,
}

impl NodeLp {
    /// Returns a shared reference to the immutable [`problem::MipProblem`].
    #[must_use]
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.model.problem
    }

    /// Returns the current search-tree lineage attached to this node LP.
    #[must_use]
    pub fn lineage(&self) -> &space_node::Lineage {
        &self.scope.lineage
    }

    /// Sets the active search-tree lineage without mutating the simplex engine.
    pub fn set_lineage(&mut self, lineage: space_node::Lineage) {
        self.scope.lineage = lineage;
    }

    /// Returns total simplex pivots executed on this node LP.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.runtime.pivots()
    }

    /// Queries active finite/steered bounds for `col` directly from the engine's single trail.
    #[must_use]
    pub fn col_bounds(&self, col: model_col::Id) -> Option<domain::Bounds> {
        const { assert!(domain::BOUND_LIMIT == simplex_column::Bounds::LIMIT) };
        let eng_col = self.model.ids.column(col)?;
        let bounds = self
            .runtime
            .engine
            .bounds(simplex_bound::Target::Column(eng_col))?;

        domain::Bounds::new(bounds.lower(), bounds.upper()).ok()
    }

    /// Queries active bounds for problem `row` directly from the engine's single trail.
    #[must_use]
    pub fn row_bounds(&self, row: model_row::Id) -> Option<domain::Bounds> {
        const { assert!(domain::BOUND_LIMIT == simplex_column::Bounds::LIMIT) };
        let eng_row = self.model.ids.row(row)?;
        let bounds = self
            .runtime
            .engine
            .bounds(simplex_bound::Target::Row(eng_row))?;

        domain::Bounds::new(bounds.lower(), bounds.upper()).ok()
    }

    /// Captures a reversible [`NodeMark`] from the simplex engine's trail.
    #[must_use]
    pub fn mark(&self) -> NodeMark {
        NodeMark {
            engine_mark: self.runtime.engine.mark(),
            generation: self.cuts.generation(),
        }
    }

    /// Rewinds the engine's single trail back to `mark`.
    pub fn undo(&mut self, mark: NodeMark) -> Result<(), NodeError> {
        if mark.generation != self.cuts.generation() {
            return Err(NodeError::StaleMark);
        }

        self.runtime
            .engine
            .undo(mark.engine_mark)
            .map_err(|_| NodeError::StaleMark)
    }

    /// Tightens one side of `col`'s box in place directly on the simplex engine trail.
    pub fn tighten(
        &mut self,
        col: model_col::Id,
        side: domain::Side,
        value: i64,
    ) -> Result<solver::Tightened, NodeError> {
        let eng_col = self.model.ids.column(col).ok_or(NodeError::UnknownTarget)?;
        let s = match side {
            domain::Side::Lower => simplex_bound::Side::Lower,
            domain::Side::Upper => simplex_bound::Side::Upper,
        };
        let res = self
            .runtime
            .engine
            .tighten(eng_col, s, value)
            .map_err(|err| match err {
                simplex_bound::Error::UnknownColumn(_) => NodeError::UnknownTarget,
                simplex_bound::Error::Widens { .. } => NodeError::WidensBound,
                _ => NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::tighten")),
            })?;

        Ok(solve::map_tightened(res))
    }

    /// Restricts one side of problem `row`'s range in place on the simplex engine trail.
    pub fn restrict_row(
        &mut self,
        row: model_row::Id,
        side: domain::Side,
        value: i64,
    ) -> Result<solver::Tightened, NodeError> {
        let eng_row = self.model.ids.row(row).ok_or(NodeError::UnknownTarget)?;
        let s = match side {
            domain::Side::Lower => simplex_bound::Side::Lower,
            domain::Side::Upper => simplex_bound::Side::Upper,
        };
        let res = self
            .runtime
            .engine
            .restrict(eng_row, s, value)
            .map_err(|err| match err {
                simplex_bound::Error::UnknownRow(_) | simplex_bound::Error::Deactivated(_) => {
                    NodeError::UnknownTarget
                }
                simplex_bound::Error::Widens { .. } => NodeError::WidensBound,
                _ => NodeError::Invariant(core_invariant::Error::new(&"milp_lp::node::restrict")),
            })?;

        Ok(solve::map_tightened(res))
    }

    /// Switches the active minimization objective in place while keeping the current basis.
    pub fn activate_objective(&mut self, obj: model_obj::Id) -> Result<(), NodeError> {
        let eng_obj = self
            .model
            .ids
            .objective(obj)
            .ok_or(NodeError::UnknownTarget)?;
        self.runtime
            .engine
            .activate(eng_obj)
            .map_err(|_| NodeError::UnknownTarget)
    }

    /// Returns a shared reference to the pure value-typed VUB / holdout table.
    #[must_use]
    pub const fn vub_holds(&self) -> &cuts::VubHoldTable {
        &self.scope.vub_holds
    }

    /// Returns a mutable reference to the pure value-typed VUB / holdout table.
    pub const fn vub_holds_mut(&mut self) -> &mut cuts::VubHoldTable {
        &mut self.scope.vub_holds
    }

    /// Computes the joined [`validity::Validity`] of the problem and all active appended cuts.
    #[must_use]
    pub fn validity(&self) -> Option<validity::Validity> {
        validity::Validity::joined_along(
            self.model.problem.validity(),
            self.cuts.validities_iter(),
            &self.scope.lineage,
        )
    }

    /// Queries active column bounds paired with exact vs steering [`view::SideAuthority`].
    #[must_use]
    pub fn col_bound_sides(&self, col: model_col::Id) -> Option<view::BoundSides> {
        let bounds = self.col_bounds(col)?;
        let model_col_def = self.model.problem.columns().get(col)?;
        let built = self.model.built_col_bounds.get(col.slot())?;
        let lower = if !model_col_def.lower().is_free() || bounds.lower() != built.lower() {
            view::SideAuthority::Exact
        } else {
            view::SideAuthority::Steering
        };
        let upper = if !model_col_def.upper().is_free() || bounds.upper() != built.upper() {
            view::SideAuthority::Exact
        } else {
            view::SideAuthority::Steering
        };

        Some(view::BoundSides::new(bounds, lower, upper))
    }

    /// Queries active or held problem row bounds paired with exact vs steering
    /// [`view::SideAuthority`].
    #[must_use]
    pub fn row_bound_sides(&self, row: model_row::Id) -> Option<view::BoundSides> {
        let model_row_def = self.model.problem.rows().get(row)?;
        let (prob_lo, prob_hi) = model_row_def.bounds();
        if let Some(eng_row) = self.model.ids.row(row) {
            let bounds = self.row_bounds(row)?;
            let built = self.model.built_row_bounds.get(&eng_row);
            let lower = if prob_lo.is_some() || built.is_some_and(|b| bounds.lower() != b.lower()) {
                view::SideAuthority::Exact
            } else {
                view::SideAuthority::Steering
            };
            let upper = if prob_hi.is_some() || built.is_some_and(|b| bounds.upper() != b.upper()) {
                view::SideAuthority::Exact
            } else {
                view::SideAuthority::Steering
            };

            return Some(view::BoundSides::new(bounds, lower, upper));
        }

        let held = self.scope.vub_holds.held_row(row)?;
        let lower = match prob_lo {
            Some(lo) if domain::Bounds::admits(i128::from(lo)) && lo == held.interval.lower() => {
                view::SideAuthority::Exact
            }
            _ => view::SideAuthority::Steering,
        };
        let upper = match prob_hi {
            Some(hi) if domain::Bounds::admits(i128::from(hi)) && hi == held.interval.upper() => {
                view::SideAuthority::Exact
            }
            _ => view::SideAuthority::Steering,
        };

        Some(view::BoundSides::new(held.interval, lower, upper))
    }

    /// Returns a read-only view of the most recent optimal or budget-stopped LP iterate, if
    /// unchanged since the solve.
    #[must_use]
    pub fn iterate(&self) -> Option<view::NodeIterate<'_>> {
        let iterate = self.runtime.engine.iterate()?;

        Some(view::NodeIterate::new(iterate, &self.model.ids, &self.cuts))
    }

    /// Returns a read-only view of the optimal simplex basis and `B^{-1}` tableau rows, if the
    /// last solve ended optimal and no state mutation occurred since.
    #[must_use]
    pub fn tableau(&mut self) -> Option<view::NodeTableau<'_>> {
        let tableau = self.runtime.engine.tableau()?;

        Some(view::NodeTableau::new(tableau, &self.model, &self.cuts))
    }

    /// Opens [`view::NodeTableau`], runs `f`, and charges all BTRAN/pricing work to `clock`.
    pub fn with_tableau<R>(
        &mut self,
        clock: &mut clock::WorkClock,
        f: impl FnOnce(&mut view::NodeTableau<'_>) -> R,
    ) -> Option<R> {
        let before = self.runtime.engine.counters();
        let result = {
            let mut tab = self.tableau()?;
            f(&mut tab)
        };
        let after = self.runtime.engine.counters();
        solver::record_counters(clock, before, after);

        Some(result)
    }

    /// Returns snapshots of all currently active appended cuts in canonical reference order.
    #[must_use]
    pub fn active_cuts_list(&self) -> Vec<cuts::ActiveCut> {
        self.cuts.active_cuts()
    }

    /// Returns snapshot metadata for active cut `row_ref`, or `None` if absent or deactivated.
    #[must_use]
    pub fn active_cut(&self, row_ref: row_origin::RowRef) -> Option<cuts::ActiveCut> {
        self.cuts.active_cut(row_ref)
    }

    /// Returns `Some(true)` if `row_ref` is registered and deactivated, `Some(false)` if active, or
    /// `None` if unknown.
    #[must_use]
    pub fn is_cut_deactivated(&self, row_ref: row_origin::RowRef) -> Option<bool> {
        self.cuts
            .get(row_ref)
            .map(|rec| rec.activity == cuts::CutActivity::Deactivated)
    }

    /// Returns the validity scope stored for appended cut `row_ref`, if registered.
    #[must_use]
    pub fn cut_validity(&self, row_ref: row_origin::RowRef) -> Option<validity::Validity> {
        self.cuts.get(row_ref).map(|rec| rec.validity)
    }
}

#[cfg(test)]
const _: fn() = || {
    const fn assert_send_sync<T: Send + Sync>() {}

    assert_send_sync::<NodeLp>();
    assert_send_sync::<NodeOutcome>();
    assert_send_sync::<NodeError>();
    assert_send_sync::<NodeFarkas>();
    assert_send_sync::<NodeSolveRequest>();
    assert_send_sync::<NodeMark>();
};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, domain, row_origin};
    use milp_exact::number;

    use crate::{basis, node, solver};

    #[test]
    fn node_lp_is_send_and_solves_with_mark_undo_cuts_and_basis() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            4,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 3), (y, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let mut nlp =
            node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let root = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            root,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == number::Rational::from(8)
        ));
        let root_basis: basis::BasisSnapshot = nlp.save_basis(basis::WeightRetention::Keep);

        let mark = nlp.mark();
        assert_eq!(
            nlp.tighten(y, domain::Side::Upper, 1).unwrap(),
            solver::Tightened::Applied
        );
        let child = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            child,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == number::Rational::from(11)
        ));

        nlp.undo(mark).unwrap();
        nlp.load_basis(&root_basis).unwrap();
        let restored = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(
            restored,
            node::NodeOutcome::Optimal {
                safe_bound: Some(ref bound),
                ..
            } if *bound == number::Rational::from(8)
        ));

        let cut_ref = row_origin::RowRef::Pool(row_origin::PoolRef::new(0));
        assert!(matches!(
            nlp.append_cut(&[(x, 1), (y, 2)], 6, problem.validity(), cut_ref)
                .unwrap(),
            node::CutAppended::Applied(_)
        ));
        assert_eq!(nlp.active_cuts(level::Id::new(0)), 1);
        assert_eq!(nlp.active_cuts_list().len(), 1);
        assert_eq!(nlp.is_cut_deactivated(cut_ref), Some(false));

        let re_solved = nlp
            .solve_with_cancel(node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        assert!(matches!(re_solved, node::NodeOutcome::Optimal { .. }));

        let iterate = nlp.iterate().unwrap();
        assert_eq!(iterate.col_values().len(), 2);
        assert!(iterate.cut_status(cut_ref).is_some());

        let col_sides = nlp.col_bound_sides(x).unwrap();
        assert!(col_sides.is_fully_exact());
        let row_sides = nlp.row_bound_sides(row::Id::new(0)).unwrap();
        assert_eq!(row_sides.exact_lower(), Some(4));
        assert_eq!(row_sides.exact_upper(), None);

        let before_work = clk.spent_raw();
        let header_len = nlp
            .with_tableau(&mut clk, |tab| {
                let hdr = tab.header();
                let mut inv = Vec::new();
                for entry in &hdr {
                    tab.inverse_row(entry.position, &mut inv).unwrap();
                }
                hdr.len()
            })
            .unwrap();
        assert_eq!(header_len, 2);
        assert!(clk.spent_raw() >= before_work);
    }

    #[test]
    fn replace_objective_rejects_coefficients_above_exact_limit_instead_of_clamping() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 1, column::Integrality::Continuous).unwrap())
            .unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let mut nlp = node::NodeLp::new(problem, solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        assert!(matches!(
            nlp.replace_objective(&[(x, domain::Coefficient::LIMIT + 1)], &mut clk),
            Err(node::NodeError::Lowering { .. })
        ));
        assert!(matches!(
            nlp.replace_objective(
                &[
                    (x, domain::Coefficient::LIMIT),
                    (x, domain::Coefficient::LIMIT),
                ],
                &mut clk
            ),
            Err(node::NodeError::Lowering { .. })
        ));
    }
}
