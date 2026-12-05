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

use std::collections::BTreeMap;
use std::sync::Arc;

use thiserror::Error;

use milp_core::certificate::proof;
use milp_core::model::{
    column as model_col, ids, objective as model_obj, problem, row as model_row,
    value as model_value,
};
use milp_core::space::{node as space_node, validity};
use milp_core::{domain, invariant as core_invariant, row_origin};
use milp_exact::number;
use milp_simplex::{
    bound as simplex_bound, column as simplex_column, engine as simplex_engine, row as simplex_row,
    trail as simplex_trail,
};

use crate::{basis, solver};

/// Opaque checkpoint on [`NodeLp`]'s single engine bound trail.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeMark {
    engine_mark: simplex_trail::Mark,
    generation: u32,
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
}

impl Default for NodeSolveRequest {
    fn default() -> Self {
        Self {
            pivot_limit: solver::PivotLimit::new(50_000),
            cutoff: None,
            bound_policy: BoundEvaluationPolicy::Each,
        }
    }
}

/// Policy controlling when an exact safe dual bound is computed on unsolved node LP stops.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundEvaluationPolicy {
    /// Evaluate the exact safe dual bound before returning [`NodeOutcome::Unsolved`].
    Each,
    /// Defer exact dual-bound evaluation on [`NodeOutcome::Unsolved`].
    OnDemand,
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

/// Certified Farkas infeasibility proof returned by [`NodeLp`] when a node LP is infeasible.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeFarkas {
    /// Scoped core proof object wrapping the verified Farkas certificate.
    pub proof: proof::Farkas,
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
pub struct NodeLp {
    pub(crate) problem: Arc<problem::MipProblem>,
    pub(crate) ids: ids::EngineIds,
    pub(crate) engine: simplex_engine::Engine,
    pub(crate) loaded_basis: Option<basis::BasisSnapshot>,
    pub(crate) cuts: cuts::CutTable,
    pub(crate) vub_holds: cuts::VubHoldTable,
    pub(crate) lineage: space_node::Lineage,
    pub(crate) engine_to_problem_row: BTreeMap<simplex_row::Id, model_row::Id>,
    pub(crate) pivots_offset: u64,
}

impl NodeLp {
    /// Returns a shared reference to the immutable [`problem::MipProblem`].
    #[must_use]
    pub fn problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    /// Returns the current search-tree lineage attached to this node LP.
    #[must_use]
    pub fn lineage(&self) -> &space_node::Lineage {
        &self.lineage
    }

    /// Sets the active search-tree lineage without mutating the simplex engine.
    pub fn set_lineage(&mut self, lineage: space_node::Lineage) {
        self.lineage = lineage;
    }

    /// Returns total simplex pivots executed on this node LP.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.engine.counters().pivots)
    }

    /// Queries active finite/steered bounds for `col` directly from the engine's single trail.
    #[must_use]
    pub fn col_bounds(&self, col: model_col::Id) -> Option<domain::Bounds> {
        const { assert!(domain::BOUND_LIMIT == simplex_column::Bounds::LIMIT) };
        let eng_col = self.ids.column(col)?;
        let bounds = self.engine.bounds(simplex_bound::Target::Column(eng_col))?;

        domain::Bounds::new(bounds.lower(), bounds.upper()).ok()
    }

    /// Queries active bounds for problem `row` directly from the engine's single trail.
    #[must_use]
    pub fn row_bounds(&self, row: model_row::Id) -> Option<domain::Bounds> {
        const { assert!(domain::BOUND_LIMIT == simplex_column::Bounds::LIMIT) };
        let eng_row = self.ids.row(row)?;
        let bounds = self.engine.bounds(simplex_bound::Target::Row(eng_row))?;

        domain::Bounds::new(bounds.lower(), bounds.upper()).ok()
    }

    /// Captures a reversible [`NodeMark`] from the simplex engine's trail.
    #[must_use]
    pub fn mark(&self) -> NodeMark {
        NodeMark {
            engine_mark: self.engine.mark(),
            generation: self.cuts.generation(),
        }
    }

    /// Rewinds the engine's single trail back to `mark`.
    pub fn undo(&mut self, mark: NodeMark) -> Result<(), NodeError> {
        if mark.generation != self.cuts.generation() {
            return Err(NodeError::StaleMark);
        }

        self.engine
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
        let eng_col = self.ids.column(col).ok_or(NodeError::UnknownTarget)?;
        let s = match side {
            domain::Side::Lower => simplex_bound::Side::Lower,
            domain::Side::Upper => simplex_bound::Side::Upper,
        };
        let res = self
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
        let eng_row = self.ids.row(row).ok_or(NodeError::UnknownTarget)?;
        let s = match side {
            domain::Side::Lower => simplex_bound::Side::Lower,
            domain::Side::Upper => simplex_bound::Side::Upper,
        };
        let res = self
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
        let eng_obj = self.ids.objective(obj).ok_or(NodeError::UnknownTarget)?;
        self.engine
            .activate(eng_obj)
            .map_err(|_| NodeError::UnknownTarget)
    }

    /// Returns a shared reference to the pure value-typed VUB / holdout table.
    #[must_use]
    pub const fn vub_holds(&self) -> &cuts::VubHoldTable {
        &self.vub_holds
    }

    /// Returns a mutable reference to the pure value-typed VUB / holdout table.
    pub const fn vub_holds_mut(&mut self) -> &mut cuts::VubHoldTable {
        &mut self.vub_holds
    }

    /// Computes the joined [`validity::Validity`] of the problem and all active appended cuts.
    #[must_use]
    pub fn validity(&self) -> Option<validity::Validity> {
        validity::Validity::joined_along(
            self.problem.validity(),
            self.cuts.validities_iter(),
            &self.lineage,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::{clock, domain, row_origin};
    use milp_exact::number;

    use crate::{basis, node, solver};

    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn node_lp_is_send_and_solves_with_mark_undo_cuts_and_basis() {
        assert_send_sync::<node::NodeLp>();
        assert_send_sync::<node::NodeOutcome>();
        assert_send_sync::<node::NodeError>();
        assert_send_sync::<node::NodeFarkas>();
        assert_send_sync::<node::NodeSolveRequest>();
        assert_send_sync::<node::NodeMark>();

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
    }
}
