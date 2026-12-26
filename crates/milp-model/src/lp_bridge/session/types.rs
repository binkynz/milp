//! Request, outcome, error, and warm-start status types for [`super::LpSession`].

use thiserror::Error;

use milp_core::{domain, problem, row_origin};
use milp_exact::value;
use milp_simplex::{bound, session as simplex_session, solve};

use crate::lp_bridge::{basis, direct};
use crate::policy;

/// Errors raised by incremental [`super::LpSession`] operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SessionError {
    /// Model lowering or direct LP call failed.
    #[error("model lowering or solve failure: {error}")]
    Direct {
        /// Underlying lowering/solve error.
        #[from]
        error: direct::DirectError,
    },
    /// Basis restore operation failed.
    #[error("basis restore failure: {error}")]
    Basis {
        /// Underlying basis error.
        #[from]
        error: basis::BridgeBasisError,
    },
    /// Rational cut scaling failed.
    #[error("cut row scaling failure: {error}")]
    Scale {
        /// Underlying scaling error.
        #[from]
        error: milp_lp::scale::ScalingError,
    },
    /// Simplex domain bound mutation rejected an invalid endpoint or column.
    #[error("simplex bound update failed: {error}")]
    Bound {
        /// Underlying simplex bound error.
        #[from]
        error: bound::Error,
    },
    /// Simplex trail undo rejected an invalid mark.
    #[error("simplex trail unwind failed: {error}")]
    Trail {
        /// Underlying trail error.
        #[from]
        error: simplex_session::trail::Error,
    },
    /// Simplex hot-start hold resume rejected a stale or foreign hold.
    #[error("simplex hot-start resume failed: {error}")]
    Hold {
        /// Underlying hold error.
        #[from]
        error: simplex_session::hold::Error,
    },
    /// Appending a dynamic cutting plane was rejected by simplex rowset checks.
    #[error("simplex session rejected appended cutting plane")]
    CutRejected,
    /// Invalid MIP column identifier passed to bridge session.
    #[error("column slot {slot} is outside LP session mapping")]
    UnknownColumn {
        /// Unmapped column slot.
        slot: usize,
    },
    /// Invalid MIP linear row identifier passed to bridge session.
    #[error("linear row slot {slot} is not present in LP session")]
    UnknownRow {
        /// Unmapped row slot.
        slot: usize,
    },
    /// Objective activation failed.
    #[error("{}", InvalidObjectiveDisplay(*slot))]
    InvalidObjective {
        /// Requested level index, or `None` when the active objective id is missing from the lowered map.
        slot: Option<usize>,
    },
}

struct InvalidObjectiveDisplay(Option<usize>);

impl std::fmt::Display for InvalidObjectiveDisplay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(idx) => write!(f, "invalid objective level slot {idx}"),
            None => f.write_str("active objective is missing from the lowered model"),
        }
    }
}

/// Metadata snapshot of one active dynamic cut row held by [`super::LpSession`].
pub struct ActiveDynamicCutRow<'a> {
    /// Dynamic row identifier inside the working LP.
    pub row_id: basis::DynamicRowId,
    /// Pool record attached with [`super::LpSession::set_dynamic_cut_ref`].
    pub stamped: Option<row_origin::StampedPoolRef>,
    /// Original-column sparse terms `(col, coeff)`.
    pub terms: &'a [(problem::column::Id, i64)],
    /// Exact activity bounds for the dynamic row.
    pub range: domain::Range,
}

/// What deactivating dynamic cuts did to the relaxation's rows.
#[must_use = "a compaction invalidates every row handle, mark and bound change taken before it"]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeactivateOutcome {
    /// Remaining rows keep their identifiers, and bound changes and marks stay valid.
    InPlace,
    /// The engine was rebuilt: remaining rows are renumbered in order, marks are void, and bounds
    /// are back at the lowered model's.
    Compacted {
        /// Dynamic rows left, all active.
        surviving: usize,
    },
}

impl DeactivateOutcome {
    /// Returns `true` when the engine was rebuilt.
    #[must_use]
    pub const fn is_compacted(self) -> bool {
        matches!(self, Self::Compacted { .. })
    }
}

/// Per-solve request parameters governing budget, cutoff, and exactness boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpRequest {
    /// Simplex pivot ceiling.
    pub pivots: policy::PositiveCount,
    /// Deterministic [`milp_core::clock::DetClock`] work limit.
    pub work: policy::DetBudget,
    /// Exact bound extraction mode (`SteeringOnly`, `Direct`, `Each`, `Asked`).
    pub bound_mode: policy::BoundEvalMode,
    /// Optional objective cutoff enabling exact early cutoff pruning.
    pub cutoff: Option<i64>,
    /// Whether an optimal LP solve also extracts exact nonbasic reduced costs.
    pub capture_reduced_costs: policy::Switch,
    /// Whether an optimal LP solve allocates and populates the primal iterate vector.
    pub capture_primal: policy::Switch,
}

impl LpRequest {
    /// Builds a relaxation request from [`policy::LpBridgePolicy`] defaults.
    #[must_use]
    pub const fn from_policy(lp_policy: &policy::LpBridgePolicy) -> Self {
        Self {
            pivots: lp_policy.max_node_pivots,
            work: lp_policy.node_work_cap,
            bound_mode: lp_policy.bound_evaluation,
            cutoff: None,
            capture_reduced_costs: policy::Switch::Off,
            capture_primal: policy::Switch::On,
        }
    }

    /// Sets an explicit objective cutoff.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: Option<i64>) -> Self {
        self.cutoff = cutoff;
        self
    }

    /// Sets [`policy::BoundEvalMode`] (`SteeringOnly` for probes/dives, `Direct` for leaves).
    #[must_use]
    pub const fn with_bound_mode(mut self, mode: policy::BoundEvalMode) -> Self {
        self.bound_mode = mode;
        self
    }

    /// Enables or disables extraction of exact nonbasic reduced costs upon optimal settlement.
    #[must_use]
    pub const fn with_reduced_costs(mut self, capture: policy::Switch) -> Self {
        self.capture_reduced_costs = capture;
        self
    }

    /// Enables or disables extraction of the column primal iterate upon optimal settlement.
    #[must_use]
    pub const fn with_capture_primal(mut self, mode: policy::Switch) -> Self {
        self.capture_primal = mode;
        self
    }

    /// Overrides pivot and deterministic work caps cleanly.
    #[must_use]
    pub const fn with_budget(
        mut self,
        pivots: policy::PositiveCount,
        work: policy::DetBudget,
    ) -> Self {
        self.pivots = pivots;
        self.work = work;
        self
    }
}

/// Terminal or budgeted outcome from [`super::LpSession::solve`].
#[derive(Clone, Debug, PartialEq)]
pub enum LpOutcome {
    /// LP solved to optimality; [`super::LpSession::bound_proof`] returns the dual proof of its
    /// safe bound.
    Optimal {
        /// Steering floating-point objective value.
        objective_approx: f64,
        /// Exact safe dual bound (`None` under [`policy::BoundEvalMode::SteeringOnly`]).
        safe_bound: Option<bound::Safe>,
        /// Whether full primal-dual verification succeeded.
        primal_dual_verified: bool,
        /// Primal iterate in canonical column order.
        primal: Vec<f64>,
    },
    /// LP proved infeasible with verified Farkas proof.
    Infeasible {
        /// Farkas verification status.
        verified: bool,
        /// Exact Farkas margin.
        margin: value::Value,
    },
    /// Exact lower bound strictly exceeded requested cutoff; [`super::LpSession::cutoff_proof`]
    /// returns its dual proof.
    Cutoff {
        /// Safe lower bound witnessing cutoff.
        safe_bound: bound::Safe,
    },
    /// LP terminated early due to budget, cancellation, or numerical trouble.
    Unsolved {
        /// Simplex stopping cause.
        cause: solve::Cause,
        /// Optional partial safe bound.
        bound: Option<bound::Safe>,
    },
}

impl LpOutcome {
    /// Returns `true` when the LP solve stopped solely due to pivot or work budget exhaustion.
    #[must_use]
    pub const fn is_budget_pause(&self) -> bool {
        matches!(
            self,
            Self::Unsolved {
                cause: solve::Cause::Budget,
                ..
            }
        )
    }
}

/// Terminal or paused status of the reduced presolved LP solve.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PresolveWarmStatus {
    /// Reduced LP solve did not settle or pause on budget.
    #[default]
    NotSettled,
    /// Reduced LP reached optimality or proved infeasibility.
    Settled,
    /// Reduced LP stopped on `Cause::Budget` with a paused iterate available.
    BudgetPaused,
}

/// Outcome of attempting a bounded LP presolve warm start on [`super::LpSession`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PresolveWarmOutcome {
    /// Whether an uncrushed reduced basis was loaded onto `self.simplex`.
    pub applied_warm: bool,
    /// Dual simplex pivots executed while solving the reduced LP.
    pub red_pivots: u64,
    /// Deterministic work sub-ticks spent inside LP presolve (`Phase::Presolve`).
    pub presolve_sub_ticks: u64,
    /// Terminal or budget-paused status of the reduced presolved LP solve.
    pub status: PresolveWarmStatus,
}

#[cfg(test)]
mod tests {
    #[test]
    fn invalid_objective_display_avoids_debug_option_syntax() {
        let missing = super::SessionError::InvalidObjective { slot: None }.to_string();
        assert_eq!(
            missing,
            "active objective is missing from the lowered model"
        );
        assert!(!missing.contains("None"));

        let indexed = super::SessionError::InvalidObjective { slot: Some(3) }.to_string();
        assert_eq!(indexed, "invalid objective level slot 3");
        assert!(!indexed.contains("Some("));
    }
}
