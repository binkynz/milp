//! Exact continuous-column completion powered by [`milp_exact::linear`].
//!
//! Completes continuous variables given fixed integer assignments across both single-level
//! problems and multi-level lexicographic formulations carrying held objective constraints and
//! optional exact objective cutoffs. Uses dual simplex for basis discovery and Dixon $p$-adic
//! lifting with deterministic word-operation-capped Markowitz elimination fallback for exact
//! primal and dual certification.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - John D. Dixon (1982). Exact solution of linear equations using p-adic expansions.
//!   Numerische Mathematik 40(1):137-141.

mod certify;
mod reduce;
mod solve;

use std::sync::atomic::AtomicBool;

use milp_core::clock;
use milp_core::model::{column as model_col, problem};
use milp_exact::{linear, number};

use crate::solver;

/// Fixed integer assignment passed to [`Completion`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FixedVar {
    /// Column identifier in the source problem.
    pub column: model_col::Id,
    /// Fixed integer value assigned to `column`.
    pub value: i64,
}

impl FixedVar {
    /// Creates a fixed variable assignment `(column, value)`.
    #[must_use]
    pub const fn new(column: model_col::Id, value: i64) -> Self {
        Self { column, value }
    }
}

/// Additional linear constraint (such as a held lexicographic objective bound) enforced during
/// continuous completion.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldConstraint {
    /// Sparse `(column, coefficient)` terms.
    pub terms: Vec<(model_col::Id, i64)>,
    /// Optional exact rational lower bound.
    pub lower: Option<number::Rational>,
    /// Optional exact rational upper bound.
    pub upper: Option<number::Rational>,
}

impl HeldConstraint {
    /// Creates an upper-bounded held constraint `sum(terms) <= upper`.
    #[must_use]
    pub fn at_most(terms: Vec<(model_col::Id, i64)>, upper: number::Rational) -> Self {
        Self {
            terms,
            lower: None,
            upper: Some(upper),
        }
    }

    /// Creates a lower-bounded held constraint `sum(terms) >= lower`.
    #[must_use]
    pub fn at_least(terms: Vec<(model_col::Id, i64)>, lower: number::Rational) -> Self {
        Self {
            terms,
            lower: Some(lower),
            upper: None,
        }
    }

    /// Creates an equality held constraint `sum(terms) == value`.
    #[must_use]
    pub fn equal(terms: Vec<(model_col::Id, i64)>, value: number::Rational) -> Self {
        Self {
            terms,
            lower: Some(value.clone()),
            upper: Some(value),
        }
    }

    /// Creates a two-sided held constraint `lower <= sum(terms) <= upper`.
    #[must_use]
    pub fn between(
        terms: Vec<(model_col::Id, i64)>,
        lower: number::Rational,
        upper: number::Rational,
    ) -> Self {
        Self {
            terms,
            lower: Some(lower),
            upper: Some(upper),
        }
    }
}

/// Input specification for a continuous completion query.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct CompletionRequest<'a> {
    /// Source immutable MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Fixed integer (or pre-fixed) variable assignments.
    pub fixed: &'a [FixedVar],
    /// Minimized linear objective terms for the active level (`&[]` for pure feasibility).
    pub active_costs: &'a [(model_col::Id, i64)],
    /// Constant integer offset added to the active objective.
    pub objective_offset: i128,
    /// Additional held constraints (for example, bounds from completed earlier lex levels).
    pub held_constraints: &'a [HeldConstraint],
    /// Optional exact objective cutoff (`objective <= cutoff` required).
    pub cutoff: Option<number::Rational>,
    /// Deterministic word-operation cap for sparse Markowitz fallback inside [`milp_exact::linear`].
    pub markowitz_limit: linear::Limit,
    /// Optional deterministic pivot limit for the reduced continuous LP.
    pub pivot_limit: Option<solver::PivotLimit>,
}

impl<'a> CompletionRequest<'a> {
    /// Creates a single-level continuous completion request with no held constraints or cutoff.
    #[must_use]
    pub fn single_level(
        problem: &'a problem::MipProblem,
        fixed: &'a [FixedVar],
        active_costs: &'a [(model_col::Id, i64)],
    ) -> Self {
        Self {
            problem,
            fixed,
            active_costs,
            objective_offset: 0,
            held_constraints: &[],
            cutoff: None,
            markowitz_limit: linear::Limit::Unlimited,
            pivot_limit: None,
        }
    }

    /// Attaches held constraints from completed higher-priority lexicographic levels.
    #[must_use]
    pub const fn with_held_constraints(mut self, held: &'a [HeldConstraint]) -> Self {
        self.held_constraints = held;
        self
    }

    /// Sets the constant integer objective offset.
    #[must_use]
    pub const fn with_offset(mut self, offset: i128) -> Self {
        self.objective_offset = offset;
        self
    }

    /// Sets an exact objective cutoff (`objective <= cutoff`).
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: number::Rational) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// Sets the deterministic word-operation cap for Markowitz linear-system fallback.
    #[must_use]
    pub const fn with_markowitz_limit(mut self, limit: linear::Limit) -> Self {
        self.markowitz_limit = limit;
        self
    }

    /// Sets the simplex pivot cap for the continuous completion LP.
    #[must_use]
    pub const fn with_pivot_limit(mut self, limit: solver::PivotLimit) -> Self {
        self.pivot_limit = Some(limit);
        self
    }
}

/// Terminal status returned by [`Completion`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompletionStatus {
    /// Exact primal completion verified and certified minimum-cost (within cutoff if provided).
    Optimal,
    /// Exact primal completion verified without dual optimality certification.
    Feasible,
    /// Proven infeasible over the fixed integer assignment, active rows, and held constraints.
    Infeasible,
    /// Active objective proved strictly worse than the requested cutoff.
    Cutoff,
    /// Stopped promptly because cooperative cancellation was signaled.
    Aborted,
    /// Could not decide feasibility/optimality within pivot or Markowitz limits.
    Undecided,
}

/// Complete exact result returned by [`Completion`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionResult {
    /// Terminal completion status.
    pub status: CompletionStatus,
    /// Full column-ordered exact rational primal point when [`CompletionStatus::Optimal`] or
    /// [`CompletionStatus::Feasible`].
    pub values: Option<Vec<number::Rational>>,
    /// Exact objective value (including offset) when `values` is available.
    pub objective: Option<number::Rational>,
    /// Dual simplex pivots executed during completion.
    pub pivots: u64,
    /// Word operations consumed by Markowitz linear-system fallback.
    pub markowitz_ops: u64,
}

impl CompletionResult {
    pub(crate) const fn empty(status: CompletionStatus, pivots: u64, markowitz_ops: u64) -> Self {
        Self {
            status,
            values: None,
            objective: None,
            pivots,
            markowitz_ops,
        }
    }
}

/// Unified exact continuous-column completion driver for single-level and multi-level MILP points.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Completion;

impl Completion {
    /// Creates a default [`Completion`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Completes continuous columns for `request`, recording deterministic work into `clock` and
    /// polling `cancel`.
    pub fn complete(
        request: &CompletionRequest<'_>,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> CompletionResult {
        solve::run_completion(request, clock, cancel)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_exact::{linear, number};

    use crate::completion;

    const fn assert_send<T: Send>() {}
    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn completion_types_satisfy_concurrency_contracts() {
        assert_send::<completion::Completion>();
        assert_send_sync::<completion::CompletionResult>();
        assert_send_sync::<completion::CompletionStatus>();
    }

    #[test]
    fn completes_single_level_and_multi_level_held_constraints_with_cutoff() {
        let mut b = builder::Builder::new();
        let x = b
            .add_column(column::Column::bounded(0, 5, column::Integrality::Integer).unwrap())
            .unwrap();
        let y = b
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        // 2x + 3y >= 7
        b.add_row(row::Row::at_least(
            vec![(x, 2), (y, 3)],
            7,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 1), (y, 2)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let fixed = [completion::FixedVar::new(x, 2)];

        // With x = 2: 3y >= 3 => y >= 1, min (2 + 2y) = 4 at y = 1.
        let costs = [(x, 1), (y, 2)];
        let req = completion::CompletionRequest::single_level(&problem, &fixed, &costs);
        let res = completion::Completion::complete(&req, &mut clk, None);
        assert_eq!(res.status, completion::CompletionStatus::Optimal);
        assert_eq!(res.objective, Some(number::Rational::from(4)));
        assert_eq!(
            res.values,
            Some(vec![number::Rational::from(2), number::Rational::from(1)])
        );

        // Multi-level held constraint: x + y >= 7/2 => y >= 3/2, min = 2 + 3 = 5.
        let held = [completion::HeldConstraint::at_least(
            vec![(x, 1), (y, 1)],
            number::Rational::new(7, 2).unwrap(),
        )];
        let req_held = completion::CompletionRequest::single_level(&problem, &fixed, &costs)
            .with_held_constraints(&held);
        let res_held = completion::Completion::complete(&req_held, &mut clk, None);
        assert_eq!(res_held.status, completion::CompletionStatus::Optimal);
        assert_eq!(res_held.objective, Some(number::Rational::from(5)));

        // Cutoff strictly below 5 triggers Cutoff.
        let req_cut = completion::CompletionRequest::single_level(&problem, &fixed, &costs)
            .with_held_constraints(&held)
            .with_cutoff(number::Rational::new(9, 2).unwrap())
            .with_markowitz_limit(linear::Limit::Steps(10_000));
        let res_cut = completion::Completion::complete(&req_cut, &mut clk, None);
        assert_eq!(res_cut.status, completion::CompletionStatus::Cutoff);

        // Cancellation returns Aborted immediately.
        let flag = AtomicBool::new(true);
        let res_abort = completion::Completion::complete(&req, &mut clk, Some(&flag));
        assert_eq!(res_abort.status, completion::CompletionStatus::Aborted);
        assert!(flag.load(Ordering::Relaxed));
    }
}
