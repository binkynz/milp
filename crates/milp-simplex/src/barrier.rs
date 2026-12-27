//! Interior-point (barrier) solver for the linear relaxation of a [`model::Model`].
//!
//! [`solve`] follows a homogeneous self-dual predictor-corrector trajectory in `f64`. Its results
//! are steering data only: a [`Point`] is an interior near-optimal pair, not a vertex, and rays
//! are unproven hints. Every exact claim still comes from [`crate::cert`] and [`crate::bound`].
//!
//! Identical models, policies and clock frames give bit-identical reports: orderings break ties
//! by index, and work is charged to the caller's [`clock::DetClock`] by operation count.

pub(crate) mod arm;
mod basis_recovery;
pub(crate) mod board;
mod coord;
mod dense;
#[cfg(test)]
pub(crate) mod fixture;
mod form;
mod graph;
pub(crate) mod hsd;
mod kernel;
mod kkt;
mod lanes;
mod lift;
mod numeric;
mod order;
mod pass;
mod problem;
mod scaling;
pub(crate) mod stepper;
mod symbolic;
#[cfg(test)]
mod tests;
mod weighted;

use milp_core::{clock, exec};

pub use self::basis_recovery::{Recovery, RecoveryStats, recover_basis};
pub use self::form::Pose;
use crate::model::{self, objective};
use crate::session::{self, snapshot};
use crate::solve as simplex;

/// Limits and strategy of a barrier solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrierPolicy {
    /// Largest number of predictor-corrector steps.
    pub max_iterations: u32,
    /// Relative primal, dual and gap tolerance, and the relative violation allowed in a ray.
    /// A solve that meets it goes on to a hundredth of it while the steps keep gaining.
    pub tolerance: f64,
    /// Which linear program to factor for.
    pub orientation: Orientation,
    /// Which columns enter the normal equations.
    pub dense_columns: DenseColumns,
}

impl Default for BarrierPolicy {
    fn default() -> BarrierPolicy {
        BarrierPolicy {
            max_iterations: 200,
            tolerance: 1e-8,
            orientation: Orientation::Shorter,
            dense_columns: DenseColumns::Split,
        }
    }
}

/// Choice between posing the model and posing its dual.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    /// Whichever pose has fewer equalities.
    #[default]
    Shorter,
    /// Always this pose.
    Fixed(Pose),
}

/// Treatment of columns that would fill the normal equations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseColumns {
    /// Eliminate them along with the rows, each when the ordering has it, where that takes far
    /// fewer edges than the cliques they make in the normal equations.
    #[default]
    Split,
    /// Keep every column in the normal equations.
    Keep,
}

/// Near-optimal primal-dual pair in model units, with its relative residuals.
#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    /// Column values, inside their owned bounds.
    pub primal: Vec<f64>,
    /// Row multipliers: nonnegative ones lean on the lower side, negative ones on the upper.
    pub dual: Vec<f64>,
    /// Reduced costs `c - Aᵀy`, with the same sign convention over the column bounds.
    pub reduced_costs: Vec<f64>,
    /// For every column, then every row: how much more its reduced cost shrank than its distance
    /// to the nearest bound late in the solve, as a logarithm. Growth counts as none. In any
    /// units, large positive values mark variables between their bounds in the limit and large
    /// negative ones variables at a bound. Zero, as for open variables, says nothing.
    pub trend: Vec<f64>,
    /// Quality of the pair.
    pub residuals: Residuals,
}

/// Relative residuals and objective values of a [`Point`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Residuals {
    /// Largest bound or range violation, relative to the largest finite side.
    pub primal: f64,
    /// Largest multiplier leaning on an open side, relative to the largest cost.
    pub dual: f64,
    /// Distance between the two objective values, relative to the primal one.
    pub gap: f64,
    /// Objective value of the primal part.
    pub primal_objective: f64,
    /// Lagrangian value of the dual part; not a safe bound.
    pub dual_objective: f64,
}

/// How a barrier solve ended.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum BarrierOutcome {
    /// The pair meets the tolerance.
    Optimal(Point),
    /// Row multipliers that combine the rows into a contradiction, up to the tolerance.
    Infeasible(Vec<f64>),
    /// A recession direction that improves the objective, up to the tolerance. The model has no
    /// finite optimum, but may have no feasible point either.
    Unbounded(Vec<f64>),
    /// The step limit came first; holds the best pair met.
    IterationLimit(Point),
    /// The clock frame expired, during analysis if there is no pair.
    WorkLimit(Option<Point>),
    /// The caller cancelled; holds the best pair met.
    Cancelled(Point),
    /// Rounding stopped progress short of the tolerance; holds the best pair met.
    Numerical(Point),
}

/// Outcome of [`solve`] with its deterministic statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct BarrierReport {
    /// How the solve ended.
    pub outcome: BarrierOutcome,
    /// Size and effort of the solve.
    pub stats: BarrierStats,
}

/// Deterministic size and effort figures of a barrier solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierStats {
    /// Predictor-corrector steps taken.
    pub iterations: u32,
    /// The pose the normal equations were formed for.
    pub pose: Pose,
    /// Dimension of the normal equations.
    pub equations: usize,
    /// Entries of the factor below its diagonal.
    pub factor_entries: usize,
    /// Multiply-adds of one numeric factorization.
    pub factor_operations: u64,
    /// Columns left out of the normal equations and eliminated along with the rows.
    pub dense_columns: usize,
    /// Rows the last factorization found dependent.
    pub dependent_rows: u32,
}

/// Errors returned by [`solve`] and [`recover_basis`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The objective does not belong to the model.
    #[error("the model has no such objective")]
    UnknownObjective(objective::Id),
    /// The point does not have one value per column and row of the model.
    #[error("the point belongs to a model of another shape")]
    ForeignPoint,
    /// The session refused the recovered basis.
    #[error(transparent)]
    Basis(#[from] snapshot::Error),
    /// The simplex solve from the recovered basis failed.
    #[error(transparent)]
    Simplex(#[from] simplex::Error),
    /// An internal invariant failed.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

/// Solves `model` under `objective` by the interior-point method.
///
/// Bounds and ranges marked as steering sides count as open. Stops at the active frame of
/// `clock`, if any, and polls `cancel` once per step.
pub fn solve(
    model: &model::Model,
    objective: objective::Id,
    policy: &BarrierPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<BarrierReport, Error> {
    solve_with_execution(
        model,
        objective,
        policy,
        &exec::Execution::Inline,
        cancel,
        clock,
    )
}

/// Does what [`solve`] does, with the workers of `execution` sharing the factorizations where that
/// shortens them. The report and the work counted are the same to the bit for any number of them.
///
/// A pool must not be the one the caller is running an epoch on.
pub fn solve_with_execution(
    model: &model::Model,
    objective: objective::Id,
    policy: &BarrierPolicy,
    execution: &exec::Execution,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<BarrierReport, Error> {
    let plan = stepper::Plan::pose(model, objective, policy, clock)?;
    let mut stats = plan.stats();
    let stepper = match plan.analyse(u64::MAX, clock)? {
        stepper::Analysis::Counted(analysed) => match analysed.stepper(clock)? {
            stepper::Allocation::Ready(stepper) => Some(stepper),
            stepper::Allocation::Expired(_) => None,
        },
        stepper::Analysis::Expired(_) | stepper::Analysis::Heavy(_) => None,
    };
    let Some(mut stepper) = stepper else {
        return Ok(BarrierReport {
            outcome: BarrierOutcome::WorkLimit(None),
            stats,
        });
    };
    stepper.set_hands(&board::Hands::Epochs(execution.clone()))?;
    let outcome = loop {
        match stepper.step(cancel, clock)? {
            stepper::Progress::Moved => {}
            stepper::Progress::Expired => break stepper.expire(clock)?,
            stepper::Progress::Ended(outcome) => break outcome,
        }
    };
    stats = stepper.stats(stats);
    Ok(BarrierReport { outcome, stats })
}

fn point(
    problem: &problem::Problem,
    pair: form::Pair,
    earlier: &form::Pair,
) -> Result<Point, session::InvariantError> {
    let quality = problem.assess(&pair.x, &pair.y)?;

    Ok(Point {
        trend: problem.trend((&pair.x, &pair.y), (&earlier.x, &earlier.y))?,
        reduced_costs: problem.reduced_costs(&pair.y)?,
        primal: pair.x,
        dual: pair.y,
        residuals: Residuals {
            primal: quality.primal,
            dual: quality.dual,
            gap: quality.gap,
            primal_objective: quality.objective,
            dual_objective: quality.bound,
        },
    })
}
