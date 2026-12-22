//! Interior-point (barrier) solver for the linear relaxation of a [`model::Model`].
//!
//! [`solve`] follows a homogeneous self-dual predictor-corrector trajectory in `f64`. Its results
//! are steering data only: a [`Point`] is an interior near-optimal pair, not a vertex, and rays
//! are unproven hints. Every exact claim still comes from [`crate::cert`] and [`crate::bound`].
//!
//! Identical models, policies and clock frames give bit-identical reports: orderings break ties
//! by index, and work is charged to the caller's [`clock::DetClock`] by operation count.

mod basis_recovery;
#[cfg(test)]
mod fixture;
mod form;
mod graph;
mod hsd;
mod kernel;
mod kkt;
mod numeric;
mod order;
mod problem;
mod scaling;
mod schur;
mod symbolic;
#[cfg(test)]
mod tests;
mod weighted;

use milp_core::clock;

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
    /// How long columns enter the normal equations.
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

/// Treatment of columns too long for sparse normal equations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DenseColumns {
    /// Separate them into a dense border where that lowers the estimated factor work.
    #[default]
    Split,
    /// Keep every column in the sparse factor.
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
    /// to the nearest bound late in the solve, as a logarithm. In any units, large positive
    /// values mark variables between their bounds in the limit and large negative ones variables
    /// at a bound. Zero, as for open variables, says nothing.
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
    /// Columns handled by the dense border.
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
    let problem =
        problem::Problem::read(model, objective).ok_or(Error::UnknownObjective(objective))?;
    let pose = match policy.orientation {
        Orientation::Shorter => form::shorter(&problem),
        Orientation::Fixed(pose) => pose,
    };
    let form = form::Form::new(&problem, pose)?;
    kernel::Step::Setup.charge(clock, kernel::ops(32 * form.by_column.nonzeros()));
    let equations = kernel::narrow(form.equations(), "barrier::solve")?;
    let kept = match policy.dense_columns {
        DenseColumns::Split => graph::split(&form.by_column, equations),
        DenseColumns::Keep => vec![true; form.cost.len()],
    };

    let mut stats = BarrierStats {
        iterations: 0,
        pose,
        equations: form.equations(),
        factor_entries: 0,
        factor_operations: 0,
        dense_columns: 0,
        dependent_rows: 0,
    };
    let Some(mut solver) = kkt::Solver::new(&form, &kept, clock)? else {
        return Ok(BarrierReport {
            outcome: BarrierOutcome::WorkLimit(None),
            stats,
        });
    };
    let limits = hsd::Limits {
        iterations: policy.max_iterations,
        tolerance: policy.tolerance,
        cancel,
    };
    let finish = hsd::run(&problem, &form, &mut solver, limits, clock)?;
    kernel::Step::Pass.charge(clock, kernel::ops(8 * form.by_column.nonzeros()));
    stats.iterations = finish.iterations;
    stats.factor_entries = solver.entries();
    stats.factor_operations = solver.operations();
    stats.dense_columns = solver.separated();
    stats.dependent_rows = solver.dependent();

    let outcome = match finish.end {
        hsd::End::Optimal => {
            BarrierOutcome::Optimal(point(&problem, finish.pair, &finish.earlier)?)
        }
        hsd::End::Infeasible => BarrierOutcome::Infeasible(finish.pair.y),
        hsd::End::Unbounded => BarrierOutcome::Unbounded(finish.pair.x),
        hsd::End::IterationLimit => {
            BarrierOutcome::IterationLimit(point(&problem, finish.pair, &finish.earlier)?)
        }
        hsd::End::WorkLimit => {
            BarrierOutcome::WorkLimit(Some(point(&problem, finish.pair, &finish.earlier)?))
        }
        hsd::End::Cancelled => {
            BarrierOutcome::Cancelled(point(&problem, finish.pair, &finish.earlier)?)
        }
        hsd::End::Numerical => {
            BarrierOutcome::Numerical(point(&problem, finish.pair, &finish.earlier)?)
        }
    };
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
