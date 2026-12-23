//! Exact `i128` LP presolve reductions and primal postsolve reconstruction.
//!
//! Applies lossless integer-arithmetic LP reductions (row and objective GCD normalization, fixed
//! and empty variables, empty/forcing/redundant rows, exact integer row singletons, continuous
//! activity bound propagation, free and inequality/dual implied-free column singletons, and
//! dominated/mergeable parallel columns) while preserving steering-side semantics, multi-objective
//! lexicographic validity on constraint reductions, and exact `i128` representability limits
//! (`Coefficient::LIMIT`, `Bounds::LIMIT`).
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use milp_core::clock;

use crate::model::{self, column, row, term};
use crate::session;

mod aggregate;
mod parallel;
mod passes;
mod postsolve;
mod signature;
mod singletons;
#[cfg(test)]
mod tests;
mod working;

pub use postsolve::{
    ParallelKind, PostsolveError, PostsolveStack, Reduction, RowRestSide, UnitSign,
};

/// Configuration thresholds controlling exact `i128` LP presolve reductions.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresolveConfig {
    /// Maximum fixed-point outer rounds across all presolve passes.
    pub max_rounds: u32,
    /// Maximum inner passes of continuous activity bound propagation per round.
    pub activity_passes: u32,
    /// Maximum pivot multiplier `|a_e| / gcd(|a_e|, |a_{r2, e}|)` permitted when substituting
    /// a non-unit equality pivot into another constraint row.
    pub aggr_max_pivot_mult: i64,
    /// Maximum net nonzero fill-in permitted per equality aggregation substitution.
    pub aggr_max_net_fill: isize,
}

impl Default for PresolveConfig {
    fn default() -> PresolveConfig {
        PresolveConfig {
            max_rounds: 12,
            activity_passes: 4,
            aggr_max_pivot_mult: 1_024,
            aggr_max_net_fill: 16,
        }
    }
}

/// Result of running exact LP presolve on a [`model::Model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Reduced model together with its postsolve reconstruction stack.
    Presolved(Box<Presolved>),
    /// Exact `i128` infeasibility proven during presolve.
    Infeasible,
    /// Cooperative cancellation was requested via `cancel`.
    Cancelled,
    /// An internal presolve invariant failed; callers must propagate the error, never fall back to
    /// solving the unpresolved model.
    Fault(session::InvariantError),
}

/// Reduced column metadata emitted alongside [`Presolved::model`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReducedColumn {
    /// Column handle in the reduced model.
    pub id: column::Id,
    /// Active bounds `[lower, upper]` (or steering stand-ins on free sides).
    pub bounds: column::Bounds,
    /// Steering flags for free sides.
    pub steering: column::Steering,
    /// Reduced objective coefficient, or `None` when zero.
    pub cost: Option<term::Coefficient>,
}

/// Reduced constraint row metadata emitted alongside [`Presolved::model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedRow {
    /// Row handle in the reduced model.
    pub id: row::Id,
    /// Sorted `(reduced_column, coeff)` terms.
    pub terms: Vec<(column::Id, term::Coefficient)>,
    /// Constraint range in the reduced model.
    pub range: row::Range,
}

/// Reduced LP model and its exact [`PostsolveStack`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Presolved {
    model: model::Model,
    stack: PostsolveStack,
    stats: Stats,
    reduced_columns: Vec<ReducedColumn>,
    reduced_rows: Vec<ReducedRow>,
}

impl Presolved {
    /// Returns the reduced LP model.
    pub fn model(&self) -> &model::Model {
        &self.model
    }

    /// Returns the postsolve stack mapping reduced solutions back to original coordinates.
    pub fn stack(&self) -> &PostsolveStack {
        &self.stack
    }

    /// Returns reduction statistics gathered during presolve.
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Returns metadata for each column of the reduced model when [`Stats::reduced`] is true.
    pub fn reduced_columns(&self) -> &[ReducedColumn] {
        &self.reduced_columns
    }

    /// Returns metadata for each row of the reduced model when [`Stats::reduced`] is true.
    pub fn reduced_rows(&self) -> &[ReducedRow] {
        &self.reduced_rows
    }

    /// Consumes `self` into the reduced model and postsolve stack.
    pub fn into_parts(self) -> (model::Model, PostsolveStack) {
        (self.model, self.stack)
    }
}

/// Counts of exact reductions applied during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScaleStats {
    /// Greatest common divisor factored out of the objective coefficients.
    pub objective_gcd: i128,
    /// Number of constraint rows divided by a common integer factor `> 1`.
    pub gcd_scaled_rows: u32,
}

/// Constraint row elimination counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowStats {
    /// Number of empty rows eliminated.
    pub empty_rows: u32,
    /// Number of exact integer singleton rows tightened into variable bounds and dropped.
    pub singleton_rows: u32,
    /// Number of activity-redundant rows dropped.
    pub redundant_rows: u32,
    /// Number of forcing rows whose implied bound fixings eliminated the row.
    pub forcing_rows: u32,
    /// Number of continuous variable bound tightenings deduced from row activity.
    pub activity_tightenings: u32,
    /// Number of proportional parallel rows merged into a surviving row.
    pub parallel_rows: u32,
}

/// Column elimination and merge counts gathered during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColumnStats {
    /// Number of columns fixed and substituted out.
    pub fixed_vars: u32,
    /// Number of doubly-free or implied-free column singletons substituted out of equalities.
    pub free_col_singletons: u32,
    /// Number of dual or inequality implied-free column singletons substituted out.
    pub dual_col_singletons: u32,
    /// Number of equality doubleton rows substituted out with exact bound transfer.
    pub doubletons: u32,
    /// Number of multi-term (`k >= 3`) equality aggregations substituted out.
    pub aggregations: u32,
    /// Number of parallel or dominated duplicate columns eliminated.
    pub parallel_cols: u32,
}

/// Counts of exact reductions applied during [`presolve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Objective and row GCD normalization counts.
    pub scaling: ScaleStats,
    /// Constraint row elimination counts.
    pub rows: RowStats,
    /// Column substitution, fixing, and merge counts.
    pub columns: ColumnStats,
}

impl Stats {
    /// Returns `true` if presolve removed at least one row or column or scaled a line.
    pub fn reduced(&self) -> bool {
        self.scaling.objective_gcd > 1
            || self.scaling.gcd_scaled_rows > 0
            || self.columns.fixed_vars > 0
            || self.rows.empty_rows > 0
            || self.rows.singleton_rows > 0
            || self.rows.redundant_rows > 0
            || self.rows.forcing_rows > 0
            || self.rows.activity_tightenings > 0
            || self.rows.parallel_rows > 0
            || self.columns.free_col_singletons > 0
            || self.columns.dual_col_singletons > 0
            || self.columns.doubletons > 0
            || self.columns.aggregations > 0
            || self.columns.parallel_cols > 0
    }
}

/// Runs exact `i128` LP presolve over `model`.
///
/// Multi-objective models preserve constraint reductions valid across all lexicographic
/// objectives while guarding single-objective dual reductions. If any builder limit prevents
/// constructing the reduced model, presolve fails closed by returning `model` unchanged.
pub fn presolve(model: &model::Model) -> Outcome {
    presolve_with_config(model, PresolveConfig::default(), None)
}

/// Runs exact `i128` LP presolve over `model` while cooperatively polling `cancel`.
///
/// Multi-objective models preserve constraint reductions valid across all lexicographic
/// objectives while guarding single-objective dual reductions. When `cancel` is observed as
/// cancelled, stops promptly with [`Outcome::Cancelled`].
pub fn presolve_with_cancel(model: &model::Model, cancel: Option<&clock::CancelToken>) -> Outcome {
    presolve_with_config(model, PresolveConfig::default(), cancel)
}

/// Runs exact `i128` LP presolve over `model` with explicit [`PresolveConfig`] thresholds.
pub fn presolve_with_config(
    model: &model::Model,
    config: PresolveConfig,
    cancel: Option<&clock::CancelToken>,
) -> Outcome {
    let mut clock = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

    presolve_with_clock(model, config, cancel, &mut clock)
}

/// Runs exact `i128` LP presolve over `model` with explicit [`PresolveConfig`] thresholds and
/// deterministic [`clock::DetClock`] accounting.
pub fn presolve_with_clock(
    model: &model::Model,
    config: PresolveConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Outcome {
    if clock::CancelToken::any_cancelled(cancel) {
        return Outcome::Cancelled;
    }
    let setup_ops = u64::from(model.rows()).saturating_add(u64::from(model.columns()));
    clock.record(clock::CounterFamily::Setup, setup_ops);

    if model.objectives() == 0
        || model.columns() == 0
        || model.rows() == 0
        || clock.is_frame_expired()
    {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    clock.record(clock::CounterFamily::Scan, model.nonzeros());
    if clock.is_frame_expired() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    let mut working = working::Working::from_model(model);
    match working.run(config, cancel, clock) {
        Ok(working::WorkingStatus::Infeasible) => {
            record_presolve_work(clock, &working.stats);
            return Outcome::Infeasible;
        }
        Ok(working::WorkingStatus::Cancelled) => {
            record_presolve_work(clock, &working.stats);
            return Outcome::Cancelled;
        }
        Ok(working::WorkingStatus::Ready) => {}
        Err(fault) => {
            record_presolve_work(clock, &working.stats);
            return Outcome::Fault(fault);
        }
    }
    record_presolve_work(clock, &working.stats);
    if !working.stats.reduced() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    match working.into_presolved(model).transpose() {
        Ok(Some(presolved)) => {
            let emit_ops = presolved
                .model()
                .nonzeros()
                .saturating_add(u64::from(presolved.model().rows()))
                .saturating_add(u64::from(presolved.model().columns()));
            clock.record(clock::CounterFamily::Scan, emit_ops);
            Outcome::Presolved(Box::new(presolved))
        }
        Ok(None) => Outcome::Presolved(Box::new(unchanged(model))),
        Err(fault) => Outcome::Fault(fault),
    }
}

fn record_presolve_work(clock: &mut clock::DetClock, stats: &Stats) {
    let prop_ops = u64::from(stats.rows.empty_rows)
        .saturating_add(u64::from(stats.rows.singleton_rows))
        .saturating_add(u64::from(stats.rows.redundant_rows))
        .saturating_add(u64::from(stats.rows.forcing_rows))
        .saturating_add(u64::from(stats.rows.activity_tightenings))
        .saturating_add(u64::from(stats.rows.parallel_rows))
        .saturating_add(u64::from(stats.columns.fixed_vars))
        .saturating_add(u64::from(stats.columns.free_col_singletons))
        .saturating_add(u64::from(stats.columns.dual_col_singletons))
        .saturating_add(u64::from(stats.columns.doubletons))
        .saturating_add(u64::from(stats.columns.aggregations))
        .saturating_add(u64::from(stats.columns.parallel_cols))
        .saturating_add(u64::from(stats.scaling.gcd_scaled_rows));
    if prop_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, prop_ops);
    }
}

fn unchanged(model: &model::Model) -> Presolved {
    let cols = model.columns();
    let rows = model.rows();
    let num_objs = usize::try_from(model.objectives()).unwrap_or(1).max(1);
    Presolved {
        model: model.clone(),
        stack: PostsolveStack {
            orig_columns: cols,
            orig_rows: rows,
            col_map: (0..cols).map(|slot| Some(column::Id::new(slot))).collect(),
            row_map: (0..rows).map(|slot| Some(row::Id::new(slot))).collect(),
            objective_gcd: 1,
            objective_offset: 0,
            objective_gcds: vec![1; num_objs],
            objective_offsets: vec![0; num_objs],
            steps: Vec::new(),
        },
        stats: Stats::default(),
        reduced_columns: Vec::new(),
        reduced_rows: Vec::new(),
    }
}
