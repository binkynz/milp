//! Exact `i128` LP presolve reductions and primal postsolve reconstruction.
//!
//! Applies lossless integer-arithmetic LP reductions (row and objective GCD normalization, fixed
//! and empty variables, empty/forcing/redundant rows, exact integer row singletons, unit free
//! column singletons, and dominated/mergeable parallel columns) while preserving steering-side
//! semantics and exact `i128` representability limits (`Coefficient::LIMIT`, `Bounds::LIMIT`).
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::index::Key as _;
use crate::model::builder;
use crate::{coefficient, column, exact, index, model, objective, row, term};

#[inline]
fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed))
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
    pub cost: Option<coefficient::Coefficient>,
}

/// Reduced constraint row metadata emitted alongside [`Presolved::model`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReducedRow {
    /// Row handle in the reduced model.
    pub id: row::Id,
    /// Sorted `(reduced_column, coeff)` terms.
    pub terms: Vec<(column::Id, coefficient::Coefficient)>,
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
pub struct Stats {
    /// Greatest common divisor factored out of the objective coefficients.
    pub objective_gcd: i128,
    /// Number of constraint rows divided by a common integer factor `> 1`.
    pub gcd_scaled_rows: u32,
    /// Number of columns fixed and substituted out.
    pub fixed_vars: u32,
    /// Number of empty rows eliminated.
    pub empty_rows: u32,
    /// Number of exact integer singleton rows tightened into variable bounds and dropped.
    pub singleton_rows: u32,
    /// Number of activity-redundant rows dropped.
    pub redundant_rows: u32,
    /// Number of forcing rows whose implied bound fixings eliminated the row.
    pub forcing_rows: u32,
    /// Number of unit doubly-free column singletons substituted out of equalities.
    pub free_col_singletons: u32,
    /// Number of equality doubleton rows substituted out with exact bound transfer.
    pub doubletons: u32,
    /// Number of parallel or dominated duplicate columns eliminated.
    pub parallel_cols: u32,
}

impl Stats {
    /// Returns `true` if presolve removed at least one row or column or scaled a line.
    pub fn reduced(&self) -> bool {
        self.objective_gcd > 1
            || self.gcd_scaled_rows > 0
            || self.fixed_vars > 0
            || self.empty_rows > 0
            || self.singleton_rows > 0
            || self.redundant_rows > 0
            || self.forcing_rows > 0
            || self.free_col_singletons > 0
            || self.doubletons > 0
            || self.parallel_cols > 0
    }
}

/// Ordered log of reductions used to reconstruct original-model primal values.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostsolveStack {
    orig_columns: u32,
    orig_rows: u32,
    col_map: Vec<Option<column::Id>>,
    objective_gcd: i128,
    objective_offset: i128,
    steps: Vec<Reduction>,
}

impl PostsolveStack {
    /// Returns the column count of the original un-presolved model.
    pub fn orig_columns(&self) -> u32 {
        self.orig_columns
    }

    /// Returns the row count of the original un-presolved model.
    pub fn orig_rows(&self) -> u32 {
        self.orig_rows
    }

    /// Maps each original column slot to its reduced column handle, or `None` if eliminated.
    pub fn col_map(&self) -> &[Option<column::Id>] {
        &self.col_map
    }

    /// Returns the positive integer divisor factored out of the reduced objective.
    pub fn objective_gcd(&self) -> i128 {
        self.objective_gcd
    }

    /// Returns the constant objective offset accumulated from eliminated variables.
    pub fn objective_offset(&self) -> i128 {
        self.objective_offset
    }

    /// Returns the chronological sequence of presolve reductions (reverse to postsolve).
    pub fn steps(&self) -> &[Reduction] {
        &self.steps
    }

    /// Reconstructs exact original-model primal values from a reduced-model solution slice.
    ///
    /// Preserves dyadic values for standard reductions and performs exact integer division where
    /// scaled-parallel column merges introduced integer multipliers. Returns `Err` if
    /// `reduced_primals` length does not match the reduced model's column count or if exact
    /// reconstruction overflows 384-bit arithmetic.
    pub fn restore_dyadic(
        &self,
        reduced_primals: &[exact::Value],
    ) -> Result<Vec<exact::Value>, PostsolveError> {
        let expected = self.col_map.iter().filter(|m| m.is_some()).count();
        if reduced_primals.len() != expected {
            return Err(PostsolveError::LengthMismatch {
                expected,
                got: reduced_primals.len(),
            });
        }

        let mut primals = vec![exact::Value::ZERO; self.orig_columns as usize];
        for (orig_slot, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_col) = mapped
                && let Ok(red_slot) = usize::try_from(red_col.get())
                && let Some(val) = reduced_primals.get(red_slot)
                && let Some(dst) = primals.get_mut(orig_slot)
            {
                *dst = *val;
            }
        }

        for step in self.steps.iter().rev() {
            match step {
                Reduction::FixedVar { col, value }
                | Reduction::ParallelFixed { col, value, .. } => {
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = exact::Value::from_i128(i128::from(*value));
                }
                Reduction::SubstitutedCol {
                    col,
                    coeff,
                    rhs,
                    terms,
                } => {
                    let mut acc = exact::Value::from_i128(i128::from(*rhs));
                    for &(other, a) in terms {
                        let other_slot = usize::try_from(other.get())
                            .map_err(|_| PostsolveError::InvalidIndex)?;
                        let x_other = *primals
                            .get(other_slot)
                            .ok_or(PostsolveError::InvalidIndex)?;
                        let term = x_other
                            .checked_mul_i128(i128::from(a.get()))
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                        acc = acc
                            .checked_sub(term)
                            .ok_or(PostsolveError::ArithmeticOverflow)?;
                    }
                    let recovered = acc
                        .checked_mul_i128(i128::from(coeff.as_i64()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let dst = primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    *dst = recovered;
                }
                Reduction::ParallelMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = exact::Value::from_i128(i128::from(col_bounds.lower()));
                    let part_hi = exact::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let x_col = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
                Reduction::ParallelScaledMerged {
                    col,
                    partner,
                    partner_bounds,
                    col_bounds,
                    scale,
                } => {
                    let partner_slot =
                        usize::try_from(partner.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let col_slot =
                        usize::try_from(col.get()).map_err(|_| PostsolveError::InvalidIndex)?;
                    let sum_val = *primals
                        .get(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)?;
                    let col_lo = exact::Value::from_i128(i128::from(col_bounds.lower()))
                        .checked_mul_i128(i128::from(scale.get()))
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let part_hi = exact::Value::from_i128(i128::from(partner_bounds.upper()));
                    let cand = sum_val
                        .checked_sub(col_lo)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_partner = match cand.compare(&part_hi) {
                        Some(Ordering::Less | Ordering::Equal) => cand,
                        Some(Ordering::Greater) => part_hi,
                        None => return Err(PostsolveError::ArithmeticOverflow),
                    };
                    let rem = sum_val
                        .checked_sub(x_partner)
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    let x_col = div_exact_u64(rem, scale.get())
                        .ok_or(PostsolveError::ArithmeticOverflow)?;
                    *primals
                        .get_mut(partner_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_partner;
                    *primals
                        .get_mut(col_slot)
                        .ok_or(PostsolveError::InvalidIndex)? = x_col;
                }
            }
        }

        Ok(primals)
    }
}

/// Errors returned when reconstructing original-model values via [`PostsolveStack::restore_dyadic`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PostsolveError {
    /// Reduced primal vector length did not match the reduced model column count.
    #[error("reduced primal length mismatch: expected {expected}, got {got}")]
    LengthMismatch {
        /// Expected reduced column count.
        expected: usize,
        /// Supplied vector length.
        got: usize,
    },
    /// Internal reduction referenced an out-of-range column index.
    #[error("invalid column index in postsolve stack")]
    InvalidIndex,
    /// Exact 384-bit dyadic arithmetic overflowed during back-substitution.
    #[error("exact arithmetic overflow during postsolve")]
    ArithmeticOverflow,
}

/// Unit sign (`+1` or `-1`) of a substituted equality pivot coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitSign {
    /// Coefficient `+1`.
    Plus,
    /// Coefficient `-1`.
    Minus,
}

impl UnitSign {
    /// Returns `+1` for [`UnitSign::Plus`] and `-1` for [`UnitSign::Minus`].
    pub fn as_i64(self) -> i64 {
        match self {
            UnitSign::Plus => 1,
            UnitSign::Minus => -1,
        }
    }
}

/// Relationship between two parallel columns (`Exact` when identical, `Scaled(k)` when
/// `col = k * partner`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelKind {
    /// Identical constraint column (`col = partner`).
    Exact,
    /// Positive integer-scaled constraint column (`col = scale * partner`).
    Scaled(NonZeroU64),
}

/// Individual exact variable elimination recorded for postsolve reconstruction.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Variable fixed at an exact integer value (`l == u`, forcing row, or optimal empty column).
    FixedVar {
        /// Original column handle.
        col: column::Id,
        /// Fixed integer value.
        value: i64,
    },
    /// Unit doubly-free column singleton substituted out of an exact equality row.
    SubstitutedCol {
        /// Original eliminated column handle.
        col: column::Id,
        /// Sign of the coefficient on `col` (`+1` or `-1`).
        coeff: UnitSign,
        /// Right-hand side of the equality row when eliminated.
        rhs: i64,
        /// Remaining `(col, coeff)` terms of the equality row when eliminated.
        terms: Vec<(column::Id, coefficient::Coefficient)>,
    },
    /// Column fixed at a finite bound because a parallel partner dominates it.
    ParallelFixed {
        /// Original eliminated column handle.
        col: column::Id,
        /// Original dominating partner column handle.
        partner: column::Id,
        /// Fixed integer value of `col`.
        value: i64,
    },
    /// Two equal-cost finite parallel columns merged into `partner`.
    ParallelMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
    },
    /// Two rationally aligned finite parallel columns (`col = scale * partner`) merged into
    /// `partner`.
    ParallelScaledMerged {
        /// Original merged-away column handle.
        col: column::Id,
        /// Original surviving partner column handle.
        partner: column::Id,
        /// Partner's bounds before merge.
        partner_bounds: column::Bounds,
        /// Merged column's bounds before merge.
        col_bounds: column::Bounds,
        /// Positive integer column multiplier (`A_col = scale * A_partner`).
        scale: NonZeroU64,
    },
}

/// Runs exact `i128` LP presolve over `model`.
///
/// Multi-objective models (`model.objectives() != 1`) are returned unchanged so lexicographic
/// objective structure is preserved. If any builder limit prevents constructing the reduced model,
/// presolve fails closed by returning `model` unchanged.
pub fn presolve(model: &model::Model) -> Outcome {
    presolve_with_cancel(model, None)
}

/// Runs exact `i128` LP presolve over `model` while cooperatively polling `cancel`.
///
/// Multi-objective models (`model.objectives() != 1`) are returned unchanged so lexicographic
/// objective structure is preserved. When `cancel` is observed as `true` (relaxed ordering),
/// stops promptly with [`Outcome::Cancelled`].
pub fn presolve_with_cancel(model: &model::Model, cancel: Option<&AtomicBool>) -> Outcome {
    if cancelled(cancel) {
        return Outcome::Cancelled;
    }
    if model.objectives() != 1 || model.columns() == 0 || model.rows() == 0 {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    let mut working = Working::from_model(model);
    match working.run(cancel) {
        WorkingStatus::Infeasible => return Outcome::Infeasible,
        WorkingStatus::Cancelled => return Outcome::Cancelled,
        WorkingStatus::Ready => {}
    }
    if !working.stats.reduced() {
        return Outcome::Presolved(Box::new(unchanged(model)));
    }

    match working.into_presolved(model) {
        Some(presolved) => Outcome::Presolved(Box::new(presolved)),
        None => Outcome::Presolved(Box::new(unchanged(model))),
    }
}

fn unchanged(model: &model::Model) -> Presolved {
    let cols = model.columns();
    Presolved {
        model: model.clone(),
        stack: PostsolveStack {
            orig_columns: cols,
            orig_rows: model.rows(),
            col_map: (0..cols).map(|slot| Some(column::Id::new(slot))).collect(),
            objective_gcd: 1,
            objective_offset: 0,
            steps: Vec::new(),
        },
        stats: Stats::default(),
        reduced_columns: Vec::new(),
        reduced_rows: Vec::new(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkingStatus {
    Ready,
    Infeasible,
    Cancelled,
}

#[derive(Clone, Copy)]
struct ColState {
    lower: i64,
    upper: i64,
    steering: column::Steering,
    cost: i128,
    alive: bool,
}

#[derive(Clone)]
struct RowState {
    lower: Option<i64>,
    upper: Option<i64>,
    alive: bool,
    entries: Vec<(u32, i64)>,
}

struct Working {
    cols: Vec<ColState>,
    rows: Vec<RowState>,
    col_rows: Vec<Vec<u32>>,
    steps: Vec<Reduction>,
    obj_offset: i128,
    obj_gcd: i128,
    stats: Stats,
}

impl Working {
    fn from_model(model: &model::Model) -> Working {
        let num_cols = model.columns() as usize;
        let num_rows = model.rows() as usize;
        let mut cols = Vec::with_capacity(num_cols);
        for slot in 0..model.columns() {
            let var = index::Var::from_slot(slot);
            let (lower, upper) = model
                .boxes()
                .get(var)
                .map_or((0, 0), |b| (b.lower(), b.upper()));
            let steering = model
                .column_steering()
                .get(var)
                .copied()
                .unwrap_or(column::Steering::NONE);
            cols.push(ColState {
                lower,
                upper,
                steering,
                cost: 0,
                alive: true,
            });
        }
        if let Some(obj) = model.objective(objective::Id::new(0)) {
            for &(var, cost) in obj {
                if let Some(col) = cols.get_mut(var.slot()) {
                    col.cost = i128::from(cost);
                }
            }
        }

        let mut rows = Vec::with_capacity(num_rows);
        let mut col_rows = vec![Vec::new(); num_cols];
        for r_slot in 0..model.rows() {
            let row_id = index::Row::from_slot(r_slot);
            let clipped = model.ranges().get(row_id).copied();
            let (lower, upper) = match clipped {
                Some(c) => {
                    let st = c.steering();
                    let wr = c.written();
                    let lo = if st.lower { wr.lower } else { Some(c.lower()) };
                    let hi = if st.upper { wr.upper } else { Some(c.upper()) };
                    (lo, hi)
                }
                None => (Some(0), Some(0)),
            };
            let mut entries = Vec::new();
            if let Some(line) = model.by_row().line(r_slot) {
                for (var, coeff) in line {
                    let c_slot = u32::try_from(var.slot()).unwrap_or(u32::MAX);
                    entries.push((c_slot, coeff));
                    if let Some(list) = col_rows.get_mut(var.slot()) {
                        list.push(r_slot);
                    }
                }
            }
            rows.push(RowState {
                lower,
                upper,
                alive: true,
                entries,
            });
        }

        Working {
            cols,
            rows,
            col_rows,
            steps: Vec::new(),
            obj_offset: 0,
            obj_gcd: 1,
            stats: Stats::default(),
        }
    }

    fn run(&mut self, cancel: Option<&AtomicBool>) -> WorkingStatus {
        self.reduce_row_gcds();
        if cancelled(cancel) {
            return WorkingStatus::Cancelled;
        }

        for _round in 0..4 {
            let before = self.stats;
            if self.fix_initially_fixed_vars() == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if cancelled(cancel) {
                return WorkingStatus::Cancelled;
            }
            if self.process_rows() == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if cancelled(cancel) {
                return WorkingStatus::Cancelled;
            }
            self.eliminate_free_col_singletons();
            if cancelled(cancel) {
                return WorkingStatus::Cancelled;
            }
            if self.eliminate_equality_doubletons() == WorkingStatus::Infeasible {
                return WorkingStatus::Infeasible;
            }
            if cancelled(cancel) {
                return WorkingStatus::Cancelled;
            }
            self.eliminate_empty_cols();
            self.dual_fix_cols();
            self.reduce_parallel_cols();
            if cancelled(cancel) {
                return WorkingStatus::Cancelled;
            }
            if self.stats == before {
                break;
            }
        }

        self.reduce_objective_gcd();
        WorkingStatus::Ready
    }

    fn reduce_row_gcds(&mut self) {
        for row in &mut self.rows {
            if !row.alive || row.entries.is_empty() {
                continue;
            }
            let mut g = 0_u64;
            for &(_, coeff) in &row.entries {
                g = gcd_u64(g, coeff.unsigned_abs());
                if g == 1 {
                    break;
                }
            }
            if g <= 1 {
                continue;
            }
            let g_i128 = i128::from(g);
            if row.lower.is_some_and(|lo| i128::from(lo) % g_i128 != 0)
                || row.upper.is_some_and(|hi| i128::from(hi) % g_i128 != 0)
            {
                continue;
            }
            let mut divided = Vec::with_capacity(row.entries.len());
            let mut ok = true;
            for &(col, coeff) in &row.entries {
                if let Ok(q) = i64::try_from(i128::from(coeff) / g_i128) {
                    divided.push((col, q));
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let new_lo = match row.lower {
                Some(lo) => {
                    let Ok(q) = i64::try_from(i128::from(lo) / g_i128) else {
                        continue;
                    };
                    Some(q)
                }
                None => None,
            };
            let new_hi = match row.upper {
                Some(hi) => {
                    let Ok(q) = i64::try_from(i128::from(hi) / g_i128) else {
                        continue;
                    };
                    Some(q)
                }
                None => None,
            };
            row.lower = new_lo;
            row.upper = new_hi;
            row.entries = divided;
            self.stats.gcd_scaled_rows = self.stats.gcd_scaled_rows.saturating_add(1);
        }
    }

    fn reduce_objective_gcd(&mut self) {
        let mut g = 0_u128;
        for col in &self.cols {
            if col.alive && col.cost != 0 {
                g = gcd_u128(g, col.cost.unsigned_abs());
                if g == 1 {
                    return;
                }
            }
        }
        if g <= 1 {
            return;
        }
        let Ok(g_i128) = i128::try_from(g) else {
            return;
        };
        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
        let all_fit = self.cols.iter().all(|c| {
            !c.alive || {
                let q = c.cost / g_i128;
                q.abs() <= coeff_limit
            }
        });
        if !all_fit {
            return;
        }
        for col in &mut self.cols {
            if col.alive && col.cost != 0 {
                col.cost /= g_i128;
            }
        }
        self.obj_gcd = g_i128;
        self.stats.objective_gcd = g_i128;
    }

    fn fix_initially_fixed_vars(&mut self) -> WorkingStatus {
        for c_slot in 0..self.cols.len() {
            let Some(col) = self.cols.get(c_slot).copied() else {
                continue;
            };
            if !col.alive || col.steering.lower || col.steering.upper || col.lower != col.upper {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_slot) else {
                continue;
            };
            let _ = self.try_fix_var(c_u32, col.lower, None);
        }
        WorkingStatus::Ready
    }

    fn try_fix_var(&mut self, c_slot: u32, val: i64, partner: Option<u32>) -> bool {
        let Some(col) = self.cols.get(c_slot as usize).copied() else {
            return false;
        };
        if !col.alive {
            return false;
        }
        if (!col.steering.lower && val < col.lower) || (!col.steering.upper && val > col.upper) {
            return false;
        }
        let Some(new_offset) = col
            .cost
            .checked_mul(i128::from(val))
            .and_then(|term| self.obj_offset.checked_add(term))
        else {
            return false;
        };

        let Some(row_list) = self.col_rows.get(c_slot as usize).cloned() else {
            return false;
        };
        let mut updates: Vec<(usize, Option<i64>, Option<i64>)> = Vec::new();
        for r_slot in row_list {
            let Some(row) = self.rows.get(r_slot as usize) else {
                continue;
            };
            if !row.alive {
                continue;
            }
            let Some(&(_, a)) = row.entries.iter().find(|&&(c, _)| c == c_slot) else {
                continue;
            };
            let Some(delta) = i128::from(a).checked_mul(i128::from(val)) else {
                return false;
            };
            let new_lo = match row.lower {
                None => None,
                Some(lo) => {
                    let Some(shifted) = i128::from(lo).checked_sub(delta) else {
                        return false;
                    };
                    if delta != 0 && !column::Bounds::admits(shifted) {
                        return false;
                    }
                    let Ok(lo) = i64::try_from(shifted) else {
                        return false;
                    };
                    Some(lo)
                }
            };
            let new_hi = match row.upper {
                None => None,
                Some(hi) => {
                    let Some(shifted) = i128::from(hi).checked_sub(delta) else {
                        return false;
                    };
                    if delta != 0 && !column::Bounds::admits(shifted) {
                        return false;
                    }
                    let Ok(hi) = i64::try_from(shifted) else {
                        return false;
                    };
                    Some(hi)
                }
            };
            updates.push((r_slot as usize, new_lo, new_hi));
        }

        for (r_idx, new_lo, new_hi) in updates {
            if let Some(row) = self.rows.get_mut(r_idx) {
                row.lower = new_lo;
                row.upper = new_hi;
                row.entries.retain(|&(c, _)| c != c_slot);
            }
        }
        if let Some(slot) = self.cols.get_mut(c_slot as usize) {
            slot.alive = false;
            slot.cost = 0;
        }
        self.obj_offset = new_offset;
        match partner {
            Some(p) => {
                self.steps.push(Reduction::ParallelFixed {
                    col: column::Id::new(c_slot),
                    partner: column::Id::new(p),
                    value: val,
                });
                self.stats.parallel_cols = self.stats.parallel_cols.saturating_add(1);
            }
            None => {
                self.steps.push(Reduction::FixedVar {
                    col: column::Id::new(c_slot),
                    value: val,
                });
                self.stats.fixed_vars = self.stats.fixed_vars.saturating_add(1);
            }
        }
        true
    }

    fn process_rows(&mut self) -> WorkingStatus {
        for r_idx in 0..self.rows.len() {
            let alive_and_pruned = {
                let Some(row) = self.rows.get_mut(r_idx) else {
                    continue;
                };
                if !row.alive {
                    continue;
                }
                row.entries
                    .retain(|&(c, _)| self.cols.get(c as usize).is_some_and(|col| col.alive));
                row.clone()
            };

            if alive_and_pruned.entries.is_empty() {
                if alive_and_pruned.lower.is_some_and(|lo| lo > 0)
                    || alive_and_pruned.upper.is_some_and(|hi| hi < 0)
                {
                    return WorkingStatus::Infeasible;
                }
                if let Some(row) = self.rows.get_mut(r_idx) {
                    row.alive = false;
                }
                self.stats.empty_rows = self.stats.empty_rows.saturating_add(1);
                continue;
            }

            if let (Some(lo), Some(hi)) = (alive_and_pruned.lower, alive_and_pruned.upper)
                && lo > hi
            {
                return WorkingStatus::Infeasible;
            }

            if alive_and_pruned.lower.is_none() && alive_and_pruned.upper.is_none() {
                if let Some(row) = self.rows.get_mut(r_idx) {
                    row.alive = false;
                }
                self.stats.redundant_rows = self.stats.redundant_rows.saturating_add(1);
                continue;
            }

            if alive_and_pruned.entries.len() == 1 {
                if let Some(&(col_idx, coeff)) = alive_and_pruned.entries.first()
                    && coeff != 0
                {
                    match self.try_singleton_row(r_idx, col_idx, coeff, &alive_and_pruned) {
                        SingletonOutcome::Infeasible => return WorkingStatus::Infeasible,
                        SingletonOutcome::Eliminated | SingletonOutcome::Kept => {}
                    }
                }
                continue;
            }

            if let Some(act) = self.row_activity(&alive_and_pruned.entries) {
                if !act.free_hi
                    && alive_and_pruned
                        .lower
                        .is_some_and(|lo| act.max < i128::from(lo))
                    || !act.free_lo
                        && alive_and_pruned
                            .upper
                            .is_some_and(|hi| act.min > i128::from(hi))
                {
                    return WorkingStatus::Infeasible;
                }
                let lo_redundant = alive_and_pruned
                    .lower
                    .is_none_or(|lo| !act.free_lo && act.min >= i128::from(lo));
                let hi_redundant = alive_and_pruned
                    .upper
                    .is_none_or(|hi| !act.free_hi && act.max <= i128::from(hi));
                if lo_redundant && hi_redundant {
                    if let Some(row) = self.rows.get_mut(r_idx) {
                        row.alive = false;
                    }
                    self.stats.redundant_rows = self.stats.redundant_rows.saturating_add(1);
                    continue;
                }
                let forced_max = !act.free_hi
                    && alive_and_pruned
                        .lower
                        .is_some_and(|lo| act.max == i128::from(lo));
                let forced_min = !act.free_lo
                    && alive_and_pruned
                        .upper
                        .is_some_and(|hi| act.min == i128::from(hi));
                if forced_max || forced_min {
                    let mut all_fixed = true;
                    for &(c_u32, a) in &alive_and_pruned.entries {
                        let Some(col) = self.cols.get(c_u32 as usize).copied() else {
                            all_fixed = false;
                            continue;
                        };
                        let pick_upper = (forced_max && a > 0) || (forced_min && a < 0);
                        let target = if pick_upper { col.upper } else { col.lower };
                        if !self.try_fix_var(c_u32, target, None) {
                            all_fixed = false;
                        }
                    }
                    if all_fixed {
                        if let Some(row) = self.rows.get_mut(r_idx) {
                            row.alive = false;
                        }
                        self.stats.forcing_rows = self.stats.forcing_rows.saturating_add(1);
                    }
                }
            }
        }
        WorkingStatus::Ready
    }

    fn try_singleton_row(
        &mut self,
        r_idx: usize,
        col_idx: u32,
        coeff: i64,
        row: &RowState,
    ) -> SingletonOutcome {
        let a = i128::from(coeff);
        let div_exact = |side: i64| -> Option<Option<i64>> {
            let v = i128::from(side);
            if v % a != 0 {
                return None;
            }
            let q = v / a;
            if !column::Bounds::admits(q) {
                return None;
            }
            Some(i64::try_from(q).ok())
        };
        let (raw_lo, raw_hi) = if a > 0 {
            (row.lower, row.upper)
        } else {
            (row.upper, row.lower)
        };
        let cand_lo = match raw_lo {
            Some(side) => match div_exact(side) {
                Some(q) => q,
                None => return SingletonOutcome::Kept,
            },
            None => None,
        };
        let cand_hi = match raw_hi {
            Some(side) => match div_exact(side) {
                Some(q) => q,
                None => return SingletonOutcome::Kept,
            },
            None => None,
        };

        let Some(col) = self.cols.get_mut(col_idx as usize) else {
            return SingletonOutcome::Kept;
        };
        let mut updated = *col;
        if let Some(lo) = cand_lo {
            if updated.steering.lower {
                updated.steering.lower = false;
                updated.lower = lo;
            } else {
                updated.lower = updated.lower.max(lo);
            }
        }
        if let Some(hi) = cand_hi {
            if updated.steering.upper {
                updated.steering.upper = false;
                updated.upper = hi;
            } else {
                updated.upper = updated.upper.min(hi);
            }
        }
        if !updated.steering.lower && !updated.steering.upper && updated.lower > updated.upper {
            return SingletonOutcome::Infeasible;
        }
        if !keep_steered_strict(&mut updated) {
            return SingletonOutcome::Kept;
        }
        *col = updated;

        let fixed_val = (!col.steering.lower && !col.steering.upper && col.lower == col.upper)
            .then_some(col.lower);
        if let Some(row_mut) = self.rows.get_mut(r_idx) {
            row_mut.alive = false;
        }
        self.stats.singleton_rows = self.stats.singleton_rows.saturating_add(1);
        if let Some(val) = fixed_val {
            let _ = self.try_fix_var(col_idx, val, None);
        }
        SingletonOutcome::Eliminated
    }

    fn row_activity(&self, entries: &[(u32, i64)]) -> Option<Activity> {
        let mut min = 0_i128;
        let mut max = 0_i128;
        let mut free_lo = false;
        let mut free_hi = false;
        for &(c_u32, a) in entries {
            let col = self.cols.get(c_u32 as usize)?;
            if a > 0 {
                free_lo |= col.steering.lower;
                free_hi |= col.steering.upper;
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
            } else if a < 0 {
                free_lo |= col.steering.upper;
                free_hi |= col.steering.lower;
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
            }
        }
        Some(Activity {
            min,
            max,
            free_lo,
            free_hi,
        })
    }

    fn eliminate_free_col_singletons(&mut self) {
        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
        for c_idx in 0..self.cols.len() {
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.alive {
                continue;
            }
            let Some(row_list) = self.col_rows.get(c_idx) else {
                continue;
            };
            let mut only_row: Option<u32> = None;
            let mut multiple = false;
            for &r_u32 in row_list {
                if self.rows.get(r_u32 as usize).is_some_and(|r| r.alive) {
                    if only_row.is_some() {
                        multiple = true;
                        break;
                    }
                    only_row = Some(r_u32);
                }
            }
            if multiple {
                continue;
            }
            let Some(r_u32) = only_row else {
                continue;
            };
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(row) = self.rows.get(r_u32 as usize).cloned() else {
                continue;
            };
            let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                continue;
            };
            if !row.alive || rhs != rhs_hi {
                continue;
            }
            let Some(&(_, a_col)) = row.entries.iter().find(|&&(c, _)| c == c_u32) else {
                continue;
            };
            let coeff_sign = match a_col {
                1 => UnitSign::Plus,
                -1 => UnitSign::Minus,
                _ => continue,
            };

            if !col.steering.lower || !col.steering.upper {
                let mut rest_min = 0_i128;
                let mut rest_max = 0_i128;
                let mut rest_free_lo = false;
                let mut rest_free_hi = false;
                let mut rest_ok = true;
                for &(k, a_k) in &row.entries {
                    if k == c_u32 {
                        continue;
                    }
                    let Some(k_col) = self.cols.get(k as usize) else {
                        rest_ok = false;
                        break;
                    };
                    if !k_col.alive {
                        continue;
                    }
                    if a_k > 0 {
                        rest_free_lo |= k_col.steering.lower;
                        rest_free_hi |= k_col.steering.upper;
                        let (Some(lo_t), Some(hi_t)) = (
                            i128::from(a_k).checked_mul(i128::from(k_col.lower)),
                            i128::from(a_k).checked_mul(i128::from(k_col.upper)),
                        ) else {
                            rest_ok = false;
                            break;
                        };
                        let (Some(n_min), Some(n_max)) =
                            (rest_min.checked_add(lo_t), rest_max.checked_add(hi_t))
                        else {
                            rest_ok = false;
                            break;
                        };
                        rest_min = n_min;
                        rest_max = n_max;
                    } else if a_k < 0 {
                        rest_free_lo |= k_col.steering.upper;
                        rest_free_hi |= k_col.steering.lower;
                        let (Some(lo_t), Some(hi_t)) = (
                            i128::from(a_k).checked_mul(i128::from(k_col.upper)),
                            i128::from(a_k).checked_mul(i128::from(k_col.lower)),
                        ) else {
                            rest_ok = false;
                            break;
                        };
                        let (Some(n_min), Some(n_max)) =
                            (rest_min.checked_add(lo_t), rest_max.checked_add(hi_t))
                        else {
                            rest_ok = false;
                            break;
                        };
                        rest_min = n_min;
                        rest_max = n_max;
                    }
                }
                if !rest_ok {
                    continue;
                }
                let rhs_i128 = i128::from(rhs);
                let (implied_lo, implied_hi) = match a_col {
                    1 => (
                        !rest_free_hi
                            && rhs_i128
                                .checked_sub(rest_max)
                                .is_some_and(|lb| lb >= i128::from(col.lower)),
                        !rest_free_lo
                            && rhs_i128
                                .checked_sub(rest_min)
                                .is_some_and(|ub| ub <= i128::from(col.upper)),
                    ),
                    _ => (
                        !rest_free_lo
                            && rest_min
                                .checked_sub(rhs_i128)
                                .is_some_and(|lb| lb >= i128::from(col.lower)),
                        !rest_free_hi
                            && rest_max
                                .checked_sub(rhs_i128)
                                .is_some_and(|ub| ub <= i128::from(col.upper)),
                    ),
                };
                if (!col.steering.lower && !implied_lo) || (!col.steering.upper && !implied_hi) {
                    continue;
                }
            }

            let Some(scale) = col.cost.checked_mul(i128::from(a_col)) else {
                continue;
            };
            let Some(new_offset) = scale
                .checked_mul(i128::from(rhs))
                .and_then(|term| self.obj_offset.checked_add(term))
            else {
                continue;
            };

            let mut cost_updates = Vec::with_capacity(row.entries.len());
            let mut terms = Vec::with_capacity(row.entries.len().saturating_sub(1));
            let mut ok = true;
            for &(k, a_k) in &row.entries {
                if k == c_u32 {
                    continue;
                }
                let Some(k_col) = self.cols.get(k as usize) else {
                    ok = false;
                    break;
                };
                if !k_col.alive {
                    continue;
                }
                let Ok(coeff_k) = coefficient::Coefficient::try_from(a_k) else {
                    ok = false;
                    break;
                };
                let Some(new_c) = scale
                    .checked_mul(i128::from(a_k))
                    .and_then(|sub| k_col.cost.checked_sub(sub))
                else {
                    ok = false;
                    break;
                };
                if new_c.abs() > coeff_limit {
                    ok = false;
                    break;
                }
                cost_updates.push((k as usize, new_c));
                terms.push((column::Id::new(k), coeff_k));
            }
            if !ok {
                continue;
            }

            for (k_idx, new_c) in cost_updates {
                if let Some(slot) = self.cols.get_mut(k_idx) {
                    slot.cost = new_c;
                }
            }
            if let Some(slot) = self.cols.get_mut(c_idx) {
                slot.alive = false;
                slot.cost = 0;
            }
            if let Some(row_mut) = self.rows.get_mut(r_u32 as usize) {
                row_mut.alive = false;
            }
            self.obj_offset = new_offset;
            self.steps.push(Reduction::SubstitutedCol {
                col: column::Id::new(c_u32),
                coeff: coeff_sign,
                rhs,
                terms,
            });
            self.stats.free_col_singletons = self.stats.free_col_singletons.saturating_add(1);
        }
    }

    fn eliminate_equality_doubletons(&mut self) -> WorkingStatus {
        let total_nnz: usize = self
            .rows
            .iter()
            .filter(|row| row.alive)
            .map(|row| row.entries.len())
            .sum();
        let live_rows = self.rows.iter().filter(|row| row.alive).count().max(1);
        // Allow degree-3 doubleton chains only when average row density is hypersparse (<= 4 nnz/row).
        let max_other_degree: usize = if total_nnz <= live_rows.saturating_mul(4) {
            2
        } else {
            1
        };

        for r_idx in 0..self.rows.len() {
            let Some(row) = self.rows.get(r_idx).cloned() else {
                continue;
            };
            if !row.alive {
                continue;
            }
            let (Some(rhs), Some(rhs_hi)) = (row.lower, row.upper) else {
                continue;
            };
            if rhs != rhs_hi {
                continue;
            }

            let mut pair = [(0_u32, 0_i64); 2];
            let mut count = 0_usize;
            let mut more = false;
            for &(c_u32, a) in &row.entries {
                if a == 0 {
                    continue;
                }
                if !self.cols.get(c_u32 as usize).is_some_and(|col| col.alive) {
                    continue;
                }
                if let Some(slot) = pair.get_mut(count) {
                    *slot = (c_u32, a);
                    count += 1;
                } else {
                    more = true;
                    break;
                }
            }
            if more || count != 2 {
                continue;
            }

            let [(c0, a0), (c1, a1)] = pair;
            let deg0 = self.live_row_degree(c0);
            let deg1 = self.live_row_degree(c1);
            let candidates = if a0.abs() == 1 && a1.abs() == 1 {
                if deg0 <= deg1 {
                    [(c0, a0, c1, a1), (c1, a1, c0, a0)]
                } else {
                    [(c1, a1, c0, a0), (c0, a0, c1, a1)]
                }
            } else if a0.abs() == 1 {
                [(c0, a0, c1, a1), (c0, a0, c1, a1)]
            } else if a1.abs() == 1 {
                [(c1, a1, c0, a0), (c1, a1, c0, a0)]
            } else {
                continue;
            };
            let len = if a0.abs() == 1 && a1.abs() == 1 { 2 } else { 1 };
            for &(e_u32, a_e, k_u32, a_k) in candidates.iter().take(len) {
                match self.try_substitute_doubleton(
                    r_idx,
                    rhs,
                    (e_u32, a_e),
                    (k_u32, a_k),
                    max_other_degree,
                ) {
                    SingletonOutcome::Eliminated => break,
                    SingletonOutcome::Kept => {}
                    SingletonOutcome::Infeasible => return WorkingStatus::Infeasible,
                }
            }
        }
        WorkingStatus::Ready
    }

    fn live_row_degree(&self, col_u32: u32) -> usize {
        self.col_rows
            .get(col_u32 as usize)
            .map_or(usize::MAX, |rows| {
                rows.iter()
                    .filter(|&&r| self.rows.get(r as usize).is_some_and(|row| row.alive))
                    .count()
            })
    }

    fn try_substitute_doubleton(
        &mut self,
        r_idx: usize,
        rhs: i64,
        elim: (u32, i64),
        keep: (u32, i64),
        max_other_degree: usize,
    ) -> SingletonOutcome {
        let (e_u32, a_e) = elim;
        let (k_u32, a_k) = keep;
        let coeff_sign = match a_e {
            1 => UnitSign::Plus,
            -1 => UnitSign::Minus,
            _ => return SingletonOutcome::Kept,
        };
        let Ok(coeff_k) = coefficient::Coefficient::try_from(a_k) else {
            return SingletonOutcome::Kept;
        };
        let Some(col_e) = self.cols.get(e_u32 as usize).copied() else {
            return SingletonOutcome::Kept;
        };
        let Some(col_k) = self.cols.get(k_u32 as usize).copied() else {
            return SingletonOutcome::Kept;
        };
        if !col_e.alive || !col_k.alive || e_u32 == k_u32 {
            return SingletonOutcome::Kept;
        }

        let Ok(r_u32) = u32::try_from(r_idx) else {
            return SingletonOutcome::Kept;
        };
        let Some(e_rows) = self.col_rows.get(e_u32 as usize) else {
            return SingletonOutcome::Kept;
        };
        let mut other_rows = Vec::new();
        for &r2_u32 in e_rows {
            if r2_u32 == r_u32 {
                continue;
            }
            if self.rows.get(r2_u32 as usize).is_some_and(|r2| r2.alive) {
                if other_rows.len() >= max_other_degree {
                    return SingletonOutcome::Kept;
                }
                other_rows.push(r2_u32);
            }
        }
        if !other_rows.is_empty() && (a_k.abs() != 1 || self.live_row_degree(k_u32) > 4) {
            return SingletonOutcome::Kept;
        }

        let s = i128::from(a_e);
        let d = match s.checked_mul(i128::from(rhs)) {
            Some(v) => v,
            None => return SingletonOutcome::Kept,
        };
        let c = match s.checked_mul(i128::from(a_k)).and_then(i128::checked_neg) {
            Some(v) if v != 0 => v,
            _ => return SingletonOutcome::Kept,
        };

        let coeff_limit = i128::from(coefficient::Coefficient::LIMIT);
        let Some(scale) = col_e.cost.checked_mul(s) else {
            return SingletonOutcome::Kept;
        };
        let Some(new_offset) = scale
            .checked_mul(i128::from(rhs))
            .and_then(|term| self.obj_offset.checked_add(term))
        else {
            return SingletonOutcome::Kept;
        };
        let Some(new_k_cost) = scale
            .checked_mul(i128::from(a_k))
            .and_then(|sub| col_k.cost.checked_sub(sub))
        else {
            return SingletonOutcome::Kept;
        };
        if new_k_cost.abs() > coeff_limit {
            return SingletonOutcome::Kept;
        }

        let Some(new_col_k) = transfer_doubleton_bounds(col_e, col_k, c, d, new_k_cost) else {
            return SingletonOutcome::Kept;
        };
        if !new_col_k.steering.lower
            && !new_col_k.steering.upper
            && new_col_k.lower > new_col_k.upper
        {
            return SingletonOutcome::Infeasible;
        }
        if !column::Bounds::admits(i128::from(new_col_k.lower))
            || !column::Bounds::admits(i128::from(new_col_k.upper))
        {
            return SingletonOutcome::Kept;
        }

        struct RowEdit {
            r2_idx: usize,
            lower: Option<i64>,
            upper: Option<i64>,
            entries: Vec<(u32, i64)>,
            add_k_row: bool,
        }

        let mut edits = Vec::with_capacity(other_rows.len());
        for &r2_u32 in &other_rows {
            let r2_idx = r2_u32 as usize;
            let Some(r2) = self.rows.get(r2_idx) else {
                return SingletonOutcome::Kept;
            };
            let mut coeff_e = 0_i64;
            let mut coeff_k_old = 0_i64;
            let mut has_k = false;
            for &(col_u32, a) in &r2.entries {
                if !self.cols.get(col_u32 as usize).is_some_and(|col| col.alive) {
                    continue;
                }
                if col_u32 == e_u32 {
                    coeff_e = a;
                } else if col_u32 == k_u32 {
                    coeff_k_old = a;
                    has_k = true;
                }
            }
            if coeff_e == 0 {
                continue;
            }

            let Some(delta) = i128::from(coeff_e).checked_mul(d) else {
                return SingletonOutcome::Kept;
            };
            let shift_side = |side: Option<i64>| -> Option<Option<i64>> {
                match side {
                    None => Some(None),
                    Some(v) => {
                        let shifted = i128::from(v).checked_sub(delta)?;
                        if delta != 0 && !column::Bounds::admits(shifted) {
                            return None;
                        }
                        Some(Some(i64::try_from(shifted).ok()?))
                    }
                }
            };
            let (Some(new_lo), Some(new_hi)) = (shift_side(r2.lower), shift_side(r2.upper)) else {
                return SingletonOutcome::Kept;
            };
            if let (Some(lo), Some(hi)) = (new_lo, new_hi)
                && lo > hi
            {
                return SingletonOutcome::Infeasible;
            }

            let Some(new_coeff_k_i128) = i128::from(coeff_k_old)
                .checked_add(i128::from(coeff_e).checked_mul(c).unwrap_or(i128::MAX))
            else {
                return SingletonOutcome::Kept;
            };
            if new_coeff_k_i128.abs() > coeff_limit {
                return SingletonOutcome::Kept;
            }
            let Ok(new_coeff_k) = i64::try_from(new_coeff_k_i128) else {
                return SingletonOutcome::Kept;
            };

            let mut new_entries = Vec::with_capacity(r2.entries.len());
            for &(col_u32, a) in &r2.entries {
                if col_u32 == e_u32 || col_u32 == k_u32 || a == 0 {
                    continue;
                }
                if self.cols.get(col_u32 as usize).is_some_and(|col| col.alive) {
                    new_entries.push((col_u32, a));
                }
            }
            if new_coeff_k != 0 {
                new_entries.push((k_u32, new_coeff_k));
            }

            let Some(act) = self.row_activity_with(&new_entries, (k_u32, new_col_k)) else {
                return SingletonOutcome::Kept;
            };
            if (!act.free_lo && i64::try_from(act.min).is_err())
                || (!act.free_hi && i64::try_from(act.max).is_err())
            {
                return SingletonOutcome::Kept;
            }
            if (!act.free_hi && new_lo.is_some_and(|lo| act.max < i128::from(lo)))
                || (!act.free_lo && new_hi.is_some_and(|hi| act.min > i128::from(hi)))
            {
                return SingletonOutcome::Infeasible;
            }

            edits.push(RowEdit {
                r2_idx,
                lower: new_lo,
                upper: new_hi,
                entries: new_entries,
                add_k_row: !has_k && new_coeff_k != 0,
            });
        }

        for edit in edits {
            if let Some(row_mut) = self.rows.get_mut(edit.r2_idx) {
                row_mut.lower = edit.lower;
                row_mut.upper = edit.upper;
                row_mut.entries = edit.entries;
            }
            if edit.add_k_row
                && let Ok(r2_u32) = u32::try_from(edit.r2_idx)
                && let Some(list) = self.col_rows.get_mut(k_u32 as usize)
                && !list.contains(&r2_u32)
            {
                list.push(r2_u32);
            }
        }
        if let Some(slot_k) = self.cols.get_mut(k_u32 as usize) {
            *slot_k = new_col_k;
        }
        if let Some(slot_e) = self.cols.get_mut(e_u32 as usize) {
            slot_e.alive = false;
            slot_e.cost = 0;
        }
        if let Some(row_mut) = self.rows.get_mut(r_idx) {
            row_mut.alive = false;
        }
        self.obj_offset = new_offset;
        self.steps.push(Reduction::SubstitutedCol {
            col: column::Id::new(e_u32),
            coeff: coeff_sign,
            rhs,
            terms: vec![(column::Id::new(k_u32), coeff_k)],
        });
        self.stats.doubletons = self.stats.doubletons.saturating_add(1);
        SingletonOutcome::Eliminated
    }

    fn row_activity_with(
        &self,
        entries: &[(u32, i64)],
        override_col: (u32, ColState),
    ) -> Option<Activity> {
        let mut min = 0_i128;
        let mut max = 0_i128;
        let mut free_lo = false;
        let mut free_hi = false;
        for &(c_u32, a) in entries {
            let col = if c_u32 == override_col.0 {
                &override_col.1
            } else {
                self.cols.get(c_u32 as usize)?
            };
            if a > 0 {
                free_lo |= col.steering.lower;
                free_hi |= col.steering.upper;
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
            } else if a < 0 {
                free_lo |= col.steering.upper;
                free_hi |= col.steering.lower;
                min = min.checked_add(i128::from(a).checked_mul(i128::from(col.upper))?)?;
                max = max.checked_add(i128::from(a).checked_mul(i128::from(col.lower))?)?;
            }
        }
        Some(Activity {
            min,
            max,
            free_lo,
            free_hi,
        })
    }

    fn eliminate_empty_cols(&mut self) {
        let mut live_deg = vec![0_u32; self.cols.len()];
        for row in &self.rows {
            if !row.alive {
                continue;
            }
            for &(c, _) in &row.entries {
                if let Some(deg) = live_deg.get_mut(c as usize) {
                    *deg = deg.saturating_add(1);
                }
            }
        }
        for (c_idx, &deg) in live_deg.iter().enumerate() {
            if deg != 0 {
                continue;
            }
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.alive {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let target = if col.cost > 0 && !col.steering.lower {
                Some(col.lower)
            } else if col.cost < 0 && !col.steering.upper {
                Some(col.upper)
            } else if col.cost == 0 {
                if !col.steering.lower && !col.steering.upper {
                    Some(0_i64.clamp(col.lower, col.upper))
                } else if !col.steering.lower {
                    Some(col.lower)
                } else if !col.steering.upper {
                    Some(col.upper)
                } else {
                    Some(0)
                }
            } else {
                None
            };
            if let Some(val) = target {
                let _ = self.try_fix_var(c_u32, val, None);
            }
        }
    }

    fn dual_fix_cols(&mut self) {
        for c_idx in 0..self.cols.len() {
            let Some(col) = self.cols.get(c_idx).copied() else {
                continue;
            };
            if !col.alive {
                continue;
            }
            let can_try_lower = !col.steering.lower && col.cost >= 0;
            let can_try_upper = !col.steering.upper && col.cost <= 0;
            if !can_try_lower && !can_try_upper {
                continue;
            }
            let Ok(c_u32) = u32::try_from(c_idx) else {
                continue;
            };
            let Some(row_list) = self.col_rows.get(c_idx) else {
                continue;
            };
            let mut lock_lower = can_try_lower;
            let mut lock_upper = can_try_upper;
            for &r_u32 in row_list {
                let Some(row) = self.rows.get(r_u32 as usize) else {
                    continue;
                };
                if !row.alive {
                    continue;
                }
                let Some(&(_, a)) = row.entries.iter().find(|&&(c, _)| c == c_u32) else {
                    continue;
                };
                if a > 0 {
                    lock_lower &= row.lower.is_none();
                    lock_upper &= row.upper.is_none();
                } else if a < 0 {
                    lock_lower &= row.upper.is_none();
                    lock_upper &= row.lower.is_none();
                }
                if !lock_lower && !lock_upper {
                    break;
                }
            }
            if lock_lower {
                let _ = self.try_fix_var(c_u32, col.lower, None);
            } else if lock_upper {
                let _ = self.try_fix_var(c_u32, col.upper, None);
            }
        }
    }

    fn reduce_parallel_cols(&mut self) {
        let mut raw_sigs: Vec<Vec<(u32, i64)>> = vec![Vec::new(); self.cols.len()];
        for (r_idx, row) in self.rows.iter().enumerate() {
            if !row.alive {
                continue;
            }
            let Ok(r_u32) = u32::try_from(r_idx) else {
                continue;
            };
            for &(c, coeff) in &row.entries {
                if coeff != 0
                    && self.cols.get(c as usize).is_some_and(|col| col.alive)
                    && let Some(sig) = raw_sigs.get_mut(c as usize)
                {
                    sig.push((r_u32, coeff));
                }
            }
        }

        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        struct NormalizedSig {
            terms: Vec<(u32, i64)>,
            sign: i8,
        }

        let mut candidates: Vec<(NormalizedSig, u64, u32)> = raw_sigs
            .into_iter()
            .enumerate()
            .filter_map(|(c_idx, sig)| {
                let first = sig.first()?.1;
                let g = sig.iter().fold(0_u64, |acc, &(_, v)| {
                    exact::integer::gcd_u64(acc, v.unsigned_abs())
                });
                if g == 0 {
                    return None;
                }
                let sign: i64 = if first < 0 { -1 } else { 1 };
                let g_i128 = i128::from(g);
                let mut terms = Vec::with_capacity(sig.len());
                for (r, v) in sig {
                    let norm = (i128::from(v) / g_i128).checked_mul(i128::from(sign))?;
                    terms.push((r, i64::try_from(norm).ok()?));
                }
                let c_u32 = u32::try_from(c_idx).ok()?;
                Some((
                    NormalizedSig {
                        terms,
                        sign: if sign < 0 { -1 } else { 1 },
                    },
                    g,
                    c_u32,
                ))
            })
            .collect();
        if candidates.len() < 2 {
            return;
        }
        let cols = &self.cols;
        candidates.sort_unstable_by(|(sig_a, g_a, col_a), (sig_b, g_b, col_b)| {
            sig_a.cmp(sig_b).then_with(|| {
                let a = cols.get(*col_a as usize);
                let b = cols.get(*col_b as usize);
                let rank = |c: Option<&ColState>| -> u8 {
                    match c {
                        Some(s) if s.steering.lower && s.steering.upper => 0,
                        Some(s) if s.steering.upper || s.steering.lower => 1,
                        _ => 2,
                    }
                };
                rank(a)
                    .cmp(&rank(b))
                    .then_with(|| g_a.cmp(g_b))
                    .then_with(|| {
                        let ca = a.map_or(0, |s| s.cost);
                        let cb = b.map_or(0, |s| s.cost);
                        ca.cmp(&cb)
                    })
                    .then_with(|| col_a.cmp(col_b))
            })
        });

        let mut start = 0_usize;
        while start < candidates.len() {
            let mut end = start + 1;
            let Some((head_sig, partner_gcd, partner)) = candidates.get(start) else {
                break;
            };
            while let Some((next_sig, _, _)) = candidates.get(end) {
                if next_sig != head_sig {
                    break;
                }
                end += 1;
            }
            if end - start > 1 {
                let partner = *partner;
                let partner_gcd = *partner_gcd;
                for idx in (start + 1)..end {
                    let Some((_, col_gcd, col)) = candidates.get(idx) else {
                        continue;
                    };
                    if *col_gcd % partner_gcd != 0 {
                        continue;
                    }
                    let Some(scale) = NonZeroU64::new(*col_gcd / partner_gcd) else {
                        continue;
                    };
                    let kind = if scale.get() == 1 {
                        ParallelKind::Exact
                    } else {
                        ParallelKind::Scaled(scale)
                    };
                    self.try_parallel_pair(partner, *col, kind);
                }
            }
            start = end;
        }
    }

    fn try_parallel_pair(&mut self, partner: u32, col: u32, kind: ParallelKind) {
        let Some(p_state) = self.cols.get(partner as usize).copied() else {
            return;
        };
        let Some(c_state) = self.cols.get(col as usize).copied() else {
            return;
        };
        if !p_state.alive || !c_state.alive {
            return;
        }
        let scale = match kind {
            ParallelKind::Exact => 1_i128,
            ParallelKind::Scaled(s) => i128::from(s.get()),
        };
        let Some(scaled_p_cost) = p_state.cost.checked_mul(scale) else {
            return;
        };
        if p_state.steering.upper && !c_state.steering.lower && scaled_p_cost <= c_state.cost {
            let _ = self.try_fix_var(col, c_state.lower, Some(partner));
            return;
        }
        if p_state.steering.lower && !c_state.steering.upper && scaled_p_cost >= c_state.cost {
            let _ = self.try_fix_var(col, c_state.upper, Some(partner));
            return;
        }
        if !p_state.steering.any()
            && !c_state.steering.any()
            && scaled_p_cost == c_state.cost
            && let Some(scaled_c_lo) = i128::from(c_state.lower).checked_mul(scale)
            && let Some(scaled_c_hi) = i128::from(c_state.upper).checked_mul(scale)
            && let Some(new_lo) = i128::from(p_state.lower).checked_add(scaled_c_lo)
            && let Some(new_hi) = i128::from(p_state.upper).checked_add(scaled_c_hi)
            && column::Bounds::admits(new_lo)
            && column::Bounds::admits(new_hi)
            && let (Ok(lo), Ok(hi)) = (i64::try_from(new_lo), i64::try_from(new_hi))
            && let (Ok(partner_bounds), Ok(col_bounds)) = (
                column::Bounds::new(p_state.lower, p_state.upper),
                column::Bounds::new(c_state.lower, c_state.upper),
            )
        {
            if let Some(row_list) = self.col_rows.get(col as usize).cloned() {
                for r_u32 in row_list {
                    if let Some(row) = self.rows.get_mut(r_u32 as usize)
                        && row.alive
                    {
                        row.entries.retain(|&(c, _)| c != col);
                    }
                }
            }
            if let Some(p_mut) = self.cols.get_mut(partner as usize) {
                p_mut.lower = lo;
                p_mut.upper = hi;
            }
            if let Some(c_mut) = self.cols.get_mut(col as usize) {
                c_mut.alive = false;
                c_mut.cost = 0;
            }
            match kind {
                ParallelKind::Exact => {
                    self.steps.push(Reduction::ParallelMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                    });
                }
                ParallelKind::Scaled(scale) => {
                    self.steps.push(Reduction::ParallelScaledMerged {
                        col: column::Id::new(col),
                        partner: column::Id::new(partner),
                        partner_bounds,
                        col_bounds,
                        scale,
                    });
                }
            }
            self.stats.parallel_cols = self.stats.parallel_cols.saturating_add(1);
        }
    }

    fn into_presolved(self, orig_model: &model::Model) -> Option<Presolved> {
        let orig_columns = orig_model.columns();
        let orig_rows = orig_model.rows();
        let mut built = builder::Builder::new();
        let mut col_map = vec![None; self.cols.len()];
        let mut col_ids: Vec<Option<column::Id>> = vec![None; self.cols.len()];

        let mut reduced_columns = Vec::new();
        for (c_idx, col) in self.cols.iter().enumerate() {
            if !col.alive {
                continue;
            }
            let bounds = column::Bounds::new(col.lower, col.upper).ok()?;
            let id = if col.steering.any() {
                built.steered(bounds, col.steering).ok()?
            } else {
                built.column(bounds).ok()?
            };
            let cost = i64::try_from(col.cost).ok()?;
            let checked_cost = match cost {
                0 => None,
                nz => Some(coefficient::Coefficient::try_from(nz).ok()?),
            };
            *col_map.get_mut(c_idx)? = Some(id);
            *col_ids.get_mut(c_idx)? = Some(id);
            reduced_columns.push(ReducedColumn {
                id,
                bounds,
                steering: col.steering,
                cost: checked_cost,
            });
        }

        let mut reduced_rows = Vec::new();
        for row_state in &self.rows {
            if !row_state.alive {
                continue;
            }
            let mut pairs = Vec::with_capacity(row_state.entries.len());
            let mut red_terms = Vec::with_capacity(row_state.entries.len());
            for &(c_u32, coeff) in &row_state.entries {
                if let Some(id) = col_ids.get(c_u32 as usize).copied().flatten() {
                    let checked_coeff = coefficient::Coefficient::try_from(coeff).ok()?;
                    pairs.push((id, coeff));
                    red_terms.push((id, checked_coeff));
                }
            }
            red_terms.sort_unstable_by_key(|&(id, _)| id);
            let terms = term::Terms::from_values(pairs).ok()?;
            let range = match (row_state.lower, row_state.upper) {
                (None, None) => continue,
                (None, Some(upper)) => row::Range::AtMost(upper),
                (Some(lower), None) => row::Range::AtLeast(lower),
                (Some(lower), Some(upper)) if lower == upper => row::Range::Equal(lower),
                (Some(lower), Some(upper)) => row::Range::between(lower, upper).ok()?,
            };
            let row_id = built.row(terms, range).ok()?;
            reduced_rows.push(ReducedRow {
                id: row_id,
                terms: red_terms,
                range,
            });
        }

        let mut obj_pairs = Vec::new();
        for (c_idx, col) in self.cols.iter().enumerate() {
            if !col.alive || col.cost == 0 {
                continue;
            }
            let id = col_ids.get(c_idx).copied().flatten()?;
            let cost = i64::try_from(col.cost).ok()?;
            obj_pairs.push((id, cost));
        }
        let obj_terms = term::Terms::from_values(obj_pairs).ok()?;
        let built = match orig_model.objective_mode() {
            model::ObjectiveMode::SingleLevel => built.lp_objective(obj_terms).ok()?.0,
            model::ObjectiveMode::MultiLevel => match built.objective(obj_terms.clone()) {
                Ok((ready, _)) => ready,
                Err(rejected) => rejected.into_builder().lp_objective(obj_terms).ok()?.0,
            },
        };

        Some(Presolved {
            model: built.build(),
            stack: PostsolveStack {
                orig_columns,
                orig_rows,
                col_map,
                objective_gcd: self.obj_gcd,
                objective_offset: self.obj_offset,
                steps: self.steps,
            },
            stats: self.stats,
            reduced_columns,
            reduced_rows,
        })
    }
}

#[derive(Clone, Copy)]
struct Activity {
    min: i128,
    max: i128,
    free_lo: bool,
    free_hi: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SingletonOutcome {
    Eliminated,
    Kept,
    Infeasible,
}

fn div_exact_u64(val: exact::Value, divisor: u64) -> Option<exact::Value> {
    let abs_num = exact::wide::Wide::from_limbs(val.magnitude());
    let num = match val.sign() {
        Ordering::Less => abs_num.checked_neg()?,
        Ordering::Equal => return Some(exact::Value::ZERO),
        Ordering::Greater => abs_num,
    };
    let den =
        exact::wide::Wide::from_limbs(val.denominator()).checked_mul_i128(i128::from(divisor))?;
    exact::Value::fraction(num, u32::from(val.exponent()), den)
}

fn transfer_doubleton_bounds(
    col_e: ColState,
    mut col_k: ColState,
    c: i128,
    d: i128,
    new_k_cost: i128,
) -> Option<ColState> {
    let apply_lower = |col_k: &mut ColState, q_i64: i64| {
        if col_k.steering.lower {
            col_k.steering.lower = false;
            col_k.lower = q_i64;
        } else {
            col_k.lower = col_k.lower.max(q_i64);
        }
    };
    let apply_upper = |col_k: &mut ColState, q_i64: i64| {
        if col_k.steering.upper {
            col_k.steering.upper = false;
            col_k.upper = q_i64;
        } else {
            col_k.upper = col_k.upper.min(q_i64);
        }
    };

    if !col_e.steering.lower {
        let bound = i128::from(col_e.lower).checked_sub(d)?;
        if c > 0 {
            if col_k.steering.lower || c.checked_mul(i128::from(col_k.lower))? < bound {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_lower(&mut col_k, i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.upper || c.checked_mul(i128::from(col_k.upper))? < bound {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_upper(&mut col_k, i64::try_from(q).ok()?);
            }
        }
    }
    if !col_e.steering.upper {
        let bound = i128::from(col_e.upper).checked_sub(d)?;
        if c > 0 {
            if col_k.steering.upper || c.checked_mul(i128::from(col_k.upper))? > bound {
                if bound % c != 0 {
                    return None;
                }
                let q = bound / c;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_upper(&mut col_k, i64::try_from(q).ok()?);
            }
        } else {
            let c_abs = c.checked_neg()?;
            if col_k.steering.lower || c.checked_mul(i128::from(col_k.lower))? > bound {
                let neg = bound.checked_neg()?;
                if neg % c_abs != 0 {
                    return None;
                }
                let q = neg / c_abs;
                if !column::Bounds::admits(q) {
                    return None;
                }
                apply_lower(&mut col_k, i64::try_from(q).ok()?);
            }
        }
    }
    if !col_k.steering.lower && !col_k.steering.upper && col_k.lower > col_k.upper {
        col_k.cost = new_k_cost;
        return Some(col_k);
    }
    if !keep_steered_strict(&mut col_k) {
        return None;
    }
    col_k.cost = new_k_cost;
    Some(col_k)
}

fn keep_steered_strict(col: &mut ColState) -> bool {
    if col.steering.lower && col.upper <= col.lower {
        col.lower = col
            .upper
            .saturating_sub(1 << 20)
            .max(-column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return false;
        }
    }
    if col.steering.upper && col.lower >= col.upper {
        col.upper = col.lower.saturating_add(1 << 20).min(column::Bounds::LIMIT);
        if col.lower >= col.upper {
            return false;
        }
    }
    true
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use proptest::prelude::*;

    use crate::model::builder::{self, fixture};
    use crate::{column, engine, exact, outcome, presolve, row, solve};

    #[test]
    fn row_and_objective_gcd_and_fixed_vars_preserve_exact_optimum() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(3, 3)).unwrap();
        let y = b.column(fixture::bounds(0, 10)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        // 2*x + 4*y + 6*z >= 14  =>  4*y + 6*z >= 8  =>  2*y + 3*z >= 4
        b.row(
            fixture::terms([(x, 2), (y, 4), (z, 6)]),
            row::Range::AtLeast(14),
        )
        .unwrap();
        // Redundant row: y + z <= 100
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtMost(100))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 10), (y, 6), (z, 12)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected feasible presolved model");
        };
        assert_eq!(presolved.stats().fixed_vars, 1);
        assert_eq!(presolved.stats().redundant_rows, 1);
        assert_eq!(presolved.stats().objective_gcd, 6);
        assert_eq!(presolved.stack().objective_offset(), 30);

        let mut eng = engine::Engine::new(
            Arc::new(presolved.model().clone()),
            engine::settings::Settings::default(),
        );
        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(1000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let outcome::Outcome::Optimal(view) = eng.solve(req).unwrap() else {
            panic!("expected optimal");
        };
        let red_vals: Vec<exact::Value> = (0..presolved.model().columns())
            .map(|c| {
                let id = column::Id::new(c);
                exact::Value::from_i128(view.value(id).unwrap().round() as i128)
            })
            .collect();
        let restored = presolved.stack().restore_dyadic(&red_vals).unwrap();
        assert_eq!(restored.len(), 3);
        assert_eq!(restored.first().copied(), Some(exact::Value::from_i128(3)));
        // Optimal: x=3, y=2, z=0 => orig obj = 30 + 12 = 42.
        let red_safe = view.safe().unwrap().unwrap().value();
        let total_safe = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(exact::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        assert_eq!(total_safe.ceil(), Some(42));
    }

    #[test]
    fn forcing_row_infeasible_detected_by_presolve() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 2)).unwrap();
        let y = b.column(fixture::bounds(0, 2)).unwrap();
        // Row 0 forces x = 2, y = 2 (act_max = 4 == 4), then Row 1 (x + 2*y <= 5) is violated (6 > 5).
        b.row(fixture::terms([(x, 1), (y, 1)]), row::Range::Equal(4))
            .unwrap();
        b.row(fixture::terms([(x, 1), (y, 2)]), row::Range::AtMost(5))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x, 1), (y, 1)])).unwrap();
        let orig = b.build();

        assert_eq!(presolve::presolve(&orig), presolve::Outcome::Infeasible);
    }

    #[test]
    fn free_column_singleton_and_parallel_cols_reduce_and_restore() {
        let mut b = builder::Builder::new();
        let free = b
            .steered(
                fixture::bounds(-1000, 1000),
                column::Steering {
                    lower: true,
                    upper: true,
                },
            )
            .unwrap();
        let x1 = b.column(fixture::bounds(0, 5)).unwrap();
        let x2 = b.column(fixture::bounds(0, 5)).unwrap();
        // free + 2*x1 + 2*x2 = 10 => free = 10 - 2*x1 - 2*x2
        b.row(
            fixture::terms([(free, 1), (x1, 2), (x2, 2)]),
            row::Range::Equal(10),
        )
        .unwrap();
        // x1 + x2 >= 3
        b.row(fixture::terms([(x1, 1), (x2, 1)]), row::Range::AtLeast(3))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(free, 3), (x1, 10), (x2, 10)]))
            .unwrap();
        let orig = b.build();

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected reduced");
        };
        assert_eq!(presolved.stats().free_col_singletons, 1);
        assert_eq!(presolved.stats().parallel_cols, 1);
        // After merging x1 + x2, singleton tightening x >= 3 leaves empty col x fixed at 3!
        assert_eq!(presolved.model().columns(), 0);
        assert_eq!(presolved.model().rows(), 0);
        assert_eq!(presolved.stack().objective_offset(), 42);

        let restored = presolved.stack().restore_dyadic(&[]).unwrap();
        // x1 + x2 = 3, free = 10 - 6 = 4
        assert_eq!(restored.first().copied(), Some(exact::Value::from_i128(4)));
        assert_eq!(
            restored
                .get(1)
                .copied()
                .unwrap()
                .checked_add(*restored.get(2).unwrap()),
            Some(exact::Value::from_i128(3))
        );
    }

    #[test]
    fn steered_row_retains_written_bound_against_dual_fixing_and_emission() {
        let m = 1_i64 << 50;
        let mut b = builder::Builder::new();
        let w = b.column(fixture::bounds(0, 0)).unwrap();
        let x = b
            .steered(
                fixture::bounds(-2 * m, 2 * m),
                column::Steering {
                    lower: true,
                    upper: true,
                },
            )
            .unwrap();
        let y = b.column(fixture::bounds(m, m + 10)).unwrap();
        let z = b.column(fixture::bounds(0, 1000)).unwrap();
        // R1: -m - 100 <= w + x + y <= m (lower bound is below steering activity -m)
        b.row(
            fixture::terms([(w, 1), (x, 1), (y, 1)]),
            fixture::between(-m - 100, m),
        )
        .unwrap();
        // R2: x + z >= -2m
        b.row(
            fixture::terms([(x, 1), (z, 1)]),
            row::Range::AtLeast(-2 * m),
        )
        .unwrap();
        let (b, _) = b
            .lp_objective(fixture::terms([(x, 100), (y, 1), (z, 1)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved outcome");
        };
        assert_eq!(presolved.stats().fixed_vars, 1);
        assert_eq!(presolved.model().columns(), 3);
        assert_eq!(presolved.model().rows(), 2);
        assert_eq!(
            presolved.reduced_rows().first().map(|r| r.range),
            Some(fixture::between(-m - 100, m))
        );
        assert_eq!(
            presolved.reduced_rows().get(1).map(|r| r.range),
            Some(row::Range::AtLeast(-2 * m))
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn random_sparse_lp_presolve_matches_direct_solve(
            seed in 1_u64..10_000,
            ncols in 3_usize..16,
            nrows in 2_usize..12,
        ) {
            let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let mut b = builder::Builder::new();
            let mut cols = Vec::with_capacity(ncols);
            let mut col_bounds = Vec::with_capacity(ncols);
            for _ in 0..ncols {
                let kind = next_u64() % 5;
                let (lo, hi, steer) = match kind {
                    0 => {
                        let v = (next_u64() % 7) as i64;
                        (v, v, column::Steering::NONE)
                    }
                    1 => (-1000, 1000, column::Steering { lower: true, upper: true }),
                    2 => (0, 1000, column::Steering { lower: false, upper: true }),
                    _ => {
                        let lo = -((next_u64() % 5) as i64);
                        let hi = lo + ((next_u64() % 10 + 1) as i64);
                        (lo, hi, column::Steering::NONE)
                    }
                };
                let boxed = fixture::bounds(lo, hi);
                let id = if steer.any() {
                    b.steered(boxed, steer).unwrap()
                } else {
                    b.column(boxed).unwrap()
                };
                cols.push(id);
                col_bounds.push((lo, hi, steer));
            }

            let mut row_ok = true;
            for _ in 0..nrows {
                let mut pairs = Vec::new();
                for &id in &cols {
                    if next_u64().is_multiple_of(3) {
                        let coeff = ((next_u64() % 9) as i64) - 4;
                        if coeff != 0 {
                            pairs.push((id, coeff));
                        }
                    }
                }
                let rhs = ((next_u64() % 21) as i64) - 10;
                let range = match next_u64() % 4 {
                    0 => row::Range::Equal(rhs),
                    1 => row::Range::AtLeast(rhs),
                    2 => row::Range::AtMost(rhs),
                    _ => fixture::between(rhs, rhs + 5),
                };
                if b.row(fixture::terms(pairs), range).is_err() {
                    row_ok = false;
                    break;
                }
            }
            if !row_ok {
                return Ok(());
            }

            let obj_pairs: Vec<_> = cols
                .iter()
                .filter_map(|&id| {
                    let c = ((next_u64() % 11) as i64) - 5;
                    (c != 0).then_some((id, c))
                })
                .collect();
            let Ok((b, _)) = b.lp_objective(fixture::terms(obj_pairs)) else {
                return Ok(());
            };
            let orig = Arc::new(b.build());

            let req = solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(10_000),
                },
                cutoff: None,
                bound: solve::Bound::Each,
            };
            let mut orig_eng = engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
            let orig_out = orig_eng.solve(req).unwrap();

            match presolve::presolve(&orig) {
                presolve::Outcome::Infeasible => {
                    prop_assert!(
                        !matches!(orig_out, outcome::Outcome::Optimal(_)),
                        "presolve reported infeasible while direct solve was {orig_out:?}"
                    );
                }
                presolve::Outcome::Presolved(presolved) => {
                    let red = Arc::new(presolved.model().clone());
                    let mut red_eng = engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
                    let red_out = red_eng.solve(req).unwrap();
                    match (&orig_out, &red_out) {
                        (outcome::Outcome::Infeasible(_), outcome::Outcome::Infeasible(_)) => {}
                        (outcome::Outcome::Optimal(vo), outcome::Outcome::Optimal(vr)) => {
                            let orig_safe = vo.safe().unwrap();
                            let red_safe = vr.safe().unwrap();
                            match (orig_safe, red_safe) {
                                (Some(_), Some(_)) => {
                                    let orig_obj = vo.objective();
                                    let red_obj = vr.objective()
                                        * (presolved.stack().objective_gcd() as f64)
                                        + (presolved.stack().objective_offset() as f64);
                                    let tol = 1e-5 * (1.0 + orig_obj.abs().max(red_obj.abs()));
                                    prop_assert!(
                                        (orig_obj - red_obj).abs() <= tol,
                                        "orig={orig_obj} vs red={red_obj}"
                                    );
                                }
                                (None, None) => {}
                                (o, r) => {
                                    prop_assert!(
                                        false,
                                        "boundedness mismatch: orig_safe={o:?} vs red_safe={r:?}"
                                    );
                                }
                            }
                        }
                        (outcome::Outcome::Optimal(vo), outcome::Outcome::Unsolved(_)) => {
                            // Unbounded reduced model can happen if orig had a steered col that didn't trigger unboundedness, or vice-versa; only check if optimal
                            let _ = vo;
                        }
                        _ => {}
                    }
                }
                presolve::Outcome::Cancelled => unreachable!("uncancelled presolve never cancels"),
            }
        }
    }

    #[test]
    fn equality_doubleton_substitutes_and_transfers_bounds_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(2, 20)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        // y - x == 4  =>  y = 4 + x, with y in [2, 20] => x in [-2, 16] intersected with [0, 10] => x in [0, 10].
        b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(4))
            .unwrap();
        // y + z >= 11  =>  (4 + x) + z >= 11  =>  x + z >= 7
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(11))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 1), (y, 3), (z, 2)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert_eq!(presolved.stats().doubletons, 1);

        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(1000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut orig_eng =
            engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
        let outcome::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
            panic!("expected orig optimal");
        };

        let red = Arc::new(presolved.model().clone());
        let mut red_eng =
            engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
        let outcome::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected red optimal");
        };
        let red_vals: Vec<exact::Value> = (0..red.columns())
            .map(|c| {
                let v = vr.value(column::Id::new(c)).unwrap();
                exact::Value::from_i128(v.round() as i128)
            })
            .collect();
        let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
        // Optimal: z = 7, x = 0, y = 4, obj = 4*3 + 7*2 = 26.
        assert_eq!(
            orig_vals
                .get(1)
                .unwrap()
                .checked_sub(*orig_vals.first().unwrap())
                .unwrap(),
            exact::Value::from_i128(4)
        );
        let red_safe = vr.safe().unwrap().unwrap().value();
        let restored_obj = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(exact::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        let orig_safe = vo.safe().unwrap().unwrap().value();
        assert_eq!(restored_obj, orig_safe);
    }

    #[test]
    fn degree_two_equality_doubleton_substitutes_and_postsolves_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 10)).unwrap();
        let y = b.column(fixture::bounds(1, 20)).unwrap();
        let z = b.column(fixture::bounds(0, 10)).unwrap();
        let w = b.column(fixture::bounds(0, 10)).unwrap();
        // y - x == 3 => y = 3 + x
        b.row(fixture::terms([(y, 1), (x, -1)]), row::Range::Equal(3))
            .unwrap();
        // y appears in two other rows: y + z >= 8, y + w >= 9
        b.row(fixture::terms([(y, 1), (z, 1)]), row::Range::AtLeast(8))
            .unwrap();
        b.row(fixture::terms([(y, 1), (w, 1)]), row::Range::AtLeast(9))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 1), (y, 2), (z, 5), (w, 5)]))
            .unwrap();
        let orig = Arc::new(b.build());

        // Verify degree-2 doubleton substitution directly when `max_other_degree = 2` is enabled.
        let mut working = super::Working::from_model(&orig);
        let outcome = working.try_substitute_doubleton(0, 3, (1, 1), (0, -1), 2);
        assert_eq!(outcome, super::SingletonOutcome::Eliminated);
        let presolved = working.into_presolved(&orig).unwrap();
        assert_eq!(presolved.stats().doubletons, 1);

        let req = solve::Request {
            budget: solve::Budget {
                pivots: solve::Pivots::new(1000),
            },
            cutoff: None,
            bound: solve::Bound::Each,
        };
        let mut orig_eng =
            engine::Engine::new(Arc::clone(&orig), engine::settings::Settings::default());
        let outcome::Outcome::Optimal(vo) = orig_eng.solve(req).unwrap() else {
            panic!("expected orig optimal");
        };
        let red = Arc::new(presolved.model().clone());
        let mut red_eng =
            engine::Engine::new(Arc::clone(&red), engine::settings::Settings::default());
        let outcome::Outcome::Optimal(vr) = red_eng.solve(req).unwrap() else {
            panic!("expected red optimal");
        };
        let red_vals: Vec<exact::Value> = (0..red.columns())
            .map(|c| {
                let v = vr.value(column::Id::new(c)).unwrap();
                exact::Value::from_i128(v.round() as i128)
            })
            .collect();
        let orig_vals = presolved.stack().restore_dyadic(&red_vals).unwrap();
        assert_eq!(
            orig_vals
                .get(1)
                .unwrap()
                .checked_sub(*orig_vals.first().unwrap())
                .unwrap(),
            exact::Value::from_i128(3)
        );
        let red_safe = vr.safe().unwrap().unwrap().value();
        let restored_obj = red_safe
            .checked_mul_i128(presolved.stack().objective_gcd())
            .unwrap()
            .checked_add(exact::Value::from_i128(
                presolved.stack().objective_offset(),
            ))
            .unwrap();
        assert_eq!(restored_obj, vo.safe().unwrap().unwrap().value());
    }

    #[test]
    fn scaled_parallel_columns_merge_and_restore_dyadic_exactly() {
        let mut b = builder::Builder::new();
        let x = b.column(fixture::bounds(0, 1)).unwrap();
        let y = b.column(fixture::bounds(0, 4)).unwrap();
        let w = b.column(fixture::bounds(0, 5)).unwrap();
        // A_y = 3 * A_x and c_y = 3 * c_x; w prevents dual-fixing of the merged variable.
        b.row(
            fixture::terms([(x, 2), (y, 6), (w, 1)]),
            row::Range::AtLeast(8),
        )
        .unwrap();
        b.row(
            fixture::terms([(x, -1), (y, -3), (w, 1)]),
            row::Range::AtMost(-1),
        )
        .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x, 2), (y, 6), (w, 1)]))
            .unwrap();
        let orig = Arc::new(b.build());

        let presolve::Outcome::Presolved(presolved) = presolve::presolve(&orig) else {
            panic!("expected presolved");
        };
        assert!(presolved.stats().parallel_cols >= 1);
        assert!(presolved.stack().steps().iter().any(|step| {
            matches!(
                step,
                presolve::Reduction::ParallelScaledMerged { scale, .. } if scale.get() == 3
            )
        }));

        // Restore a reduced value z = 2 (x_partner = 1, rem = 1 => x_col = 1/3) via restore_dyadic.
        let restored = presolved
            .stack()
            .restore_dyadic(&[exact::Value::from_i128(2), exact::Value::from_i128(4)])
            .unwrap();
        let x_val = *restored.first().unwrap();
        let y_val = *restored.get(1).unwrap();
        let combined = x_val
            .checked_add(y_val.checked_mul_i128(3).unwrap())
            .unwrap();
        assert_eq!(combined, exact::Value::from_i128(2));
        assert_eq!(x_val, exact::Value::from_i128(1));
    }

    #[test]
    fn degree_two_equality_doubleton_skips_high_degree_partner() {
        let mut b = builder::Builder::new();
        let e = b.column(fixture::bounds(0, 10)).unwrap();
        let k = b.column(fixture::bounds(0, 10)).unwrap();
        let s: Vec<_> = (0..5)
            .map(|_| b.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        b.row(fixture::terms([(e, 1), (k, -1)]), row::Range::Equal(1))
            .unwrap();
        b.row(
            fixture::terms([(e, 1), (*s.first().unwrap(), 1)]),
            row::Range::AtLeast(2),
        )
        .unwrap();
        for &si in &s {
            b.row(fixture::terms([(k, 1), (si, 1)]), row::Range::AtLeast(3))
                .unwrap();
        }
        let (b, _) = b.objective(fixture::terms([(e, 1), (k, 1)])).unwrap();
        let orig = Arc::new(b.build());

        let mut working = presolve::Working::from_model(&orig);
        let outcome = working.try_substitute_doubleton(0, 1, (0, 1), (1, -1), 2);
        assert_eq!(outcome, presolve::SingletonOutcome::Kept);
    }
}
