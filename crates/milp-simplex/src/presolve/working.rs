//! Mutable presolve workspace, state records, and reduced model emission.
//!
//! # References
//!
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical Programming 71(2):221-245.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020). Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;

use milp_core::clock;
use milp_exact::{value, wide};

use crate::model::{column, term};
use crate::{presolve, session};

mod model;

/// A computed endpoint or coefficient failed an exactness, divisibility or range check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rejected;

/// `value` as a finite column or row endpoint.
pub(super) fn endpoint(value: i128) -> Result<i64, Rejected> {
    if !column::Bounds::admits(value) {
        return Err(Rejected);
    }
    i64::try_from(value).map_err(|_| Rejected)
}

/// `value` as a row coefficient.
pub(super) fn coefficient(value: i128) -> Result<i64, Rejected> {
    if value.abs() > i128::from(term::Coefficient::LIMIT) {
        return Err(Rejected);
    }
    i64::try_from(value).map_err(|_| Rejected)
}

/// Charges one scan step, or ends the pass where it was cancelled or its frame has run out.
pub(super) fn tick(
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(), WorkingStatus> {
    if clock::CancelToken::any_cancelled(cancel) {
        return Err(WorkingStatus::Cancelled);
    }
    clock.record(clock::CounterFamily::Scan, 1);
    if clock.is_frame_expired() {
        return Err(WorkingStatus::Ready);
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EntityStatus {
    Alive,
    Eliminated,
}

impl EntityStatus {
    #[inline]
    pub(super) const fn is_alive(self) -> bool {
        matches!(self, EntityStatus::Alive)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SideFreedom {
    Bounded,
    Steered,
}

impl SideFreedom {
    #[inline]
    pub(super) const fn join(self, role: column::SideRole) -> Self {
        if role.is_steering() {
            SideFreedom::Steered
        } else {
            self
        }
    }

    #[inline]
    pub(super) const fn is_bounded(self) -> bool {
        matches!(self, SideFreedom::Bounded)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StrictBounds {
    Valid,
    Infeasible,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkingStatus {
    Ready,
    Infeasible,
    Cancelled,
}

#[derive(Clone, Copy)]
pub(super) struct ColState {
    pub(super) lower: i64,
    pub(super) upper: i64,
    pub(super) steering: column::Steering,
    pub(super) cost: i128,
    pub(super) status: EntityStatus,
}

impl ColState {
    /// Whether the column owns both its sides and they meet.
    #[inline]
    pub(super) fn is_fixed(&self) -> bool {
        !self.steering.any() && self.lower == self.upper
    }

    /// Whether the column owns both its sides and they cross.
    #[inline]
    pub(super) fn is_crossed(&self) -> bool {
        !self.steering.any() && self.lower > self.upper
    }

    /// Takes `lower` over a steering side, or tightens an owned one to it.
    #[inline]
    pub(super) fn raise_lower(&mut self, lower: i64) {
        if self.steering.lower.is_steering() {
            self.steering.lower = column::SideRole::Owned;
            self.lower = lower;
        } else {
            self.lower = self.lower.max(lower);
        }
    }

    /// Takes `upper` over a steering side, or tightens an owned one to it.
    #[inline]
    pub(super) fn cut_upper(&mut self, upper: i64) {
        if self.steering.upper.is_steering() {
            self.steering.upper = column::SideRole::Owned;
            self.upper = upper;
        } else {
            self.upper = self.upper.min(upper);
        }
    }
}

/// Which passes have nothing left to find in a row until it or one of its columns changes.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct RowSeen {
    /// The row pass has visited it.
    pub(super) pruned: bool,
    /// Its activity tightens none of its columns.
    pub(super) propagated: bool,
}

#[derive(Clone)]
pub(super) struct RowState {
    pub(super) lower: Option<i64>,
    pub(super) upper: Option<i64>,
    pub(super) status: EntityStatus,
    pub(super) seen: RowSeen,
    /// In ascending column order, one entry per live column.
    pub(super) entries: Vec<(u32, i64)>,
}

impl RowState {
    /// The row's coefficient on `col`, `None` where it has no entry.
    #[inline]
    pub(super) fn coefficient(&self, col: u32) -> Option<i64> {
        let at = self.entries.binary_search_by_key(&col, |&(c, _)| c).ok()?;
        self.entries.get(at).map(|&(_, coeff)| coeff)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingFixes {
    Needed,
    Clear,
}

/// One step of a presolve round, in the order [`PASSES`] gives.
#[derive(Clone, Copy)]
enum Pass {
    PendingFixes,
    Rows,
    FreeSingletons,
    InequalitySingletons,
    Activity,
    ParallelRows,
    Columns,
    Equalities,
}

const PASSES: [Pass; 8] = [
    Pass::PendingFixes,
    Pass::Rows,
    Pass::FreeSingletons,
    Pass::InequalitySingletons,
    Pass::Activity,
    Pass::ParallelRows,
    Pass::Columns,
    Pass::Equalities,
];

#[derive(Clone)]
pub(super) struct Working {
    pub(super) cols: Vec<ColState>,
    pub(super) rows: Vec<RowState>,
    /// Each column's rows in ascending order, eliminated ones among them.
    pub(super) col_rows: Vec<Vec<u32>>,
    pub(super) col_deg: Vec<u32>,
    pub(super) steps: Vec<presolve::Reduction>,
    pub(super) obj_offset: i128,
    pub(super) obj_gcd: i128,
    pub(super) extra_costs: Vec<Vec<i128>>,
    pub(super) extra_offsets: Vec<i128>,
    pub(super) extra_gcds: Vec<i128>,
    pub(super) stats: presolve::Stats,
    pub(super) pending_fixes: PendingFixes,
}

impl Working {
    #[inline]
    pub(super) fn num_objectives(&self) -> usize {
        self.extra_costs.len().saturating_add(1)
    }

    #[inline]
    pub(super) fn is_single_objective(&self) -> bool {
        self.extra_costs.is_empty()
    }

    #[inline]
    pub(super) fn col_cost(
        &self,
        obj_idx: usize,
        col_idx: usize,
    ) -> Result<i128, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"working::col_cost",
        };
        if obj_idx == 0 {
            self.cols.get(col_idx).map(|c| c.cost).ok_or(missing)
        } else {
            self.extra_costs
                .get(obj_idx - 1)
                .and_then(|row| row.get(col_idx))
                .copied()
                .ok_or(missing)
        }
    }

    #[inline]
    pub(super) fn obj_offset_at(&self, obj_idx: usize) -> Result<i128, session::InvariantError> {
        if obj_idx == 0 {
            return Ok(self.obj_offset);
        }
        self.extra_offsets
            .get(obj_idx - 1)
            .copied()
            .ok_or(session::InvariantError {
                at: &"working::obj_offset_at",
            })
    }

    #[inline]
    pub(super) fn set_col_cost(&mut self, obj_idx: usize, col_idx: usize, value: i128) {
        if obj_idx == 0 {
            if let Some(col) = self.cols.get_mut(col_idx) {
                col.cost = value;
            }
        } else if let Some(dst) = self
            .extra_costs
            .get_mut(obj_idx - 1)
            .and_then(|row| row.get_mut(col_idx))
        {
            *dst = value;
        }
    }

    #[inline]
    pub(super) fn zero_col_all_costs(&mut self, col_idx: usize) {
        if let Some(col) = self.cols.get_mut(col_idx) {
            col.cost = 0;
        }
        for row in &mut self.extra_costs {
            if let Some(dst) = row.get_mut(col_idx) {
                *dst = 0;
            }
        }
    }

    /// The column's cost in the first objective that has one, zero where none does.
    pub(super) fn first_nonzero_cost(
        &self,
        col_idx: usize,
    ) -> Result<i128, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"working::first_nonzero_cost",
        };
        let mut cost = self.cols.get(col_idx).ok_or(missing)?.cost;
        for row in &self.extra_costs {
            if cost != 0 {
                break;
            }
            cost = *row.get(col_idx).ok_or(missing)?;
        }
        Ok(cost)
    }

    pub(super) fn eliminate_row(&mut self, r_idx: usize) {
        let Some(row) = self.rows.get_mut(r_idx) else {
            return;
        };
        if !row.status.is_alive() {
            return;
        }
        row.status = EntityStatus::Eliminated;
        for &(c_u32, a) in &row.entries {
            if a != 0
                && self
                    .cols
                    .get(c_u32 as usize)
                    .is_some_and(|c| c.status.is_alive())
                && let Some(deg) = self.col_deg.get_mut(c_u32 as usize)
            {
                *deg = deg.saturating_sub(1);
            }
        }
    }

    fn row_elimination_count(&self) -> u64 {
        let stats = &self.stats;
        u64::from(stats.rows.empty_rows)
            .saturating_add(u64::from(stats.rows.singleton_rows))
            .saturating_add(u64::from(stats.rows.redundant_rows))
            .saturating_add(u64::from(stats.rows.forcing_rows))
            .saturating_add(u64::from(stats.rows.parallel_rows))
            .saturating_add(u64::from(stats.columns.free_col_singletons))
            .saturating_add(u64::from(stats.columns.dual_col_singletons))
            .saturating_add(u64::from(stats.columns.doubletons))
            .saturating_add(u64::from(stats.columns.aggregations))
    }

    /// Replaces the state of `col`, whose rows then need another look.
    pub(super) fn update_col(&mut self, col: u32, state: ColState) {
        if let Some(slot) = self.cols.get_mut(col as usize) {
            *slot = state;
        }
        for &row in self.col_rows.get(col as usize).into_iter().flatten() {
            if let Some(row) = self.rows.get_mut(row as usize) {
                row.seen = RowSeen::default();
            }
        }
    }

    /// Runs rounds of [`PASSES`] until every pass in turn has found nothing, `config` allows no
    /// more, or the frame expires.
    pub(super) fn run(
        &mut self,
        config: presolve::PresolveConfig,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<WorkingStatus, session::InvariantError> {
        clock.record(clock::CounterFamily::Scan, self.reduce_row_gcds());
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(WorkingStatus::Cancelled);
        }

        let mut columns_seen = None;
        // Passes since the last one that changed anything; each depends on the state alone.
        let mut quiet = 0_usize;
        let rounds = (0..config.max_rounds).flat_map(|_| PASSES);
        for pass in rounds {
            if quiet == PASSES.len() || clock.is_frame_expired() {
                break;
            }
            let before = self.stats;
            let status = self.run_pass(pass, &mut columns_seen, config, cancel, clock)?;
            if status != WorkingStatus::Ready {
                return Ok(status);
            }
            if clock::CancelToken::any_cancelled(cancel) {
                return Ok(WorkingStatus::Cancelled);
            }
            quiet = if self.stats == before { quiet + 1 } else { 0 };
        }

        if !clock.is_frame_expired() {
            let obj_scan = self.reduce_objective_gcd()?;
            clock.record(clock::CounterFamily::Scan, obj_scan);
        }
        Ok(WorkingStatus::Ready)
    }

    /// `columns_seen` is the row elimination count [`Pass::Columns`] last ran at.
    fn run_pass(
        &mut self,
        pass: Pass,
        columns_seen: &mut Option<u64>,
        config: presolve::PresolveConfig,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<WorkingStatus, session::InvariantError> {
        let (status, scanned) = match pass {
            Pass::PendingFixes if self.pending_fixes == PendingFixes::Needed => {
                self.pending_fixes = PendingFixes::Clear;
                self.fix_initially_fixed_vars()?
            }
            Pass::PendingFixes => (WorkingStatus::Ready, 0),
            Pass::Rows => self.process_rows()?,
            Pass::FreeSingletons => (WorkingStatus::Ready, self.eliminate_free_col_singletons()?),
            Pass::InequalitySingletons => (
                WorkingStatus::Ready,
                self.eliminate_inequality_col_singletons()?,
            ),
            Pass::Activity => {
                let status =
                    self.propagate_activity_bounds(config.activity_passes, cancel, clock)?;
                (status, 0)
            }
            Pass::ParallelRows => (self.reduce_parallel_rows(cancel, clock), 0),
            Pass::Columns => {
                if columns_seen.is_none_or(|seen| self.row_elimination_count() > seen) {
                    self.reduce_columns(clock)?;
                    *columns_seen = Some(self.row_elimination_count());
                }
                (WorkingStatus::Ready, 0)
            }
            Pass::Equalities => (self.aggregate_equalities(config, cancel, clock)?, 0),
        };
        clock.record(clock::CounterFamily::Scan, scanned);
        Ok(status)
    }

    fn reduce_columns(
        &mut self,
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let empty_scan = self.eliminate_empty_cols()?;
        clock.record(clock::CounterFamily::Scan, empty_scan);
        if !self.is_single_objective() || clock.is_frame_expired() {
            return Ok(());
        }
        let dual_scan = self.dual_fix_cols()?;
        clock.record(clock::CounterFamily::Scan, dual_scan);
        if !clock.is_frame_expired() {
            let par_scan = self.reduce_parallel_cols()?;
            clock.record(clock::CounterFamily::Scan, par_scan);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct Activity {
    pub(super) min: i128,
    pub(super) max: i128,
    pub(super) lower_freedom: SideFreedom,
    pub(super) upper_freedom: SideFreedom,
    /// The most one column that owns both its sides moves the row.
    widest: i128,
}

impl Activity {
    /// The range `entries` span over the columns `col_at` gives, `None` where it leaves `i128`.
    pub(super) fn of<'a>(
        entries: &[(u32, i64)],
        col_at: impl Fn(u32) -> Option<&'a ColState>,
    ) -> Option<Activity> {
        let mut act = Activity {
            min: 0,
            max: 0,
            lower_freedom: SideFreedom::Bounded,
            upper_freedom: SideFreedom::Bounded,
            widest: 0,
        };
        for &(slot, a) in entries {
            let col = col_at(slot)?;
            let (low, low_role, high, high_role) = match a.cmp(&0) {
                Ordering::Greater => (col.lower, col.steering.lower, col.upper, col.steering.upper),
                Ordering::Less => (col.upper, col.steering.upper, col.lower, col.steering.lower),
                Ordering::Equal => continue,
            };
            act.lower_freedom = act.lower_freedom.join(low_role);
            act.upper_freedom = act.upper_freedom.join(high_role);
            let low = i128::from(a).checked_mul(i128::from(low))?;
            let high = i128::from(a).checked_mul(i128::from(high))?;
            act.min = act.min.checked_add(low)?;
            act.max = act.max.checked_add(high)?;
            if !low_role.is_steering() && !high_role.is_steering() {
                act.widest = act.widest.max(high.saturating_sub(low));
            }
        }
        Some(act)
    }

    /// Whether no value of the activity lies in `lower..=upper`.
    pub(super) fn misses(&self, lower: Option<i64>, upper: Option<i64>) -> bool {
        (self.upper_freedom.is_bounded() && lower.is_some_and(|lo| self.max < i128::from(lo)))
            || (self.lower_freedom.is_bounded()
                && upper.is_some_and(|hi| self.min > i128::from(hi)))
    }

    /// Whether a row holding this activity in `lower..=upper` could tighten one of its columns.
    ///
    /// A side does so only where a column can use up its slack alone (Achterberg et al. 2020).
    /// Beside a free column it is taken to.
    pub(super) fn may_tighten(&self, lower: Option<i64>, upper: Option<i64>) -> bool {
        lower.is_some_and(|lower| {
            !self.upper_freedom.is_bounded()
                || self.max.saturating_sub(i128::from(lower)) < self.widest
        }) || upper.is_some_and(|upper| {
            !self.lower_freedom.is_bounded()
                || i128::from(upper).saturating_sub(self.min) < self.widest
        })
    }
}

pub(super) fn div_exact_u64(val: value::Value, divisor: u64) -> Option<value::Value> {
    let abs_num = wide::Wide::from_limbs(val.magnitude());
    let num = match val.sign() {
        Ordering::Less => abs_num.checked_neg()?,
        Ordering::Equal => return Some(value::Value::ZERO),
        Ordering::Greater => abs_num,
    };
    let den = wide::Wide::from_limbs(val.denominator()).checked_mul_i128(i128::from(divisor))?;
    value::Value::fraction(num, u32::from(val.exponent()), den)
}
